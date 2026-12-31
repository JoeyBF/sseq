//! The values of a lift over the classical algebra where its target has filtration zero.

use std::{ops::Range, sync::Arc};

use fp::{matrix::Subspace, prime::TWO, vector::FpVector};
use maybe_rayon::prelude::*;
use rustc_hash::FxHashMap;

use super::doubled::{DoubledLift, Elt, Sum, collect, monomials, ones, operation_degree, times};
use crate::{
    algebraic_novikov::{QMono, qmono_len},
    koszul_lift::gen_degree,
    motivic::{
        cochain::{self, Entries},
        equation::known_before,
    },
    tau_lift::{Backbone, Gen},
};

/// The values of $X_p$ on $\Gamma \otimes P_{s + 2p}$.
pub struct Start {
    /// The largest degree they are known in.
    pub(super) max_t: i32,
    /// Those that are not zero.
    pub(super) values: FxHashMap<Gen, Arc<Elt>>,
}

/// How [`Start`] was found.
pub struct Found {
    /// The number of basis cochains.
    pub unknowns: usize,
    /// The dimension of the cohomology the solution can be changed by.
    pub classes: usize,
    /// The number of cells with a value that is not zero.
    pub nonzero: usize,
}

/// The basis of the cochains on some cells: a cell and a monomial.
struct Basis {
    by_cell: Vec<(Gen, Range<usize>)>,
    elements: Vec<(Gen, QMono)>,
    index: FxHashMap<(Gen, QMono), usize>,
}

/// The cochains the obstruction to $X_p$ lives in, and the image of the coboundary into them.
pub struct Reduction {
    to: Basis,
    image: Subspace,
}

/// There is no $X_p$ given those before.
#[derive(Debug)]
pub struct NoSolution {
    pub p: u32,
}

impl<'l, B: Backbone + Sync> dyn DoubledLift<B> + 'l {
    /// The length of the monomials that $X_p$ has on a cell.
    pub(super) fn length(&self, p: u32, g: &Gen) -> i32 {
        qmono_len(&g.2) as i32 + 2 * p as i32 - self.order() as i32
    }

    /// Finds the values of $X_p$ on $\Gamma \otimes P_{s + 2p}$, which take values in
    /// $\Gamma \otimes P_0$, on the cells of degree at most `max_t`. Not to be called from several
    /// threads at once.
    ///
    /// Modulo boundaries $\Gamma \otimes P_0$ is $\Gamma$, so that they are a cochain on $P$ with
    /// values in the operators on $\Gamma$ that change length by $2p - m$, and the equation gives its
    /// coboundary in terms of $X_i$ for $i < p$. The class $i$ of a basis of the cohomology is added
    /// to the solution if `choose(i)`.
    pub(super) fn find_start(
        &self,
        p: u32,
        max_t: i32,
        choose: impl Fn(usize) -> bool,
    ) -> Result<Found, NoSolution> {
        let a = self.shift().0 + 2 * p as i32;
        let [before, from, to] = [a - 1, a, a + 1].map(|a| self.cochains(p, a, max_t));
        let dims = |x: &Basis, y: &Basis| (x.elements.len(), y.elements.len());
        self.fill_for(p, &to);
        let want: Vec<Vec<usize>> = (to.by_cell.iter())
            .map(|x| x.0)
            .collect::<Vec<_>>()
            .into_maybe_par_iter()
            .map(|y| {
                let hit = self.obstruction(p, y).into_iter();
                hit.map(|k| to.index[&(y, k)]).collect()
            })
            .collect();
        let entries = self.coboundary(&from, &to);
        let solution = cochain::solve(dims(&from, &to), &entries, want.into_iter().flatten());
        let mut c = solution.cochain.ok_or(NoSolution { p })?;
        let coboundaries = self.coboundary(&before, &from);
        let cocycles = solution.cocycles.iter().map(|z| z.to_owned());
        let classes = cochain::classes(cocycles, dims(&before, &from), &coboundaries);
        for (i, z) in classes.iter().enumerate() {
            if choose(i) {
                c.add(z, 1);
            }
        }
        let mut on: FxHashMap<Gen, Sum> = FxHashMap::default();
        for (i, _) in c.iter_nonzero() {
            let (x, k) = from.elements[i];
            (self.context()).add(on.entry(x).or_default(), (0, (0, 0), k), 0);
        }
        let found = Found {
            unknowns: from.elements.len(),
            classes: classes.len(),
            nonzero: on.len(),
        };
        let values = (on.into_iter())
            .map(|(x, e)| (x, Arc::new(collect(e))))
            .collect();
        (self.values().starts).insert(p, Arc::new(Start { max_t, values }));
        Ok(found)
    }

    /// What is left of the obstruction to $X_p$ once reduced modulo coboundaries: zero exactly when [`Self::find_start`] has a solution, and linear in the
    /// obstruction.
    pub(super) fn residual(&self, p: u32, reduction: &Reduction) -> FpVector {
        let to = &reduction.to;
        self.fill_for(p, to);
        let want: Vec<Vec<usize>> = (to.by_cell.iter())
            .map(|x| x.0)
            .collect::<Vec<_>>()
            .into_maybe_par_iter()
            .map(|y| {
                let hit = self.obstruction(p, y).into_iter();
                hit.map(|k| to.index[&(y, k)]).collect()
            })
            .collect();
        let mut out = FpVector::new(TWO, to.elements.len());
        for i in want.into_iter().flatten() {
            out.add_basis_element(i, 1);
        }
        reduction.image.reduce(out.as_slice_mut());
        out
    }

    /// What [`Self::residual`] reduces by for $X_p$ on cells of degree at most `max_t`, which does
    /// not depend on the values.
    pub(super) fn reduction(&self, p: u32, max_t: i32) -> Reduction {
        let a = self.shift().0 + 2 * p as i32;
        let [from, to] = [a, a + 1].map(|a| self.cochains(p, a, max_t));
        let entries = self.coboundary(&from, &to);
        let image = cochain::image((from.elements.len(), to.elements.len()), &entries);
        Reduction { to, image }
    }

    /// The dimension of the classes [`Self::find_start`] chooses between on cells of degree at most
    /// `max_t`, restricted to those of degree at most `low`.
    pub fn choices(&self, p: u32, max_t: i32, low: i32) -> usize {
        let a = self.shift().0 + 2 * p as i32;
        let [from, to] = [a, a + 1].map(|a| self.cochains(p, a, max_t));
        let [before, below] = [a - 1, a].map(|a| self.cochains(p, a, low));
        let entries = self.coboundary(&from, &to);
        let dims = (from.elements.len(), to.elements.len());
        let cocycles = cochain::solve(dims, &entries, []).cocycles;
        let restricted = cocycles.iter().map(|z| {
            let mut out = FpVector::new(TWO, below.elements.len());
            for (i, _) in z.iter_nonzero() {
                if let Some(&j) = below.index.get(&from.elements[i]) {
                    out.add_basis_element(j, 1);
                }
            }
            out
        });
        let dims = (before.elements.len(), below.elements.len());
        cochain::classes(restricted, dims, &self.coboundary(&before, &below)).len()
    }

    /// The cochains for $X_p$ on the cells of degree at most `max_t` on $P_a$ that determine it.
    fn cochains(&self, p: u32, a: i32, max_t: i32) -> Basis {
        let mut out = Basis {
            by_cell: Vec::new(),
            elements: Vec::new(),
            index: FxHashMap::default(),
        };
        let bb = self.context().bb;
        for t in (0..=max_t / 2).filter(|_| a >= 0) {
            for z in 0..bb.num_gens(a, t) as u32 {
                for len in 0..=self.order() {
                    let top = (max_t - 2 * t - len as i32).div_euclid(2);
                    for k in (0..=top).flat_map(|d| monomials(len, d)) {
                        out.push(self, p, (a, (t, z), k));
                    }
                }
            }
        }
        out
    }

    /// The coboundary $c \mapsto c d$ from the cochains on `from` to those on `to`.
    fn coboundary(&self, from: &Basis, to: &Basis) -> Entries {
        let context = self.context();
        let on: FxHashMap<Gen, Range<usize>> = from.by_cell.iter().cloned().collect();
        let equation = self.equation();
        let differential = equation.source_differential(self);
        let entries: Vec<Entries> = (to.by_cell.iter())
            .map(|x| x.0)
            .collect::<Vec<_>>()
            .into_maybe_par_iter()
            .map(|y| {
                let mut entries = Vec::new();
                for (x, c) in differential.on_cell(0, y).iter() {
                    let d = operation_degree(gen_degree(&y), x) as usize;
                    for i in on.get(x).into_iter().flat_map(Clone::clone) {
                        for r in ones(c).map(|j| context.products.exponents[d][j]) {
                            let up = context.source.up(r, from.elements[i].1).into_iter();
                            entries.extend(up.map(|k| (i, to.index[&(y, k)])));
                        }
                    }
                }
                entries
            })
            .collect();
        entries.into_iter().flatten().collect()
    }

    /// Computes what [`Self::obstruction`] reads on the generators of `on`.
    fn fill_for(&self, p: u32, on: &Basis) {
        for term in self.equation().terms() {
            if let Some(last) = known_before(p, term).last() {
                let xs = on.by_cell.iter().map(|x| ((x.0.0, x.0.1), last));
                term.0.of(self).fill(xs.collect());
            }
        }
    }

    /// The part at $\tau^p$ of the equation on `y`, where it lands in filtration zero, modulo
    /// boundaries and without $X_p$: a sum of the monomials given.
    fn obstruction(&self, p: u32, y: Gen) -> Vec<QMono> {
        let context = self.context();
        let mut out = Vec::new();
        for term in self.equation().terms() {
            let (l, r) = (term.0.of(self), term.1.of(self));
            let t = gen_degree(&y) - l.shift().1;
            for i in known_before(p, term) {
                for (g, c) in l.on_cell(i, y).iter() {
                    let ks = r.modulo_boundaries(p - i, *g);
                    if ks.is_empty() {
                        continue;
                    }
                    let exponents = &context.products.exponents[operation_degree(t, g) as usize];
                    for j in ones(c) {
                        out.extend(ks.iter().flat_map(|&k| context.source.up(exponents[j], k)));
                    }
                }
            }
        }
        out
    }

    /// $X_p$ on a cell taken to $\Gamma \otimes P_0$, modulo boundaries.
    fn modulo_boundaries(&self, p: u32, g: Gen) -> Vec<QMono> {
        let context = self.context();
        let t = gen_degree(&g) - self.shift().1;
        if self.order() == 0 && p > 0 {
            // The values are in Gamma itself, and there is no need to act on it.
            let value = self.value(p, (g.0, g.1));
            return (value.iter())
                .filter_map(|(m, _)| times(&g.2, &m.2))
                .collect();
        }
        let mut out = Vec::new();
        for (m, c) in self.on_cell(p, g).iter() {
            let exponents = &context.products.exponents[operation_degree(t, m) as usize];
            out.extend(ones(c).flat_map(|j| context.source.up(exponents[j], m.2)));
        }
        out
    }
}

impl Basis {
    /// Adds the cochains for $X_p$ on the cell `g`.
    fn push<B: Backbone + Sync>(&mut self, lift: &(dyn DoubledLift<B> + '_), p: u32, g: Gen) {
        let (len, t) = (lift.length(p, &g), gen_degree(&g) - lift.shift().1);
        if len <= 0 || t < len {
            return;
        }
        let first = self.elements.len();
        for k in monomials(len as u32, (t - len) / 2) {
            self.index.insert((g, k), self.elements.len());
            self.elements.push((g, k));
        }
        if first < self.elements.len() {
            self.by_cell.push((g, first..self.elements.len()));
        }
    }
}
