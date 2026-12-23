//! Maps of the resolution on cells with every $Q_i$ set to zero, solved over the classical algebra.

use std::sync::{Arc, OnceLock};

use fp::{matrix::AugmentedMatrix, prime::TWO, vector::FpVector};
use maybe_rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::{
    algebraic_novikov::{QMono, qmono_len},
    koszul_lift::gen_degree,
    motivic::{
        lift::Factor,
        tensored::{
            doubled::{
                Context, DoubledLift, Elt, Sum, Values, collect, monomials, ones, operation_degree,
            },
            theta::Thetas,
        },
    },
    tau_lift::{Backbone, Gen},
};

/// The map $\Phi = \sum \tau^p \Phi_p$ from $\Gamma \otimes P_\bullet$ to itself that a cocycle
/// on cells $x \otimes \gamma_K$ gives.
///
/// Let $m$ be the largest $|K|$, and $x$ be in $P_s$ for those with it. Then $\Phi$ is a differential
/// operator of order $m$ on $\Gamma$, and
/// $$\Phi_p \colon \Gamma_l \otimes P_a \to \Gamma_{l + 2p - m} \otimes P_{a - 2p - s}.$$
/// For $m = 0$, a classical cocycle, it is linear over $\Gamma$. For $h_0$, on
/// $1 \otimes \gamma_0$, it is the derivation $\partial_0$ and terms linear over $\Gamma$.
pub struct CellMap<'a, B> {
    thetas: &'a Thetas<'a, B>,
    cocycle: Vec<Gen>,
    /// $m$.
    order: u32,
    /// The filtration $s$ and the degree of the cocycle.
    shift: (i32, i32),
    values: Values,
    /// $\Phi_p$ on $\Gamma \otimes P_{s + 2p}$ and the largest degree it is known in, by $p$, filled by
    /// [`Self::prepare`].
    starts: Vec<OnceLock<(i32, FxHashMap<Gen, Arc<Elt>>)>>,
}

impl<'a, B: Backbone + Sync> CellMap<'a, B> {
    /// The map for the sum of the duals of the cells in `cocycle`, all in one bidegree, on
    /// $\Gamma \otimes P_a$ for $a$ through `max_s`.
    pub fn new(thetas: &'a Thetas<'a, B>, cocycle: Vec<Gen>, max_s: i32) -> Self {
        let top = cocycle.iter().max_by_key(|g| qmono_len(&g.2));
        let top = top.expect("a nonzero cocycle");
        let max_p = (max_s - top.0).max(0) as u32 / 2;
        Self {
            thetas,
            order: qmono_len(&top.2),
            shift: (top.0, gen_degree(top)),
            cocycle,
            values: Values::default(),
            starts: (0..=max_p).map(|_| OnceLock::new()).collect(),
        }
    }

    /// The methods of a [`DoubledLift`].
    pub fn lift(&self) -> &(dyn DoubledLift<B> + '_) {
        self
    }

    /// The length of the monomials that $\Phi_p$ has on a cell.
    fn length(&self, p: u32, g: &Gen) -> i32 {
        qmono_len(&g.2) as i32 + 2 * p as i32 - self.order as i32
    }

    /// The cells of degree at most `max_t` on $P_a$ that determine $\Phi$, with the monomials
    /// $\Phi_p$ can have on them where it reaches $P_0$, those that the cocycle gives left out.
    fn cells(&self, p: u32, a: i32, max_t: i32) -> Vec<(Gen, Vec<QMono>)> {
        let bb = self.context().bb;
        let mut out = Vec::new();
        for t in 0..=max_t / 2 {
            for z in 0..bb.num_gens(a, t) as u32 {
                for len in 0..=self.order as i32 {
                    for degree in 0..=(max_t - 2 * t - len).max(-1) / 2 {
                        for k in monomials(len as u32, degree) {
                            let g = (a, (t, z), k);
                            let (n, t) = (self.length(p, &g), gen_degree(&g) - self.shift.1);
                            if gen_degree(&g) <= max_t && n > 0 && t >= n {
                                out.push((g, monomials(n as u32, (t - n) / 2)));
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// The image in $\Gamma$, the homology of $\Gamma \otimes P$, of the terms on $P_0$ of the
    /// equation at $\tau^p$ on a cell, without $\Phi_p$.
    fn obstruction(&self, p: u32, y: Gen) -> Vec<QMono> {
        let theta = self.thetas.lift();
        let (t, t_out) = (gen_degree(&y), gen_degree(&y) - self.shift.1);
        let mut sum = Sum::default();
        for i in 0..p {
            for (g, c) in self.lift().on_cell(i, y).iter() {
                theta.multiply(&mut sum, operation_degree(t_out, g), c, p - i, *g);
            }
            for (g, c) in theta.on_cell(i + 1, y).iter() {
                (self.lift()).multiply(&mut sum, operation_degree(t, g), c, p - i - 1, *g);
            }
        }
        let mut out = Vec::new();
        for (g, c) in &sum {
            let exponents = &self.context().products.exponents[operation_degree(t_out, g) as usize];
            for i in ones(c) {
                out.extend(self.context().source.up(exponents[i], g.2));
            }
        }
        out
    }

    /// Solves for the starting values, on cells of degree at most `max_t`. Everything keeps the degree,
    /// so that this is all that the values up to there need.
    ///
    /// Each $\Phi_p$ is found given those before, and is determined only up to a cocycle. For $m \leq 1$
    /// every choice has been seen to extend and to give the same products (`choices_agree`). For
    /// $m \geq 2$ some do not extend and some give other products, those of a map over the quotient that
    /// is not one of comodules over $\Gamma \otimes P$, and nothing here tells them apart.
    ///
    /// # Errors
    ///
    /// The power of $\tau$ at which there is no solution.
    pub fn prepare(&self, max_t: i32) -> Result<(), u32> {
        self.prepare_with(max_t, |_, _| false).map(|_| ())
    }

    /// [`Self::prepare`], adding to the solution for $\Phi_p$ each element $i$ of a basis of the
    /// cocycles for which `choose(p, i)`. Returns how many there are for each $p$.
    pub(super) fn prepare_with(
        &self,
        max_t: i32,
        mut choose: impl FnMut(u32, usize) -> bool,
    ) -> Result<Vec<usize>, u32> {
        let mut free = Vec::new();
        for p in u32::from(self.order == 0)..self.starts.len() as u32 {
            let a = self.shift.0 + 2 * p as i32;
            let mut rows: Vec<(Gen, QMono)> = Vec::new();
            let mut of_cell: FxHashMap<Gen, Vec<(usize, QMono)>> = FxHashMap::default();
            for (x, ks) in self.cells(p, a, max_t) {
                for k in ks {
                    of_cell.entry(x).or_default().push((rows.len(), k));
                    rows.push((x, k));
                }
            }
            let mut cols: FxHashMap<(Gen, QMono), usize> = FxHashMap::default();
            let ys = self.cells(p, a + 1, max_t);
            for (y, ks) in &ys {
                for &k in ks {
                    cols.insert((*y, k), cols.len());
                }
            }
            // The coboundary, and what it has to be.
            let on: Vec<(Vec<(usize, usize)>, Vec<usize>)> = (ys.into_maybe_par_iter())
                .map(|(y, _)| {
                    let mut entries = Vec::new();
                    for (x, c) in self.thetas.lift().on_cell(0, y).iter() {
                        let d = operation_degree(gen_degree(&y), x) as usize;
                        for (i, k) in of_cell.get(x).into_iter().flatten() {
                            for r in ones(c).map(|j| self.context().products.exponents[d][j]) {
                                let up = self.context().source.up(r, *k).into_iter();
                                entries.extend(up.map(|k| (*i, cols[&(y, k)])));
                            }
                        }
                    }
                    let want = self.obstruction(p, y).into_iter();
                    (entries, want.map(|k| cols[&(y, k)]).collect())
                })
                .collect();
            let mut want = FpVector::new(TWO, cols.len());
            let mut m = AugmentedMatrix::<2>::new(TWO, rows.len(), [cols.len(), rows.len()]);
            for (entries, hit) in on {
                hit.into_iter().for_each(|j| want.add_basis_element(j, 1));
                for (i, j) in entries {
                    m.row_segment_mut(i, 0, 0).add_basis_element(j, 1);
                }
            }
            let d: Vec<FpVector> = (0..rows.len())
                .map(|i| m.row_segment(i, 0, 0).to_owned())
                .collect();
            m.segment(1, 1).add_identity();
            m.row_reduce();
            let kernel = m.compute_kernel();
            let mut c = FpVector::new(TWO, rows.len());
            m.compute_quasi_inverse()
                .apply(c.as_slice_mut(), 1, want.as_slice());
            for (i, z) in kernel.iter().enumerate() {
                if choose(p, i) {
                    c.as_slice_mut().add(z, 1);
                }
            }
            let mut on: FxHashMap<Gen, Sum> = FxHashMap::default();
            for (i, _) in c.iter_nonzero() {
                want.add(&d[i], 1);
                let (x, k) = rows[i];
                (self.context()).add(on.entry(x).or_default(), (0, (0, 0), k), 0);
            }
            if !want.is_zero() {
                return Err(p);
            }
            free.push(kernel.dimension());
            let values = on.into_iter().map(|(x, e)| (x, Arc::new(collect(e))));
            let _ = self.starts[p as usize].set((max_t, values.collect()));
        }
        Ok(free)
    }
}

impl<B: Backbone + Sync> DoubledLift<B> for CellMap<'_, B> {
    fn context(&self) -> &Context<'_, B> {
        self.thetas.context()
    }

    fn values(&self) -> &Values {
        &self.values
    }

    fn shift(&self) -> (i32, i32) {
        self.shift
    }

    fn order(&self) -> u32 {
        self.order
    }

    fn composite(
        &self,
    ) -> Vec<(
        Factor<'_, dyn DoubledLift<B> + '_>,
        Factor<'_, dyn DoubledLift<B> + '_>,
    )> {
        let theta = self.thetas.lift();
        vec![
            (Factor::This, Factor::Other(theta)),
            (Factor::Other(theta), Factor::This),
        ]
    }

    fn given(&self, p: u32, g: Gen) -> Option<Arc<Elt>> {
        let length = self.length(p, &g);
        if length < 0 {
            return Some(Arc::default());
        }
        if g.0 != self.shift.0 + 2 * p as i32 {
            return None;
        }
        if length > 0 {
            let (max_t, values) = self.starts[p as usize].get().expect("prepare comes first");
            assert!(
                gen_degree(&g) <= *max_t,
                "no starting value on {g:?} at tau^{p}"
            );
            return Some(values.get(&g).cloned().unwrap_or_default());
        }
        let mut out = Sum::default();
        if self.cocycle.contains(&g) {
            (self.context()).add(&mut out, (0, (0, 0), QMono::default()), 0);
        }
        Some(Arc::new(collect(out)))
    }
}

#[cfg(test)]
mod tests {
    use algebra::{MilnorAlgebra, MotivicMilnorAlgebra};
    use sseq::coordinates::Bidegree;

    use super::*;
    use crate::{
        koszul_lift::D1Source,
        motivic::{
            Class, ClassMap, Cocycle, Cohomology, Differential, MotivicLift,
            tensored::{
                QuickMap, Shortcut, Tensored,
                theta::tests::{SmallResolution, resolve},
            },
        },
        tau_lift::Resolved,
    };

    /// For classes on cells with $|K| \leq 1$, the products are those found over all of
    /// $A_\mathbb{C}$, whichever solutions are chosen for the starting values.
    #[test]
    fn choices_agree() {
        const MARGIN: i32 = 12;
        let (max_n, max_s) = (15, 8);
        let max = Bidegree::s_t(max_s + 1, max_n + max_s + 1);
        let engine = MotivicMilnorAlgebra::new();
        let range = Tensored::<Resolved<'_, SmallResolution>>::classical_range(max, MARGIN);
        let classical = resolve(MilnorAlgebra::new(TWO, false), range.s(), range.t());
        let bb = Resolved(&classical);
        let source = D1Source::new(&bb, max.s(), 2 * range.t());
        let cells = Tensored::new(&engine, &source, &bb, max)
            .with_thetas(&bb, MARGIN)
            .completed();
        let d = Differential::new(&cells);
        let ext = Cohomology::new(&d);
        // By the order of the class.
        let (mut choices, mut nonzero) = ([0; 2], [0; 2]);
        let classes = || ext.classes.values().flatten();
        for x in classes().filter(|x| x.order != Some(0) && x.b.n() <= max_n && x.b.s() > 0) {
            let cocycle: Vec<Gen> = x.cocycle.iter().map(|&g| cells.cell(g)).collect();
            let order = cocycle.iter().map(|g| qmono_len(&g.2)).max().unwrap() as usize;
            if order > 1 {
                continue;
            }
            let ys: Vec<&Class> = classes()
                .filter(|y| {
                    let b = x.b + y.b;
                    b.n() <= max_n && b.s() <= max_s && b.t() <= max.t()
                })
                .collect();
            let general = ClassMap::new(&d, &d, x.clone()).without_shortcut();
            let expected: Vec<_> = (ys.iter())
                .map(|y| ext.classify(&general.product(y)))
                .collect();
            nonzero[order] += expected.iter().filter(|v| !v.is_empty()).count();
            let weight = cocycle.iter().map(crate::koszul_lift::gen_weight).min();
            let tau = (weight.unwrap() - x.weight) as u32;
            let check = |choice: Option<(u32, usize)>| {
                let map = CellMap::new(cells.thetas.as_ref().unwrap(), cocycle.clone(), max.s());
                let free = map.prepare_with(max.t(), |p, i| choice == Some((p, i)));
                let free = free.unwrap_or_else(|p| panic!("{x:?}, {choice:?}: none at tau^{p}"));
                let resolution = &cells;
                let map = QuickMap {
                    resolution,
                    map,
                    tau,
                };
                for (y, expected) in ys.iter().zip(&expected) {
                    let b = x.b + y.b;
                    let product = Cocycle {
                        b,
                        weight: x.weight + y.weight,
                        gens: <dyn MotivicLift>::pull_back(
                            |g| map.constants(g),
                            &cells,
                            b,
                            &y.cocycle,
                        ),
                    };
                    assert_eq!(&ext.classify(&product), expected, "{x:?} {y:?} {choice:?}");
                }
                free
            };
            let first = u32::from(order == 0);
            for (p, n) in (first..).zip(check(None)) {
                for i in 0..n {
                    check(Some((p, i)));
                    choices[order] += 1;
                }
            }
        }
        assert!(choices.iter().chain(&nonzero).all(|&n| n > 20), "vacuous");
    }
}
