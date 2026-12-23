//! Lifts of classical chain maps with every $Q_i$ set to zero, solved over the classical algebra.

use std::sync::{Arc, OnceLock};

use fp::{
    matrix::{AugmentedMatrix, Matrix},
    prime::TWO,
    vector::FpVector,
};
use maybe_rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::{
    algebraic_novikov::QMono,
    koszul_lift::{Classical, gen_degree},
    motivic_lift::{
        Context, Elt, Factor, MotivicLift, Sum, Values, collect, half_degree, monomials, ones,
    },
    motivic_theta::Thetas,
    tau_lift::{Backbone, Gen},
};

/// The map $\Phi = \sum \tau^p \Phi_p$ from $\Gamma \otimes P_\bullet$ to itself for a classical
/// cocycle on $P_s$, with $\Phi_p \colon P_a \to \Gamma_{2p} \otimes P_{a - 2p - s}$.
///
/// The cocycles of $\mathrm{Ext}_{A_\mathbb{C}}$ that this covers are those on cells $x \otimes 1$:
/// one on $x \otimes \gamma_K$ with $K \neq 0$, like that of $h_0$, gives a map that takes factors
/// off $\Gamma$ and so is not the extension of its values on these cells.
pub struct CellMap<'a, B> {
    thetas: &'a Thetas<'a, B>,
    /// The generators the cocycle is a sum of, all in one bidegree.
    class: Vec<Classical>,
    values: Values,
    /// $\Phi_p$ on $P_{s + 2p}$ and the largest degree it is known in, by $p$, filled by
    /// [`Self::prepare`].
    starts: Vec<OnceLock<(i32, FxHashMap<Classical, Arc<Elt>>)>>,
}

impl<'a, B: Backbone + Sync> CellMap<'a, B> {
    /// The map for the sum of the duals of `class`, for powers of $\tau$ through `max_p`.
    pub fn new(thetas: &'a Thetas<'a, B>, class: Vec<Classical>, max_p: u32) -> Self {
        Self {
            thetas,
            class,
            values: Values::default(),
            starts: (0..=max_p).map(|_| OnceLock::new()).collect(),
        }
    }

    /// The methods of a [`MotivicLift`].
    pub fn lift(&self) -> &(dyn MotivicLift<B> + '_) {
        self
    }

    /// The basis $(x, \gamma_L)$, $|L| = 2p$, of the maps of the degree of this from $P_a$ to
    /// $\Gamma_{2p}$, on generators of degree at most `max_t`.
    fn cochains(&self, p: u32, a: i32, max_t: i32) -> Vec<(Classical, QMono)> {
        let shift = self.shift().1;
        let bb = self.context().bb;
        (0..=max_t)
            .flat_map(|t| (0..bb.num_gens(a, t) as u32).map(move |z| (a, (t, z))))
            .flat_map(|x| {
                (monomials(2 * p, x.1.0 - shift - p as i32).into_iter()).map(move |k| (x, k))
            })
            .collect()
    }

    /// The coboundary on [`Self::cochains`] from $P_a$, a row for each basis cochain.
    fn coboundary(&self, p: u32, a: i32, max_t: i32) -> Matrix {
        let Context { source, bb, .. } = self.context();
        let index = |a| -> FxHashMap<_, _> {
            (self.cochains(p, a, max_t).into_iter().enumerate())
                .map(|(i, c)| (c, i))
                .collect()
        };
        let (from, to) = (index(a), index(a + 1));
        let mut m = Matrix::new(TWO, from.len(), to.len());
        for t in 0..=max_t {
            for z in 0..bb.num_gens(a + 1, t) as u32 {
                for (r, x) in bb.terms(a + 1, t, z) {
                    for k in monomials(2 * p, x.0 - self.shift().1 - p as i32) {
                        for k2 in source.up(r, k) {
                            let (i, j) = (from[&((a, x), k)], to[&((a + 1, (t, z)), k2)]);
                            m.row_mut(i).add_basis_element(j, 1);
                        }
                    }
                }
            }
        }
        m
    }

    /// The equation at $\tau^p$ on `y` in $P_{s + 2p + 1}$ without $\Phi_p$, in
    /// $\Gamma_{2p} \otimes P_0$ modulo boundaries, which is $\Gamma_{2p}$.
    fn obstruction(&self, p: u32, y: Classical) -> Vec<QMono> {
        let theta = self.thetas.lift();
        let t = y.1.0;
        let mut sum = Sum::default();
        for i in 0..p {
            for (g, c) in self.lift().value(i, y).iter() {
                theta.multiply(&mut sum, t - self.shift().1 - half_degree(g), c, p - i, *g);
            }
            for (g, c) in theta.value(i + 1, y).iter() {
                (self.lift()).multiply(&mut sum, t - half_degree(g), c, p - i - 1, *g);
            }
        }
        let mut out = Vec::new();
        for (g, c) in &sum {
            let exponents =
                &self.context().products.exponents[(t - self.shift().1 - half_degree(g)) as usize];
            for i in ones(c) {
                out.extend(self.context().source.up(exponents[i], g.2));
            }
        }
        out
    }

    /// Solves for the starting values, on generators of stem at most `max_n`, and returns the
    /// dimension of the choices the equation leaves for each $p \geq 1$.
    ///
    /// The choice does not matter: only $\Phi_0$ reaches filtration zero from the cells of filtration
    /// $s$, so that all of them lift the same cocycle and are chain homotopic.
    ///
    /// # Errors
    ///
    /// The power of $\tau$ at which there is no solution.
    pub fn prepare(&self, max_n: i32) -> Result<Vec<usize>, u32> {
        self.prepare_with(max_n, |_| false)
    }

    /// [`Self::prepare`], adding to the solution each element of a basis of the cocycles for which
    /// `choose` answers yes.
    pub(crate) fn prepare_with(
        &self,
        max_n: i32,
        mut choose: impl FnMut(usize) -> bool,
    ) -> Result<Vec<usize>, u32> {
        let mut free = Vec::new();
        for p in 1..self.starts.len() as u32 {
            let a = self.shift().0 + 2 * p as i32;
            // A constant term of a theta_i raises the stem by one, and leads to a lower power here.
            let max_t = (max_n + self.starts.len() as i32 - p as i32 + a) / 2;
            let (rows, cols) = (self.cochains(p, a, max_t), self.cochains(p, a + 1, max_t));
            let index: FxHashMap<_, _> = cols.iter().enumerate().map(|(j, &c)| (c, j)).collect();
            let mut ys: Vec<Classical> = cols.iter().map(|c| c.0).collect();
            ys.dedup();
            let hit: Vec<Vec<usize>> = ys
                .into_maybe_par_iter()
                .map(|y| {
                    (self.obstruction(p, y).into_iter())
                        .map(|k| index[&(y, k)])
                        .collect()
                })
                .collect();
            let mut want = FpVector::new(TWO, cols.len());
            for j in hit.into_iter().flatten() {
                want.add_basis_element(j, 1);
            }
            let d = self.coboundary(p, a, max_t);
            let mut m = AugmentedMatrix::<2>::new(TWO, rows.len(), [cols.len(), rows.len()]);
            for i in 0..rows.len() {
                m.row_segment_mut(i, 0, 0).add(d.row(i), 1);
            }
            m.segment(1, 1).add_identity();
            m.row_reduce();
            let kernel = m.compute_kernel();
            let mut c = FpVector::new(TWO, rows.len());
            m.compute_quasi_inverse()
                .apply(c.as_slice_mut(), 1, want.as_slice());
            for (i, z) in kernel.iter().enumerate() {
                if choose(i) {
                    c.as_slice_mut().add(z, 1);
                }
            }
            let mut on: FxHashMap<Classical, Sum> = FxHashMap::default();
            for (i, _) in c.iter_nonzero() {
                want.as_slice_mut().add(d.row(i), 1);
                let (x, k) = rows[i];
                (self.context()).add(on.entry(x).or_default(), (0, (0, 0), k), 0);
            }
            if !want.is_zero() {
                return Err(p);
            }
            free.push(kernel.dimension() - self.coboundary(p, a - 1, max_t).row_reduce());
            let values = on.into_iter().map(|(x, e)| (x, Arc::new(collect(e))));
            let _ = self.starts[p as usize].set((max_t, values.collect()));
        }
        Ok(free)
    }

    /// The constant terms $\tau^p g'$ on a cell.
    pub fn constants(&self, g: Gen) -> Vec<(Gen, u32)> {
        let (s, t) = self.shift();
        let mut out = Vec::new();
        for p in 0..=(g.0 - s).max(0) as u32 / 2 {
            for &(g2, _) in self.lift().on_cell(p, g).iter() {
                if gen_degree(&g2) == gen_degree(&g) - 2 * t {
                    out.push((g2, p));
                }
            }
        }
        out
    }
}

impl<B: Backbone + Sync> MotivicLift<B> for CellMap<'_, B> {
    fn context(&self) -> &Context<'_, B> {
        self.thetas.context()
    }

    fn values(&self) -> &Values {
        &self.values
    }

    fn shift(&self) -> (i32, i32) {
        (self.class[0].0, self.class[0].1.0)
    }

    fn composite(
        &self,
    ) -> Vec<(
        Factor<'_, dyn MotivicLift<B> + '_>,
        Factor<'_, dyn MotivicLift<B> + '_>,
    )> {
        let theta = self.thetas.lift();
        vec![
            (Factor::This, Factor::Other(theta)),
            (Factor::Other(theta), Factor::This),
        ]
    }

    fn given(&self, p: u32, x: Classical) -> Option<Arc<Elt>> {
        if x.0 != self.shift().0 + 2 * p as i32 {
            return None;
        }
        if p > 0 {
            let (max_t, values) = self.starts[p as usize].get().expect("prepare comes first");
            assert!(x.1.0 <= *max_t, "no starting value on {x:?} at tau^{p}");
            return Some(values.get(&x).cloned().unwrap_or_default());
        }
        let mut out = Sum::default();
        if self.class.contains(&x) {
            (self.context()).add(&mut out, (0, (0, 0), Default::default()), 0);
        }
        Some(Arc::new(collect(out)))
    }
}
