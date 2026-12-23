//! The lifted differential with every $Q_i$ set to zero, solved over the classical Steenrod algebra.

use std::sync::{Arc, OnceLock, atomic::Ordering::Relaxed};

use fp::{
    matrix::{AugmentedMatrix, Matrix, Subspace},
    prime::TWO,
    vector::FpVector,
};
use maybe_rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::{
    algebraic_novikov::{QMono, v_degree},
    koszul_lift::{Classical, D1Source, Orders, Prepared},
    motivic_lift::{
        Context, Elt, Factor, MotivicLift, Sum, Values, collect, half_degree, ones, times,
    },
    tau_lift::Backbone,
};

/// The monomials $\gamma_K$ with $|K|$ = `len` and halved degree `degree`.
fn monomials(len: u32, degree: i32) -> Vec<QMono> {
    /// Chooses the exponent of `i`, then those below it, with `k[0]` what is left of the length.
    fn rec(i: usize, len: u32, degree: i32, k: &mut QMono, out: &mut Vec<QMono>) {
        if i == 0 {
            if degree == 0 {
                k[0] = len as _;
                out.push(*k);
            }
            return;
        }
        for e in 0..=len.min((degree / v_degree(i)) as u32) {
            k[i] = e as _;
            rec(i - 1, len - e, degree - e as i32 * v_degree(i), k, out);
        }
        k[i] = 0;
    }
    let mut out = Vec::new();
    if degree >= 0 {
        let mut k = QMono::default();
        rec(k.len() - 1, len, degree, &mut k, &mut out);
    }
    out
}

/// Where [`Thetas`] takes its starting values $\theta_p$ on $P_{2p+1}$ from.
pub enum Start<'a> {
    /// The lift over the whole algebra, which also gives the values below filtration $2p + 1$ for
    /// the largest $p$, as `seeded` in [`Thetas`].
    Recursion(&'a Orders<'a>),
    /// The equation for them, on generators of stem at most `max_n`. `flips` are classes, as
    /// `(p, index)`, to add to the solution found; $\theta_1$ is the nonzero class.
    Solved {
        max_n: i32,
        flips: Vec<(u32, usize)>,
    },
}

/// The parts $\theta_p \colon P_a \to \Gamma_{2p} \otimes P_{a-2p-1}$ of the lifted differential.
///
/// In $A_\mathbb{C} / (Q_0, Q_1, \ldots)$, the classical algebra doubled with $\tau$ adjoined,
/// $D$ becomes $\sum \tau^p \theta_p$ with $\theta_0 = d$ and $\theta_p$ the $Q$-free part of
/// $D_{2p+1}$, and $D^2 = 0$ reads
/// $$d \theta_p + \theta_p d = \sum_{0 < i < p} \theta_i \theta_{p-i}.$$
/// Starting from [`Start::Recursion`], the $\theta_p$ through filtration `seeded`, $2p + 1$ for the
/// largest $p$, are those of [`Orders`]. Another choice of preimages changes $D$ by an
/// automorphism of $\Gamma \otimes P$, which is the identity on the starting values.
pub struct Thetas<'a, B> {
    context: Context<'a, B>,
    values: Values,
    start: Start<'a>,
    /// By $p$, for [`Start::Solved`], filled by [`Self::prepare`].
    solved: Vec<OnceLock<FxHashMap<Classical, Arc<Elt>>>>,
    max_p: u32,
}

impl<B: Backbone + Sync> MotivicLift<B> for Thetas<'_, B> {
    fn context(&self) -> &Context<'_, B> {
        &self.context
    }

    fn values(&self) -> &Values {
        &self.values
    }

    fn shift(&self) -> (i32, i32) {
        (1, 0)
    }

    fn composite(
        &self,
    ) -> Vec<(
        Factor<'_, dyn MotivicLift<B> + '_>,
        Factor<'_, dyn MotivicLift<B> + '_>,
    )> {
        vec![(Factor::This, Factor::This)]
    }

    fn given(&self, p: u32, x: Classical) -> Option<Arc<Elt>> {
        assert!(p <= self.max_p, "theta_{p} is past the seeds");
        if p == 0 {
            return Some(Arc::new(self.context.differential(x)));
        }
        match self.start {
            Start::Recursion(orders) => (x.0 <= 2 * self.max_p as i32 + 1).then(|| {
                let start = std::time::Instant::now();
                let terms = orders.q_free(p, x);
                self.context.count(0, start, terms.len());
                let mut out = Sum::default();
                for (r, g) in terms {
                    self.context.add(&mut out, g, r);
                }
                Arc::new(collect(out))
            }),
            Start::Solved { .. } => (x.0 == 2 * p as i32 + 1).then(|| {
                let values = self.solved[p as usize].get();
                let values = values.expect("prepare comes first");
                values.get(&x).cloned().unwrap_or_default()
            }),
        }
    }
}

impl<'a, B: Backbone + Sync> Thetas<'a, B> {
    /// The $\theta_p$ for $p$ at most `max_p` on generators of halved degree at most `max_t`.
    pub fn new(
        source: &'a D1Source<'a, B>,
        bb: &'a B,
        max_p: u32,
        max_t: i32,
        start: Start<'a>,
    ) -> Self {
        Self {
            context: Context::new(source, bb, max_t),
            values: Values::default(),
            start,
            solved: (0..=max_p).map(|_| OnceLock::new()).collect(),
            max_p,
        }
    }

    /// The methods of a [`MotivicLift`].
    pub fn lift(&self) -> &(dyn MotivicLift<B> + '_) {
        self
    }

    /// The terms $\tau^p P(R) g$, $1 \leq p \leq$ `pow`, of $D(x \otimes 1)$ modulo the $Q_i$.
    pub fn prepared(&self, x: Classical, pow: u32) -> Prepared {
        let t = x.1.0;
        let mut terms = Vec::new();
        for p in 1..=pow {
            for (g, v) in self.lift().value(p, x).iter() {
                let exponents = &self.context.products.exponents[(t - half_degree(g)) as usize];
                terms.extend(ones(v).map(|i| (exponents[i], *g, p)));
            }
        }
        Prepared::new(terms)
    }

    /// The basis $(x, \gamma_L)$, $|L| = 2p$, of $\mathrm{Hom}_P(P_a, \Gamma_{2p})$ on generators
    /// of degree at most `max_t`.
    fn cochains(&self, p: u32, a: i32, max_t: i32) -> Vec<(Classical, QMono)> {
        let mut out = Vec::new();
        for t in p as i32..=max_t {
            let n = self.context.bb.num_gens(a, t) as u32;
            if n > 0 {
                let monomials = monomials(2 * p, t - p as i32);
                out.extend((0..n).flat_map(|z| monomials.iter().map(move |&k| ((a, (t, z)), k))));
            }
        }
        out
    }

    /// The coboundary on [`Self::cochains`] from $P_a$, a row for each basis cochain.
    fn coboundary(&self, p: u32, a: i32, max_t: i32) -> Matrix {
        let source: FxHashMap<_, _> = (self.cochains(p, a, max_t).into_iter().enumerate())
            .map(|(i, c)| (c, i))
            .collect();
        let target: FxHashMap<_, _> = (self.cochains(p, a + 1, max_t).into_iter().enumerate())
            .map(|(i, c)| (c, i))
            .collect();
        let mut m = Matrix::new(TWO, source.len(), target.len());
        for t in 0..=max_t {
            for z in 0..self.context.bb.num_gens(a + 1, t) as u32 {
                for (r, x) in self.context.bb.terms(a + 1, t, z) {
                    for k in monomials(2 * p, x.0 - p as i32) {
                        for k2 in self.context.source.up(r, k) {
                            let (i, j) = (source[&((a, x), k)], target[&((a + 1, (t, z)), k2)]);
                            m.row_mut(i).add_basis_element(j, 1);
                        }
                    }
                }
            }
        }
        m
    }

    /// Readies the $\theta_p$ for $p$ at most `max_p`. With [`Start::Solved`], solves the
    /// equation for them on $P_{2p+1}$, $\Gamma_{2p}$-valued since $\Gamma \otimes P_0$ is that
    /// modulo boundaries. Not to be called from several threads at once.
    ///
    /// # Panics
    ///
    /// If the choices made for lower $p$ leave no solution.
    pub fn prepare(&self, max_p: u32) {
        let Start::Solved { max_n, flips } = &self.start else {
            return;
        };
        for p in 1..=max_p {
            if self.solved[p as usize].get().is_some() {
                continue;
            }
            let start = std::time::Instant::now();
            let a = 2 * p as i32 + 1;
            let max_t = (max_n + a + 1) / 2;
            let (rows, cols) = (self.cochains(p, a, max_t), self.cochains(p, a + 1, max_t));
            let mut want = self.obstruction(p, &cols);
            let mut m = AugmentedMatrix::<2>::new(TWO, rows.len(), [cols.len(), rows.len()]);
            let d = self.coboundary(p, a, max_t);
            for i in 0..rows.len() {
                m.row_segment_mut(i, 0, 0).add(d.row(i), 1);
            }
            m.segment(1, 1).add_identity();
            m.row_reduce();
            let kernel = m.compute_kernel();
            let inverse = m.compute_quasi_inverse();
            let mut c = FpVector::new(TWO, rows.len());
            inverse.apply(c.as_slice_mut(), 1, want.as_slice());
            for (i, _) in c.iter_nonzero() {
                want.as_slice_mut().add(d.row(i), 1);
            }
            assert!(want.is_zero(), "theta_{p} has no solution");
            let mut image = self.coboundary(p, a - 1, max_t);
            let free = kernel.dimension() - image.row_reduce();
            // theta_1 is the class that is not zero.
            if p == 1 || flips.iter().any(|f| f.0 == p) {
                for (i, z) in Self::classes(&kernel, &image).iter().enumerate() {
                    if p == 1 || flips.contains(&(p, i)) {
                        c.add(z, 1);
                    }
                }
            }
            let mut on: FxHashMap<Classical, Sum> = FxHashMap::default();
            for (i, _) in c.iter_nonzero() {
                let (x, k) = rows[i];
                self.context
                    .add(on.entry(x).or_default(), (0, (0, 0), k), 0);
            }
            eprintln!(
                "theta_{p}: {} unknowns, {} classes to choose from, {} generators nonzero, {:.1?}",
                rows.len(),
                free,
                on.len(),
                start.elapsed()
            );
            let values = on
                .into_iter()
                .map(|(x, e)| (x, Arc::new(collect(e))))
                .collect();
            let _ = self.solved[p as usize].set(values);
        }
    }

    /// A basis of `cocycles` modulo the rows of `image`.
    fn classes(cocycles: &Subspace, image: &Matrix) -> Vec<FpVector> {
        let mut span = Subspace::new(TWO, image.columns());
        for row in image.iter() {
            span.add_vector(row);
        }
        let mut classes = Vec::new();
        for z in cocycles.iter() {
            let mut z = z.to_owned();
            span.reduce(z.as_slice_mut());
            if !z.is_zero() {
                span.add_vector(z.as_slice());
                classes.push(z);
            }
        }
        classes
    }

    /// $\sum_{0 < i < p} \theta_i \theta_{p-i}$ on $P_{2p+2}$ in $\Gamma_{2p} \otimes P_0$ modulo
    /// boundaries, in the basis `cols` of [`Self::cochains`].
    ///
    /// Modulo boundaries $\theta_j(P(R)(\gamma_L \otimes x')) = P(R)(\gamma_L \theta_j(x'))$, with
    /// $\theta_j(x')$ a starting value.
    fn obstruction(&self, p: u32, cols: &[(Classical, QMono)]) -> FpVector {
        let index: FxHashMap<_, _> = cols.iter().enumerate().map(|(j, &c)| (c, j)).collect();
        let mut ys: Vec<Classical> = cols.iter().map(|c| c.0).collect();
        ys.dedup();
        if p > 1 {
            self.lift().fill(ys.iter().map(|&y| (y, p - 1)).collect());
        }
        let hit: Vec<Vec<usize>> = ys
            .into_maybe_par_iter()
            .map(|y| {
                let mut hit = Vec::new();
                for i in 1..p {
                    for (g, v) in self.lift().value(i, y).iter() {
                        let right = self.lift().value(p - i, (g.0, g.1));
                        let ks: Vec<QMono> = right
                            .iter()
                            .filter_map(|(m, _)| times(&g.2, &m.2))
                            .collect();
                        if ks.is_empty() {
                            continue;
                        }
                        for l in ones(v) {
                            let r = self.context.products.exponents
                                [(y.1.0 - half_degree(g)) as usize][l];
                            for &k in &ks {
                                hit.extend(
                                    self.context
                                        .source
                                        .up(r, k)
                                        .into_iter()
                                        .map(|k| index[&(y, k)]),
                                );
                            }
                        }
                    }
                }
                hit
            })
            .collect();
        let mut out = FpVector::new(TWO, cols.len());
        for j in hit.into_iter().flatten() {
            out.add_basis_element(j, 1);
        }
        out
    }

    /// The dimension of the cohomology of degree $2p + 1$ of
    /// $\mathrm{Hom}_P(P_\bullet, \Gamma_{2p})$ on generators of degree at most `low` that is
    /// restricted from those of degree at most `max_t`: the choices of $\theta_p$ on
    /// $P_{2p+1}$ the equation leaves there once solved through `max_t`.
    pub fn choices(&self, p: u32, max_t: i32, low: i32) -> usize {
        let a = 2 * p as i32 + 1;
        let rows = self.cochains(p, a, max_t);
        // The generators are listed by degree, so those of degree at most `low` come first.
        let n = rows.partition_point(|c| c.0.1.0 <= low);
        let d = self.coboundary(p, a, max_t);
        let mut m = AugmentedMatrix::<2>::new(TWO, rows.len(), [d.columns(), rows.len()]);
        for i in 0..rows.len() {
            m.row_segment_mut(i, 0, 0).add(d.row(i), 1);
        }
        m.segment(1, 1).add_identity();
        m.row_reduce();
        let kernel = m.compute_kernel();
        let image = self.coboundary(p, a - 1, low);
        // The rank of the image, and of the image with the restricted kernel.
        let mut both = Matrix::new(TWO, image.rows() + kernel.dimension(), n);
        for (i, row) in image.iter().enumerate() {
            both.row_mut(i).add(row, 1);
        }
        let boundaries = both.row_reduce();
        for (i, z) in kernel.iter().enumerate() {
            both.row_mut(boundaries + i).add(z.restrict(0, n), 1);
        }
        both.row_reduce() - boundaries
    }

    /// Thread-seconds and work so far by step, and the terms of the $\theta_p$ in memory.
    pub fn report(&self) -> String {
        let mut out = String::from("theta:");
        let steps = ["seed terms", "pairs", "cells", "columns reduced", "solves"];
        for (name, [ns, work]) in steps.iter().zip(&self.context.stats) {
            let (ns, work) = (ns.load(Relaxed) as f64 / 1e9, work.load(Relaxed));
            out += &format!(" {ns:.1} s {work} {name};");
        }
        let mut sizes = vec![(0, 0, 0); self.max_p as usize + 1];
        for e in self.values.base.iter() {
            let n: usize = e.value().iter().map(|(_, v)| ones(v).count()).sum();
            let s = &mut sizes[e.key().0 as usize];
            *s = (s.0 + 1, s.1 + n, s.2.max(n));
        }
        let held = |e: &Elt| -> usize { e.iter().map(|(_, v)| 48 + 8 * v.len() + 16).sum() };
        let gb = |n: usize| n as f64 / 1e9;
        eprintln!(
            "  held: theta {:.2} GB, cells {:.2} GB in {}, acting {:?}, blocks {:.2} GB",
            gb(self.values.base.iter().map(|e| held(e.value())).sum()),
            gb(self.values.cells.iter().map(|e| held(e.value())).sum()),
            self.values
                .cells
                .iter()
                .map(|e| e.value().len())
                .sum::<usize>(),
            self.context.source.acting_stats(),
            gb(self
                .context
                .blocks
                .iter()
                .map(|e| {
                    let q = &e.value().inverse;
                    q.source_dimension() * q.target_dimension() / 8
                })
                .sum()),
        );
        let table = self.context.products.bytes.load(Relaxed) as f64 / 1e9;
        out + &format!(" {table:.1} GB products; (generators, terms, longest) by p {sizes:?}")
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::BTreeMap;

    use algebra::{Algebra, MilnorAlgebra};
    use rustc_hash::FxHashSet;
    use sseq::coordinates::Bidegree;

    use super::*;
    use crate::{
        algebraic_novikov::{PackedXi, qmono_len},
        chain_complex::{ChainComplex, FiniteChainComplex, FreeChainComplex},
        koszul_lift::{gen_degree, gen_weight, splits},
        resolution::Resolution,
        tau_lift::{Gen, Resolved},
    };

    /// The classes checked are those of stem and filtration at most these.
    const MAX_N: i32 = 30;
    const MAX_S: i32 = 16;

    /// Runs `check` on the lift of the sphere through `max_n` and `max_s`, all of it.
    fn with_thetas(
        (max_n, max_s): (i32, i32),
        check: impl FnOnce(&Thetas<'_, Resolved<'_, SmallResolution>>),
    ) {
        let max_t = (max_n + max_s) / 2 + 3;
        let res = resolve(MilnorAlgebra::new(TWO, false), max_s + 3, max_t);
        let bb = Resolved(&res);
        let source = D1Source::new(&bb, max_s + 2, 2 * max_t);
        let max_p = (max_s / 2) as u32;
        let start = Start::Solved {
            max_n: max_n + 3,
            flips: vec![],
        };
        let thetas = Thetas::new(&source, &bb, max_p, max_t, start);
        thetas.prepare(max_p);
        check(&thetas);
    }

    pub(crate) type SmallResolution =
        Resolution<FiniteChainComplex<algebra::module::FDModule<MilnorAlgebra>>>;

    /// The resolution of $\mathbb{F}_2$ over `algebra` through a few degrees.
    pub(crate) fn resolve(algebra: MilnorAlgebra, max_s: i32, max_t: i32) -> SmallResolution {
        let mut unit = bivec::BiVec::new(0);
        unit.push(1);
        let unit = algebra::module::FDModule::new(Arc::new(algebra), "F2".into(), unit);
        let res = Resolution::new(Arc::new(FiniteChainComplex::ccdz(Arc::new(unit))));
        res.compute_through_bidegree(Bidegree::s_t(max_s, max_t));
        res
    }

    /// The generators of the motivic $E_2$ page through [`MAX_N`] and [`MAX_S`], as
    /// `(n, s, w, order)`, sorted, with 0 for no torsion.
    pub(crate) fn page() -> Vec<(i32, i32, i32, i32)> {
        let mut out: Vec<_> = include_str!("../tests/data/motivic_e2_stem_30.csv")
            .lines()
            .skip(1)
            .map(|line| {
                let v: Vec<i32> = (line.split(','))
                    .map(|x| if x == "free" { 0 } else { x.parse().unwrap() })
                    .collect();
                (v[0], v[1], v[2], v[3])
            })
            .collect();
        out.sort_unstable();
        out
    }

    /// The terms $P(R) g$ of $X_p(x \otimes 1)$.
    fn terms<B: Backbone + Sync>(
        lift: &dyn MotivicLift<B>,
        p: u32,
        x: Classical,
    ) -> Vec<(PackedXi, Gen)> {
        let mut out = Vec::new();
        for (g, v) in lift.value(p, x).iter() {
            let d = x.1.0 - lift.shift().1 - half_degree(g);
            let exponents = &lift.context().products.exponents[d as usize];
            out.extend(ones(v).map(|i| (exponents[i], *g)));
        }
        out
    }

    /// The equation of `lift` at $\tau^p$ on `x`, multiplied out one term at a time without the
    /// tables the solver reads.
    fn equation<B: Backbone + Sync>(
        lift: &dyn MotivicLift<B>,
        p: u32,
        x: Classical,
    ) -> FxHashSet<(PackedXi, Gen)> {
        let Context {
            products, source, ..
        } = lift.context();
        let mut sum: FxHashSet<(PackedXi, Gen)> = FxHashSet::default();
        for (first, second) in &lift.composite() {
            let (first, second) = (lift.factor(first), lift.factor(second));
            for i in 0..=p {
                for (r, g) in terms(first, i, x) {
                    let (dr, ir) = products.labels[&r];
                    for (s, g2) in terms(second, p - i, (g.0, g.1)) {
                        for s2 in splits(s) {
                            let (ds, is) = products.labels[&(s - s2)];
                            let mut product = FpVector::new(TWO, products.dim(dr + ds));
                            products.algebra.multiply_basis_elements(
                                product.as_slice_mut(),
                                1,
                                dr,
                                ir,
                                ds,
                                is,
                            );
                            for k in source.act(s2, g.2).iter() {
                                let Some(k) = times(&g2.2, k) else {
                                    continue;
                                };
                                for (l, _) in product.iter_nonzero() {
                                    let r = products.exponents[(dr + ds) as usize][l];
                                    let term = (r, (g2.0, g2.1, k));
                                    if !sum.remove(&term) {
                                        sum.insert(term);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        sum
    }

    /// Checks the equation of `lift` on every generator of stem at most `max_n` and filtration
    /// at most `max_a`, and returns the number of terms at each power of $\tau$ through `max_p`.
    fn check_equation<B: Backbone + Sync>(
        lift: &dyn MotivicLift<B>,
        (max_n, max_a): (i32, i32),
        max_p: u32,
    ) -> Vec<usize> {
        let mut nonzero = vec![0; max_p as usize + 1];
        for a in 0..=max_a {
            for t in 0..=(max_n + a) / 2 {
                for z in 0..lift.context().bb.num_gens(a, t) as u32 {
                    let x = (a, (t, z));
                    for p in 0..=max_p {
                        nonzero[p as usize] += terms(lift, p, x).len();
                        let left = equation(lift, p, x);
                        assert!(left.is_empty(), "p = {p} on {x:?}: {} terms", left.len());
                    }
                }
            }
        }
        nonzero
    }

    /// $\Theta \Theta = 0$.
    #[test]
    fn differential_squares_to_zero() {
        with_thetas((60, 14), |thetas| {
            let nonzero = check_equation(thetas.lift(), (60, 16), thetas.max_p);
            assert!(nonzero[..5].iter().all(|&n| n > 0), "vacuous: {nonzero:?}");
        });
    }

    /// The map of the resolution of the sphere to itself that takes the generator `class` to
    /// that of $P_0$, with zero for the other starting values.
    struct Multiplication<'a, B> {
        thetas: &'a Thetas<'a, B>,
        class: Classical,
        values: Values,
    }

    impl<B: Backbone + Sync> MotivicLift<B> for Multiplication<'_, B> {
        fn context(&self) -> &Context<'_, B> {
            self.thetas.context()
        }

        fn values(&self) -> &Values {
            &self.values
        }

        fn shift(&self) -> (i32, i32) {
            (self.class.0, self.class.1.0)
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
            (x.0 == self.class.0 + 2 * p as i32).then(|| {
                let mut out = Sum::default();
                if x == self.class {
                    let unit = (0, (0, 0), Default::default());
                    self.context().add(&mut out, unit, 0);
                }
                Arc::new(collect(out))
            })
        }
    }

    /// Multiplication by $h_1$ solves its equation, whether its values are asked for one by one or
    /// by `fill`. From stem 52 on it needs other starting values.
    #[test]
    fn chain_map_lifts() {
        with_thetas((50, 14), |thetas| {
            let make = || Multiplication {
                thetas,
                class: (1, (1, 0)),
                values: Values::default(),
            };
            let (one, all) = (make(), make());
            let (one, all): (&dyn MotivicLift<_>, &dyn MotivicLift<_>) = (&one, &all);
            let nonzero = check_equation(one, (50, 15), 5);
            assert!(nonzero[..3].iter().all(|&n| n > 0), "vacuous: {nonzero:?}");
            let xs: Vec<Classical> = (one.values().base.iter()).map(|e| e.key().1).collect();
            all.fill(xs.iter().map(|&x| (x, 5)).collect());
            for e in one.values().base.iter() {
                assert_eq!(all.values().base.get(e.key()).as_deref(), Some(e.value()));
            }
        });
    }

    /// The homology of the constant terms of $D$ on cells, as `(n, s, w, order)` with 0 for no
    /// torsion, in stems at most `max_n` and filtrations at most `max_s`.
    fn homology<B: Backbone + Sync>(
        thetas: &Thetas<'_, B>,
        (max_n, max_s): (i32, i32),
    ) -> Vec<(i32, i32, i32, i32)> {
        // By motivic degree and filtration, from the highest weight down: tau lowers it.
        let mut cells: BTreeMap<(i32, i32), Vec<Gen>> = BTreeMap::new();
        for a in 0..=max_s + 1 {
            for t in 0..=(max_n + 1 + a) / 2 {
                for z in 0..thetas.context.bb.num_gens(a, t) as u32 {
                    for len in 0..=(max_s + 1 - a) as u32 {
                        for d in 0..=(max_n + 1 + a) / 2 - t {
                            for k in monomials(len, d) {
                                let g = (a, (t, z), k);
                                let s = a + len as i32;
                                cells.entry((gen_degree(&g), s)).or_default().push(g);
                            }
                        }
                    }
                }
            }
        }
        for v in cells.values_mut() {
            v.sort_unstable_by_key(|g| (-gen_weight(g), *g));
        }
        let mut killed: FxHashMap<Gen, i32> = FxHashMap::default();
        let mut cycles: Vec<Gen> = Vec::new();
        for (&(t, s), sources) in &cells {
            let targets = cells.get(&(t, s + 1)).map_or(&[][..], |v| v);
            let column: FxHashMap<Gen, usize> =
                sources.iter().enumerate().map(|(i, &g)| (g, i)).collect();
            let mut coboundary: Vec<Vec<usize>> = vec![Vec::new(); sources.len()];
            for (j, g) in targets.iter().enumerate() {
                for p in 0..=(g.0 - 1).max(0) as u32 / 2 {
                    for (g2, _) in thetas.lift().on_cell(p, *g).iter() {
                        if half_degree(g2) == half_degree(g) {
                            assert_eq!(gen_weight(g) - gen_weight(g2), p as i32);
                            coboundary[column[g2]].push(j);
                        }
                    }
                }
            }
            // Column reduction with the last target as pivot, which is the persistence algorithm.
            let mut by_pivot: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
            for (g, mut c) in sources.iter().zip(coboundary) {
                while let Some(other) = c.last().and_then(|last| by_pivot.get(last)) {
                    let (old, other): (FxHashSet<_>, FxHashSet<_>) =
                        (c.into_iter().collect(), other.iter().copied().collect());
                    c = old.symmetric_difference(&other).copied().collect();
                    c.sort_unstable();
                }
                match c.last() {
                    Some(&last) => {
                        killed.insert(targets[last], gen_weight(&targets[last]) - gen_weight(g));
                        by_pivot.insert(last, c);
                    }
                    None => cycles.push(*g),
                }
            }
        }
        let mut out: Vec<_> = (cycles.iter())
            .map(|g| {
                let s = g.0 + qmono_len(&g.2) as i32;
                let order = killed.get(g).copied().unwrap_or(i32::MAX);
                (gen_degree(g) - s, s, gen_weight(g), order)
            })
            .filter(|&(n, s, _, order)| n <= max_n && s <= max_s && order > 0)
            .map(|(n, s, w, order)| (n, s, w, if order == i32::MAX { 0 } else { order }))
            .collect();
        out.sort_unstable();
        out
    }

    /// The motivic $E_2$ page in low stems, and classical Ext once $\tau$ is inverted.
    #[test]
    fn homology_is_motivic_ext() {
        with_thetas((MAX_N, MAX_S), |thetas| {
            let found = homology(thetas, (MAX_N, MAX_S));
            assert_eq!(found, page());

            let classical = resolve(MilnorAlgebra::new(TWO, false), MAX_S, MAX_N + MAX_S);
            for n in 0..=MAX_N {
                for s in 0..=MAX_S {
                    let free = (found.iter()).filter(|c| (c.0, c.1, c.3) == (n, s, 0));
                    let b = Bidegree::n_s(n, s);
                    assert_eq!(free.count(), classical.number_of_gens_in_bidegree(b), "{b}");
                }
            }
        });
    }
}
