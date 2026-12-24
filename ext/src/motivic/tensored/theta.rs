//! The lifted differential with every $Q_i$ set to zero, solved over the classical Steenrod algebra.

use std::sync::{Arc, atomic::Ordering::Relaxed};

use super::{
    doubled::{Context, DoubledLift, Elt, Sum, Values, collect, ones, operation_degree},
    start::Found,
};
use crate::{
    koszul_lift::{Classical, D1Source, Orders, Prepared},
    motivic::lift::Factor,
    tau_lift::{Backbone, Gen},
};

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
    max_p: u32,
}

impl<B: Backbone + Sync> DoubledLift<B> for Thetas<'_, B> {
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
        Factor<'_, dyn DoubledLift<B> + '_>,
        Factor<'_, dyn DoubledLift<B> + '_>,
    )> {
        vec![(Factor::This, Factor::This)]
    }

    fn given(&self, p: u32, g: Gen) -> Option<Arc<Elt>> {
        let x = (g.0, g.1);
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
            Start::Solved { .. } => None,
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
            max_p,
        }
    }

    /// The methods of a [`DoubledLift`].
    pub fn lift(&self) -> &(dyn DoubledLift<B> + '_) {
        self
    }

    /// The terms $\tau^p P(R) g$, $1 \leq p \leq$ `pow`, of $D(x \otimes 1)$ modulo the $Q_i$.
    pub fn prepared(&self, x: Classical, pow: u32) -> Prepared {
        let t = 2 * x.1.0;
        let mut terms = Vec::new();
        for p in 1..=pow {
            for (g, v) in self.lift().value(p, x).iter() {
                let exponents = &self.context.products.exponents[operation_degree(t, g) as usize];
                terms.extend(ones(v).map(|i| (exponents[i], *g, p)));
            }
        }
        Prepared::new(terms)
    }

    /// Readies the $\theta_p$ for $p$ at most `max_p`: with [`Start::Solved`], solves for them on
    /// $P_{2p+1}$. Not to be called from several threads at once.
    ///
    /// # Panics
    ///
    /// If the choices made for lower $p$ leave no solution.
    pub fn prepare(&self, max_p: u32) {
        let Start::Solved { max_n, flips } = &self.start else {
            return;
        };
        for p in 1..=max_p {
            if self.values.starts.contains_key(&p) {
                continue;
            }
            let start = std::time::Instant::now();
            let max_t = Self::solved_through(*max_n, p);
            // theta_1 is the class that is not zero.
            let choose = |i| p == 1 || flips.contains(&(p, i));
            let found = self.lift().find_start(p, max_t, choose);
            let Found {
                unknowns,
                classes,
                nonzero,
            } = found.unwrap_or_else(|_| panic!("theta_{p} has no solution"));
            eprintln!(
                "theta_{p}: {unknowns} unknowns, {classes} classes to choose from, {nonzero} \
                 generators nonzero, {:.1?}",
                start.elapsed()
            );
        }
    }

    /// The dimension of the choices of $\theta_p$ the equation leaves on generators of degree at most
    /// `low`, solved as far as [`Start::Solved`] says.
    pub fn choices(&self, p: u32, low: i32) -> usize {
        let Start::Solved { max_n, .. } = &self.start else {
            return 0;
        };
        self.lift().choices(p, Self::solved_through(*max_n, p), low)
    }

    /// The largest degree on $P_{2p+1}$ of a generator of stem at most `max_n`.
    fn solved_through(max_n: i32, p: u32) -> i32 {
        2 * ((max_n + 2 * p as i32 + 2) / 2)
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
    use fp::{prime::TWO, vector::FpVector};
    use rustc_hash::{FxHashMap, FxHashSet};
    use sseq::coordinates::Bidegree;

    use super::{
        super::doubled::{monomials, times},
        *,
    };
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
        let mut out: Vec<_> = include_str!("../../../tests/data/motivic_e2_stem_30.csv")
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
        lift: &dyn DoubledLift<B>,
        p: u32,
        x: Classical,
    ) -> Vec<(PackedXi, Gen)> {
        let mut out = Vec::new();
        for (g, v) in lift.value(p, x).iter() {
            let d = operation_degree(2 * x.1.0 - lift.shift().1, g);
            let exponents = &lift.context().products.exponents[d as usize];
            out.extend(ones(v).map(|i| (exponents[i], *g)));
        }
        out
    }

    /// The equation of `lift` at $\tau^p$ on `x`, multiplied out one term at a time without the
    /// tables the solver reads.
    fn equation<B: Backbone + Sync>(
        lift: &dyn DoubledLift<B>,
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
        lift: &dyn DoubledLift<B>,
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

    impl<B: Backbone + Sync> DoubledLift<B> for Multiplication<'_, B> {
        fn context(&self) -> &Context<'_, B> {
            self.thetas.context()
        }

        fn values(&self) -> &Values {
            &self.values
        }

        fn shift(&self) -> (i32, i32) {
            (self.class.0, 2 * self.class.1.0)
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
            let x = (g.0, g.1);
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
            let (one, all): (&dyn DoubledLift<_>, &dyn DoubledLift<_>) = (&one, &all);
            let nonzero = check_equation(one, (50, 15), 5);
            assert!(nonzero[..3].iter().all(|&n| n > 0), "vacuous: {nonzero:?}");
            let xs: Vec<Classical> = (one.values().base.iter())
                .map(|e| (e.key().1.0, e.key().1.1))
                .collect();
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
                        if gen_degree(g2) == gen_degree(g) {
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
