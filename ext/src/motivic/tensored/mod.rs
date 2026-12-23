//! The resolution over $A_\mathbb{C}/\tau$ on the classical one, doubled, tensored with $\Gamma$.

use std::sync::{Arc, OnceLock};

use algebra::{
    MotivicMilnorAlgebra,
    milnor_algebra::PPart,
    motivic::milnor::{Bigraded, Dual, Monomial},
};
use fp::{
    matrix::{AugmentedMatrix, QuasiInverse},
    prime::TWO,
    vector::FpVector,
};
use rustc_hash::{FxHashMap, FxHashSet};
use sseq::coordinates::{Bidegree, BidegreeGenerator};

use self::{
    doubled::{DashMap, DoubledLift, ones},
    map::CellMap,
    theta::{Start, Thetas},
};
use super::{
    cohomology::{Class, toggle},
    lift::Differential,
    resolution::{
        Constants, Element, MotivicResolution, Shortcut, Sum, collect, operation_weight, order,
    },
};
use crate::{
    algebraic_novikov::{PackedXi, QMono, pack, qmono_len, unpack, v_degree},
    koszul_lift::{D1Source, gen_degree, gen_weight},
    tau_lift::{Backbone, Gen},
};

pub mod doubled;
pub mod map;
pub mod theta;

/// The basis of $F_s$ in one degree and weight modulo $\tau$, with the differential inverted.
struct Block {
    source: Vec<(BidegreeGenerator, usize)>,
    target: FxHashMap<(BidegreeGenerator, usize), usize>,
    inverse: QuasiInverse,
}

/// The resolution on the cells $x \otimes \gamma_K$, for $x$ a generator of a classical resolution,
/// with
/// $$d(x \otimes \gamma_K) = \sum_i Q_i (x \otimes \gamma_{K - e_i}) + \sum P(R') (y \otimes
/// \chi(P(R'')) \gamma_K)$$
/// over the terms $P(R) y$ of $dx$ and $R = R' + R''$, modulo $\tau$.
///
/// The differentials are inverted by dense reductions, so that without [`Self::with_thetas`] this is
/// for low stems.
pub struct Tensored<'a, B> {
    engine: &'a MotivicMilnorAlgebra,
    source: &'a D1Source<'a, B>,
    max: Bidegree,
    /// By filtration and degree.
    cells: Vec<Vec<Vec<Gen>>>,
    /// The generator that each cell is.
    generators: FxHashMap<Gen, BidegreeGenerator>,
    /// The differentials inverted, by bidegree and weight.
    blocks: DashMap<(i32, i32, i32, bool), Arc<OnceLock<Block>>>,
    thetas: Option<Thetas<'a, B>>,
    /// The cells $1 \otimes \gamma_M$ whose differential, times $\tau^p$, is in the lifted
    /// differential of a cell on $P_{2p}$. Found by [`Self::completed`].
    completion: FxHashMap<BidegreeGenerator, Vec<BidegreeGenerator>>,
}

impl<'a, B: Backbone + Sync> Tensored<'a, B> {
    /// The cells of filtration and degree at most `max` over `bb`, whose action is `source`.
    pub fn new(
        engine: &'a MotivicMilnorAlgebra,
        source: &'a D1Source<'a, B>,
        bb: &B,
        max: Bidegree,
    ) -> Self {
        engine.compute_basis(max.t());
        let mut cells = vec![vec![Vec::new(); max.t() as usize + 1]; max.s() as usize + 1];
        for a in 0..=max.s() {
            for t in 0..=max.t() / 2 {
                for z in 0..bb.num_gens(a, t) as u32 {
                    for (&(len, d), ks) in source.q_by() {
                        let (s, t_g) = (a + len as i32, 2 * (t + d) + len as i32);
                        if s <= max.s() && t_g <= max.t() {
                            cells[s as usize][t_g as usize]
                                .extend(ks.iter().map(|&k| (a, (t, z), k)));
                        }
                    }
                }
            }
        }
        let mut generators = FxHashMap::default();
        for (s, by_t) in cells.iter_mut().enumerate() {
            for (t, v) in by_t.iter_mut().enumerate() {
                v.sort_unstable();
                for (i, &g) in v.iter().enumerate() {
                    generators.insert(g, BidegreeGenerator::s_t(s as i32, t as i32, i));
                }
            }
        }
        Self {
            engine,
            source,
            max,
            cells,
            generators,
            blocks: Default::default(),
            thetas: None,
            completion: FxHashMap::default(),
        }
    }

    /// Has the terms without a $Q_i$ of the lifted differential, and of the maps this can, solved
    /// over the classical algebra. The resolution and the action must reach
    /// [`Self::classical_range`].
    ///
    /// Those terms are the lift of the resolution of the classical algebra, doubled, to
    /// $A_\mathbb{C}/(Q_0, Q_1, \ldots)$. That alone has too many solutions; the right ones extend to
    /// $A_\mathbb{C}$, which [`Self::correct`] then does. Solving `margin` stems further leaves
    /// only them.
    pub fn with_thetas(mut self, bb: &'a B, margin: i32) -> Self {
        let max_p = self.max.s() as u32 / 2;
        let start = Start::Solved {
            max_n: self.max.t() + max_p as i32 + margin,
            flips: Vec::new(),
        };
        let max_t = Self::classical_range(self.max, margin).t();
        let thetas = Thetas::new(self.source, bb, max_p, max_t, start);
        thetas.prepare(max_p);
        self.thetas = Some(thetas);
        self
    }

    /// The filtration and degree the classical resolution is needed through for
    /// [`Self::with_thetas`] on cells through `max`.
    pub fn classical_range(max: Bidegree, margin: i32) -> Bidegree {
        let max_p = max.s() / 2;
        Bidegree::s_t(max.s() + 2, (max.t() + 3 * max_p + margin) / 2 + 2)
    }

    /// Readies the general lifts, which take all of the differential, over what
    /// [`Self::with_thetas`] solved.
    ///
    /// The terms with a $Q_i$ of the differential on $P_{2p}$ can be changed by
    /// $\tau^p d \gamma_M$, which no equation there sees, but which decides whether what
    /// [`Self::known`] gives on $P_{2p+1}$ can be completed. The obstruction there is in $\Gamma$, the
    /// homology modulo the $Q_i$, and the change $k$ adds its coboundary to it.
    pub fn completed(mut self) -> Self {
        let mut values = FxHashMap::default();
        for s in 1..self.max.s() {
            for p in 1..=s / 2 {
                let found = {
                    let differential = Differential::new(&self);
                    for (g, v) in std::mem::take(&mut values) {
                        differential.lift().values().insert(g, v);
                    }
                    let found = self.completion_at(&differential, s, p);
                    // What was found changes the values from filtration s on.
                    let kept = differential.lift().values().iter();
                    let kept = kept.filter(|v| found.is_empty() || v.key().s() < s);
                    values = kept.map(|v| (*v.key(), Arc::clone(v.value()))).collect();
                    found
                };
                self.completion.extend(found);
            }
        }
        self
    }

    /// The part of [`Self::completed`] on the cells of filtration `s` on $P_{2p}$.
    fn completion_at(
        &self,
        differential: &Differential<'_>,
        s: i32,
        p: i32,
    ) -> FxHashMap<BidegreeGenerator, Vec<BidegreeGenerator>> {
        let this: &dyn MotivicResolution = self;
        let on = |s: i32, a: i32| -> Vec<BidegreeGenerator> {
            let gens = this.gens(s, self.max.t());
            gens.filter(|&g| self.cell(g).0 == a).collect()
        };
        let mut obstructions: Vec<(BidegreeGenerator, Vec<QMono>)> = Vec::new();
        let ys = on(s + 1, 2 * p + 1);
        for &y in &ys {
            let Err((q, rest)) = differential.lift().try_value(y) else {
                continue;
            };
            assert_eq!(q, p, "no completion on {:?}", self.cell(y));
            let c = self.divide(Bidegree::s_t(s, y.t()), self.weight(y) - q, &rest);
            obstructions.push((
                y,
                self.modulo_q(y.t(), &c, |g| {
                    let (a, _, k) = self.cell(g);
                    if a == 0 { vec![k] } else { Vec::new() }
                }),
            ));
        }
        if obstructions.is_empty() {
            return FxHashMap::default();
        }
        // The unknowns: (x, gamma_M) of the same degree.
        let gammas = on(s, 0);
        let mut unknowns: FxHashMap<BidegreeGenerator, Vec<(usize, QMono)>> = FxHashMap::default();
        let mut rows = Vec::new();
        for x in on(s, 2 * p) {
            for &m in gammas.iter().filter(|m| m.t() == x.t()) {
                unknowns
                    .entry(x)
                    .or_default()
                    .push((rows.len(), self.cell(m).2));
                rows.push((x, m));
            }
        }
        let mut cols: FxHashMap<(BidegreeGenerator, QMono), usize> = FxHashMap::default();
        let mut entries: Vec<(usize, usize)> = Vec::new();
        for &y in &ys {
            for (x, c) in self.differential(y) {
                for (i, k) in unknowns.get(&x).into_iter().flatten() {
                    for k in self.modulo_q(y.t(), &vec![(x, c.clone())], |_| vec![*k]) {
                        let n = cols.len();
                        entries.push((*i, *cols.entry((y, k)).or_insert(n)));
                    }
                }
            }
        }
        let mut want: FxHashSet<usize> = FxHashSet::default();
        for (y, ks) in obstructions {
            for k in ks {
                let at = cols.get(&(y, k)).expect("a coboundary");
                toggle(&mut want, &[*at]);
            }
        }
        let mut m = AugmentedMatrix::<2>::new(TWO, rows.len(), [cols.len(), rows.len()]);
        for (i, j) in entries {
            m.row_segment_mut(i, 0, 0).add_basis_element(j, 1);
        }
        let d = (0..rows.len())
            .map(|i| m.row_segment(i, 0, 0).to_owned())
            .collect::<Vec<_>>();
        m.segment(1, 1).add_identity();
        m.row_reduce();
        let mut left = FpVector::new(TWO, cols.len());
        want.into_iter().for_each(|j| left.add_basis_element(j, 1));
        let mut k = FpVector::new(TWO, rows.len());
        let inverse = m.compute_quasi_inverse();
        inverse.apply(k.as_slice_mut(), 1, left.as_slice());
        let mut out: FxHashMap<_, Vec<_>> = FxHashMap::default();
        for (i, _) in k.iter_nonzero() {
            left.add(&d[i], 1);
            out.entry(rows[i].0).or_default().push(rows[i].1);
        }
        assert!(left.is_zero(), "no completion in filtration {s} at tau^{p}");
        out
    }

    /// The image in $\Gamma$ of an element of degree `t` modulo the $Q_i$, where the cells $g$ go to
    /// `to(g)`, linear over the action.
    fn modulo_q(
        &self,
        t: i32,
        e: &Element,
        to: impl Fn(BidegreeGenerator) -> Vec<QMono>,
    ) -> Vec<QMono> {
        let mut out: FxHashSet<QMono> = FxHashSet::default();
        for (g, c) in e {
            let to = to(*g);
            for i in ones(c).take_while(|_| !to.is_empty()) {
                let Dual(m) = self.engine.basis_element(t - g.t(), i);
                if m.q_part == 0 {
                    let r = pack(&m.p_part.iter().collect::<Vec<_>>());
                    to.iter()
                        .for_each(|&k| toggle(&mut out, &self.source.up(r, k)));
                }
            }
        }
        out.into_iter().collect()
    }

    /// The cell that a generator is.
    pub fn cell(&self, g: BidegreeGenerator) -> Gen {
        self.cells[g.s() as usize][g.t() as usize][g.idx()]
    }

    /// The degree and index of a basis element of $A_\mathbb{C}$.
    fn operation(&self, q_part: u32, r: PackedXi) -> (i32, usize) {
        let p_part: PPart = unpack(r).into_iter().collect();
        let m = Dual(Monomial::new(q_part, p_part));
        let (d, _) = m.bidegree();
        (d, self.engine.index_of(d, &m).expect("a basis element"))
    }

    /// Makes the [`Block`] of $F_s \to F_{s-1}$ in degree $t$ and a weight.
    fn block(&self, b: Bidegree, weight: i32, with_q: bool) -> Block {
        let this: &dyn MotivicResolution = self;
        let basis = |s: i32| -> Vec<(BidegreeGenerator, usize)> {
            this.gens(s, b.t())
                .flat_map(|g| {
                    let d = b.t() - g.t();
                    let w = weight - self.weight(g);
                    (0..self.engine.dimension(d))
                        .filter(move |&i| operation_weight(self.engine, d, i) == w)
                        .map(move |i| (g, i))
                })
                .collect()
        };
        let mut source = basis(b.s());
        source
            .retain(|&(g, i)| !with_q || self.engine.basis_element(b.t() - g.t(), i).0.q_part != 0);
        let target: FxHashMap<_, _> = (basis(b.s() - 1).into_iter().enumerate())
            .map(|(i, x)| (x, i))
            .collect();
        let mut m = AugmentedMatrix::<2>::new(TWO, source.len(), [target.len(), source.len()]);
        for of_g in source.chunk_by(|a, b| a.0 == b.0) {
            let g = of_g[0].0;
            let d = b.t() - g.t();
            let start = source.partition_point(|x| order(&x.0) < order(&g));
            for (g2, c) in self.differential(g) {
                for (row, &(_, i)) in of_g.iter().enumerate() {
                    let mut row = m.row_segment_mut(start + row, 0, 0);
                    for j in ones(&c) {
                        self.engine
                            .product_indexed_with(g.t() - g2.t(), j, d, i, |product| {
                                for &l in product {
                                    // The others have a positive power of tau.
                                    if let Some(&at) = target.get(&(g2, l)) {
                                        row.add_basis_element(at, 1);
                                    }
                                }
                            });
                    }
                }
            }
        }
        m.segment(1, 1).add_identity();
        m.row_reduce();
        Block {
            source,
            target,
            inverse: m.compute_quasi_inverse(),
        }
    }

    /// An element of $F_s$ with differential `e` modulo $\tau$, with a $Q_i$ on every term if
    /// `with_q`.
    fn preimage(&self, b: Bidegree, weight: i32, with_q: bool, e: &Element) -> Element {
        let this: &dyn MotivicResolution = self;
        let slot = Arc::clone(
            &self
                .blocks
                .entry((b.s(), b.t(), weight, with_q))
                .or_default(),
        );
        let block = slot.get_or_init(|| self.block(b, weight, with_q));
        let mut v = FpVector::new(TWO, block.target.len());
        for (g, c) in e {
            for i in ones(c) {
                v.add_basis_element(block.target[&(*g, i)], 1);
            }
        }
        let mut z = FpVector::new(TWO, block.source.len());
        block.inverse.apply(z.as_slice_mut(), 1, v.as_slice());
        let mut out = Sum::default();
        for (i, _) in z.iter_nonzero() {
            let (g, i) = block.source[i];
            this.add(&mut out, b.t(), g, i);
        }
        collect(out)
    }
}

impl<B: Backbone + Sync> MotivicResolution for Tensored<'_, B> {
    fn engine(&self) -> &MotivicMilnorAlgebra {
        self.engine
    }

    fn max(&self) -> Bidegree {
        self.max
    }

    fn num_gens(&self, b: Bidegree) -> usize {
        self.cells[b.s() as usize][b.t() as usize].len()
    }

    fn weight(&self, g: BidegreeGenerator) -> i32 {
        gen_weight(&self.cell(g))
    }

    fn differential(&self, g: BidegreeGenerator) -> Element {
        let this: &dyn MotivicResolution = self;
        let cell = self.cell(g);
        let mut out = Sum::default();
        self.source.terms(cell, false, &mut |r, cell2| {
            let (_, i) = self.operation(0, r);
            this.add(&mut out, g.t(), self.generators[&cell2], i);
        });
        for (i, &e) in cell.2.iter().enumerate() {
            if e > 0 {
                let mut cell2 = cell;
                cell2.2[i] -= 1;
                let (d, op) = self.operation(1 << i, 0);
                debug_assert_eq!(d, 2 * v_degree(i) + 1);
                this.add(&mut out, g.t(), self.generators[&cell2], op);
            }
        }
        collect(out)
    }

    fn divide(&self, b: Bidegree, weight: i32, e: &Element) -> Element {
        self.preimage(b, weight, false, e)
    }

    fn correct(&self, b: Bidegree, weight: i32, e: &Element) -> Element {
        self.preimage(b, weight, self.thetas.is_some(), e)
    }

    /// With [`Thetas`], all the terms without a $Q_i$.
    fn known(&self, g: BidegreeGenerator) -> Element {
        let this: &dyn MotivicResolution = self;
        let mut out: Sum = self.differential(g).into_iter().collect();
        let Some(thetas) = &self.thetas else {
            return collect(out);
        };
        let cell = self.cell(g);
        for p in 1..=(cell.0 - 1).max(0) as u32 / 2 {
            for (cell2, c) in thetas.lift().on_cell(p, cell).iter() {
                let d = (gen_degree(&cell) - gen_degree(cell2)) / 2;
                for i in ones(c) {
                    let r = thetas.lift().context().products.exponents[d as usize][i];
                    let (_, i) = self.operation(0, r);
                    this.add(&mut out, g.t(), self.generators[cell2], i);
                }
            }
        }
        for &m in self.completion.get(&g).into_iter().flatten() {
            for (g2, c) in self.differential(m) {
                ones(&c).for_each(|i| this.add(&mut out, g.t(), g2, i));
            }
        }
        collect(out)
    }

    fn quick_differential(&self) -> Option<&dyn Shortcut> {
        self.thetas.is_some().then_some(self)
    }

    /// For a class on cells $x \otimes 1$. A cocycle on $x \otimes \gamma_K$ with $K \neq 0$, like
    /// that of $h_0$, gives a map that takes factors off $\Gamma$, which is not determined by its
    /// values on the $x \otimes 1$.
    fn quick_map(&self, class: &Class) -> Option<Box<dyn Shortcut + '_>> {
        let thetas = self.thetas.as_ref()?;
        let cells: Vec<Gen> = class.cocycle.iter().map(|&g| self.cell(g)).collect();
        if cells.is_empty() || cells.iter().any(|g| qmono_len(&g.2) > 0) {
            return None;
        }
        let map = CellMap::new(
            thetas,
            cells.iter().map(|g| (g.0, g.1)).collect(),
            (self.max.s() - class.b.s()).max(0) as u32 / 2,
        );
        map.prepare(self.max.t()).ok()?;
        Some(Box::new(QuickMap {
            resolution: self,
            map,
            tau: (gen_weight(&cells[0]) - class.weight) as u32,
        }))
    }
}

impl<B: Backbone + Sync> Tensored<'_, B> {
    /// The constant terms $\tau^p g'$ on `g` of a series lowering filtration by `s` and the halved
    /// degree by `t` at $p = 0$.
    fn constants_of(&self, lift: &dyn DoubledLift<B>, g: BidegreeGenerator) -> Constants {
        let ((s, t), cell) = (lift.shift(), self.cell(g));
        let mut out = Vec::new();
        for p in 0..=(cell.0 - s).max(0) as u32 / 2 {
            for (cell2, _) in lift.on_cell(p, cell).iter() {
                if gen_degree(cell2) == gen_degree(&cell) - 2 * t {
                    out.push((self.generators[cell2], p));
                }
            }
        }
        out
    }
}

impl<B: Backbone + Sync> Shortcut for Tensored<'_, B> {
    fn constants(&self, g: BidegreeGenerator) -> Constants {
        let thetas = self
            .thetas
            .as_ref()
            .expect("asked for through quick_differential");
        self.constants_of(thetas.lift(), g)
    }
}

/// $\tau$ to the power `tau` times a [`CellMap`].
struct QuickMap<'a, B> {
    resolution: &'a Tensored<'a, B>,
    map: CellMap<'a, B>,
    tau: u32,
}

impl<B: Backbone + Sync> Shortcut for QuickMap<'_, B> {
    fn constants(&self, g: BidegreeGenerator) -> Constants {
        let constants = self.resolution.constants_of(self.map.lift(), g).into_iter();
        constants.map(|(g, p)| (g, p + self.tau)).collect()
    }
}
