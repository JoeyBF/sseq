//! Free resolutions over $A_\mathbb{C}/\tau$ of any kind, and lifts of maps between them.

use std::sync::{Arc, OnceLock};

use algebra::{
    MilnorAlgebra, MotivicMilnorAlgebra,
    milnor_algebra::PPart,
    module::{FreeModule, Module},
    motivic::milnor::{Bigraded, Dual, Monomial},
};
use fp::{
    matrix::{AugmentedMatrix, QuasiInverse},
    prime::TWO,
    vector::FpVector,
};
use maybe_rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use sseq::coordinates::{Bidegree, BidegreeGenerator};

use crate::{
    algebraic_novikov::{PackedXi, unpack, v_degree},
    chain_complex::FreeChainComplex,
    koszul_lift::{D1Source, gen_degree, gen_weight},
    motivic_lift::{Bits, DashMap, Factor, ones, vanishes, xor},
    motivic_map::CellMap,
    motivic_theta::Thetas,
    tau_lift::{Backbone, Gen},
};

/// $\sum c_g \cdot g$ in one $F_s$ in one degree, with a bit of $c_g$ for each element of the basis
/// of $A_\mathbb{C}$, sorted by $g$.
///
/// Elements are homogeneous in weight, so the power of $\tau$ on each term is implicit: in an
/// element of weight $W$, $b \cdot g$ carries $\tau^{W - w(b) - w(g)}$.
pub type Element = Vec<(BidegreeGenerator, Bits)>;
/// An [`Element`] being added to.
type Sum = FxHashMap<BidegreeGenerator, Bits>;

/// The order generators are listed in.
fn order(g: &BidegreeGenerator) -> (i32, i32, usize) {
    (g.s(), g.t(), g.idx())
}

/// The weight of the `i`-th basis element of $A_\mathbb{C}$ in degree `d`: each $P(R)$ has half its
/// degree, and each $Q_i$ half its degree rounded down.
pub fn operation_weight(engine: &MotivicMilnorAlgebra, d: i32, i: usize) -> i32 {
    let Dual(m) = engine.basis_element(d, i);
    (d - m.q_part.count_ones() as i32) / 2
}

/// A free resolution $F_\bullet$ of $\mathbb{F}_2$ over $A_\mathbb{C}/\tau$ through a bidegree, with
/// $F_0$ free on one generator.
///
/// What is needed to lift it, and maps to and from it, to $A_\mathbb{C}$; it need not be minimal.
pub trait MotivicResolution: Sync {
    /// The products in $A_\mathbb{C}$.
    fn engine(&self) -> &MotivicMilnorAlgebra;

    /// The largest filtration and degree resolved: all $(s, t)$ with neither larger are.
    fn max(&self) -> Bidegree;

    /// The number of generators of $F_s$ in degree $t$.
    fn num_gens(&self, b: Bidegree) -> usize;

    /// The weight of a generator.
    fn weight(&self, g: BidegreeGenerator) -> i32;

    /// The differential of a generator modulo $\tau$.
    fn differential(&self, g: BidegreeGenerator) -> Element;

    /// An element of $F_s$ in degree $t$ and weight `weight` with differential `e` modulo $\tau$,
    /// for `b` $= (s, t)$. If there is none, what it gives is unspecified.
    fn divide(&self, b: Bidegree, weight: i32, e: &Element) -> Element;

    /// The constant terms $\tau^p g'$ of the lifted differential of `g`, from a resolution that
    /// has a faster way to them than [`Differential`].
    fn constants(&self, _g: BidegreeGenerator) -> Option<Vec<(BidegreeGenerator, u32)>> {
        None
    }
}

impl dyn MotivicResolution + '_ {
    /// The generators of $F_s$ in degree at most `t`.
    pub fn gens(&self, s: i32, t: i32) -> impl Iterator<Item = BidegreeGenerator> + '_ {
        (0..=t).flat_map(move |t| {
            (0..self.num_gens(Bidegree::s_t(s, t))).map(move |i| BidegreeGenerator::s_t(s, t, i))
        })
    }

    /// The terms of an element of degree `t` and weight `w`: the generator, the index of the
    /// operation in its degree, and the power of $\tau$.
    fn terms<'e>(
        &'e self,
        (t, w): (i32, i32),
        e: impl IntoIterator<Item = (&'e BidegreeGenerator, &'e Bits)>,
    ) -> impl Iterator<Item = (BidegreeGenerator, usize, i32)> {
        e.into_iter().flat_map(move |(&g, c)| {
            let w = w - self.weight(g);
            ones(c).map(move |i| (g, i, w - operation_weight(self.engine(), t - g.t(), i)))
        })
    }

    /// The words a coefficient in degree `d` takes.
    fn words(&self, d: i32) -> usize {
        self.engine().dimension(d).div_ceil(64)
    }

    /// Adds the `i`-th operation on `g` to `out`, of degree `t`.
    fn add(&self, out: &mut Sum, t: i32, g: BidegreeGenerator, i: usize) {
        let words = self.words(t - g.t());
        out.entry(g).or_insert_with(|| vec![0; words].into())[i / 64] ^= 1 << (i % 64);
    }
}

/// The nonzero coefficients of `sum`.
fn collect(sum: Sum) -> Element {
    let mut out: Element = sum.into_iter().filter(|(_, c)| !vanishes(c)).collect();
    out.sort_unstable_by_key(|(g, _)| order(g));
    out
}

/// A map between resolutions over $A_\mathbb{C}$ lifted from $A_\mathbb{C}/\tau$, lowering
/// filtration, degree and weight by [`Self::shift`], that solves $\sum L R = 0$ over the pairs of
/// maps [`Self::composite`] gives, $L$ applied first: those of
/// [`MotivicLift`](crate::motivic_lift::MotivicLift).
///
/// Unlike there, all powers of $\tau$ lower filtration by the same amount, and the resolutions are
/// exact, so that values are solved for wherever the target has positive filtration and an
/// obstruction can only be met where it has filtration one.
///
/// The methods that solve it are on `dyn LinearLift`.
pub trait LinearLift: Sync {
    /// The resolution mapped from.
    fn source(&self) -> &dyn MotivicResolution;

    /// The resolution mapped to.
    fn target(&self) -> &dyn MotivicResolution;

    /// The values found so far.
    fn values(&self) -> &DashMap<BidegreeGenerator, Arc<Element>>;

    /// What this lowers filtration, degree and weight by.
    fn shift(&self) -> (i32, i32, i32);

    /// The pairs $(L, R)$, in the order they are applied. One is `This` followed by the
    /// differential of the target, and any other with `This` second has the differential of the
    /// source first.
    fn composite(
        &self,
    ) -> Vec<(
        Factor<'_, dyn LinearLift + '_>,
        Factor<'_, dyn LinearLift + '_>,
    )>;

    /// The value on `x`, where the target has filtration zero.
    fn given(&self, x: BidegreeGenerator) -> Element;

    /// What to add the solution to, where it is solved for: the part modulo $\tau$, for a map
    /// already known there.
    fn start(&self, _x: BidegreeGenerator) -> Element {
        Vec::new()
    }
}

impl<'l> dyn LinearLift + 'l {
    /// The lift `factor` stands for.
    fn factor<'s>(&'s self, factor: &Factor<'s, dyn LinearLift + 's>) -> &'s (dyn LinearLift + 's) {
        match factor {
            Factor::This => self,
            Factor::Other(lift) => *lift,
        }
    }

    /// The value on a generator.
    ///
    /// # Panics
    ///
    /// If there is none, because what is given has no lift.
    pub fn value(&self, x: BidegreeGenerator) -> Arc<Element> {
        let s = x.s() - self.shift().0;
        if s < 0 {
            return Arc::default();
        }
        if let Some(v) = self.values().get(&x) {
            return Arc::clone(&v);
        }
        let made = Arc::new(if s == 0 { self.given(x) } else { self.solve(x) });
        self.values().insert(x, Arc::clone(&made));
        made
    }

    /// Computes the values on all generators of filtration at most `s` and degree at most `t`.
    pub fn fill(&self, s: i32, t: i32) {
        for (l, r) in &self.composite() {
            if let Factor::Other(l) = l {
                l.fill(s, t);
            }
            if let Factor::Other(r) = r {
                r.fill(s - self.factor(l).shift().0, t);
            }
        }
        for s in 0..=s {
            let xs: Vec<BidegreeGenerator> = self.source().gens(s, t).collect();
            xs.into_maybe_par_iter().for_each(|x| {
                self.value(x);
            });
        }
    }

    /// Adds to `out` the value on an element of the source of degree `t`.
    fn apply(&self, out: &mut Sum, t: i32, e: &Element) {
        let (engine, t_out) = (self.target().engine(), t - self.shift().1);
        for (g, c) in e {
            for (g2, c2) in self.value(*g).iter() {
                let (d, d2) = (t - g.t(), t_out - (t - g.t()) - g2.t());
                let words = self.target().words(t_out - g2.t());
                let v = out.entry(*g2).or_insert_with(|| vec![0; words].into());
                for i in ones(c) {
                    for j in ones(c2) {
                        // The engine multiplies in the other order.
                        engine.product_indexed_with(d2, j, d, i, |product| {
                            for &l in product {
                                v[l / 64] ^= 1 << (l % 64);
                            }
                        });
                    }
                }
            }
        }
    }

    /// The value on `x` from the equation, a power of $\tau$ at a time.
    fn solve(&self, x: BidegreeGenerator) -> Element {
        let (ds, dt, dw) = self.shift();
        let target = self.target();
        let (b, w) = (
            Bidegree::s_t(x.s() - ds, x.t() - dt),
            self.source().weight(x) - dw,
        );
        let mut out = Sum::default();
        let mut rest = Sum::default();
        let mut differential = None;
        for (l, r) in &self.composite() {
            let right = self.factor(r);
            if matches!(l, Factor::This) {
                let start = self.start(x);
                right.apply(&mut rest, b.t(), &start);
                out.extend(start);
                differential = Some(right);
            } else {
                let left = self.factor(l);
                right.apply(&mut rest, x.t() - left.shift().1, &left.value(x));
            }
        }
        let differential = differential.expect("This followed by the differential of the target");
        let mut after = -1;
        loop {
            let terms: Vec<_> = target.terms((b.t(), w), &rest).collect();
            let Some(p) = terms.iter().map(|x| x.2).min() else {
                return collect(out);
            };
            assert!(p > after, "no value on {x}: not a boundary at tau^{p}");
            after = p;
            let mut e = Sum::default();
            for (g, i, q) in terms {
                if q == p {
                    target.add(&mut e, b.t(), g, i);
                }
            }
            let c = target.divide(b, w - p, &collect(e));
            differential.apply(&mut rest, b.t(), &c);
            for (g, c) in c {
                match out.get_mut(&g) {
                    Some(v) => xor(v, &c),
                    None => {
                        out.insert(g, c);
                    }
                }
            }
        }
    }
}

/// The differential of a resolution over $A_\mathbb{C}$.
pub struct Differential<'a> {
    resolution: &'a dyn MotivicResolution,
    values: DashMap<BidegreeGenerator, Arc<Element>>,
}

impl<'a> Differential<'a> {
    /// The lift of the differential of `resolution`.
    pub fn new(resolution: &'a dyn MotivicResolution) -> Self {
        Self {
            resolution,
            values: Default::default(),
        }
    }

    /// The constant terms $\tau^p g'$ on `g`, by the quickest way there is.
    pub fn constants(&self, g: BidegreeGenerator) -> Vec<(BidegreeGenerator, u32)> {
        if let Some(v) = self.resolution.constants(g) {
            return v;
        }
        let lift: &dyn LinearLift = self;
        let value = lift.value(g);
        (self.resolution)
            .terms(
                (g.t(), self.resolution.weight(g)),
                value.iter().map(|x| (&x.0, &x.1)),
            )
            .filter(|(g2, ..)| g2.t() == g.t())
            .map(|(g2, _, p)| (g2, p as u32))
            .collect()
    }
}

impl LinearLift for Differential<'_> {
    fn source(&self) -> &dyn MotivicResolution {
        self.resolution
    }

    fn target(&self) -> &dyn MotivicResolution {
        self.resolution
    }

    fn values(&self) -> &DashMap<BidegreeGenerator, Arc<Element>> {
        &self.values
    }

    fn shift(&self) -> (i32, i32, i32) {
        (1, 0, 0)
    }

    fn composite(
        &self,
    ) -> Vec<(
        Factor<'_, dyn LinearLift + '_>,
        Factor<'_, dyn LinearLift + '_>,
    )> {
        vec![(Factor::This, Factor::This)]
    }

    /// Nothing needs correcting: this lands in the augmentation ideal.
    fn given(&self, x: BidegreeGenerator) -> Element {
        self.resolution.differential(x)
    }

    fn start(&self, x: BidegreeGenerator) -> Element {
        self.resolution.differential(x)
    }
}

/// A minimal resolution over $A_\mathbb{C}/\tau$ from one of the resolution engines.
pub struct Minimal<'a, CC> {
    engine: &'a MotivicMilnorAlgebra,
    resolution: &'a CC,
    max: Bidegree,
    weights: FxHashMap<BidegreeGenerator, i32>,
}

impl<'a, CC> Minimal<'a, CC>
where
    CC: FreeChainComplex<Algebra = MilnorAlgebra>,
{
    /// The part of `resolution` through filtration and degree `max`, which must be resolved. Its
    /// algebra is that of [`MilnorAlgebra::motivic_mod_tau`].
    pub fn new(engine: &'a MotivicMilnorAlgebra, resolution: &'a CC, max: Bidegree) -> Self {
        engine.compute_basis(max.t());
        let mut this = Self {
            engine,
            resolution,
            max,
            weights: FxHashMap::default(),
        };
        for s in 0..=max.s() {
            for t in 0..=max.t() {
                for i in 0..this.num_gens(Bidegree::s_t(s, t)) {
                    let g = BidegreeGenerator::s_t(s, t, i);
                    // Any term of the differential gives the weight.
                    let w = if s == 0 {
                        0
                    } else {
                        let d = this.differential(g);
                        let (g2, c) = d.first().expect("minimal resolutions have no cycles");
                        let i = ones(c).next().unwrap();
                        this.weights[g2] + operation_weight(engine, t - g2.t(), i)
                    };
                    this.weights.insert(g, w);
                }
            }
        }
        this
    }

    /// The element of `module`, $F_s$, in degree `t` that `v` is.
    fn element(
        module: &FreeModule<MilnorAlgebra>,
        engine: &MotivicMilnorAlgebra,
        (s, t): (i32, i32),
        v: &FpVector,
    ) -> Element {
        let mut out = Sum::default();
        for (i, _) in v.iter_nonzero() {
            let x = module.index_to_op_gen(t, i);
            let g = BidegreeGenerator::s_t(s, x.generator_degree, x.generator_index);
            let words = engine.dimension(x.operation_degree).div_ceil(64);
            let i = x.operation_index;
            out.entry(g).or_insert_with(|| vec![0; words].into())[i / 64] ^= 1 << (i % 64);
        }
        collect(out)
    }
}

impl<CC> MotivicResolution for Minimal<'_, CC>
where
    CC: FreeChainComplex<Algebra = MilnorAlgebra>,
{
    fn engine(&self) -> &MotivicMilnorAlgebra {
        self.engine
    }

    fn max(&self) -> Bidegree {
        self.max
    }

    fn num_gens(&self, b: Bidegree) -> usize {
        self.resolution.number_of_gens_in_bidegree(b)
    }

    fn weight(&self, g: BidegreeGenerator) -> i32 {
        self.weights[&g]
    }

    fn differential(&self, g: BidegreeGenerator) -> Element {
        if g.s() == 0 {
            return Vec::new();
        }
        let module = self.resolution.module(g.s() - 1);
        let d = self.resolution.differential(g.s());
        let v = d.output(g.t(), g.idx());
        Self::element(&module, self.engine, (g.s() - 1, g.t()), v)
    }

    fn divide(&self, b: Bidegree, _weight: i32, e: &Element) -> Element {
        let (source, target) = (
            self.resolution.module(b.s()),
            self.resolution.module(b.s() - 1),
        );
        let mut v = FpVector::new(TWO, target.dimension(b.t()));
        for (g, c) in e {
            for i in ones(c) {
                let i = target.operation_generator_to_index(b.t() - g.t(), i, g.t(), g.idx());
                v.add_basis_element(i, 1);
            }
        }
        let mut out = [FpVector::new(TWO, source.dimension(b.t()))];
        assert!(
            self.resolution.apply_quasi_inverse(&mut out, b, &[v]),
            "no quasi-inverse at {b}"
        );
        Self::element(&source, self.engine, (b.s(), b.t()), &out[0])
    }
}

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
/// over the terms $P(R) y$ of $dx$ and $R = R' + R''$.
pub struct Tensored<'a, B> {
    engine: &'a MotivicMilnorAlgebra,
    source: &'a D1Source<'a, B>,
    max: Bidegree,
    /// By filtration and degree.
    cells: Vec<Vec<Vec<Gen>>>,
    /// The generator that each cell is.
    generators: FxHashMap<Gen, BidegreeGenerator>,
    /// The differentials inverted, by bidegree and weight.
    blocks: DashMap<(i32, i32, i32), Arc<OnceLock<Block>>>,
    thetas: Option<&'a Thetas<'a, B>>,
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
        }
    }

    /// Has the constants of the lift come from `thetas`, solved over the classical algebra.
    pub fn with_thetas(mut self, thetas: &'a Thetas<'a, B>) -> Self {
        self.thetas = Some(thetas);
        self
    }

    /// The product of the class that `map` is for, of weight `weight`, with `class`, as
    /// [`ClassMap::product`] gives it.
    pub fn product(
        &self,
        map: &CellMap<'_, B>,
        weight: i32,
        class: &Class,
    ) -> (Bidegree, i32, Vec<BidegreeGenerator>) {
        let (s, t) = map.lift().shift();
        let b = class.b + Bidegree::s_t(s, 2 * t);
        let gens = (0..self.num_gens(b)).map(|i| BidegreeGenerator::s_t(b.s(), b.t(), i));
        let cocycle = gens.filter(|&g| {
            let constants = map.constants(self.cell(g));
            let hit = |g2| class.cocycle.contains(&self.generators[g2]);
            (constants.iter()).filter(|(g2, _)| hit(g2)).count() % 2 == 1
        });
        (b, weight + class.weight, cocycle.collect())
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
    fn block(&self, b: Bidegree, weight: i32) -> Block {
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
        let source = basis(b.s());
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
        let this: &dyn MotivicResolution = self;
        let slot = Arc::clone(&self.blocks.entry((b.s(), b.t(), weight)).or_default());
        let block = slot.get_or_init(|| self.block(b, weight));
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

    fn constants(&self, g: BidegreeGenerator) -> Option<Vec<(BidegreeGenerator, u32)>> {
        let thetas = self.thetas?;
        let cell = self.cell(g);
        let mut out = Vec::new();
        for p in 0..=(cell.0 - 1).max(0) as u32 / 2 {
            for (cell2, _) in thetas.lift().on_cell(p, cell).iter() {
                if gen_degree(cell2) == gen_degree(&cell) {
                    out.push((self.generators[cell2], p));
                }
            }
        }
        Some(out)
    }
}

/// A generator of $\mathrm{Ext}_{A_\mathbb{C}}(\mathbb{F}_2[\tau])$ as an $\mathbb{F}_2[\tau]$-module.
#[derive(Clone, Debug)]
pub struct Class {
    /// The filtration and degree.
    pub b: Bidegree,
    pub weight: i32,
    /// The least power of $\tau$ that kills it, if any does.
    pub order: Option<i32>,
    /// A cocycle, $\sum \tau^{w(g) - w} g^*$ over these $g$.
    pub cocycle: Vec<BidegreeGenerator>,
}

/// $\mathrm{Ext}_{A_\mathbb{C}}(\mathbb{F}_2[\tau])$ from a resolution over $A_\mathbb{C}/\tau$, in the
/// filtrations below the last one resolved.
pub struct Cohomology {
    /// By filtration and degree.
    classes: FxHashMap<Bidegree, Vec<Class>>,
    weights: FxHashMap<BidegreeGenerator, i32>,
}

impl Cohomology {
    /// The cohomology of the constant terms of the lifted differential.
    pub fn new(differential: &Differential<'_>) -> Self {
        let resolution = differential.resolution;
        let max = resolution.max();
        if max.s() > 0 {
            let first = resolution.gens(1, max.t()).next();
            if first.is_some_and(|g| resolution.constants(g).is_none()) {
                (differential as &dyn LinearLift).fill(max.s(), max.t());
            }
        }
        // By degree and filtration, in the order of decreasing weight in which multiplication by
        // powers of tau brings the generators in.
        let mut weights = FxHashMap::default();
        let mut gens: FxHashMap<Bidegree, Vec<BidegreeGenerator>> = FxHashMap::default();
        for s in 0..=max.s() {
            for g in resolution.gens(s, max.t()) {
                weights.insert(g, resolution.weight(g));
                gens.entry(Bidegree::s_t(s, g.t())).or_default().push(g);
            }
        }
        for v in gens.values_mut() {
            v.sort_unstable_by_key(|g| (-weights[g], order(g)));
        }
        let mut classes: FxHashMap<Bidegree, Vec<Class>> = FxHashMap::default();
        for t in 0..=max.t() {
            // The boundaries in the filtration at hand, by their last generator.
            let mut boundaries: FxHashMap<BidegreeGenerator, (i32, Vec<BidegreeGenerator>)> =
                FxHashMap::default();
            for s in 0..max.s() {
                let b = Bidegree::s_t(s, t);
                let next = gens.get(&Bidegree::s_t(s + 1, t));
                let next: &[BidegreeGenerator] = next.map_or(&[], |v| v);
                let here = gens.get(&b).map_or(&[][..], |v| v);
                let mut coboundary: FxHashMap<BidegreeGenerator, Vec<usize>> = FxHashMap::default();
                for (j, &g) in next.iter().enumerate() {
                    for (g2, p) in differential.constants(g) {
                        assert_eq!(weights[&g] - weights[&g2], p as i32);
                        coboundary.entry(g2).or_default().push(j);
                    }
                }
                // Reduce each coboundary by the earlier ones, keeping the combination made.
                let mut reduced: FxHashMap<usize, (Vec<usize>, Vec<usize>)> = FxHashMap::default();
                let mut found = Vec::new();
                for (i, g) in here.iter().enumerate() {
                    let mut c: FxHashSet<usize> = FxHashSet::default();
                    toggle(&mut c, coboundary.get(g).map_or(&[], |v| v));
                    let mut combination: FxHashSet<usize> = [i].into_iter().collect();
                    while let Some((c2, made)) = c.iter().max().and_then(|last| reduced.get(last)) {
                        toggle(&mut c, c2);
                        toggle(&mut combination, made);
                    }
                    let sorted = |x: FxHashSet<usize>| {
                        let mut v: Vec<usize> = x.into_iter().collect();
                        v.sort_unstable();
                        v
                    };
                    if let Some(&last) = c.iter().max() {
                        reduced.insert(last, (sorted(c), sorted(combination)));
                    } else {
                        // A boundary ending here is a multiple of a better representative.
                        let (order, cocycle) = match boundaries.remove(g) {
                            Some((w, v)) => (Some(weights[g] - w), v),
                            None => (
                                None,
                                sorted(combination).into_iter().map(|i| here[i]).collect(),
                            ),
                        };
                        found.push(Class {
                            b,
                            weight: weights[g],
                            order,
                            cocycle,
                        });
                    }
                }
                boundaries = reduced
                    .into_iter()
                    .map(|(last, (c, made))| {
                        let w = weights[&here[*made.last().unwrap()]];
                        (next[last], (w, c.into_iter().map(|j| next[j]).collect()))
                    })
                    .collect();
                if !found.is_empty() {
                    classes.insert(b, found);
                }
            }
        }
        Self { classes, weights }
    }

    /// The generators in a bidegree, with those that $\tau^0$ kills: [`Self::classify`] numbers
    /// them all.
    pub fn at(&self, b: Bidegree) -> &[Class] {
        self.classes.get(&b).map_or(&[], |v| v)
    }

    /// The generators as `(n, s, w, order)`, sorted, with 0 for no torsion, in stems at most
    /// `max_n`.
    pub fn table(&self, max_n: i32) -> Vec<(i32, i32, i32, i32)> {
        let mut out: Vec<_> = (self.classes.values().flatten())
            .filter(|c| c.order != Some(0) && c.b.n() <= max_n)
            .map(|c| (c.b.n(), c.b.s(), c.weight, c.order.unwrap_or(0)))
            .collect();
        out.sort_unstable();
        out
    }

    /// The class of a cocycle of weight `w` in `b`, given by its generators, as a sum of
    /// $\tau^p$ times the generators [`Self::at`] numbers.
    ///
    /// # Panics
    ///
    /// If it is not a cocycle.
    pub fn classify(
        &self,
        b: Bidegree,
        w: i32,
        cocycle: &[BidegreeGenerator],
    ) -> Vec<(usize, i32)> {
        let key = |g: &BidegreeGenerator| (-self.weights[g], order(g));
        let classes = self.at(b);
        let mut left: FxHashSet<BidegreeGenerator> = FxHashSet::default();
        toggle(&mut left, cocycle);
        let mut out = Vec::new();
        while let Some(last) = left.iter().max_by_key(|g| key(g)) {
            let i = (classes.iter())
                .position(|c| c.cocycle.iter().max_by_key(|g| key(g)) == Some(last))
                .expect("a cocycle");
            let p = classes[i].weight - w;
            toggle(&mut left, &classes[i].cocycle);
            if classes[i].order.is_none_or(|order| p < order) {
                out.push((i, p));
            }
        }
        out.sort_unstable();
        out
    }
}

/// Adds each of `v` to `set` modulo 2.
fn toggle<T: Copy + Eq + std::hash::Hash>(set: &mut FxHashSet<T>, v: &[T]) {
    for x in v {
        if !set.remove(x) {
            set.insert(*x);
        }
    }
}

/// The map $F_\bullet \to F'_{\bullet - s}$ of resolutions over $A_\mathbb{C}$ that a cocycle on
/// $F_s$ gives.
pub struct ClassMap<'a> {
    source: &'a Differential<'a>,
    target: &'a Differential<'a>,
    b: Bidegree,
    weight: i32,
    cocycle: Vec<BidegreeGenerator>,
    values: DashMap<BidegreeGenerator, Arc<Element>>,
}

impl<'a> ClassMap<'a> {
    /// The map for `class`, a cocycle on `source`.
    pub fn new(source: &'a Differential<'a>, target: &'a Differential<'a>, class: &Class) -> Self {
        Self {
            source,
            target,
            b: class.b,
            weight: class.weight,
            cocycle: class.cocycle.clone(),
            values: Default::default(),
        }
    }

    /// The product with `class`, a cocycle on the target, as a cocycle on the source: its
    /// bidegree, weight and generators.
    pub fn product(&self, class: &Class) -> (Bidegree, i32, Vec<BidegreeGenerator>) {
        let b = self.b + class.b;
        let this: &dyn LinearLift = self;
        let gens = (0..self.source().num_gens(b)).map(|i| BidegreeGenerator::s_t(b.s(), b.t(), i));
        let cocycle = gens.filter(|&g| {
            let constants = this.value(g);
            let hit = |g2| class.cocycle.contains(g2);
            (constants.iter()).filter(|(g2, _)| hit(g2)).count() % 2 == 1
        });
        (b, self.weight + class.weight, cocycle.collect())
    }
}

impl LinearLift for ClassMap<'_> {
    fn source(&self) -> &dyn MotivicResolution {
        self.source.resolution
    }

    fn target(&self) -> &dyn MotivicResolution {
        self.target.resolution
    }

    fn values(&self) -> &DashMap<BidegreeGenerator, Arc<Element>> {
        &self.values
    }

    fn shift(&self) -> (i32, i32, i32) {
        (self.b.s(), self.b.t(), self.weight)
    }

    fn composite(
        &self,
    ) -> Vec<(
        Factor<'_, dyn LinearLift + '_>,
        Factor<'_, dyn LinearLift + '_>,
    )> {
        vec![
            (Factor::This, Factor::Other(self.target)),
            (Factor::Other(self.source), Factor::This),
        ]
    }

    fn given(&self, x: BidegreeGenerator) -> Element {
        if self.cocycle.contains(&x) {
            vec![(BidegreeGenerator::s_t(0, 0, 0), vec![1].into())]
        } else {
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        motivic_theta::{
            Start,
            tests::{SmallResolution, page, resolve},
        },
        tau_lift::Resolved,
    };

    /// Runs `check` on resolutions through stem `max_n` and filtration `max_s`: a minimal one, the
    /// one on cells, and that with the constants of [`Thetas`].
    fn with_resolutions(
        (max_n, max_s): (i32, i32),
        check: impl FnOnce([&dyn MotivicResolution; 3], &Tensored<'_, Resolved<'_, SmallResolution>>),
    ) {
        let max = Bidegree::s_t(max_s + 1, max_n + max_s + 1);
        let engine = MotivicMilnorAlgebra::new();
        let algebra = MilnorAlgebra::motivic_mod_tau(Default::default(), false);
        let direct: SmallResolution = resolve(algebra, max.s(), max.t());
        let minimal = Minimal::new(&engine, &direct, max);

        let half = max.t() / 2 + 3 + max.s() / 4;
        let classical = resolve(MilnorAlgebra::new(TWO, false), max.s() + 1, half);
        let bb = Resolved(&classical);
        let source = D1Source::new(&bb, max.s(), 2 * half);
        let cells = Tensored::new(&engine, &source, &bb, max);
        let max_p = max.s() as u32 / 2;
        let start = Start::Solved {
            max_n: max_n + 2 + max_p as i32,
            flips: vec![],
        };
        let thetas = Thetas::new(&source, &bb, max_p, half, start);
        thetas.prepare(max_p);
        let quick = Tensored::new(&engine, &source, &bb, max).with_thetas(&thetas);
        check([&minimal, &cells, &quick], &quick);
    }

    /// The motivic $E_2$ page does not depend on the resolution, nor on how it is lifted.
    #[test]
    fn resolutions_agree() {
        let (max_n, max_s) = (14, 8);
        let expected: Vec<_> = (page().into_iter())
            .filter(|c| c.0 <= max_n && c.1 <= max_s)
            .collect();
        with_resolutions((max_n, max_s), |resolutions, _| {
            for (i, resolution) in resolutions.into_iter().enumerate() {
                let start = std::time::Instant::now();
                let found = Cohomology::new(&Differential::new(resolution)).table(max_n);
                eprintln!("RES {i}: {} classes {:?}", found.len(), start.elapsed());
                assert_eq!(found, expected, "resolution {i}");
            }
        });
    }

    /// A weight below that of every multiple of a torsion class in range.
    const TAU_INVERTED: i32 = -100;

    /// A product with a class of bidegree `by`, as its bidegree, weight and cocycle.
    type Product<'p> = &'p dyn Fn(&Class) -> (Bidegree, i32, Vec<BidegreeGenerator>);

    /// The rank of multiplication by a class of bidegree `by` on $\mathrm{Ext}$ in each
    /// `(n, s, w)`, where it is not zero, on classes of stem at most `max_n` with the product in
    /// the range resolved.
    fn ranks(
        cohomology: &Cohomology,
        max: Bidegree,
        by: Bidegree,
        product: Product<'_>,
        max_n: i32,
    ) -> std::collections::BTreeMap<(i32, i32, i32), usize> {
        let mut out = std::collections::BTreeMap::new();
        for (&b, classes) in &cohomology.classes {
            let c = b + by;
            if c.n() > max_n || c.s() >= max.s() || c.t() > max.t() {
                continue;
            }
            // Each product with a generator; those with its multiples by powers of tau follow.
            let products: Vec<Vec<(usize, i32)>> = (classes.iter())
                .map(|y| {
                    let (c, w, cocycle) = product(y);
                    cohomology.classify(c, w, &cocycle)
                })
                .collect();
            let target = cohomology.at(c);
            let Some(top) = (classes.iter())
                .filter(|y| y.order != Some(0))
                .map(|y| y.weight)
                .max()
            else {
                continue;
            };
            for w in (top - 12..=top).chain([TAU_INVERTED]) {
                let mut m = fp::matrix::Matrix::new(TWO, classes.len(), target.len());
                for (i, (y, product)) in classes.iter().zip(&products).enumerate() {
                    let p = y.weight - w;
                    if p < 0 || y.order.is_some_and(|order| p >= order) {
                        continue;
                    }
                    for &(j, q) in product {
                        if target[j].order.is_none_or(|order| p + q < order) {
                            m.row_mut(i).add_basis_element(j, 1);
                        }
                    }
                }
                let rank = m.row_reduce();
                if rank > 0 {
                    out.insert((b.n(), b.s(), w), rank);
                }
            }
        }
        out
    }

    /// The generator in a bidegree with only one.
    fn only(cohomology: &Cohomology, n: i32, s: i32) -> &Class {
        let mut of_order =
            (cohomology.at(Bidegree::n_s(n, s)).iter()).filter(|c| c.order != Some(0));
        let class = of_order.next().unwrap();
        assert!(of_order.next().is_none());
        class
    }

    /// Multiplication by each $h_i$ has the same rank everywhere over a minimal resolution and
    /// over the one on cells, and with $\tau$ inverted that over the classical algebra.
    #[test]
    fn products_agree() {
        let (max_n, max_s) = (15, 9);
        with_resolutions((max_n, max_s), |[minimal, cells, _], _| {
            let max = minimal.max();
            let classical = resolve(MilnorAlgebra::new(TWO, false), max.s(), max.t());
            let (d, e) = (Differential::new(minimal), Differential::new(cells));
            let (ext, ext2) = (Cohomology::new(&d), Cohomology::new(&e));
            for i in 0..=3 {
                let of = |ext: &Cohomology, d: &Differential<'_>| {
                    let x = only(ext, (1 << i) - 1, 1);
                    let map = ClassMap::new(d, d, x);
                    ranks(ext, max, x.b, &|y| map.product(y), max_n)
                };
                let found = of(&ext, &d);
                assert_eq!(found, of(&ext2, &e), "h_{i}");
                let h_i = Bidegree::s_t(1, 1 << i);
                for n in 0..=max_n - (h_i.n()) {
                    for s in 0..max_s {
                        let b = Bidegree::n_s(n, s);
                        // This is by the columns, and h_i is dual to the first operation.
                        let product = classical.filtration_one_product(h_i.t(), 0, b);
                        let mut m = fp::matrix::Matrix::from_vec(TWO, &product.unwrap());
                        let rank = if m.columns() == 0 { 0 } else { m.row_reduce() };
                        let key = (n, s, TAU_INVERTED);
                        assert_eq!(found.get(&key).copied().unwrap_or(0), rank, "h_{i} at {b}");
                    }
                }
            }
        });
    }

    /// The maps solved over the classical algebra give the products of the general ones, whichever
    /// starting values are taken.
    #[test]
    fn cell_maps_agree() {
        let (max_n, max_s) = (22, 12);
        with_resolutions((max_n, max_s), |[minimal, _, quick], cells| {
            let (d, e) = (Differential::new(minimal), Differential::new(quick));
            let (ext, ext2) = (Cohomology::new(&d), Cohomology::new(&e));
            let thetas = cells.thetas.unwrap();
            let max_p = (max_s as u32).div_ceil(2);
            let mut choices = 0;
            for i in 1..=4 {
                let x = only(&ext, (1 << i) - 1, 1);
                let general = ClassMap::new(&d, &d, x);
                let expected = ranks(&ext, minimal.max(), x.b, &|y| general.product(y), max_n);

                let class = vec![(1, (1 << (i - 1), 0))];
                let maps = [(); 2].map(|()| CellMap::new(thetas, class.clone(), max_p));
                let free = maps[0].prepare(max_n + 1).unwrap();
                maps[1].prepare_with(max_n + 1, |i| i % 3 != 1).unwrap();
                choices += free.iter().sum::<usize>();
                let product = |y: &Class| cells.product(&maps[0], x.weight, y);
                let found = ranks(&ext2, quick.max(), x.b, &product, max_n);
                assert_eq!(found, expected, "h_{i}");
                for (&b, classes) in &ext2.classes {
                    let c = b + x.b;
                    if c.n() > max_n || c.s() > max_s || c.t() > quick.max().t() {
                        continue;
                    }
                    for y in classes {
                        let [one, other] = [&maps[0], &maps[1]].map(|map| {
                            let (c, w, cocycle) = cells.product(map, x.weight, y);
                            ext2.classify(c, w, &cocycle)
                        });
                        assert_eq!(one, other, "h_{i} at {b}");
                    }
                }
            }
            assert!(choices > 0, "vacuous: the starting values are forced");
        });
    }

    /// $\tau h_1^4 = 0$, $h_1^4 \neq 0$, $h_0 h_1 = 0$ and $h_0^2 h_2 = \tau h_1^3$.
    #[test]
    fn relations() {
        with_resolutions((6, 6), |resolutions, _| {
            for resolution in &resolutions[..2] {
                let d = Differential::new(*resolution);
                let ext = Cohomology::new(&d);
                let map = |n, s| ClassMap::new(&d, &d, only(&ext, n, s));
                let product = |x: &ClassMap<'_>, y: &Class| {
                    let (b, w, cocycle) = x.product(y);
                    let v = ext.classify(b, w, &cocycle);
                    (b, v)
                };
                let (h_0, h_1) = (map(0, 1), map(1, 1));
                assert!(product(&h_0, only(&ext, 1, 1)).1.is_empty());
                // h_1^k is the generator in stem k, as is h_0^2 h_2 / tau in stem 3.
                for k in 1..4 {
                    let (b, v) = product(&h_1, only(&ext, k, k));
                    assert_eq!(v.len(), 1, "h_1^{}", k + 1);
                    let (i, p) = v[0];
                    assert_eq!((p, ext.at(b)[i].order), (0, (k == 3).then_some(1)));
                }
                let (b, v) = product(&h_0, only(&ext, 3, 2));
                assert_eq!((b.n(), b.s(), v.len(), v[0].1), (3, 3, 1, 1));
            }
        });
    }
}
