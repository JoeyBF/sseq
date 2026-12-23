//! Lifts to $A_\mathbb{C}$ of differentials, maps and homotopies.

use std::sync::Arc;

use fp::{matrix::AugmentedMatrix, prime::TWO, vector::FpVector};
use maybe_rayon::prelude::*;
use rustc_hash::FxHashSet;
use sseq::coordinates::{Bidegree, BidegreeGenerator};

use super::{
    cohomology::{Class, Cocycle, toggle},
    resolution::{Constants, Element, MotivicResolution, Shortcut, Sum, collect},
    tensored::doubled::{DashMap, ones, vanishes, xor},
};

/// A factor of a term of a composite.
pub enum Factor<'l, L: ?Sized> {
    /// The lift the equation is for.
    This,
    /// One known without it.
    Other(&'l L),
}

/// A map between resolutions over $A_\mathbb{C}$ lifted from $A_\mathbb{C}/\tau$, lowering
/// filtration, degree and weight by [`Self::shift`], that solves $\sum L R = 0$ over the pairs of
/// maps [`Self::composite`] gives, $L$ applied first:
///
/// * the differential $D$ of a resolution, by $D D = 0$: `(This, This)`;
/// * a map $\Phi$, by $\Phi D' + D \Phi = 0$: `(This, Other(D'))`, `(Other(D), This)`;
/// * a homotopy $H$ from $\Phi \Psi$ to zero: those with $H$ for $\Phi$, and
///   `(Other(Phi), Other(Psi))`.
///
/// It is solved for a power of $\tau$ at a time. The resolutions are exact, so there is a solution
/// wherever the target has positive filtration once [`Self::given`] is right where it has zero.
///
/// $\mathrm{Ext}$ and its products need only the constant terms, which a
/// resolution may have a [`Shortcut`] to.
///
/// The methods that solve it are on `dyn MotivicLift`.
pub trait MotivicLift: Sync {
    /// The resolution mapped from.
    fn source(&self) -> &dyn MotivicResolution;

    /// The resolution mapped to.
    fn target(&self) -> &dyn MotivicResolution;

    /// The values found so far.
    fn values(&self) -> &DashMap<BidegreeGenerator, Arc<Element>>;

    /// What this lowers filtration, degree and weight by.
    fn shift(&self) -> (i32, i32, i32);

    /// A faster way to the constant terms.
    fn quick(&self) -> Option<&dyn Shortcut> {
        None
    }

    /// The pairs $(L, R)$, in the order they are applied. One is `This` followed by the
    /// differential of the target, and any other with `This` second has the differential of the
    /// source first.
    fn composite(
        &self,
    ) -> Vec<(
        Factor<'_, dyn MotivicLift + '_>,
        Factor<'_, dyn MotivicLift + '_>,
    )>;

    /// The value on `x`, where the target has filtration zero.
    fn given(&self, x: BidegreeGenerator) -> Element;

    /// What to add the solution to, where it is solved for: the part modulo $\tau$, for a map
    /// already known there.
    fn start(&self, _x: BidegreeGenerator) -> Element {
        Vec::new()
    }

    /// An element of the target that has differential `e` modulo $\tau$, to add to a value.
    fn divide(&self, b: Bidegree, weight: i32, e: &Element) -> Element {
        self.target().divide(b, weight, e)
    }
}

impl<'l> dyn MotivicLift + 'l {
    /// The lift `factor` stands for.
    fn factor<'s>(
        &'s self,
        factor: &Factor<'s, dyn MotivicLift + 's>,
    ) -> &'s (dyn MotivicLift + 's) {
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
        self.try_value(x).unwrap_or_else(|(p, _)| {
            panic!("no value on {x}: not a boundary at tau^{p}");
        })
    }

    /// The value on a generator, or the power of $\tau$ at which there is none and what is not a
    /// boundary there.
    pub(super) fn try_value(&self, x: BidegreeGenerator) -> Result<Arc<Element>, (i32, Element)> {
        let s = x.s() - self.shift().0;
        if s < 0 {
            return Ok(Arc::default());
        }
        if let Some(v) = self.values().get(&x) {
            return Ok(Arc::clone(&v));
        }
        let made = Arc::new(if s == 0 {
            self.given(x)
        } else {
            self.solve(x)?
        });
        self.values().insert(x, Arc::clone(&made));
        Ok(made)
    }

    /// The constant terms on a generator, by the quickest way there is.
    pub fn constants(&self, x: BidegreeGenerator) -> Constants {
        match self.quick() {
            Some(quick) => quick.constants(x),
            None => self.constants_of_value(x),
        }
    }

    /// The constant terms of [`Self::value`]. Those of [`Self::constants`] can be of another
    /// solution.
    pub(super) fn constants_of_value(&self, x: BidegreeGenerator) -> Constants {
        let (_, dt, dw) = self.shift();
        let (t, w) = (x.t() - dt, self.source().weight(x) - dw);
        (self.value(x).iter())
            .filter(|(g, c)| g.t() == t && !vanishes(c))
            .map(|(g, _)| (*g, (w - self.target().weight(*g)) as u32))
            .collect()
    }

    /// The generators in `b` of the source on which the sum of the constant terms in `cocycle`, a
    /// cochain on the target, is not zero.
    pub(super) fn pull_back(
        constants: impl Fn(BidegreeGenerator) -> Constants,
        source: &dyn MotivicResolution,
        b: Bidegree,
        cocycle: &[BidegreeGenerator],
    ) -> Vec<BidegreeGenerator> {
        (0..source.num_gens(b))
            .map(|i| BidegreeGenerator::s_t(b.s(), b.t(), i))
            .filter(|&g| {
                let hits = constants(g)
                    .into_iter()
                    .filter(|(g2, _)| cocycle.contains(g2));
                hits.count() % 2 == 1
            })
            .collect()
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
    fn solve(&self, x: BidegreeGenerator) -> Result<Element, (i32, Element)> {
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
                return Ok(collect(out));
            };
            let mut e = Sum::default();
            for (g, i, q) in terms {
                if q == p {
                    target.add(&mut e, b.t(), g, i);
                }
            }
            let e = collect(e);
            if p == after {
                return Err((p, e));
            }
            after = p;
            let c = self.divide(b, w - p, &e);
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
    pub(super) resolution: &'a dyn MotivicResolution,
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

    /// The methods of a [`MotivicLift`].
    pub fn lift(&self) -> &(dyn MotivicLift + '_) {
        self
    }
}

impl MotivicLift for Differential<'_> {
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

    fn quick(&self) -> Option<&dyn Shortcut> {
        self.resolution.quick_differential()
    }

    fn composite(
        &self,
    ) -> Vec<(
        Factor<'_, dyn MotivicLift + '_>,
        Factor<'_, dyn MotivicLift + '_>,
    )> {
        vec![(Factor::This, Factor::This)]
    }

    /// Nothing needs correcting: this lands in the augmentation ideal.
    fn given(&self, x: BidegreeGenerator) -> Element {
        self.resolution.differential(x)
    }

    fn start(&self, x: BidegreeGenerator) -> Element {
        self.resolution.known(x)
    }

    fn divide(&self, b: Bidegree, weight: i32, e: &Element) -> Element {
        self.resolution.correct(b, weight, e)
    }
}

/// $1$ times the generator of $F_0$ on the generators in `cochain`, and zero on others.
fn on_unit(cochain: &[BidegreeGenerator], x: BidegreeGenerator) -> Element {
    if cochain.contains(&x) {
        vec![(BidegreeGenerator::s_t(0, 0, 0), vec![1].into())]
    } else {
        Vec::new()
    }
}

/// The map $F_\bullet \to F'_{\bullet - s}$ that a class in filtration $s$ gives.
pub struct ClassMap<'a> {
    source: &'a Differential<'a>,
    target: &'a Differential<'a>,
    class: Class,
    values: DashMap<BidegreeGenerator, Arc<Element>>,
    quick: Option<Box<dyn Shortcut + 'a>>,
}

impl<'a> ClassMap<'a> {
    /// The map for `class`, a cocycle on `source`.
    pub fn new(source: &'a Differential<'a>, target: &'a Differential<'a>, class: Class) -> Self {
        let endomorphism = std::ptr::addr_eq(source.resolution, target.resolution);
        let quick = endomorphism
            .then(|| source.resolution.quick_map(&class))
            .flatten();
        Self {
            source,
            target,
            class,
            values: Default::default(),
            quick,
        }
    }

    /// The methods of a [`MotivicLift`].
    pub fn lift(&self) -> &(dyn MotivicLift + '_) {
        self
    }

    /// This map, solved over all of $A_\mathbb{C}$ even where there is a shortcut.
    #[cfg(test)]
    pub(super) fn without_shortcut(mut self) -> Self {
        self.quick = None;
        self
    }

    /// The class this is the map of.
    pub fn class(&self) -> &Class {
        &self.class
    }

    /// The product with `class`, a cocycle on the target.
    pub fn product(&self, class: &Class) -> Cocycle {
        let b = self.class.b + class.b;
        Cocycle {
            b,
            weight: self.class.weight + class.weight,
            gens: <dyn MotivicLift>::pull_back(
                |g| self.lift().constants(g),
                self.source(),
                b,
                &class.cocycle,
            ),
        }
    }
}

impl MotivicLift for ClassMap<'_> {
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
        (self.class.b.s(), self.class.b.t(), self.class.weight)
    }

    fn quick(&self) -> Option<&dyn Shortcut> {
        self.quick.as_deref().map(|quick| quick as &dyn Shortcut)
    }

    fn composite(
        &self,
    ) -> Vec<(
        Factor<'_, dyn MotivicLift + '_>,
        Factor<'_, dyn MotivicLift + '_>,
    )> {
        vec![
            (Factor::This, Factor::Other(self.target)),
            (Factor::Other(self.source), Factor::This),
        ]
    }

    fn given(&self, x: BidegreeGenerator) -> Element {
        on_unit(&self.class.cocycle, x)
    }
}

/// A homotopy to zero from the composite of two [`ClassMap`]s.
pub struct NullHomotopy<'a> {
    first: &'a ClassMap<'a>,
    second: &'a ClassMap<'a>,
    /// A cochain with coboundary the product of the classes.
    cochain: Vec<BidegreeGenerator>,
    values: DashMap<BidegreeGenerator, Arc<Element>>,
}

impl<'a> NullHomotopy<'a> {
    /// A homotopy for `first` followed by `second`, if their product is zero.
    pub fn new(first: &'a ClassMap<'a>, second: &'a ClassMap<'a>) -> Option<Self> {
        let source = first.source();
        let b = first.class.b + second.class.b;
        let weight = first.class.weight + second.class.weight;
        let product = <dyn MotivicLift>::pull_back(
            |g| first.lift().constants_of_value(g),
            source,
            b,
            &second.class.cocycle,
        );
        // The generators whose duals have a multiple of this weight.
        let unknowns: Vec<BidegreeGenerator> = (0..source.num_gens(b - Bidegree::s_t(1, 0)))
            .map(|i| BidegreeGenerator::s_t(b.s() - 1, b.t(), i))
            .filter(|&g| source.weight(g) >= weight)
            .collect();
        let n = source.num_gens(b);
        let mut m = AugmentedMatrix::<2>::new(TWO, unknowns.len(), [n, unknowns.len()]);
        for j in 0..n {
            let g = BidegreeGenerator::s_t(b.s(), b.t(), j);
            for (g2, _) in first.source.lift().constants_of_value(g) {
                if let Some(i) = unknowns.iter().position(|&x| x == g2) {
                    m.row_segment_mut(i, 0, 0).add_basis_element(j, 1);
                }
            }
        }
        m.segment(1, 1).add_identity();
        m.row_reduce();
        let mut want = FpVector::new(TWO, n);
        for g in product {
            want.add_basis_element(g.idx(), 1);
        }
        let mut found = FpVector::new(TWO, unknowns.len());
        let inverse = m.compute_quasi_inverse();
        inverse.apply(found.as_slice_mut(), 1, want.as_slice());
        let cochain: Vec<_> = found.iter_nonzero().map(|(i, _)| unknowns[i]).collect();
        // Applied to what is not in the image, a quasi-inverse gives something all the same.
        for j in 0..n {
            let g = BidegreeGenerator::s_t(b.s(), b.t(), j);
            let constants = first.source.lift().constants_of_value(g);
            let hits = constants
                .iter()
                .filter(|(g2, _)| cochain.contains(g2))
                .count();
            if hits as u32 % 2 != want.entry(j) {
                return None;
            }
        }
        Some(Self {
            first,
            second,
            cochain,
            values: Default::default(),
        })
    }

    /// The methods of a [`MotivicLift`].
    pub fn lift(&self) -> &(dyn MotivicLift + '_) {
        self
    }

    /// The Massey product $\langle a, b, c \rangle$, for this from $a b$ to zero and `other`
    /// from $b c$ to zero.
    pub fn massey(&self, other: &NullHomotopy<'_>) -> Cocycle {
        let (s, t, weight) = self.lift().shift();
        let c = &other.second.class;
        let b = Bidegree::s_t(s, t) + c.b;
        let pull_back = |lift: &dyn MotivicLift, cochain: &[_]| {
            let constants = |g| lift.constants_of_value(g);
            <dyn MotivicLift>::pull_back(constants, self.source(), b, cochain)
        };
        let mut gens: FxHashSet<_> = pull_back(self, &c.cocycle).into_iter().collect();
        toggle(&mut gens, &pull_back(self.first, &other.cochain));
        Cocycle {
            b,
            weight: weight + c.weight,
            gens: gens.into_iter().collect(),
        }
    }
}

impl MotivicLift for NullHomotopy<'_> {
    fn source(&self) -> &dyn MotivicResolution {
        self.first.source()
    }

    fn target(&self) -> &dyn MotivicResolution {
        self.second.target()
    }

    fn values(&self) -> &DashMap<BidegreeGenerator, Arc<Element>> {
        &self.values
    }

    fn shift(&self) -> (i32, i32, i32) {
        let ((s, t, w), (s2, t2, w2)) = (self.first.shift(), self.second.shift());
        (s + s2 - 1, t + t2, w + w2)
    }

    fn composite(
        &self,
    ) -> Vec<(
        Factor<'_, dyn MotivicLift + '_>,
        Factor<'_, dyn MotivicLift + '_>,
    )> {
        vec![
            (Factor::This, Factor::Other(self.second.target)),
            (Factor::Other(self.first.source), Factor::This),
            (Factor::Other(self.first), Factor::Other(self.second)),
        ]
    }

    fn given(&self, x: BidegreeGenerator) -> Element {
        on_unit(&self.cochain, x)
    }
}
