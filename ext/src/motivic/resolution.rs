//! Free resolutions over $A_\mathbb{C}/\tau$ of any kind.

use algebra::{MotivicMilnorAlgebra, motivic::milnor::Dual};
use rustc_hash::FxHashMap;
use sseq::coordinates::{Bidegree, BidegreeGenerator};

use super::{
    cohomology::Class,
    tensored::doubled::{Bits, ones, vanishes},
};

/// $\sum c_g \cdot g$ in one $F_s$ in one degree, with a bit of $c_g$ for each element of the basis
/// of $A_\mathbb{C}$, sorted by $g$.
///
/// Elements are homogeneous in weight, so the power of $\tau$ on each term is implicit: in an
/// element of weight $W$, $b \cdot g$ carries $\tau^{W - w(b) - w(g)}$.
pub type Element = Vec<(BidegreeGenerator, Bits)>;
/// An [`Element`] being added to.
pub(in crate::motivic) type Sum = FxHashMap<BidegreeGenerator, Bits>;

/// The order generators are listed in.
pub(in crate::motivic) fn order(g: &BidegreeGenerator) -> (i32, i32, usize) {
    (g.s(), g.t(), g.idx())
}

/// The weight of the `i`-th basis element of $A_\mathbb{C}$ in degree `d`: each $P(R)$ has half its
/// degree, and each $Q_i$ half its degree rounded down.
pub fn operation_weight(engine: &MotivicMilnorAlgebra, d: i32, i: usize) -> i32 {
    let Dual(m) = engine.basis_element(d, i);
    (d - m.q_part.count_ones() as i32) / 2
}

/// Constant terms $\tau^p g$.
pub type Constants = Vec<(BidegreeGenerator, u32)>;

/// What gives the constant terms of a lift without the rest of it.
pub trait Shortcut: Sync {
    /// The constant terms on a generator of the source.
    fn constants(&self, g: BidegreeGenerator) -> Constants;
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

    /// What is known of the lifted differential of `g` before solving for the rest: at least the
    /// part modulo $\tau$.
    fn known(&self, g: BidegreeGenerator) -> Element {
        self.differential(g)
    }

    /// [`Self::divide`] for a term to add to what [`Self::known`] gives.
    fn correct(&self, b: Bidegree, weight: i32, e: &Element) -> Element {
        self.divide(b, weight, e)
    }

    /// A faster way to the constant terms of the lifted differential, if there is one.
    fn quick_differential(&self) -> Option<&dyn Shortcut> {
        None
    }

    /// A faster way to the constant terms of a map from this to itself that `class` gives, if there
    /// is one.
    fn quick_map(&self, _class: &Class) -> Option<Box<dyn Shortcut + '_>> {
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
    pub(in crate::motivic) fn terms<'e>(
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
    pub(in crate::motivic) fn words(&self, d: i32) -> usize {
        self.engine().dimension(d).div_ceil(64)
    }

    /// Adds the `i`-th operation on `g` to `out`, of degree `t`.
    pub(in crate::motivic) fn add(&self, out: &mut Sum, t: i32, g: BidegreeGenerator, i: usize) {
        let words = self.words(t - g.t());
        out.entry(g).or_insert_with(|| vec![0; words].into())[i / 64] ^= 1 << (i % 64);
    }
}

/// The nonzero coefficients of `sum`.
pub(in crate::motivic) fn collect(sum: Sum) -> Element {
    let mut out: Element = sum.into_iter().filter(|(_, c)| !vanishes(c)).collect();
    out.sort_unstable_by_key(|(g, _)| order(g));
    out
}
