//! Minimal resolutions over $A_\mathbb{C}/\tau$.

use algebra::{
    MilnorAlgebra, MotivicMilnorAlgebra,
    module::{FreeModule, Module},
};
use fp::{prime::TWO, vector::FpVector};
use rustc_hash::FxHashMap;
use sseq::coordinates::{Bidegree, BidegreeGenerator};

use super::{
    resolution::{Element, MotivicResolution, Sum, collect, operation_weight},
    tensored::doubled::ones,
};
use crate::chain_complex::FreeChainComplex;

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
