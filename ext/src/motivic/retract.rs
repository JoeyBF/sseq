//! The functor $\tau = 1$, and what it takes classical maps back to.

use std::sync::Arc;

use algebra::{
    Algebra, MilnorAlgebra, MotivicMilnorAlgebra,
    milnor_algebra::{MilnorBasisElement, PPart},
    module::{
        FreeModule, Module,
        homomorphism::{FreeModuleHomomorphism, ModuleHomomorphism},
    },
    motivic::milnor::Dual,
};
use fp::{prime::TWO, vector::FpVector};
use rustc_hash::FxHashSet;
use sseq::coordinates::{Bidegree, BidegreeGenerator};

use super::{
    cohomology::{Class, Cocycle, Cohomology, toggle},
    lift::{ClassMap, Differential},
    tensored::doubled::ones,
};
use crate::{
    chain_complex::{ChainComplex, FiniteChainComplex, FreeChainComplex},
    resolution_homomorphism::ResolutionHomomorphism,
};

/// A resolution over $A_\mathbb{C}$ at $\tau = 1$, where it is one over the classical $A$.
type AtOne = FiniteChainComplex<
    FreeModule<MilnorAlgebra>,
    FreeModuleHomomorphism<FreeModule<MilnorAlgebra>>,
>;

/// The classical basis element that the `i`-th basis element $Q(E) P(R)$ of $A_\mathbb{C}$ in degree
/// `d` is at $\tau = 1$.
///
/// There $\tau_i^2 = \xi_{i+1}$ makes $\tau_i$ the generator $\zeta_{i+1}$ of the classical dual, so
/// that this is $P(E + 2R)$.
fn at_one(engine: &MotivicMilnorAlgebra, classical: &MilnorAlgebra, d: i32, i: usize) -> usize {
    let Dual(m) = engine.basis_element(d, i);
    let len = m
        .p_part
        .len()
        .max((u32::BITS - m.q_part.leading_zeros()) as usize);
    let p_part: PPart = (0..len)
        .map(|j| 2 * m.p_part.get(j) + (m.q_part >> j & 1))
        .collect();
    classical.basis_element_to_index(&MilnorBasisElement {
        q_part: 0,
        p_part,
        degree: d,
    })
}

/// The equivalence of a resolution over $A_\mathbb{C}$ at $\tau = 1$ with a classical one.
///
/// Classical data extends along it: $\tau = 1$ of [`Self::extend`] is what it was given.
pub struct Retract<'a, CC>
where
    CC: ChainComplex<Algebra = MilnorAlgebra>,
{
    differential: &'a Differential<'a>,
    cohomology: &'a Cohomology,
    /// To the classical resolution, over the identity.
    comparison: ResolutionHomomorphism<AtOne, CC>,
}

impl<'a, CC> Retract<'a, CC>
where
    CC: FreeChainComplex<Algebra = MilnorAlgebra>,
{
    /// The equivalence with `classical`, which must reach as far as the resolution, with $F_0$ free on
    /// one generator.
    pub fn new(
        differential: &'a Differential<'a>,
        cohomology: &'a Cohomology,
        classical: Arc<CC>,
    ) -> Self {
        let resolution = differential.resolution;
        let (max, algebra) = (resolution.max(), classical.algebra());
        algebra.compute_basis(max.t() + 1);
        let modules: Vec<_> = (0..=max.s())
            .map(|s| {
                let module = FreeModule::new(Arc::clone(&algebra), format!("F{s}"), 0);
                module.compute_basis(max.t() + 1);
                for t in 0..=max.t() {
                    module.add_generators(t, resolution.num_gens(Bidegree::s_t(s, t)), None);
                }
                // A finite complex counts as computed below its last degree.
                module.add_generators(max.t() + 1, 0, None);
                Arc::new(module)
            })
            .collect();
        let differentials = (1..=max.s())
            .map(|s| {
                let (from, to) = (&modules[s as usize], &modules[s as usize - 1]);
                let d = FreeModuleHomomorphism::new(Arc::clone(from), Arc::clone(to), 0);
                for t in 0..=max.t() {
                    let rows = (0..resolution.num_gens(Bidegree::s_t(s, t))).map(|i| {
                        let mut v = FpVector::new(TWO, to.dimension(t));
                        let value = differential.lift().value(BidegreeGenerator::s_t(s, t, i));
                        for (g, c) in value.iter() {
                            for i in ones(c) {
                                let i = at_one(resolution.engine(), &algebra, t - g.t(), i);
                                let (d, z) = (t - g.t(), g.idx());
                                v.add_basis_element(
                                    to.operation_generator_to_index(d, i, g.t(), z),
                                    1,
                                );
                            }
                        }
                        v
                    });
                    d.add_generators_from_rows(t, rows.collect());
                }
                Arc::new(d)
            })
            .collect();
        let complex = Arc::new(AtOne::new(modules, differentials));
        let zero = Bidegree::zero();
        let comparison = ResolutionHomomorphism::new(String::new(), complex, classical, zero);
        let mut unit = FpVector::new(TWO, 1);
        unit.set_entry(0, 1);
        comparison.extend_step_raw(zero, Some(vec![unit]));
        // By filtration: tau^p is a unit now, so that this is not minimal, as `extend` assumes.
        for s in 0..=max.s() {
            for t in i32::from(s == 0)..=max.t() {
                comparison.extend_step_raw(Bidegree::s_t(s, t), None);
            }
        }
        Self {
            differential,
            cohomology,
            comparison,
        }
    }

    /// The cocycle at $\tau = 1$ that a classical one, the sum of the duals of `class` in `b`, is.
    pub fn pull_back(&self, b: Bidegree, class: &[usize]) -> Vec<BidegreeGenerator> {
        let map = self.comparison.get_map(b.s());
        let module = map.target();
        (0..self.differential.resolution.num_gens(b))
            .filter(|&i| {
                let v = map.output(b.t(), i);
                let hit =
                    |&z: &usize| v.entry(module.operation_generator_to_index(0, 0, b.t(), z)) != 0;
                class.iter().filter(|z| hit(z)).count() % 2 == 1
            })
            .map(|i| BidegreeGenerator::s_t(b.s(), b.t(), i))
            .collect()
    }

    /// The motivic class that is a classical one at $\tau = 1$ and is divisible by no more powers of
    /// $\tau$. It is unique up to $\tau$-torsion.
    pub fn lift(&self, b: Bidegree, class: &[usize]) -> Class {
        let at = self.cohomology.at(b);
        let cocycle = Cocycle {
            b,
            // Below every class, which leaves those that tau does not kill.
            weight: -b.t() - 1,
            gens: self.pull_back(b, class),
        };
        let free = self.cohomology.classify(&cocycle);
        let free: Vec<&Class> = free.into_iter().map(|(i, _)| &at[i]).collect();
        debug_assert!(free.iter().all(|c| c.order.is_none()));
        let mut gens = FxHashSet::default();
        for c in &free {
            toggle(&mut gens, &c.cocycle);
        }
        Class {
            b,
            weight: free.iter().map(|c| c.weight).min().unwrap_or(0),
            order: None,
            cocycle: gens.into_iter().collect(),
        }
    }

    /// The motivic map that extends a classical one, as [`Self::lift`] does its class.
    pub fn extend<CC1>(&self, map: &ResolutionHomomorphism<CC1, CC>) -> ClassMap<'a>
    where
        CC1: FreeChainComplex<Algebra = MilnorAlgebra>,
    {
        let b = map.shift;
        let at = map.get_map(b.s());
        let class: Vec<usize> = (0..map.source.number_of_gens_in_bidegree(b))
            .filter(|&i| at.output(b.t(), i).entry(0) != 0)
            .collect();
        ClassMap::new(self.differential, self.differential, self.lift(b, &class))
    }
}
