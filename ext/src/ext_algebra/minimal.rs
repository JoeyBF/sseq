//! The products that minimal resolutions give.

use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{Arc, RwLock},
};

use fp::{matrix::Matrix, prime::ValidPrime, vector::FpVector};
use sseq::coordinates::{Bidegree, BidegreeGenerator};

use super::lin::YonedaProducts;
use crate::{
    chain_complex::{AugmentedChainComplex, FreeChainComplex},
    lift::{LiftRequest, Liftable, MultiLift},
    resolution_homomorphism::ResolutionHomomorphism,
};

/// $\Ext(M, k)$ and its products by $\Ext(k, k)$ from minimal resolutions of `M` and `k`, in the basis
/// dual to the generators.
pub struct MinimalProducts<CC: FreeChainComplex> {
    /// The resolution of `M`.
    source: Arc<CC>,
    /// The resolution of `k`.
    target: Arc<CC>,
    /// Whether products by the `h_i` are read off the differentials.
    free_h: bool,
    maps: Vec<Arc<Staircase<CC>>>,
}

impl<CC: FreeChainComplex> MinimalProducts<CC> {
    /// The products of the module resolved by `source` over the ring resolved by `target`.
    pub fn new(source: Arc<CC>, target: Arc<CC>) -> Self {
        let free_h = super::reads_h_products(&*source) && source.min_degree() >= 0;
        Self {
            source,
            target,
            free_h,
            maps: Vec::new(),
        }
    }
}

/// A chain map lifted only over a downward-closed staircase of output bidegrees: row `s` through
/// stem `stair[s]` (`-1`: nothing), `stair[s - 1] >= stair[s]`.
struct Staircase<CC: FreeChainComplex> {
    hom: ResolutionHomomorphism<CC, CC>,
    stair: RwLock<Vec<i32>>,
}

impl<CC: FreeChainComplex> Staircase<CC> {
    /// Whether the staircase has the bidegree.
    fn covers(&self, c: Bidegree) -> bool {
        let stair = self.stair.read().unwrap();
        c.s() >= 0 && stair.get(c.s() as usize).is_some_and(|&n| c.n() <= n)
    }

    /// Grow the staircase to cover the rows `0..=c.s()` through stem `c.n()`. Whether it grew.
    fn grow(&self, c: Bidegree) -> bool {
        let mut stair = self.stair.write().unwrap();
        let rows = c.s() as usize + 1;
        if stair.len() < rows {
            stair.resize(rows, -1);
        }
        let mut grew = false;
        for n in &mut stair[..rows] {
            if c.n() > *n {
                *n = c.n();
                grew = true;
            }
        }
        grew
    }

    /// The largest output stem and row covered.
    fn extent(&self) -> Bidegree {
        let stair = self.stair.read().unwrap();
        let max_n = stair.iter().copied().max().unwrap_or(-1);
        let max_s = stair.iter().rposition(|&n| n >= 0).map_or(-1, |s| s as i32);
        Bidegree::n_s(max_n, max_s)
    }
}

impl<CC> Liftable for Staircase<CC>
where
    CC: FreeChainComplex + AugmentedChainComplex + 'static,
{
    fn prepare(&self, b: Bidegree) -> Option<LiftRequest<'_>> {
        if !self.covers(b) {
            return None;
        }
        self.hom.prepare(b)
    }

    fn lifts_through(&self, target: &dyn std::any::Any) -> bool {
        self.hom.lifts_through(target)
    }
}

impl<CC> YonedaProducts<2> for MinimalProducts<CC>
where
    CC: FreeChainComplex + AugmentedChainComplex + 'static,
{
    fn prime(&self) -> ValidPrime {
        self.source.prime()
    }

    fn dimension(&self, b: Bidegree) -> usize {
        self.source.number_of_gens_in_bidegree(b)
    }

    fn degrees(&self, t: Range<i32>, max_s: i32) -> Vec<Bidegree> {
        t.flat_map(|t| (0..=max_s).map(move |s| Bidegree::s_t(s, t)))
            .filter(|&b| self.source.has_computed_bidegree(b) && self.dimension(b) > 0)
            .collect()
    }

    fn reads_off(&self, g: BidegreeGenerator) -> bool {
        self.free_h && g.s() == 1 && (g.t() as u32).is_power_of_two()
    }

    /// See [`h_product`](super::h_product).
    fn read_off(&self, g: BidegreeGenerator, b: Bidegree) -> Matrix {
        super::h_product(&*self.source, g.t().trailing_zeros(), b)
            .expect("h_k products in range are readable")
    }

    fn add_map(&mut self, b: Bidegree, class: &FpVector) {
        let class: Vec<u32> = class.iter().collect();
        self.maps.push(Arc::new(Staircase {
            hom: ResolutionHomomorphism::from_class(
                String::new(),
                Arc::clone(&self.source),
                Arc::clone(&self.target),
                b,
                &class,
            ),
            stair: RwLock::new(vec![]),
        }));
    }

    /// The maps are lifted together, by one [`MultiLift`] sweep.
    fn lift(&mut self, maps: &BTreeMap<usize, Vec<Bidegree>>) -> anyhow::Result<()> {
        let mut bound = Bidegree::n_s(-1, -1);
        let mut liftables: Vec<Arc<dyn Liftable>> = Vec::new();
        for (&map, degrees) in maps {
            let map = &self.maps[map];
            let grew = degrees.iter().fold(false, |grew, &b| map.grow(b) | grew);
            if grew {
                let e = map.extent();
                bound = Bidegree::n_s(bound.n().max(e.n()), bound.s().max(e.s()));
                liftables.push(Arc::clone(map) as Arc<dyn Liftable>);
            }
        }
        if !liftables.is_empty() {
            MultiLift::new(Arc::clone(&self.target), liftables).extend_through_stem(bound)?;
        }
        Ok(())
    }

    fn product(&self, map: usize, g: BidegreeGenerator, out: &mut FpVector) {
        self.maps[map].hom.act(out.as_slice_mut(), 1, g);
    }
}
