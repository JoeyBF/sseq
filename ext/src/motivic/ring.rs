//! $\mathrm{Ext}$ over $A_\mathbb{C}$ as an algebra, for [`Lin`](crate::ext_algebra::lin::Lin).

use std::{collections::BTreeMap, ops::Range};

use fp::{
    matrix::Matrix,
    prime::{TWO, ValidPrime},
    vector::{FpSliceMut, FpVector},
};
use maybe_rayon::prelude::*;
use rustc_hash::FxHashSet;
use sseq::coordinates::{Bidegree, BidegreeGenerator, MultiDegree, MultiDegreeGenerator};

use super::{
    cohomology::{Class, Cocycle, Cohomology, toggle},
    lift::{ClassMap, Differential},
    tensored::doubled::ones,
};
use crate::ext_algebra::lin::{LinRange, YonedaProducts};

/// $\mathrm{Ext}_{A_\mathbb{C}}$ in stems and filtrations up to some bounds as an algebra over
/// $\mathbb{F}_2$, graded by stem, filtration and weight, with $\tau$ one of its elements.
///
/// The basis is that of the $\tau^p g$ for `g` the generators over $\mathbb{F}_2[\tau]$.
pub struct MotivicProducts<'a> {
    differential: &'a Differential<'a>,
    cohomology: &'a Cohomology,
    range: LinRange,
    maps: Vec<ClassMap<'a>>,
}

impl<'a> MotivicProducts<'a> {
    /// The products of `cohomology`, that of `differential`, in the range given.
    pub fn new(
        differential: &'a Differential<'a>,
        cohomology: &'a Cohomology,
        range: LinRange,
    ) -> Self {
        Self {
            differential,
            cohomology,
            range,
            maps: Vec::new(),
        }
    }

    /// The generators of $\mathrm{Ext}$ in the bidegree of `d`.
    fn classes(&self, d: MultiDegree<3>) -> &'a [Class] {
        if self.range.contains(d) {
            self.cohomology.at(Bidegree::n_s(d.n(), d.s()))
        } else {
            &[]
        }
    }

    /// The basis in a degree, as the numbers of the generators and the powers of $\tau$: the
    /// multiples of $\tau$ and then the generators.
    pub fn basis(&self, d: MultiDegree<3>) -> Vec<(usize, i32)> {
        let w = d.coords()[2];
        let mut out: Vec<(usize, i32)> = (self.classes(d).iter().enumerate())
            .map(|(i, c)| (i, c.weight - w, c.order))
            .filter(|&(_, p, order)| p >= 0 && order.is_none_or(|order| p < order))
            .map(|(i, p, _)| (i, p))
            .collect();
        out.sort_unstable_by_key(|&(i, p)| (p == 0, i));
        out
    }

    /// A cocycle of a class in degree `d`.
    fn cocycle(&self, d: MultiDegree<3>, class: &FpVector) -> Cocycle {
        let (basis, classes) = (self.basis(d), self.classes(d));
        let mut gens = FxHashSet::default();
        for (i, _) in class.iter_nonzero() {
            toggle(&mut gens, &classes[basis[i].0].cocycle);
        }
        Cocycle {
            b: Bidegree::n_s(d.n(), d.s()),
            weight: d.coords()[2],
            gens: gens.into_iter().collect(),
        }
    }

    /// Adds the class of a cocycle of degree `d` to `out`.
    fn classify(&self, d: MultiDegree<3>, cocycle: &Cocycle, mut out: FpSliceMut) {
        let basis = self.basis(d);
        for x in self.cohomology.classify(cocycle) {
            let i = basis.iter().position(|&y| y == x);
            out.add_basis_element(i.expect("a class outside its degree"), 1);
        }
    }

    /// $h_j$ times a cocycle: the duals of the generators with an odd number of terms
    /// $\theta g$ in their differential, for `g` in the cocycle and $\theta$ the operation dual to
    /// $h_j$, $Q_0$ or $P^{2^{j-1}}$.
    fn times_h(&self, j: u32, x: &Cocycle) -> Cocycle {
        let resolution = self.differential.resolution;
        let theta = hopf_operation(resolution.engine(), j);
        let b = x.b + Bidegree::s_t(1, 1 << j);
        let gens = (0..resolution.num_gens(b))
            .map(|i| BidegreeGenerator::new(b, i))
            .filter(|&y| {
                let value = self.differential.lift().value(y);
                let hits = value
                    .iter()
                    .filter(|(g, c)| x.gens.contains(g) && ones(c).any(|i| i == theta));
                hits.count() % 2 == 1
            })
            .collect();
        Cocycle {
            b,
            weight: x.weight + if j == 0 { 0 } else { 1 << (j - 1) },
            gens,
        }
    }
}

/// The index in degree $2^j$ of $Q_0$ for `j` zero and of $P^{2^{j-1}}$ otherwise.
fn hopf_operation(engine: &algebra::MotivicMilnorAlgebra, j: u32) -> usize {
    use algebra::{
        milnor_algebra::PPart,
        motivic::milnor::{Dual, Monomial},
    };
    let x = match j {
        0 => Monomial::new(1, PPart::default()),
        _ => Monomial::from_paper(0, &[0, 1 << (j - 1)]).expect("exponent out of range"),
    };
    engine.index_of(1 << j, &Dual(x)).expect("no dual")
}

impl YonedaProducts<3> for MotivicProducts<'_> {
    fn prime(&self) -> ValidPrime {
        TWO
    }

    fn dimension(&self, d: MultiDegree<3>) -> usize {
        self.basis(d).len()
    }

    /// Those of weight at least zero, where the products of the generators are, and that of $\tau$.
    fn degrees(&self, t: Range<i32>, max_s: i32) -> Vec<MultiDegree<3>> {
        t.flat_map(|t| (0..=max_s).map(move |s| (t - s, s)))
            .flat_map(|(n, s)| {
                let classes = self.classes(MultiDegree::new([n, s, 0]));
                let top = classes.iter().map(|c| c.weight).max().unwrap_or(-2);
                let least = if (n, s) == (0, 0) { -1 } else { 0 };
                (least..=top)
                    .rev()
                    .map(move |w| MultiDegree::new([n, s, w]))
            })
            .filter(|&d| self.dimension(d) > 0)
            .collect()
    }

    /// Those by $\tau$ and the $h_j$.
    fn reads_off(&self, g: MultiDegreeGenerator<3>) -> bool {
        g.s() <= 1
    }

    fn read_off(&self, g: MultiDegreeGenerator<3>, d: MultiDegree<3>) -> Matrix {
        let to = d + g.degree();
        let dim = self.dimension(d);
        let mut out = Matrix::new(TWO, dim, self.dimension(to));
        for i in 0..dim {
            let mut x = FpVector::new(TWO, dim);
            x.set_entry(i, 1);
            let mut x = self.cocycle(d, &x);
            if g.s() == 1 {
                x = self.times_h(g.t().trailing_zeros(), &x);
            }
            x.weight = to.coords()[2];
            self.classify(to, &x, out.row_mut(i));
        }
        out
    }

    fn add_map(&mut self, d: MultiDegree<3>, class: &FpVector) {
        let x = self.cocycle(d, class);
        self.maps.push(ClassMap::new(
            self.differential,
            self.differential,
            Class {
                b: x.b,
                weight: x.weight,
                order: None,
                cocycle: x.gens,
            },
        ));
    }

    fn lift(&mut self, maps: &BTreeMap<usize, Vec<MultiDegree<3>>>) -> anyhow::Result<()> {
        let resolution = self.differential.resolution;
        // Each generator that a product is read on, those of low filtration first.
        let mut wanted: Vec<(i32, usize, BidegreeGenerator)> = (maps.iter())
            .flat_map(|(&i, degrees)| {
                let from = self.maps[i].class().b;
                let bidegrees: FxHashSet<Bidegree> = (degrees.iter())
                    .map(|d| Bidegree::n_s(d.n(), d.s()))
                    .collect();
                bidegrees.into_iter().flat_map(move |b| {
                    (0..resolution.num_gens(from + b))
                        .map(move |z| (b.s(), i, BidegreeGenerator::new(from + b, z)))
                })
            })
            .collect();
        wanted.sort_unstable_by_key(|&(s, i, x)| (s, i, x.t(), x.idx()));
        for level in wanted.chunk_by(|x, y| x.0 == y.0) {
            level.into_maybe_par_iter().for_each(|&(_, i, x)| {
                self.maps[i].lift().constants(x);
            });
        }
        Ok(())
    }

    fn product(&self, map: usize, g: MultiDegreeGenerator<3>, out: &mut FpVector) {
        let map = &self.maps[map];
        let x = &self.classes(g.degree())[self.basis(g.degree())[g.idx()].0];
        let y = map.product(x);
        let [n, s, w] = [map.class().b.n(), map.class().b.s(), map.class().weight];
        self.classify(
            g.degree() + MultiDegree::new([n, s, w]),
            &y,
            out.as_slice_mut(),
        );
    }
}
