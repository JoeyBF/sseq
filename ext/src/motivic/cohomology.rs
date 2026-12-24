//! $\mathrm{Ext}$ over $A_\mathbb{C}$ from the constant terms of a lifted differential.

use maybe_rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use sseq::coordinates::{Bidegree, BidegreeGenerator};

use super::{lift::Differential, resolution::order};

/// A generator of $\mathrm{Ext}_{A_\mathbb{C}}(\mathbb{F}_2[\tau])$ as an $\mathbb{F}_2[\tau]$-module.
#[derive(Clone, Debug)]
pub struct Class {
    /// The filtration and degree.
    pub b: Bidegree,
    pub weight: i32,
    /// The least power of $\tau$ that kills it, if any does.
    pub order: Option<i32>,
    /// A cocycle for it, as in [`Cocycle`].
    pub cocycle: Vec<BidegreeGenerator>,
}

/// A cocycle $\sum \tau^{w(g) - w} g^*$ over the $g$ of `gens`, for $w$ its weight.
#[derive(Clone, Debug)]
pub struct Cocycle {
    pub b: Bidegree,
    pub weight: i32,
    pub gens: Vec<BidegreeGenerator>,
}

/// $\mathrm{Ext}_{A_\mathbb{C}}(\mathbb{F}_2[\tau])$ from a resolution over $A_\mathbb{C}/\tau$, in the
/// filtrations below the last one resolved.
pub struct Cohomology {
    /// By filtration and degree.
    pub(super) classes: FxHashMap<Bidegree, Vec<Class>>,
    weights: FxHashMap<BidegreeGenerator, i32>,
}

impl Cohomology {
    /// The cohomology of the constant terms of the lifted differential.
    pub fn new(differential: &Differential<'_>) -> Self {
        Self::through_stem(differential, differential.resolution.max().t())
    }

    /// The cohomology in stems at most `max_n`, lifting the differential only as far as that needs.
    pub fn through_stem(differential: &Differential<'_>, max_n: i32) -> Self {
        let resolution = differential.resolution;
        let max = resolution.max();
        // The boundaries in the last stem come from the one after it.
        let near = |g: &BidegreeGenerator| g.n() <= max_n + 1;
        if resolution.quick_differential().is_none() {
            for s in 0..=max.s() {
                let xs: Vec<_> = resolution.gens(s, max.t()).filter(near).collect();
                xs.into_maybe_par_iter().for_each(|x| {
                    differential.lift().value(x);
                });
            }
        }
        // By degree and filtration, in the order of decreasing weight in which multiplication by
        // powers of tau brings the generators in.
        let mut weights = FxHashMap::default();
        let mut gens: FxHashMap<Bidegree, Vec<BidegreeGenerator>> = FxHashMap::default();
        for s in 0..=max.s() {
            for g in resolution.gens(s, max.t()).filter(near) {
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
                    let constants = differential.lift().constants(g).into_iter();
                    for (g2, p) in constants.filter(|(g2, _)| near(g2)) {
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
                if !found.is_empty() && b.n() <= max_n {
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

    /// The class of a cocycle as a sum of $\tau^p$ times the generators [`Self::at`] numbers.
    ///
    /// # Panics
    ///
    /// If it is not a cocycle.
    pub fn classify(&self, cocycle: &Cocycle) -> Vec<(usize, i32)> {
        let key = |g: &BidegreeGenerator| (-self.weights[g], order(g));
        let classes = self.at(cocycle.b);
        let mut left: FxHashSet<BidegreeGenerator> = FxHashSet::default();
        toggle(&mut left, &cocycle.gens);
        let mut out = Vec::new();
        while let Some(last) = left.iter().max_by_key(|g| key(g)) {
            let i = (classes.iter())
                .position(|c| c.cocycle.iter().max_by_key(|g| key(g)) == Some(last))
                .expect("a cocycle");
            let p = classes[i].weight - cocycle.weight;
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
pub(super) fn toggle<T: Copy + Eq + std::hash::Hash>(set: &mut FxHashSet<T>, v: &[T]) {
    for x in v {
        if !set.remove(x) {
            set.insert(*x);
        }
    }
}
