//! The resolutions, the lifts and the ways to compute them, against each other and known values.

use std::{collections::BTreeMap, sync::Arc};

use algebra::{MilnorAlgebra, MotivicMilnorAlgebra};
use fp::{matrix::Matrix, prime::TWO};
use sseq::coordinates::{Bidegree, BidegreeGenerator};

use super::{
    tensored::theta::tests::{SmallResolution, page, resolve},
    *,
};
use crate::{
    chain_complex::{ChainComplex, FreeChainComplex},
    koszul_lift::D1Source,
    resolution_homomorphism::ResolutionHomomorphism,
    tau_lift::Resolved,
};

/// How much further than the cells the lift over the classical algebra is solved.
const MARGIN: i32 = 12;

/// Runs `check` on resolutions through stem `max_n` and filtration `max_s`: a minimal one, the one
/// on cells, and that with the lift over the classical algebra.
fn with_resolutions(
    (max_n, max_s): (i32, i32),
    check: impl FnOnce([&dyn MotivicResolution; 3], Arc<SmallResolution>),
) {
    let max = Bidegree::s_t(max_s + 1, max_n + max_s + 1);
    let engine = MotivicMilnorAlgebra::new();
    let algebra = MilnorAlgebra::motivic_mod_tau(Default::default(), false);
    let direct: SmallResolution = resolve(algebra, max.s(), max.t());
    let minimal = Minimal::new(&engine, &direct, max);

    let range = Tensored::<Resolved<'_, SmallResolution>>::classical_range(max, MARGIN);
    let range = Bidegree::s_t(range.s(), range.t().max(max.t()));
    let classical = Arc::new(resolve(
        MilnorAlgebra::new(TWO, false),
        range.s(),
        range.t(),
    ));
    let bb = Resolved(&*classical);
    let source = D1Source::new(&bb, max.s(), 2 * range.t());
    let cells = Tensored::new(&engine, &source, &bb, max);
    let quick = Tensored::new(&engine, &source, &bb, max)
        .with_thetas(&bb, MARGIN)
        .completed();
    check([&minimal, &cells, &quick], Arc::clone(&classical));
}

/// The rank of multiplication by the class of `x` on $\mathrm{Ext}$ in each `(n, s, w)`, where it
/// is not zero, on products in the range resolved of stem at most `max_n`.
fn ranks(
    cohomology: &Cohomology,
    x: &ClassMap<'_>,
    max_n: i32,
) -> BTreeMap<(i32, i32, i32), usize> {
    let max = x.source().max();
    let mut out = BTreeMap::new();
    for (&b, classes) in &cohomology.classes {
        let c = b + x.class().b;
        if c.n() > max_n || c.s() >= max.s() || c.t() > max.t() {
            continue;
        }
        // Each product with a generator; those with its multiples by powers of tau follow.
        let products: Vec<_> = (classes.iter())
            .map(|y| cohomology.classify(&x.product(y)))
            .collect();
        let target = cohomology.at(c);
        let nonzero = classes.iter().filter(|y| y.order != Some(0));
        let Some(top) = nonzero.map(|y| y.weight).max() else {
            continue;
        };
        for w in top - 12..=top {
            let mut m = Matrix::new(TWO, classes.len(), target.len());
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
fn only(cohomology: &Cohomology, n: i32, s: i32) -> Class {
    let mut of_order = (cohomology.at(Bidegree::n_s(n, s)).iter()).filter(|c| c.order != Some(0));
    let class = of_order.next().unwrap().clone();
    assert!(of_order.next().is_none());
    class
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
            let found = Cohomology::new(&Differential::new(resolution)).table(max_n);
            assert_eq!(found, expected, "resolution {i}");
        }
    });
}

/// Multiplication by each $h_i$ has the same rank everywhere over each resolution, whether or not
/// there is a shortcut to it.
#[test]
fn products_agree() {
    let (max_n, max_s) = (18, 10);
    with_resolutions((max_n, max_s), |resolutions, _| {
        let found = resolutions.map(|resolution| {
            let d = Differential::new(resolution);
            let ext = Cohomology::new(&d);
            let quick = resolution.quick_differential().is_some();
            (0..=4)
                .map(|i| {
                    let x = ClassMap::new(&d, &d, only(&ext, (1 << i) - 1, 1));
                    assert_eq!(x.quick().is_some(), quick && i > 0, "h_{i}");
                    ranks(&ext, &x, max_n)
                })
                .collect::<Vec<_>>()
        });
        assert_eq!(found[0], found[1]);
        assert_eq!(found[0], found[2]);
    });
}

/// What is solved over the classical algebra is part of a lift to all of $A_\mathbb{C}$: it can be
/// completed, with the same constant terms.
#[test]
fn thetas_extend() {
    // The first choice in completing it that matters is in stem 27.
    with_resolutions((24, 7), |[_, _, quick], _| {
        let d = Differential::new(quick);
        let mut higher = 0;
        for g in (0..=quick.max().s()).flat_map(|s| quick.gens(s, quick.max().t())) {
            let sorted = |mut v: Vec<(BidegreeGenerator, u32)>| {
                v.sort_unstable_by_key(|(g, _)| (g.t(), g.idx()));
                v
            };
            let found = sorted(d.lift().constants(g));
            higher += found.iter().filter(|x| x.1 > 1).count();
            assert_eq!(found, sorted(d.lift().constants_of_value(g)), "{g}");
        }
        assert!(higher > 0, "vacuous: no terms past theta_1");
    });
}

/// Classical classes extend to motivic ones that are what they were at $\tau = 1$, and so are the
/// products of their extensions.
#[test]
fn classical_maps_extend() {
    let (max_n, max_s) = (15, 7);
    with_resolutions((max_n, max_s), |[minimal, _, quick], classical| {
        for resolution in [minimal, quick] {
            let max = resolution.max();
            let d = Differential::new(resolution);
            let ext = Cohomology::new(&d);
            let retract = Retract::new(&d, &ext, Arc::clone(&classical));
            // The part of a cocycle that no power of tau kills, by the generators it involves.
            let at_one = |cocycle: &Cocycle| -> Vec<usize> {
                let classes = ext.at(cocycle.b);
                let free = ext.classify(cocycle).into_iter().map(|(i, _)| i);
                free.filter(|&i| classes[i].order.is_none()).collect()
            };
            let mut nonzero = 0;
            for i in 0..=3 {
                let h_i = Bidegree::s_t(1, 1 << i);
                let (source, target) = (Arc::clone(&classical), Arc::clone(&classical));
                let map =
                    ResolutionHomomorphism::from_class(String::new(), source, target, h_i, &[1]);
                map.extend(max);
                let extended = retract.extend(&map);
                assert_eq!(
                    extended.class().weight,
                    if i == 0 { 0 } else { 1 << (i - 1) }
                );
                for b in (0..max_s).flat_map(|s| (0..=max_n).map(move |n| Bidegree::n_s(n, s))) {
                    let c = b + h_i;
                    if c.n() > max_n {
                        continue;
                    }
                    for z in 0..classical.number_of_gens_in_bidegree(b) {
                        let product: Vec<usize> = (0..classical.number_of_gens_in_bidegree(c))
                            .filter(|&y| {
                                let module = classical.module(b.s());
                                let z = module.operation_generator_to_index(0, 0, b.t(), z);
                                map.get_map(c.s()).output(c.t(), y).entry(z) != 0
                            })
                            .collect();
                        nonzero += usize::from(!product.is_empty());
                        let expected = Cocycle {
                            b: c,
                            weight: -c.t(),
                            gens: retract.pull_back(c, &product),
                        };
                        let found = extended.product(&retract.lift(b, &[z]));
                        assert_eq!(at_one(&found), at_one(&expected), "h_{i} on {z} in {b}");
                    }
                }
            }
            assert!(nonzero > 20);
        }
    });
}

/// $\tau h_1^4 = 0$, $h_1^4 \neq 0$, $h_0 h_1 = 0$, $h_0^2 h_2 = \tau h_1^3$,
/// $\langle h_0, h_1, h_0 \rangle = \tau h_1^2$, $\langle h_1, h_0, h_1 \rangle = h_0 h_2$.
#[test]
fn relations() {
    with_resolutions((6, 6), |resolutions, _| {
        for resolution in resolutions {
            let d = Differential::new(resolution);
            let ext = Cohomology::new(&d);
            let map = |n, s| ClassMap::new(&d, &d, only(&ext, n, s));
            let product = |x: &ClassMap<'_>, y: &Class| {
                let product = x.product(y);
                (product.b, ext.classify(&product))
            };
            let (h_0, h_1) = (map(0, 1), map(1, 1));
            assert!(product(&h_0, h_1.class()).1.is_empty());
            for k in 1..4 {
                let (b, v) = product(&h_1, &only(&ext, k, k));
                assert_eq!(v.len(), 1, "h_1^{}", k + 1);
                let (i, p) = v[0];
                assert_eq!((p, ext.at(b)[i].order), (0, (k == 3).then_some(1)));
            }
            let (b, v) = product(&h_0, &only(&ext, 3, 2));
            assert_eq!((b.n(), b.s(), v.len(), v[0].1), (3, 3, 1, 1));

            assert!(NullHomotopy::new(&h_1, &h_1).is_none());
            let left = NullHomotopy::new(&h_0, &h_1).unwrap();
            let right = NullHomotopy::new(&h_1, &h_0).unwrap();
            // Each of h_1^2 and h_0 h_2 is the only generator where it is.
            for (bracket, n, p) in [(left.massey(&right), 2, 1), (right.massey(&left), 3, 0)] {
                assert_eq!((bracket.b.n(), bracket.b.s()), (n, 2));
                let v = ext.classify(&bracket);
                assert_eq!(v.len(), 1, "{bracket:?}");
                assert_eq!(v[0].1, p);
            }
        }
    });
}
