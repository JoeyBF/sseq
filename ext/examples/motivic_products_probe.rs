//! Checks the complex and the chain maps of [`ext::motivic_products`] on a small box.

use std::time::Instant;

use algebra::{
    MilnorAlgebra,
    milnor_algebra::MilnorBasisElement,
    module::{FreeModule, Module, homomorphism::ModuleHomomorphism},
};
use ext::{
    chain_complex::ChainComplex,
    koszul_lift::{Build, KoszulLift},
    motivic_products::Ktilde,
    motivic_sphere::{SavedBackbone, TauExt},
    utils::construct_nassau,
};
use fp::{prime::TWO, vector::FpVector};
use sseq::coordinates::Bidegree;

/// Compares the differential induced on the retract of the Koszul contraction with that of the
/// saved classical resolution, on every basis element through motivic stem `max_n`.
fn compare_classical(k: &Ktilde, dir: &std::path::Path, max_n: i32) -> anyhow::Result<()> {
    let res = construct_nassau("S_2", Some(dir.to_path_buf()))?;
    let max_s = max_n;
    res.compute_through_stem(Bidegree::n_s(max_n, max_s));
    let algebra = res.algebra();
    let (mut entries, mut elements, mut differ) = (0, 0, 0);
    for a in 1..=max_s {
        let d = res.differential(a);
        let (source, target) = (d.source(), d.target());
        // Classical degree t is motivic degree 2t.
        for t in a..=(max_n + a) / 2 {
            // The operation and generator of a cell, as an index into the classical module.
            let index = |m: &FreeModule<MilnorAlgebra>, (g, b): (u32, u32)| {
                let (_, (gt, gi), _) = k.lift.gens[g as usize];
                let p_part = k.ac.basis_element(2 * (t - gt), b).p_part;
                let op = algebra.basis_element_to_index(&MilnorBasisElement {
                    q_part: 0,
                    p_part,
                    degree: t - gt,
                });
                m.operation_generator_to_index(t - gt, op, gt, gi as usize)
            };
            let rows = k.classical_matrix(a, 2 * t);
            assert_eq!(rows.len(), source.dimension(t), "at a = {a}, t = {t}");
            for (cell, image) in rows {
                let mut want = FpVector::new(TWO, target.dimension(t));
                d.apply_to_basis_element(want.as_slice_mut(), 1, t, index(&source, cell));
                let mut got = FpVector::new(TWO, target.dimension(t));
                for c in image {
                    got.add_basis_element(index(&target, c), 1);
                }
                elements += 1;
                entries += want.iter_nonzero().count();
                differ += usize::from(want != got);
            }
        }
    }
    eprintln!(
        "classical differential: {elements} basis elements, {entries} terms, {differ} differ"
    );
    Ok(())
}

/// Usage: `motivic_products_probe <save copy> <max stem> <check degree> <product stem>`.
///
/// Checks $D^2 = 0$ through `check degree`, then multiplies every pair of generators whose
/// stems add to at most `product stem`, lifting the one of larger degree. With `KOSZUL` set, the
/// chain maps are lifted by [`Ktilde::with_koszul`].
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let check_d: i32 = args[3].parse()?;
    let prod_n: i32 = args[4].parse()?;
    let margin = 3;
    let box_n = max_n + margin;
    let max_h = max_n + 2;
    let max_t = box_n + max_h + 1;
    let start = Instant::now();
    let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min((box_n + a) / 2 + 2))?;
    let mut lift = KoszulLift::new_box(&bb, max_h, max_t, box_n, Build::Lean);
    let lean = lift.lean();
    let ext = TauExt::new(&lean, max_h);
    eprintln!(
        "Ext: {} generators, {:.1?}",
        ext.classes.len(),
        start.elapsed()
    );
    let mut k = Ktilde::new(&lean, max_t, box_n - 2);
    if std::env::var("KOSZUL").is_ok() {
        k = k.with_koszul();
        if let Ok(n) = std::env::var("CLASSICAL") {
            compare_classical(&k, &dir, n.parse()?)?;
        }
    }
    let (n, bad) = k.check(check_d);
    eprintln!(
        "D^2 = 0 and weights: {n} generators, {} fail, {:.1?}",
        bad.len(),
        start.elapsed()
    );
    for &g in bad.iter().take(5) {
        eprintln!("  fails: {:?}", lean.gens[g as usize]);
    }

    let name = |i: usize| {
        let c = &ext.classes[i];
        format!("({},{},{})", c.n(), c.h, c.w)
    };
    let classes: Vec<usize> = (0..ext.classes.len())
        .filter(|&i| ext.classes[i].n() <= prod_n && ext.classes[i].h >= 1)
        .collect();
    let lifting = Instant::now();
    let mut done = 0;
    let mut nonzero = 0;
    let (mut chain_checked, mut chain_bad) = (0, 0);
    for &b in &classes {
        let cb = &ext.classes[b];
        let partners: Vec<usize> = classes
            .iter()
            .copied()
            .filter(|&a| {
                let ca = &ext.classes[a];
                (ca.t, a) <= (cb.t, b)
                    && ca.n() + cb.n() <= prod_n
                    && ca.n() + cb.n() <= k.max_stem
                    && ca.h + cb.h <= max_h
            })
            .collect();
        if partners.is_empty() {
            continue;
        }
        let depth = partners.iter().map(|&a| ext.classes[a].h).max().unwrap();
        let extra = partners.iter().map(|&a| ext.classes[a].t).max().unwrap();
        let reach = partners.iter().map(|&a| ext.classes[a].n()).max().unwrap();
        let g = k.lift_cocycle(&cb.rep, (cb.h, cb.t, cb.w), depth, extra, cb.n() + reach);
        let (checked, bad) = k.check_chain_map(&g, cb.n() + reach);
        chain_checked += checked;
        chain_bad += bad;
        for a in partners {
            let ca = &ext.classes[a];
            let cells = k.product(&g, &ca.rep, ca.h, ca.t);
            let Some(v) = ext.classify(&cells, ca.w + cb.w) else {
                eprintln!(
                    "{} * {}: not a cocycle ({} cells)",
                    name(a),
                    name(b),
                    cells.len()
                );
                continue;
            };
            done += 1;
            if !v.is_empty() {
                nonzero += 1;
            }
            if std::env::var("PRINT").is_ok() || ca.n() + cb.n() <= 8 {
                let terms: Vec<String> = v
                    .iter()
                    .map(|&(c, p)| format!("t^{p} {}", name(c as usize)))
                    .collect();
                println!("{} * {} = {}", name(a), name(b), terms.join(" + "));
            }
        }
    }
    eprintln!("chain maps: D G = G D on {chain_checked} generators, {chain_bad} fail");
    let (blocks, cols) = k.block_sizes();
    eprintln!(
        "{done} products, {nonzero} nonzero; {blocks} blocks, {cols} columns, {} non-unit pivots; {:.1?}",
        k.non_unit_pivots(),
        start.elapsed()
    );
    let (n, cols, largest) = k.sigma_sizes();
    eprintln!(
        "lifting {:.2?}; largest block {}; classical: {n} blocks, {cols} columns, largest {largest}",
        lifting.elapsed(),
        k.largest_block(),
    );
    Ok(())
}
