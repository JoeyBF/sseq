//! The $C\tau$ Adams $E_2$ page as tensor-resolution `ExtModule`s over a saved resolution of the sphere.

use std::{sync::Arc, time::Instant};

use ext::{
    chain_complex::ChainComplex,
    ctau::{Backbone, Cells, CtauExt, OpTable, QAlgebra, Tri},
    ctau_tensor::ctau_ext,
    ext_algebra::ExtAlgebra,
    save::SaveKind,
    utils::construct_nassau,
};
use maybe_rayon::prelude::*;
use sseq::coordinates::Bidegree;

/// `ctau_tensor <save dir of S_2> <max motivic stem> <max filtration>`: opens the saved Nassau
/// resolution, which must already cover the range (nothing is resolved), builds the classes of each
/// Chow degree with [`ctau_ext`], checks every tridegree against [`CtauExt`] on the same
/// resolution, and prints the ranks as `stem,filtration,weight,rank`.
fn main() -> anyhow::Result<()> {
    ext::utils::init_logging()?;
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(
        args.len() == 4,
        "usage: ctau_tensor <save dir> <max stem> <max filtration>"
    );
    let save = std::path::PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let max_s: i32 = args[3].parse()?;
    // CTAU_SAVE_DELTA=1 keeps the coboundaries in the save, which syncs every write to disk.
    let save_delta = std::env::var("CTAU_SAVE_DELTA").is_ok_and(|v| v == "1");

    let start = Instant::now();
    let res = Arc::new(construct_nassau("S_2", Some(save))?);
    let (max_a, max_t) = CtauExt::backbone_range(max_n, max_s);
    let top_stem = (0..=max_a).map(|a| max_t(a) - a).max().unwrap();
    let store = res.save_dir().store().expect("a saved resolution");
    for a in 1..=max_a + 1 {
        for n in 0..=top_stem + 1 {
            let b = Bidegree::n_s(n, a);
            anyhow::ensure!(
                store.exists(SaveKind::NassauDifferential, b),
                "the save lacks {b}; refusing to resolve"
            );
        }
    }
    res.compute_through_stem(Bidegree::n_s(top_stem + 1, max_a + 1));
    eprintln!(
        "loaded through stem {}, filtration {}: {:.1?}",
        top_stem + 1,
        max_a + 1,
        start.elapsed()
    );

    let start = Instant::now();
    let ops = OpTable::new(res.algebra());
    let bb = Backbone::new(&*res, &ops, max_a, &max_t);
    let q = QAlgebra::new((max_n + max_s) / 2, max_s as u32);
    let reference = CtauExt::new(&q, &bb, Cells::sphere(), max_n, max_s);
    eprintln!("CtauExt: {:.1?}", start.elapsed());

    let start = Instant::now();
    let ring = Arc::new(ExtAlgebra::new(Arc::clone(&res)));
    let max_u = (max_n + max_s) / 2;
    // Every Chow degree is its own module; they are computed side by side, as are the bidegrees
    // within each.
    let per_k: Vec<(Vec<(i32, i32, i32, usize)>, usize)> = (0..=max_s)
        .into_maybe_par_iter()
        .map(|k| {
            let ext = ctau_ext(Arc::clone(&ring), k as u32, max_u, save_delta);
            ext.precompute_cohomology(
                (0..=max_s - k)
                    .flat_map(|a| (0..=(max_n + a) / 2).map(move |u| Bidegree::s_t(a, u)))
                    .collect(),
            );
            let mut rows = Vec::new();
            let mut mismatches = 0;
            for a in 0..=max_s - k {
                for u in 0..=(max_n + a) / 2 {
                    let x = Tri::new(a, u, k);
                    let got = ext
                        .cohomology_dimension(Bidegree::s_t(a, u))
                        .expect("computed");
                    let want = reference.dimension(x);
                    if got != want {
                        mismatches += 1;
                        eprintln!(
                            "mismatch at (n, s, w) = ({}, {}, {}): tensor {got}, CtauExt {want}",
                            x.stem(),
                            x.filtration(),
                            x.weight()
                        );
                    }
                    if got > 0 {
                        rows.push((x.stem(), x.filtration(), x.weight(), got));
                    }
                }
            }
            (rows, mismatches)
        })
        .collect();
    let mismatches: usize = per_k.iter().map(|x| x.1).sum();
    let mut rows: Vec<_> = per_k.into_iter().flat_map(|x| x.0).collect();
    eprintln!(
        "tensor resolution: {:.1?}, {} nonzero tridegrees, {mismatches} mismatches",
        start.elapsed(),
        rows.len()
    );
    rows.sort_unstable();
    println!("stem,filtration,weight,rank");
    for (n, s, w, r) in rows {
        println!("{n},{s},{w},{r}");
    }
    anyhow::ensure!(mismatches == 0, "{mismatches} tridegrees differ");
    Ok(())
}
