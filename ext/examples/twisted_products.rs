//! Motivic products by twisted chain maps, against those of the box chain maps.

use std::{path::PathBuf, time::Instant};

use ext::{
    koszul_lift::{Build, D1Source, KoszulLift, LeanLift},
    motivic_products::Ktilde,
    motivic_sphere::{SavedBackbone, TauClass, TauExt},
    motivic_twisted::{GammaLinear, Solve, Twisted},
};
use maybe_rayon::prelude::*;

/// Usage: `twisted_products <save copy> <max stem> <maps>`.
///
/// Lifts `maps` classes spread over those of positive filtration and stem at most a third of the
/// range to twisted chain maps and to box chain maps, and compares the class of the product of
/// each with every class of positive filtration in range. `CHECK=1` also checks $D \Phi = \Phi D$
/// on every cell of the twisted maps; `NOBOX=1` skips the box maps; `SOLVE=koszul` or
/// `SOLVE=koszul_only` or `SOLVE=homotopy` picks the [`Solve`] mode; `STEMWISE=1` bounds the
/// twisted maps by the stem of the box alone.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let n_maps: usize = args[3].parse()?;
    let (box_n, max_h) = (max_n + 3, max_n + 2);
    let max_t = box_n + max_h + 1;
    let start = Instant::now();
    let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min((box_n + a) / 2 + 2))?;
    let lean = KoszulLift::new_box(&bb, max_h, max_t, box_n, Build::Lean).lean();
    let ext = TauExt::new(&lean, max_h);
    let solve = match std::env::var("SOLVE").as_deref() {
        Ok("koszul") => Solve::Koszul,
        Ok("koszul_only") => Solve::KoszulOnly,
        Ok("homotopy") => Solve::Homotopy,
        _ => Solve::Blocks,
    };
    let d1 = D1Source::new(&bb, max_h, max_t);
    // LAZY=1: D on the generators with K = 0 only, the rest by linearity over the divided powers
    // when first read, checked against the lift on every generator first.
    let lazy = std::env::var("LAZY").is_ok();
    let plain: Vec<u32> = (0..lean.gens.len() as u32)
        .filter(|&g| lean.gens[g as usize].2.iter().all(|&e| e == 0))
        .collect();
    let base = LeanLift {
        gens: lean.gens.clone(),
        id: lean.id.clone(),
        deg: lean.deg.clone(),
        d: (0..lean.gens.len())
            .map(|g| {
                if lean.gens[g].2.iter().all(|&e| e == 0) {
                    lean.d[g].clone()
                } else {
                    Vec::new()
                }
            })
            .collect(),
        d0: lean.d0.clone(),
    };
    let gl = GammaLinear::new(&base, &d1, max_t);
    if lazy && std::env::var("NOVERIFY").is_err() {
        let wrong = (0..lean.gens.len() as u32)
            .into_maybe_par_iter()
            .filter(|&g| {
                let mut want: Vec<_> = lean.d[g as usize].iter().flatten().copied().collect();
                want.sort_unstable();
                gl.terms_of(g) != want
            })
            .count();
        println!(
            "linearity over the divided powers: {wrong} of {} generators differ",
            lean.gens.len()
        );
        // the terms of D with no power of tau on the generators with K = 0 that reach K != 0
        let (mut untwisted, mut off) = (0usize, 0usize);
        for &g in &plain {
            for &(g2, _, e) in lean.d[g as usize].iter().flatten() {
                if e == 0 {
                    untwisted += 1;
                    off += usize::from(lean.gens[g2 as usize].2.iter().any(|&x| x > 0));
                }
            }
        }
        println!("terms of D with no tau on K = 0: {untwisted}, of them reaching K != 0: {off}");
        let all: Vec<u32> = (0..lean.gens.len() as u32).collect();
        let moved = gl.delta(&all);
        let mut want = lean.delta();
        want.sort_unstable();
        println!(
            "constant terms by transport: {} against {} in the lift, equal: {}",
            moved.len(),
            want.len(),
            moved == want
        );
    }
    let mut k = if lazy {
        let skeleton = LeanLift {
            gens: lean.gens.clone(),
            id: lean.id.clone(),
            deg: lean.deg.clone(),
            d: vec![Vec::new(); lean.gens.len()],
            d0: vec![Vec::new(); lean.gens.len()],
        };
        Ktilde::lazy(skeleton, gl, max_t, box_n - 2, &plain)
    } else {
        Ktilde::new(&lean, max_t, box_n - 2)
    };
    if solve != Solve::Blocks {
        k = k.with_koszul();
    }
    let mut tw = Twisted::new(&k, &d1);
    tw.solve = solve;
    eprintln!(
        "{} generators, {} classes, {:.1?}",
        lean.gens.len(),
        ext.classes.len(),
        start.elapsed()
    );
    // TABLE=<file>: write every product with the smaller-stem factor of stem at most a third of
    // the range, as `formula_lift` with `TWISTED` does, and stop.
    if let Ok(path) = std::env::var("TABLE") {
        let t0 = Instant::now();
        let rows = ext::motivic_twisted::product_table(&tw, &ext, max_n - 2, max_n / 3, max_h);
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
        ext::motivic_twisted::write_table(&rows, &mut f)?;
        let mut classes =
            std::io::BufWriter::new(std::fs::File::create(format!("{path}.classes"))?);
        ext::motivic_twisted::write_classes(&ext, &mut classes)?;
        let bad = rows.iter().filter(|r| r.2.is_none()).count();
        println!(
            "{} products, {bad} not cocycles, in {:.1?}; written to {path}",
            rows.len(),
            t0.elapsed()
        );
        return Ok(());
    }
    let (check, nobox) = (
        std::env::var("CHECK").is_ok(),
        std::env::var("NOBOX").is_ok(),
    );
    let positive: Vec<&TauClass> = ext.classes.iter().filter(|c| c.h >= 1).collect();
    let sources: Vec<&TauClass> = (positive.iter())
        .filter(|c| c.n() <= max_n / 3)
        .copied()
        .collect();
    let chosen: Vec<&TauClass> = (sources.iter())
        .step_by(sources.len().div_ceil(n_maps).max(1))
        .copied()
        .collect();
    let mut total = [0usize; 8];
    let (mut t_tw, mut t_box) = (0.0f64, 0.0f64);
    for y in chosen {
        let (s, t, w) = (y.h, y.t, y.w);
        let top = max_h - s;
        // STEMWISE=1: no bound on the degree but the stem of the box.
        let top_deg = if std::env::var("STEMWISE").is_ok() {
            i32::MAX / 2
        } else {
            s + k.max_stem
        };
        let t0 = Instant::now();
        let map = tw.lift(&y.rep, (s, t, w), top_deg);
        t_tw += t0.elapsed().as_secs_f64();
        let (entries, terms) = map.size();
        let bad = if check {
            let (n, bad) = tw.check(&map, top_deg);
            total[6] += n;
            bad
        } else {
            0
        };
        total[7] += bad;
        let pairs: Vec<&&TauClass> = (positive.iter())
            .filter(|x| x.n() + y.n() <= max_n - 2 && x.h <= top && t + x.t <= top_deg)
            .collect();
        let (mut agree, mut differ, mut unclass, mut box_terms) = (0, 0, 0, 0);
        if !nobox {
            let t1 = Instant::now();
            let mut boxmap = k.chain_map(&y.rep, (s, t, w));
            k.extend(&mut boxmap, (max_n - y.n(), top));
            t_box += t1.elapsed().as_secs_f64();
            box_terms = boxmap
                .levels
                .iter()
                .flat_map(|l| l.values())
                .map(|v| v.len())
                .sum();
            for x in &pairs {
                let direct = k.product(&boxmap, &x.rep, x.h, x.t);
                let twisted = tw.product(&map, &x.rep, x.h, x.t);
                let a = ext.classify(&direct, w + x.w);
                match ext.classify(&twisted, w + x.w) {
                    None => unclass += 1,
                    Some(b) if Some(&b) == a.as_ref() => agree += 1,
                    Some(_) => differ += 1,
                }
            }
        }
        total[0] += agree;
        total[1] += differ;
        total[2] += unclass;
        total[3] += terms;
        total[4] += box_terms;
        total[5] += map.off_plain;
        println!(
            "y=({s},{},{w}): {} solved, {} off K = 0; {entries} coefficients, {terms} terms \
             (box {box_terms}); products agree {agree} differ {differ} not cocycles {unclass}; \
             chain map fails on {bad} cells",
            y.n(),
            map.solved,
            map.off_plain
        );
    }
    println!(
        "total: products agree {} differ {} not cocycles {}; twisted {} terms in {t_tw:.1} s, box \
         {} terms in {t_box:.1} s; {} coefficients off K = 0; chain map checked on {} cells, \
         fails on {}",
        total[0], total[1], total[2], total[3], total[4], total[5], total[6], total[7]
    );
    if lazy {
        println!(
            "D computed on {} of {} generators",
            k.computed(),
            lean.gens.len()
        );
    }
    eprintln!("total {:.1?}", start.elapsed());
    Ok(())
}
