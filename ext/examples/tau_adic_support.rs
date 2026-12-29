//! How much of a motivic Lin chain map, and of the lifted differential, lies in each power of $\tau$.

use std::{path::PathBuf, time::Instant};

use ext::{
    koszul_lift::{Build, KoszulLift},
    motivic_products::Ktilde,
    motivic_sphere::{SavedBackbone, TauExt},
};
use maybe_rayon::prelude::*;

/// The powers of $\tau$ counted one by one; higher ones are counted together.
const POWERS: usize = 10;

/// Usage: `tau_adic_support <save copy> <max stem> <maps>`.
///
/// Lifts the chain maps of `maps` classes of positive filtration and stem at most half the range,
/// spread evenly over them, through every product inside the box, and prints:
/// * the terms of $D$ by their power of $\tau$;
/// * the terms of the maps by their power of $\tau$;
/// * for each `m`, the generators on which a map is nonzero mod $\tau^m$, against those on which
///   it is nonzero: the part of the box a lift mod $\tau^m$ has to visit.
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
    let mut d_terms = [0usize; POWERS + 1];
    for &(_, _, e) in lean.d.iter().flatten().flatten() {
        d_terms[(e as usize).min(POWERS)] += 1;
    }
    let d0: usize = lean.d0.iter().map(Vec::len).sum();
    eprintln!("D: {} generators, {:.1?}", lean.gens.len(), start.elapsed());
    println!("D_0 (Koszul) terms: {d0}");
    println!("D_m terms by power of tau (last = {POWERS} and above): {d_terms:?}");
    let ext = TauExt::new(&lean, max_h);
    let k = Ktilde::new(&lean, max_t, box_n - 2);
    let sources: Vec<usize> = (0..ext.classes.len())
        .filter(|&i| {
            let c = &ext.classes[i];
            c.h >= 1 && c.n() <= max_n / 2
        })
        .collect();
    let step = sources.len().div_ceil(n_maps).max(1);
    let chosen: Vec<usize> = sources.iter().step_by(step).copied().collect();
    eprintln!(
        "{} maps of {} classes, {:.1?}",
        chosen.len(),
        sources.len(),
        start.elapsed()
    );
    // Per map: terms by power, and generators nonzero mod tau^m for m = 1..=POWERS, then at all.
    let tallies: Vec<([usize; POWERS + 1], [usize; POWERS + 1], [usize; 2])> = chosen
        .as_slice()
        .into_maybe_par_iter()
        .map(|&i| {
            let c = &ext.classes[i];
            let mut map = k.chain_map(&c.rep, (c.h, c.t, c.w));
            k.extend(&mut map, (max_n - c.n(), max_h - c.h));
            let mut terms = [0usize; POWERS + 1];
            let mut support = [0usize; POWERS + 1];
            // Generators of the support with K = 0, and their terms.
            let mut plain = [0usize; 2];
            for level in &map.levels {
                for (&z, value) in level {
                    if lean.gens[z as usize].2.iter().all(|&e| e == 0) {
                        plain[0] += 1;
                        plain[1] += value.len();
                    }
                    let d = lean.deg[z as usize] - c.t;
                    let w = k.weight[z as usize] - c.w;
                    let least = (value.iter())
                        .map(|&cell| {
                            let e = (w - k.term_weight(cell, d)) as usize;
                            terms[e.min(POWERS)] += 1;
                            e
                        })
                        .min();
                    if let Some(least) = least {
                        for m in least + 1..=POWERS {
                            support[m - 1] += 1;
                        }
                        support[POWERS] += 1;
                    }
                }
            }
            (terms, support, plain)
        })
        .collect();
    let mut terms = [0usize; POWERS + 1];
    let mut support = [0usize; POWERS + 1];
    let mut plain = [0usize; 2];
    for (t, s, p) in &tallies {
        plain[0] += p[0];
        plain[1] += p[1];
        for i in 0..=POWERS {
            terms[i] += t[i];
            support[i] += s[i];
        }
    }
    println!("map terms by power of tau (last = {POWERS} and above): {terms:?}");
    println!("generators nonzero mod tau^1..tau^{POWERS}, then at all: {support:?}");
    let all = support[POWERS].max(1) as f64;
    let share: Vec<String> = (0..POWERS)
        .map(|m| format!("{:.3}", support[m] as f64 / all))
        .collect();
    println!("share of the support mod tau^1..: {}", share.join(" "));
    println!(
        "support on generators with K = 0: {} of {}, {} of {} terms",
        plain[0],
        support[POWERS],
        plain[1],
        terms.iter().sum::<usize>()
    );
    eprintln!("total {:.1?}", start.elapsed());
    Ok(())
}
