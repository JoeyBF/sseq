//! Whether the lifted differential is linear over the divided powers $\Gamma$: whether
//! $D(x \otimes \gamma_K)$ is $D(x \otimes 1) \cdot \gamma_K$ apart from its Koszul part.

use std::{path::PathBuf, time::Instant};

use algebra::{milnor_algebra::PPart, motivic::milnor::Monomial};
use ext::{
    ctau::pack,
    koszul_lift::{Build, D1Source, KoszulLift},
    motivic_products::AcMul,
    motivic_sphere::SavedBackbone,
};
use maybe_rayon::prelude::*;
use rustc_hash::FxHashMap;

/// The $S \le R$ termwise, with $R - S$.
fn splits(r: &[u32]) -> Vec<(Vec<u32>, Vec<u32>)> {
    let mut out = vec![(Vec::new(), Vec::new())];
    for &e in r {
        out = out
            .into_iter()
            .flat_map(|(s, t)| {
                (0..=e).map(move |x| {
                    let (mut s, mut t) = (s.clone(), t.clone());
                    s.push(x);
                    t.push(e - x);
                    (s, t)
                })
            })
            .collect();
    }
    out
}

/// Usage: `gamma_linear <save copy> <max stem>`.
///
/// On every generator $g = x \otimes \gamma_K$ with $K \neq 0$ of stem at most two below the top,
/// compares the terms of $D_m g$, $m \ge 1$, with those of $D(x \otimes 1) \cdot \gamma_K$, where
/// $(Q^E P(R)\, c) \cdot \gamma_K = \sum_{S \le R} Q^E P(S)\, (c \cdot \chi(P(R - S)) \gamma_K)$ and
/// $c \cdot \gamma_{K'}$ multiplies the divided powers of the cell $c$ by $\gamma_{K'}$.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let (box_n, max_h) = (max_n + 3, max_n + 2);
    let max_t = box_n + max_h + 1;
    let start = Instant::now();
    let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min((box_n + a) / 2 + 2))?;
    let lean = KoszulLift::new_box(&bb, max_h, max_t, box_n, Build::Lean).lean();
    let ac = AcMul::new(max_t);
    let d1 = D1Source::new(&bb, max_h, max_t);
    eprintln!("{} generators, {:.1?}", lean.gens.len(), start.elapsed());
    // The terms of D on the generators with K = 0, which determine D everywhere, by power of tau.
    let mut plain = [0usize; 3];
    for (g, gen_) in lean.gens.iter().enumerate() {
        if gen_.2.iter().all(|&e| e == 0) {
            plain[0] += 1;
            for &(_, _, e) in lean.d[g].iter().flatten() {
                plain[1] += 1;
                plain[2] += usize::from(e == 0);
            }
        }
    }
    println!(
        "generators with K = 0: {} of {}; their terms of D: {} of {} ({} at tau^0)",
        plain[0],
        lean.gens.len(),
        plain[1],
        lean.num_terms(),
        plain[2]
    );
    let cells: Vec<usize> = (0..lean.gens.len())
        .filter(|&g| {
            let gen_ = lean.gens[g];
            gen_.2.iter().any(|&e| e > 0) && lean.deg[g] - gen_.0 - level_k(&gen_.2) <= max_n - 2
        })
        .collect();
    // exact cells, cells, predicted terms, actual terms, terms in only one
    let tallies: Vec<[usize; 5]> = cells
        .as_slice()
        .into_maybe_par_iter()
        .map(|&g| {
            let gen_ = lean.gens[g];
            let Some(&x0) = lean.id.get(&(gen_.0, gen_.1, Default::default())) else {
                return [0; 5];
            };
            let mut terms: FxHashMap<(u32, u32), bool> = FxHashMap::default();
            for &(c, idx, _) in lean.d[x0 as usize].iter().flatten() {
                let bd = lean.deg[x0 as usize] - lean.deg[c as usize];
                let m = ac.basis_element(bd, u32::from(idx));
                let r: Vec<u32> = m.p_part.iter().collect();
                let gc = lean.gens[c as usize];
                for (s, t) in splits(&r) {
                    for k2 in d1.act(pack(t.iter().copied()), gen_.2).iter() {
                        let mut kk = gc.2;
                        let mut disjoint = true;
                        for j in 0..kk.len() {
                            disjoint &= kk[j] & k2[j] == 0;
                            kk[j] += k2[j];
                        }
                        if !disjoint {
                            continue;
                        }
                        let Some(&c2) = lean.id.get(&(gc.0, gc.1, kk)) else {
                            continue;
                        };
                        let d2 = lean.deg[g] - lean.deg[c2 as usize];
                        let op = Monomial::new(m.q_part, PPart::from_slice(&s));
                        if let Some(i) = ac.index_of(d2, op) {
                            *terms.entry((c2, i)).or_default() ^= true;
                        }
                    }
                }
            }
            let predicted: Vec<(u32, u32)> = terms
                .into_iter()
                .filter(|&(_, v)| v)
                .map(|(k, _)| k)
                .collect();
            let mut actual: FxHashMap<(u32, u32), bool> = FxHashMap::default();
            for &(c, idx, _) in lean.d[g].iter().flatten() {
                *actual.entry((c, u32::from(idx))).or_default() ^= true;
            }
            let actual: Vec<(u32, u32)> = actual
                .into_iter()
                .filter(|&(_, v)| v)
                .map(|(k, _)| k)
                .collect();
            let a: rustc_hash::FxHashSet<_> = actual.iter().copied().collect();
            let p: rustc_hash::FxHashSet<_> = predicted.iter().copied().collect();
            let only = a.symmetric_difference(&p).count();
            [usize::from(only == 0), 1, p.len(), a.len(), only]
        })
        .collect();
    let mut total = [0usize; 5];
    for t in &tallies {
        for i in 0..5 {
            total[i] += t[i];
        }
    }
    println!(
        "cells with K != 0: {} of {} exact; terms predicted {}, actual {}, in only one {}",
        total[0], total[1], total[2], total[3], total[4]
    );
    eprintln!("total {:.1?}", start.elapsed());
    Ok(())
}

/// The homological length $|K|$ of the divided power $\gamma_K$.
fn level_k(k: &[u16]) -> i32 {
    k.iter().map(|&e| i32::from(e)).sum()
}
