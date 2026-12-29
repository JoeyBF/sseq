//! Whether motivic products are read off a Lin chain map on the cells with $K = 0$ alone, through
//! the transport that gives the cochain differential on $x \otimes \gamma_K$ from $D(x \otimes 1)$.

use std::{path::PathBuf, time::Instant};

use ext::{
    ctau::pack,
    koszul_lift::{Build, D1Source, KoszulLift},
    motivic_products::{ChainMap, Ktilde},
    motivic_sphere::{SavedBackbone, TauClass, TauExt},
};
use maybe_rayon::prelude::*;
use rustc_hash::FxHashSet;

/// Usage: `transport_products <save copy> <max stem> <maps>`.
///
/// For the chain maps of `maps` classes $x$ of positive filtration, spread evenly over those of
/// stem at most a third of the range, and every class $y$ of positive filtration with $xy$ in the
/// range, compares the class of the cocycle $y \circ G$ with that of its transport: on a cell
/// $z = a \otimes \gamma_K$, each term $P(R)\, c$ of $G(a \otimes 1)$ with no $Q$ contributes the
/// cells $c \cdot \gamma_{K'}$ for the $\gamma_{K'}$ in $\chi(P(R)) \gamma_K$. Prints the pairs
/// whose classes agree, differ, or whose transport is not a cocycle.
/// The symmetric difference of two sorted lists.
fn motivic_sphere_xor(a: &[u32], b: &[u32]) -> Vec<u32> {
    let x: FxHashSet<u32> = a.iter().copied().collect();
    let y: FxHashSet<u32> = b.iter().copied().collect();
    let mut v: Vec<u32> = x.symmetric_difference(&y).copied().collect();
    v.sort_unstable();
    v
}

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
    let k = Ktilde::new(&lean, max_t, box_n - 2);
    let d1 = D1Source::new(&bb, max_h, max_t);
    eprintln!(
        "{} generators, {} classes, {:.1?}",
        lean.gens.len(),
        ext.classes.len(),
        start.elapsed()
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

    // The transported cocycle of y G on the cells of level h and degree t.
    let transported = |map: &ChainMap, y: &TauClass| -> Vec<u32> {
        let (sx, tx, _) = map.degree;
        let rep: FxHashSet<u32> = y.rep.iter().copied().collect();
        let mut out: Vec<u32> = k
            .cells(sx + y.h, tx + y.t, tx + y.t)
            .filter(|&z| {
                let g = lean.gens[z as usize];
                let level = y.h - (k.level[z as usize] - g.0);
                let Some(values) = map.levels.get(level.max(0) as usize) else {
                    return false;
                };
                if level < 0 {
                    return false;
                }
                let Some(&z0) = lean.id.get(&(g.0, g.1, Default::default())) else {
                    return false;
                };
                let Some(value) = values.get(&z0) else {
                    return false;
                };
                let mut odd = false;
                for &(c, b) in value {
                    let bd = lean.deg[z0 as usize] - tx - lean.deg[c as usize];
                    let m = k.ac.basis_element(bd, b);
                    if m.q_part != 0 {
                        continue;
                    }
                    let r = pack(m.p_part.iter().map(|e| e as u32));
                    let gc = lean.gens[c as usize];
                    for k2 in d1.act(r, g.2).iter() {
                        let mut kk = gc.2;
                        let mut disjoint = true;
                        for j in 0..kk.len() {
                            disjoint &= kk[j] & k2[j] == 0;
                            kk[j] += k2[j];
                        }
                        if !disjoint {
                            continue;
                        }
                        if let Some(&c2) = lean.id.get(&(gc.0, gc.1, kk)) {
                            odd ^= rep.contains(&c2);
                        }
                    }
                }
                odd
            })
            .collect();
        out.sort_unstable();
        out
    };

    let tallies: Vec<[usize; 9]> = chosen
        .as_slice()
        .into_maybe_par_iter()
        .map(|x| {
            let mut map = k.chain_map(&x.rep, (x.h, x.t, x.w));
            k.extend(&mut map, (max_n - x.n(), max_h - x.h));
            // agree, differ, transport not a cocycle, same cochain
            let mut t = [0usize; 9];
            for y in &positive {
                if x.n() + y.n() > max_n - 2 || (y.h as usize) >= map.levels.len() {
                    continue;
                }
                let w = x.w + y.w;
                let direct = k.product(&map, &y.rep, y.h, y.t);
                let moved = transported(&map, y);
                t[3] += usize::from(direct == moved);
                let a = ext.classify(&direct, w);
                match ext.classify(&moved, w) {
                    None => t[2] += 1,
                    Some(b) if Some(&b) == a.as_ref() => t[0] += 1,
                    Some(_) => {
                        t[1] += 1;
                        // The least power of tau in the difference, and whether every term of
                        // it is on a tau-torsion generator.
                        let diff = motivic_sphere_xor(&direct, &moved);
                        let d = ext.classify(&diff, w).unwrap_or_default();
                        let least = d.iter().map(|&(_, p)| p).min().unwrap_or(0) as usize;
                        t[4 + least.min(3)] += 1;
                        let torsion = d
                            .iter()
                            .all(|&(g, _)| ext.classes[g as usize].order.is_some());
                        t[8] += usize::from(torsion);
                    }
                }
            }
            t
        })
        .collect();
    let mut total = [0usize; 9];
    for t in &tallies {
        for i in 0..9 {
            total[i] += t[i];
        }
    }
    println!(
        "{} maps; pairs: {} classes agree, {} differ, {} transports not a cocycle; {} identical \
         cochains",
        chosen.len(),
        total[0],
        total[1],
        total[2],
        total[3]
    );
    println!(
        "differences by least power of tau 0, 1, 2, 3+: {:?}; all on tau-torsion generators: {}",
        &total[4..8],
        total[8]
    );
    eprintln!("total {:.1?}", start.elapsed());
    Ok(())
}
