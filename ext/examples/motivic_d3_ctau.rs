//! The $\tau$-Bockstein $d_3$ of the motivic sphere on the cocycles of `ctau_scale`.

use std::{sync::Arc, time::Instant};

use algebra::{MilnorAlgebra, MotivicMilnorAlgebra};
use ext::{
    ctau::{OpTable, QAlgebra, QMono as CtauMono},
    ctau_dual::{DualOptions, Maps},
    ctau_scale::{
        BackboneSource, Complex, NEVER, OpTables, ScaledExt, Space, StreamedBackbone,
        needed_operations,
    },
    koszul_lift::{Build, CocycleInputs, D1Source, D1Terms, KoszulLift},
    motivic_sphere::SavedBackbone,
    save::ZarrSaveStore,
    tau_lift::Gen,
};
use fp::{prime::TWO, vector::FpVector};

/// The peak resident memory so far, in GB.
fn peak_gb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        })
        .map_or(0.0, |kb| kb / 1e6)
}

/// The resident memory now, in GB.
fn rss_gb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        })
        .map_or(0.0, |kb| kb / 1e6)
}

/// The shifts of `h_1, ..., h_4` and the Hopf cell actions, as `ctau_scale` builds its tables.
const SHIFTS: [u128; 10] = [1, 2, 3, 4, 5, 6, 8, 9, 10, 12];

/// The cell of the cochain at `pos` of `space` (filtration `a`) read in polynomial degree `k`:
/// its monomial padded with $q_0^{k - |m|}$.
fn cell(q: &QAlgebra, space: &Space, a: i32, pos: u32, k: u16) -> Gen {
    let (_, t, i, m, level): (usize, u16, u32, CtauMono, u16) = space.decode(q, pos);
    let mut g: Gen = (a, (t as i32, i), Default::default());
    g.2[0] = k - level;
    for (j, &e) in m.iter().enumerate() {
        g.2[j + 1] = e;
    }
    g
}

/// The inverse over $\mathbb{F}_2$ of a square matrix given by its rows, if it is invertible.
fn invert(m: &[Vec<bool>]) -> Option<Vec<Vec<bool>>> {
    let n = m.len();
    let mut a: Vec<Vec<bool>> = m
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let mut row = r.clone();
            row.extend((0..n).map(|j| j == i));
            row
        })
        .collect();
    for c in 0..n {
        let p = (c..n).find(|&r| a[r][c])?;
        a.swap(c, p);
        for r in 0..n {
            if r != c && a[r][c] {
                let pivot = a[c].clone();
                for (x, y) in a[r].iter_mut().zip(pivot) {
                    *x ^= y;
                }
            }
        }
    }
    Some(a.into_iter().map(|r| r[n..].to_vec()).collect())
}

/// The rank of a set of rows over $\mathbb{F}_2$.
fn rank(rows: Vec<FpVector>) -> usize {
    let mut pivots: Vec<(usize, FpVector)> = Vec::new();
    for mut v in rows {
        for (p, r) in &pivots {
            if v.entry(*p) == 1 {
                v.add(r, 1);
            }
        }
        if let Some((p, _)) = v.first_nonzero() {
            pivots.push((p, v));
        }
    }
    pivots.len()
}

/// Usage: `motivic_d3_ctau <save copy> <max stem> <out csv>`. Writes `n,s,w,e1,rank` and the
/// cost columns per tridegree with $E_1 \neq 0$ and a target.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let begin = Instant::now();

    // Ext of A_C/τ: the towers and their cocycles, then the functionals dual to them.
    let store = ZarrSaveStore::create(&dir)?;
    let algebra = Arc::new(MilnorAlgebra::new(TWO, false));
    let ops = OpTable::new(Arc::clone(&algebra));
    let (max_a, max_t) = ScaledExt::backbone_range(max_n);
    let bb = StreamedBackbone::read(&store, &algebra, &ops, max_a, &max_t)?;
    let q_degree = max_n / 2 + 2;
    let mut q = QAlgebra::new(q_degree, q_degree as u32);
    q.set_memo_limit(1 << 31);
    let tables = OpTables::new(
        &q,
        Some(&needed_operations(
            bb.operations(ScaledExt::reach(max_n)),
            &SHIFTS,
        )),
        q_degree,
    );
    q.clear_memo();
    let ext = ScaledExt::new(&q, &bb, &tables, Complex::sphere(), max_n);
    q.clear_memo();
    let t_ext = begin.elapsed();
    let source = BackboneSource::open(&store, &algebra, &ops, max_a, &max_t, None)?;
    let scratch = std::env::temp_dir().join(format!("motivic_d3_ctau_{}", std::process::id()));
    std::fs::create_dir_all(&scratch)?;
    let (dual, _) = ext::ctau_dual::export(
        &q,
        &source,
        &tables,
        &Complex::sphere(),
        max_n,
        &Maps::Products,
        &|_| true,
        &scratch,
        &DualOptions {
            in_flight: 8,
            products: Vec::new(),
            max_h: 4,
        },
    )?;
    std::fs::remove_dir_all(&scratch)?;
    let t_dual = begin.elapsed() - t_ext;
    eprintln!(
        "Ext(A/τ): {} towers; reduction {t_ext:.1?}, functionals {t_dual:.1?}, peak {:.1} GB",
        ext.num_towers(),
        peak_gb()
    );
    // With PSI_STATS=<file>, the supports of the towers instead of d_3, as
    // `side,a,u,i,birth,end,len,generators`: side `z` for the functional of tower i (its
    // coordinates at every level, end its death), `x` for its cocycle (end its birth plus its
    // length); generators are the classical generators `t:i` under the support, `;`-separated.
    if let Ok(path) = std::env::var("PSI_STATS") {
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        use std::io::Write;
        writeln!(w, "side,a,u,i,birth,end,len,generators")?;
        let gens = |space: &Space, ps: &mut dyn Iterator<Item = u32>| -> (usize, String) {
            let mut n = 0;
            let mut g: Vec<(u16, u32)> = ps
                .inspect(|_| n += 1)
                .map(|p| {
                    let (_, t, i, _, _) = space.decode(&q, p);
                    (t, i)
                })
                .collect();
            g.sort_unstable();
            g.dedup();
            let s: Vec<String> = g.iter().map(|(t, i)| format!("{t}:{i}")).collect();
            (n, s.join(";"))
        };
        for &(a, u) in ext.keys() {
            let space = ext.space(&q, &bb, a, u);
            if let Some(red) = ext.reduced(a, u) {
                for i in 0..red.towers.len() {
                    let (b, len) = red.tower(i);
                    let (n, g) = gens(&space, &mut red.generator(i).iter().copied());
                    writeln!(w, "x,{a},{u},{i},{b},{},{n},{g}", b as u32 + len as u32)?;
                }
            }
            for (j, z) in dual.towers_at(a, u).iter().enumerate() {
                let (n, g) = gens(&space, &mut z.psi().iter().copied());
                let birth = space.level(z.psi()[0]);
                writeln!(w, "z,{a},{u},{j},{birth},{},{n},{g}", z.death())?;
            }
        }
        return Ok(());
    }

    // The first-order lift on demand.
    let start = Instant::now();
    let box_n = max_n + 3;
    let max_h = max_n + 2;
    let top_t = box_n + max_h + 1;
    let sbb = SavedBackbone::read(&dir, max_h + 1, |a| top_t.min((box_n + a) / 2 + 2))?;
    eprintln!("  backbone read: {:.1?}", start.elapsed());
    let lift = KoszulLift::new_box(&sbb, max_h, top_t, box_n, Build::Bare);
    eprintln!("  box: {:.1?}", start.elapsed());
    let d1_source = D1Source::new(&sbb, max_h, top_t);
    eprintln!("  D1Source: {:.1?}", start.elapsed());
    let cache: dashmap::DashMap<Gen, D1Terms> = Default::default();
    // D_1 is recomputed on each read unless D1_CACHE=all (kept for the whole run) or
    // D1_CACHE=key (kept for one (a, u)): the lift memoises D_2 per cell, so each D_1 is read a
    // few times, while keeping them all holds the D_1 of every cell any key touched.
    let cache_mode = std::env::var("D1_CACHE").unwrap_or_default();
    let no_cache = cache_mode != "all" && cache_mode != "key";
    let d1 = |g: Gen| {
        if no_cache {
            let mut v = Vec::new();
            d1_source.terms(g, false, &mut |r, g2| v.push((r, g2)));
            return D1Terms::from(v);
        }
        if let Some(v) = cache.get(&g) {
            return D1Terms::clone(&v);
        }
        let mut v = Vec::new();
        d1_source.terms(g, false, &mut |r, g2| v.push((r, g2)));
        let v: D1Terms = v.into();
        cache.insert(g, D1Terms::clone(&v));
        v
    };
    let no_constants = |_: Gen| Vec::new();
    let classical_up = d1_source.classical_up(max_h + 1, top_t / 2);
    eprintln!("  classical_up: {:.1?}", start.elapsed());
    let input = CocycleInputs {
        d1: &d1,
        constants: &no_constants,
        classical_up: &classical_up,
    };
    let per_key_cache = std::env::var("D1_CACHE").is_ok_and(|v| v == "key");
    // With D3_TWISTED=1, delta_1 on every cell comes from D_3 on the cells with K = 0
    // (KoszulLift::delta1_twisted), computed once per classical generator.
    let twisted = std::env::var("D3_TWISTED").is_ok_and(|v| v == "1");
    let bases: dashmap::DashMap<Gen, Arc<rustc_hash::FxHashMap<Gen, FpVector>>> =
        Default::default();
    let engine = MotivicMilnorAlgebra::new();
    engine.compute_basis(top_t);
    eprintln!(
        "lift setup: {:.1?}, peak {:.1} GB",
        start.elapsed(),
        peak_gb()
    );

    // d_3 from (a, u) at level k to (a + 3, u + 1) at level k - 2. It is h_0-linear, and a
    // functional pairs with a cocycle the same way at every level where both are alive, so it
    // is computed once per tower, at its birth level b against the functionals alive at b - 2;
    // a functional born later pairs to zero with it. A tower born below level 2 has d_3 = 0.
    let start = Instant::now();
    use maybe_rayon::prelude::*;
    use std::io::Write;
    // ONLY=a,u restricts to one filtration and weight, for profiling.
    let only: Option<(i32, i32)> = std::env::var("ONLY").ok().and_then(|v| {
        let (a, u) = v.split_once(',')?;
        Some((a.parse().ok()?, u.parse().ok()?))
    });
    // D3_STEMS=lo..hi restricts to the keys of stems lo to hi, for profiling.
    let stems: Option<(i32, i32)> = std::env::var("D3_STEMS").ok().and_then(|v| {
        let (lo, hi) = v.split_once("..")?;
        Some((lo.parse().ok()?, hi.parse().ok()?))
    });
    let keys: Vec<(i32, i32)> = ext
        .keys()
        .iter()
        .copied()
        .filter(|k| only.is_none_or(|o| o == *k))
        .filter(|&(a, u)| stems.is_none_or(|(lo, hi)| (lo..=hi).contains(&(2 * u - a))))
        .collect();
    // D3_KEY_LOG=1 logs each key's time and the resident memory after it.
    let key_log = std::env::var("D3_KEY_LOG").is_ok_and(|v| v == "1");
    let reported = std::sync::atomic::AtomicI32::new(0);
    // With DELTA_OUT=<file>, d_3 itself as `a,u,i,k,j`: tower i of (a, u) at level k to tower j
    // of (a + 3, u + 1) at level k - 2.
    // Written to <file>.partial and renamed when complete, so that a run that dies leaves no
    // file a later run could read as all of d_3.
    let delta_path = std::env::var("DELTA_OUT").ok();
    let delta_out = match &delta_path {
        Some(p) => Some(std::sync::Mutex::new(std::io::BufWriter::new(
            std::fs::File::create(format!("{p}.partial"))?,
        ))),
        None => None,
    };
    let per_key: Vec<(String, [usize; 6])> = keys
        .into_maybe_par_iter()
        .map(|(a, u)| {
            let key_start = Instant::now();
            let result = (|| {
                let mut out = String::new();
                let mut delta_rows = String::new();
                let mut stats = [0usize; 6];
                let n = 2 * u - a;
                if n % 10 == 0 && reported.fetch_max(n, std::sync::atomic::Ordering::Relaxed) < n {
                    eprintln!(
                        "d_3: stem {n} after {:.1?}, rss {:.1} GB",
                        start.elapsed(),
                        rss_gb()
                    );
                }
                let Some(red) = ext.reduced(a, u) else {
                    return (out, stats);
                };
                let targets = dual.towers_at(a + 3, u + 1);
                if n < 1 || red.towers.is_empty() || targets.is_empty() {
                    return (out, stats);
                }
                // With D1_CACHE=key, D_1 is cached for this (a, u) only, which bounds the memory by
                // the largest of them at the price of recomputing what neighbours share.
                let local: dashmap::DashMap<Gen, D1Terms> = Default::default();
                let d1_local = |g: Gen| {
                    if let Some(v) = local.get(&g) {
                        return D1Terms::clone(&v);
                    }
                    let mut v = Vec::new();
                    d1_source.terms(g, false, &mut |r, g2| v.push((r, g2)));
                    let v: D1Terms = v.into();
                    local.insert(g, D1Terms::clone(&v));
                    v
                };
                let input_local = CocycleInputs {
                    d1: &d1_local,
                    constants: &no_constants,
                    classical_up: &classical_up,
                };
                let input = if per_key_cache { &input_local } else { &input };
                let space = ext.build_space(&q, &bb, a, u);
                let tspace = ext.build_space(&q, &bb, a + 3, u + 1);
                // The levels each lives at, capped where a box of stem max_n would stop.
                let cap = (max_h - a).max(0) as u16;
                let towers: Vec<(u16, u16)> = (0..red.towers.len())
                    .map(|i| {
                        let (b, len) = red.tower(i);
                        (
                            b,
                            if len == NEVER {
                                NEVER
                            } else {
                                b.saturating_add(len)
                            }
                            .min(cap + 1),
                        )
                    })
                    .collect();
                let funcs: Vec<(u16, u16)> = targets
                    .iter()
                    .map(|z| (tspace.level(z.psi()[0]), z.death()))
                    .collect();
                let alive_f = |j: usize, k: u16| funcs[j].0 <= k && k < funcs[j].1;
                // The functionals each tower's d_3 pairs to 1 with, at its birth level.
                let mut coef: Vec<Vec<usize>> = vec![Vec::new(); towers.len()];
                let births: std::collections::BTreeSet<u16> = towers
                    .iter()
                    .filter(|&&(b, d)| b >= 2 && b < d)
                    .map(|&(b, _)| b)
                    .collect();
                for b in births {
                    let xs: Vec<usize> = (0..towers.len()).filter(|&i| towers[i].0 == b).collect();
                    let zs: Vec<usize> = (0..funcs.len()).filter(|&j| alive_f(j, b - 2)).collect();
                    if zs.is_empty() {
                        continue;
                    }
                    let x_cells: Vec<Vec<Gen>> = xs
                        .iter()
                        .map(|&i| {
                            red.generator(i)
                                .iter()
                                .map(|&p| cell(&q, &space, a, p, b))
                                .collect()
                        })
                        .collect();
                    let z_cells: Vec<Vec<Gen>> = zs
                        .iter()
                        .map(|&j| {
                            targets[j]
                                .psi()
                                .iter()
                                .filter(|&&p| tspace.level(p) <= b - 2)
                                .map(|&p| cell(&q, &tspace, a + 3, p, b - 2))
                                .collect()
                        })
                        .collect();
                    let mut support: Vec<Gen> = x_cells.iter().flatten().copied().collect();
                    support.sort_unstable();
                    support.dedup();
                    let mut sources: Vec<Gen> = z_cells.iter().flatten().copied().collect();
                    sources.sort_unstable();
                    sources.dedup();
                    let (d, counts) = if twisted {
                        let zero = |g: &Gen| -> Gen { (g.0, g.1, Default::default()) };
                        let mut missing: Vec<Gen> = sources
                            .iter()
                            .map(zero)
                            .filter(|b| !bases.contains_key(b))
                            .collect();
                        missing.sort_unstable();
                        missing.dedup();
                        let mut products = 0;
                        if !missing.is_empty() {
                            let (made, p) = lift.d3_bases(&engine, input, &missing);
                            products = p;
                            for (b, e) in made {
                                bases.insert(b, Arc::new(e));
                            }
                        }
                        let support: rustc_hash::FxHashSet<Gen> = support.iter().copied().collect();
                        let mut terms = 0;
                        let d: rustc_hash::FxHashMap<Gen, Vec<Gen>> = sources
                            .iter()
                            .map(|&g| {
                                let base = Arc::clone(&bases.get(&zero(&g)).unwrap());
                                terms += base.len();
                                let v: Vec<Gen> = lift
                                    .delta1_twisted(&d1_source, &base, g)
                                    .into_iter()
                                    .filter(|g2| support.contains(g2))
                                    .collect();
                                (g, v)
                            })
                            .collect();
                        (d, [0, terms, products, missing.len()])
                    } else {
                        lift.delta1_on(&engine, input, &support, &sources)
                    };
                    for (xi, x) in xs.iter().zip(&x_cells) {
                        for (zj, z) in zs.iter().zip(&z_cells) {
                            let mut c = 0;
                            for g in z {
                                for g2 in &d[g] {
                                    c ^= u32::from(x.contains(g2));
                                }
                            }
                            if c == 1 {
                                coef[*xi].push(*zj);
                            }
                        }
                    }
                    stats[0] += 1;
                    for i in 0..4 {
                        stats[i + 2] += counts[i];
                    }
                    stats[1] = stats[1].max(counts[2]);
                }
                // d_3 of each element, by h_0-linearity from its tower's generator: tower i at
                // level k to the towers j of (a + 3, u + 1) at level k - 2.
                if delta_out.is_some() {
                    // The functionals at a level are dual to the towers there only up to a
                    // unitriangular change of basis (one can see a lower-born tower's h_0-multiple), so
                    // the values of the functionals are turned into tower coordinates by the inverse
                    // of their matrix on the tower generators. Each functional is that of the tower
                    // whose reduced column has its own position as pivot.
                    let tred = ext
                        .reduced(a + 3, u + 1)
                        .expect("functionals without towers");
                    let tower: Vec<usize> = targets
                        .iter()
                        .map(|z| {
                            let c = tred.echelon.pivot_column(z.psi()[0] as usize)?;
                            Some(tred.tower_of(c)? as usize)
                        })
                        .collect::<Option<_>>()
                        .expect("a functional without a tower");
                    let gens: Vec<rustc_hash::FxHashSet<u32>> = (0..tred.towers.len())
                        .map(|t| tred.generator(t).iter().copied().collect())
                        .collect();
                    let mut by_level: rustc_hash::FxHashMap<u16, (Vec<usize>, Vec<Vec<bool>>)> =
                        Default::default();
                    for (i, &(b, d)) in towers.iter().enumerate() {
                        for k in b.max(2)..d {
                            let l = k - 2;
                            let (js, inv) = by_level.entry(l).or_insert_with(|| {
                                let js: Vec<usize> =
                                    (0..funcs.len()).filter(|&j| alive_f(j, l)).collect();
                                let m: Vec<Vec<bool>> = js
                                    .iter()
                                    .map(|&j| {
                                        js.iter()
                                            .map(|&j2| {
                                                targets[j]
                                                    .psi()
                                                    .iter()
                                                    .filter(|p| gens[tower[j2]].contains(p))
                                                    .count()
                                                    % 2
                                                    == 1
                                            })
                                            .collect()
                                    })
                                    .collect();
                                (js, invert(&m).expect("functionals not dual to the towers"))
                            });
                            // f: the values of the functionals alive at l on d_3 of the element.
                            let f: Vec<bool> = js.iter().map(|j| coef[i].contains(j)).collect();
                            for (c, row) in inv.iter().enumerate() {
                                let bit = row.iter().zip(&f).filter(|&(&r, &v)| r && v).count() % 2;
                                if bit == 1 {
                                    let t = tower[js[c]];
                                    delta_rows.push_str(&format!("{a},{u},{i},{k},{t}\n"));
                                }
                            }
                        }
                    }
                }
                // The rank at each level, from the tower structure.
                let levels: std::collections::BTreeSet<u16> = towers
                    .iter()
                    .flat_map(|&(b, d)| b..d)
                    .filter(|&k| k >= 2)
                    .collect();
                for k in levels {
                    let xs: Vec<usize> = (0..towers.len())
                        .filter(|&i| towers[i].0 <= k && k < towers[i].1)
                        .collect();
                    let zs: Vec<usize> = (0..funcs.len()).filter(|&j| alive_f(j, k - 2)).collect();
                    if xs.is_empty() || zs.is_empty() {
                        continue;
                    }
                    let rows: Vec<FpVector> = xs
                        .iter()
                        .map(|&i| {
                            let mut row = FpVector::new(TWO, zs.len());
                            for (c, &j) in zs.iter().enumerate() {
                                if coef[i].contains(&j) {
                                    row.add_basis_element(c, 1);
                                }
                            }
                            row
                        })
                        .collect();
                    let r = rank(rows);
                    out.push_str(&format!("{n},{},{u},{},{r}\n", a + k as i32, xs.len()));
                }
                if let Some(f) = &delta_out {
                    f.lock()
                        .unwrap()
                        .write_all(delta_rows.as_bytes())
                        .expect("writing DELTA_OUT");
                }
                (out, stats)
            })();
            if key_log {
                eprintln!(
                    "key ({a}, {u}) stem {}: {:.1?}, rss {:.1} GB, peak {:.1} GB",
                    2 * u - a,
                    key_start.elapsed(),
                    rss_gb(),
                    peak_gb()
                );
            }
            result
        })
        .collect();
    if let (Some(f), Some(p)) = (delta_out, &delta_path) {
        f.into_inner()
            .expect("DELTA_OUT lock")
            .into_inner()
            .map_err(|e| e.into_error())?
            .sync_all()?;
        std::fs::rename(format!("{p}.partial"), p)?;
    }
    ext.clear_spaces();
    let mut f = std::io::BufWriter::new(std::fs::File::create(&args[3])?);
    writeln!(f, "n,s,w,e1,rank")?;
    let mut sum = [0usize; 6];
    for (rows, stats) in &per_key {
        f.write_all(rows.as_bytes())?;
        for i in 0..6 {
            sum[i] = if i == 1 {
                sum[i].max(stats[i])
            } else {
                sum[i] + stats[i]
            };
        }
    }
    let (total, nonzero) = per_key
        .iter()
        .flat_map(|(rows, _)| rows.lines())
        .fold((0, 0), |(t, z), l| {
            (t + 1, z + usize::from(!l.ends_with(",0")))
        });
    let built = lift.bases_built();
    eprintln!(
        "change of basis built in {} degrees, largest {:?}",
        built.len(),
        built.iter().max_by_key(|x| x.1)
    );
    eprintln!(
        "d_3: {total} tridegrees, {nonzero} nonzero; {} lifts (largest {} products); D_2 {} D_3 \
         {} terms, {} products, D_1 on {} cells: {:.1?}; total {:.1?}, peak {:.1} GB",
        sum[0],
        sum[1],
        sum[2],
        sum[3],
        sum[4],
        cache.len(),
        start.elapsed(),
        begin.elapsed(),
        peak_gb()
    );
    Ok(())
}
