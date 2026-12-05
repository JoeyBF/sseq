//! The $\tau$-Bockstein $d_3$ of the motivic sphere on the cocycles of `ctau_scale`.

use std::{cell::RefCell, sync::Arc, time::Instant};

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
use rustc_hash::FxHashMap;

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
        &DualOptions { in_flight: 8 },
    )?;
    std::fs::remove_dir_all(&scratch)?;
    let t_dual = begin.elapsed() - t_ext;
    eprintln!(
        "Ext(A/τ): {} towers; reduction {t_ext:.1?}, functionals {t_dual:.1?}, peak {:.1} GB",
        ext.num_towers(),
        peak_gb()
    );

    // The first-order lift on demand.
    let start = Instant::now();
    let box_n = max_n + 3;
    let max_h = max_n + 2;
    let top_t = box_n + max_h + 1;
    let sbb = SavedBackbone::read(&dir, max_h + 1, |a| top_t.min((box_n + a) / 2 + 2))?;
    let lift = KoszulLift::new_box(&sbb, max_h, top_t, box_n, Build::Bare);
    let d1_source = D1Source::new(&sbb, max_h, top_t);
    let cache: RefCell<FxHashMap<Gen, D1Terms>> = RefCell::default();
    let d1 = |g: Gen| {
        if let Some(v) = cache.borrow().get(&g) {
            return D1Terms::clone(v);
        }
        let mut v = Vec::new();
        d1_source.terms(g, false, &mut |r, g2| v.push((r, g2)));
        let v: D1Terms = v.into();
        cache.borrow_mut().insert(g, D1Terms::clone(&v));
        v
    };
    let no_constants = |_: Gen| Vec::new();
    let classical_up = d1_source.classical_up(max_h + 1, top_t / 2);
    let input = CocycleInputs {
        d1: &d1,
        constants: &no_constants,
        classical_up: &classical_up,
    };
    let engine = MotivicMilnorAlgebra::new();
    engine.compute_basis(top_t);
    eprintln!(
        "lift setup: {:.1?}, peak {:.1} GB",
        start.elapsed(),
        peak_gb()
    );

    // d_3 from (a, u) at level k to (a + 3, u + 1) at level k - 2.
    let start = Instant::now();
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(&args[3])?);
    writeln!(f, "n,s,w,e1,rank,support,sources,d2,d3,products,d1_cells")?;
    let (mut total, mut nonzero, mut sum) = (0usize, 0usize, [0usize; 4]);
    for &(a, u) in ext.keys() {
        let n = 2 * u - a;
        let Some(red) = ext.reduced(a, u) else {
            continue;
        };
        let targets = dual.towers_at(a + 3, u + 1);
        if n < 1 || red.towers.is_empty() || targets.is_empty() {
            continue;
        }
        let space = ext.space(&q, &bb, a, u);
        let tspace = ext.space(&q, &bb, a + 3, u + 1);
        // The levels each lives at, capped where a box of stem max_n would stop.
        let cap = (max_h - a).max(0) as u16;
        let alive = |birth: u16, death: u16| birth..death.min(cap + 1);
        let towers: Vec<(u16, u16)> = (0..red.towers.len())
            .map(|i| {
                let (b, len) = red.tower(i);
                (b, if len == NEVER { NEVER } else { b + len })
            })
            .collect();
        let funcs: Vec<(u16, u16)> = targets
            .iter()
            .map(|z| (tspace.level(z.psi()[0]), z.death()))
            .collect();
        let levels: std::collections::BTreeSet<u16> = towers
            .iter()
            .flat_map(|&(b, d)| alive(b, d))
            .filter(|&k| k >= 2)
            .collect();
        for k in levels {
            let xs: Vec<usize> = (0..towers.len())
                .filter(|&i| alive(towers[i].0, towers[i].1).contains(&k))
                .collect();
            let zs: Vec<usize> = (0..funcs.len())
                .filter(|&j| funcs[j].0 <= k - 2 && k - 2 < funcs[j].1)
                .collect();
            if xs.is_empty() || zs.is_empty() {
                continue;
            }
            let x_cells: Vec<Vec<Gen>> = xs
                .iter()
                .map(|&i| {
                    red.generator(i)
                        .iter()
                        .map(|&p| cell(&q, &space, a, p, k))
                        .collect()
                })
                .collect();
            let z_cells: Vec<Vec<Gen>> = zs
                .iter()
                .map(|&j| {
                    targets[j]
                        .psi()
                        .iter()
                        .filter(|&&p| tspace.level(p) <= k - 2)
                        .map(|&p| cell(&q, &tspace, a + 3, p, k - 2))
                        .collect()
                })
                .collect();
            let mut support: Vec<Gen> = x_cells.iter().flatten().copied().collect();
            support.sort_unstable();
            support.dedup();
            let mut sources: Vec<Gen> = z_cells.iter().flatten().copied().collect();
            sources.sort_unstable();
            sources.dedup();
            let (d, counts) = lift.delta1_on(&engine, &input, &support, &sources);
            let rows: Vec<FpVector> = x_cells
                .iter()
                .map(|x| {
                    let mut row = FpVector::new(TWO, zs.len());
                    for (j, z) in z_cells.iter().enumerate() {
                        let mut c = 0;
                        for g in z {
                            for g2 in &d[g] {
                                c ^= u32::from(x.contains(g2));
                            }
                        }
                        if c == 1 {
                            row.add_basis_element(j, 1);
                        }
                    }
                    row
                })
                .collect();
            let r = rank(rows);
            total += 1;
            nonzero += usize::from(r > 0);
            for i in 0..4 {
                sum[i] += counts[i];
            }
            writeln!(
                f,
                "{n},{},{u},{},{r},{},{},{},{},{},{}",
                a + k as i32,
                xs.len(),
                support.len(),
                sources.len(),
                counts[0],
                counts[1],
                counts[2],
                counts[3]
            )?;
        }
        ext.clear_spaces();
    }
    let built = lift.bases_built();
    eprintln!(
        "change of basis built in {} degrees, largest {:?}",
        built.len(),
        built.iter().max_by_key(|x| x.1)
    );
    eprintln!(
        "d_3: {total} tridegrees, {nonzero} nonzero; D_2 {} D_3 {} terms, {} products, D_1 on {} \
         cells: {:.1?}; total {:.1?}, peak {:.1} GB",
        sum[0],
        sum[1],
        sum[2],
        cache.borrow().len(),
        start.elapsed(),
        begin.elapsed(),
        peak_gb()
    );
    Ok(())
}
