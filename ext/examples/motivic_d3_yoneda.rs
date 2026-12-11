//! Whether $d_3$ is determined by its value on Chow degree two, through the coproduct.

use std::time::Instant;

use ext::{
    koszul_lift::{Build, D1Source, KoszulLift},
    motivic_sphere::SavedBackbone,
    tau_lift::Gen,
};
use rustc_hash::FxHashMap;

/// $\binom{a + b}{a}$ mod 2.
fn binom2(a: u16, b: u16) -> bool {
    a & b == 0
}

/// $\delta_1$ predicted from its value on the generators with $K = 0$: on $(a, x, K)$, the
/// targets $(a - 3, x', K + K_2)$ of the $(a - 3, x', K_2)$ in $\delta_1(a, x, 0)$, each counted
/// $\binom{K + K_2}{K}$ times when `divided`, once otherwise.
fn predicted(exact: &FxHashMap<Gen, Vec<Gen>>, divided: bool) -> FxHashMap<Gen, Vec<Gen>> {
    exact
        .keys()
        .map(|&g| {
            let base: Gen = (g.0, g.1, Default::default());
            let mut c: FxHashMap<Gen, u8> = FxHashMap::default();
            for &(a2, x2, k2) in exact.get(&base).into_iter().flatten() {
                let mut k = g.2;
                let mut odd = true;
                for j in 0..k.len() {
                    odd &= !divided || binom2(g.2[j], k2[j]);
                    k[j] += k2[j];
                }
                if odd {
                    *c.entry((a2, x2, k)).or_default() ^= 1;
                }
            }
            let mut v: Vec<Gen> = c
                .into_iter()
                .filter(|&(_, x)| x == 1)
                .map(|(g2, _)| g2)
                .collect();
            v.sort_unstable();
            (g, v)
        })
        .collect()
}

/// Usage: `motivic_d3_yoneda <save copy> <max stem> <out prefix>`. Writes `n,s,w,e1,rank` for the
/// exact $\delta_1$ and the two predictions to `<prefix>_{exact,divided,plain}.csv`, and counts
/// the generators where each prediction differs from $\delta_1$.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let box_n = max_n + 3;
    let max_h = max_n + 2;
    let max_t = box_n + max_h + 1;
    let start = Instant::now();
    let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min((box_n + a) / 2 + 2))?;
    let lift = KoszulLift::new_box(&bb, max_h, max_t, box_n, Build::Full);
    eprintln!("full box: {:.1?}", start.elapsed());
    let exact = lift.full_delta1();
    let source = D1Source::new(&bb, max_h, max_t);
    let twisted: FxHashMap<Gen, Vec<Gen>> = exact
        .keys()
        .map(|&g| (g, lift.predicted_delta1(&source, g)))
        .collect();
    // What the prediction reads: D_3 on the cells with K = 0 only, against D_3 on all of them.
    let (mut base, mut base_terms, mut base_max, mut all_terms) = (0usize, 0usize, 0usize, 0usize);
    for g in exact.keys() {
        let n = lift.d3_size(g);
        all_terms += n;
        if g.2.iter().all(|&e| e == 0) {
            base += 1;
            base_terms += n;
            base_max = base_max.max(n);
        }
    }
    eprintln!(
        "D_3 on {} cells: {all_terms} terms; on the {base} with K = 0: {base_terms} terms, largest \
         {base_max}",
        exact.len()
    );
    // Theta_2 as a cocycle P_3 -> Gamma^2: the gamma_L with iota (x) gamma_L in delta_1(x (x) 1).
    if std::env::var("THETA").is_ok() {
        let mut keys: Vec<&Gen> = exact
            .keys()
            .filter(|g| g.0 == 3 && g.2.iter().all(|&e| e == 0))
            .collect();
        keys.sort_unstable();
        for g in keys {
            let ls: Vec<Vec<u16>> = exact[g]
                .iter()
                .filter(|g2| g2.0 == 0)
                .map(|g2| {
                    let last = g2.2.iter().rposition(|&e| e > 0).map_or(0, |i| i + 1);
                    g2.2[..last].to_vec()
                })
                .collect();
            if !ls.is_empty() {
                eprintln!(
                    "  Theta_2 on P_3 generator (t = {}, #{}): {ls:?}",
                    g.1.0, g.1.1
                );
            }
        }
    }
    use std::io::Write;
    for (name, delta1) in [
        ("exact", None),
        ("divided", Some(predicted(&exact, true))),
        ("plain", Some(predicted(&exact, false))),
        ("twisted", Some(twisted)),
    ] {
        if let Some(d) = &delta1 {
            // Differences by the length of K on the source.
            let mut by_len: std::collections::BTreeMap<usize, (usize, usize)> = Default::default();
            for (g, v) in &exact {
                let len: usize = g.2.iter().map(|&e| e as usize).sum();
                let e = by_len.entry(len).or_default();
                e.0 += 1;
                if d.get(g) != Some(v) {
                    e.1 += 1;
                }
            }
            eprintln!(
                "{name}: generators differing from delta_1 by |K| (total, differ): {by_len:?}"
            );
            if let Ok(max_len) = std::env::var("SHOW") {
                let max_len: usize = max_len.parse()?;
                let mut keys: Vec<&Gen> = exact.keys().collect();
                keys.sort_unstable();
                for g in keys {
                    let len: usize = g.2.iter().map(|&e| e as usize).sum();
                    let v = &exact[g];
                    let p = d.get(g).cloned().unwrap_or_default();
                    if len <= max_len && &p != v {
                        let only = |a: &[Gen], b: &[Gen]| -> Vec<Gen> {
                            a.iter().filter(|x| !b.contains(x)).copied().collect()
                        };
                        eprintln!(
                            "  {g:?}: exact only {:?}; predicted only {:?}",
                            only(v, &p),
                            only(&p, v)
                        );
                    }
                }
            }
        }
        let pages = lift.pages_with(delta1.as_ref());
        let mut f =
            std::io::BufWriter::new(std::fs::File::create(format!("{}_{name}.csv", args[3]))?);
        writeln!(f, "n,s,w,e1,rank")?;
        for ((n, s, w), (e1, rank)) in pages {
            if n <= max_n {
                writeln!(f, "{n},{s},{w},{e1},{rank}")?;
            }
        }
    }
    eprintln!("total {:.1?}", start.elapsed());
    Ok(())
}
