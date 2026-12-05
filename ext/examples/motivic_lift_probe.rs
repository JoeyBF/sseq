//! Times the Koszul-gauge lift on the saved backbone and checks it against classical Ext.

use std::{collections::BTreeSet, time::Instant};

use ext::{
    koszul_lift::{Build, KoszulLift},
    motivic_sphere::SavedBackbone,
    tau_lift::{Backbone, Gen},
};
use rustc_hash::FxHashMap;

/// The terms of δ as a set, with repeated terms cancelled in pairs.
fn as_set(d: &FxHashMap<Gen, Vec<(Gen, u32)>>) -> BTreeSet<(Gen, Gen, u32)> {
    let mut s = BTreeSet::new();
    for (g, v) in d {
        for &(g2, e) in v {
            let k = (*g, g2, e);
            if !s.remove(&k) {
                s.insert(k);
            }
        }
    }
    s
}

/// Usage: `motivic_lift_probe <save copy> <max_h> <max_t> <max_n>`; `LEAN=1` for the lean
/// engine, `COMPARE=1` to compare it with `all_orders`.
/// Resident memory now, in GB.
fn rss() -> f64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    let pages: f64 = s
        .split_whitespace()
        .nth(1)
        .and_then(|x| x.parse().ok())
        .unwrap_or(0.0);
    pages * 4096.0 / 1e9
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let (max_h, max_t): (i32, i32) = (args[2].parse()?, args[3].parse()?);
    let max_n: i32 = args.get(4).map_or(i32::MAX, |x| x.parse().unwrap());
    let lean = std::env::var("LEAN").is_ok();
    let start = Instant::now();
    let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min(max_n.min(1 << 20) + a + 4))?;
    eprintln!("backbone: {} terms, {:?}", bb.num_terms, start.elapsed());
    let build = if lean { Build::Lean } else { Build::Full };
    let mut lift = KoszulLift::new_box(&bb, max_h, max_t, max_n, build);
    eprintln!("lift: {:?}, rss {:.2} GB", start.elapsed(), rss());
    let compare = (lean && std::env::var("COMPARE").is_ok())
        .then(|| KoszulLift::new_box(&bb, max_h, max_t, max_n, Build::Full).all_orders());
    let delta = if lean {
        let l = lift.lean();
        eprintln!(
            "lean: {} generators, {} terms, {:?}, rss {:.2} GB",
            l.gens.len(),
            l.num_terms(),
            start.elapsed(),
            rss()
        );
        let mut out: FxHashMap<Gen, Vec<(Gen, u32)>> =
            l.gens.iter().map(|g| (*g, Vec::new())).collect();
        for (g, g2, e) in l.delta() {
            out.entry(l.gens[g as usize])
                .or_default()
                .push((l.gens[g2 as usize], e as u32));
        }
        out
    } else {
        lift.all_orders()
    };
    eprintln!("delta: {:?}", start.elapsed());
    if let Some(full) = compare {
        let lift_ids: std::collections::HashSet<Gen> = delta.keys().copied().collect();
        let (a, b) = (as_set(&delta), as_set(&full));
        eprintln!(
            "lean vs all_orders: {} vs {} terms, {} only lean, {} only all_orders",
            a.len(),
            b.len(),
            a.difference(&b).count(),
            b.difference(&a).count()
        );
        let inside = |g: &Gen| lift_ids.contains(g);
        eprintln!(
            "  of those, with both ends lifted: {}",
            b.difference(&a)
                .filter(|x| inside(&x.0) && inside(&x.1))
                .count()
        );
    }
    let mut by_e = std::collections::BTreeMap::<u32, usize>::new();
    for (_, _, e) in as_set(&delta) {
        *by_e.entry(e).or_default() += 1;
    }
    eprintln!("delta terms by tau-order: {by_e:?}");
    let mut bad = 0;
    let mut total = 0;
    for ((n, s), d) in lift.classical(&delta) {
        if n > max_n.saturating_sub(4) {
            continue;
        }
        let want = bb.num_gens(s, n + s);
        total += d;
        if d != want {
            bad += 1;
            eprintln!("({n}, {s}): lift {d}, save {want}");
        }
    }
    eprintln!(
        "classical: {total} classes, {bad} mismatches; total {:?}",
        start.elapsed()
    );
    Ok(())
}
