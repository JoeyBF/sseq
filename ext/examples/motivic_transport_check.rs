//! Whether every $\delta_e$ on every cell is transported from $D(x \otimes 1)$.

use std::{collections::BTreeMap, time::Instant};

use ext::{
    koszul_lift::{Build, D1Source, KoszulLift},
    motivic_sphere::SavedBackbone,
    tau_lift::Gen,
};
use rustc_hash::FxHashMap;

/// The terms of `v` that occur an odd number of times, grouped by power of $\tau$ and sorted.
fn by_power(v: &[(Gen, u32)]) -> BTreeMap<u32, Vec<Gen>> {
    let mut c: FxHashMap<(Gen, u32), u8> = FxHashMap::default();
    for &x in v {
        *c.entry(x).or_default() ^= 1;
    }
    let mut out: BTreeMap<u32, Vec<Gen>> = BTreeMap::new();
    for ((g, pow), x) in c {
        if x == 1 {
            out.entry(pow).or_default().push(g);
        }
    }
    for v in out.values_mut() {
        v.sort_unstable();
    }
    out
}

/// Usage: `motivic_transport_check <save copy> <max stem>`. Prints, for each power $e$ of
/// $\tau$ and each length of $K$, how many cells have $\delta_e$ differing from the
/// transported one. `SHOW=<e>` lists the differing cells for that power.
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
    let source = D1Source::new(&bb, max_h, max_t);
    eprintln!("full box: {:.1?}", start.elapsed());
    if let Ok(max_pow) = std::env::var("ORDERS") {
        // D(x (x) 1) to every order on demand, against the full box.
        let max_pow: u32 = max_pow.parse()?;
        let d1 = |g: Gen| -> ext::koszul_lift::D1Terms {
            let mut v = Vec::new();
            source.terms(g, false, &mut |r, g2| v.push((r, g2)));
            v.into()
        };
        let (cells, differ, touched, memo) = lift.check_orders(&d1, max_n, max_pow);
        eprintln!(
            "on demand mod tau^{}: {cells} cells with K = 0, {differ} differ; {touched} cells \
             touched, {memo} D_m memoised; {:.1?}",
            max_pow + 1,
            start.elapsed()
        );
        return Ok(());
    }
    let (exact, predicted, with_q) = lift.all_orders_transported(&source);
    eprintln!("all orders and transport: {:.1?}", start.elapsed());
    eprintln!("terms of D(x (x) 1) with a Q, by power of tau: {with_q:?}");
    let show: Option<u32> = std::env::var("SHOW").ok().and_then(|v| v.parse().ok());
    let cells: std::collections::BTreeSet<Gen> =
        exact.keys().chain(predicted.keys()).copied().collect();
    // (power, |K|) -> (cells with a term at that power, cells differing there)
    let mut tally: BTreeMap<(u32, u16), (usize, usize)> = BTreeMap::new();
    let mut shown = 0;
    for g in &cells {
        let len: u16 = g.2.iter().sum();
        let e = by_power(exact.get(g).map_or(&[][..], |v| &v[..]));
        let p = by_power(predicted.get(g).map_or(&[][..], |v| &v[..]));
        let powers: std::collections::BTreeSet<u32> = e.keys().chain(p.keys()).copied().collect();
        for pow in powers {
            let (ev, pv) = (e.get(&pow), p.get(&pow));
            let t = tally.entry((pow, len)).or_default();
            t.0 += 1;
            if ev != pv {
                t.1 += 1;
                if show == Some(pow) && shown < 30 {
                    shown += 1;
                    eprintln!("  {g:?} tau^{pow}: exact {ev:?}; transported {pv:?}");
                }
            }
        }
    }
    for ((pow, len), (n, bad)) in &tally {
        println!("tau^{pow} |K|={len}: {n} cells, {bad} differ");
    }
    eprintln!("total {:.1?}", start.elapsed());
    Ok(())
}
