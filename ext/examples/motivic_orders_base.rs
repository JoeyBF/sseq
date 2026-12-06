//! The lifted differential to every order on the classical generators, timed by stem.

use std::time::Instant;

use ext::{
    koszul_lift::{Build, D1Source, D1Terms, KoszulLift, Orders, gen_degree},
    motivic_sphere::SavedBackbone,
    tau_lift::{Backbone, Gen},
};

/// Resident memory now, in GB.
fn rss_gb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    let pages: f64 = s
        .split_whitespace()
        .nth(1)
        .and_then(|x| x.parse().ok())
        .unwrap_or(0.0);
    pages * 4096.0 / 1e9
}

/// Usage: `motivic_orders_base <save copy> <max stem> <max power>`. Computes $D(x \otimes 1)$
/// modulo $\tau^{\text{max power} + 1}$ for every classical generator $x$ of motivic stem at most
/// `max stem`, in order of stem, and prints the time, the cells touched and the memory every
/// ten stems.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let max_pow: u32 = args[3].parse()?;
    let start = Instant::now();
    let box_n = max_n + 3;
    let max_h = max_n + 2;
    let top_t = box_n + max_h + 1;
    let sbb = SavedBackbone::read(&dir, max_h + 1, |a| top_t.min((box_n + a) / 2 + 2))?;
    let lift = KoszulLift::new_box(&sbb, max_h, top_t, box_n, Build::Bare);
    let source = D1Source::new(&sbb, max_h, top_t);
    eprintln!("setup: {:.1?}", start.elapsed());
    let d1 = |g: Gen| -> D1Terms {
        let mut v = Vec::new();
        source.terms(g, false, &mut |r, g2| v.push((r, g2)));
        v.into()
    };
    let mut gens: Vec<Gen> = Vec::new();
    for a in 0..=max_h {
        for t in 0..=top_t / 2 {
            for z in 0..sbb.num_gens(a, t) as u32 {
                let g: Gen = (a, (t, z), Default::default());
                if gen_degree(&g) - a <= max_n {
                    gens.push(g);
                }
            }
        }
    }
    gens.sort_by_key(|g| (gen_degree(g) - g.0, g.0, *g));
    let orders = Orders::new(&lift, &d1, max_pow);
    let begin = Instant::now();
    if std::env::var("ORDERS_PAR").is_ok() {
        // Every generator at once, sharing the memo between threads.
        use maybe_rayon::prelude::*;
        let terms: usize = gens
            .clone()
            .into_maybe_par_iter()
            .map(|g| {
                orders
                    .total(g)
                    .values()
                    .map(|c| c.values().map(|v| v.iter_nonzero().count()).sum::<usize>())
                    .sum::<usize>()
            })
            .sum();
        eprintln!(
            "done: {} generators, {:.1?}, {} cells touched, {} D_m memoised, {terms} terms, rss \
             {:.1} GB",
            gens.len(),
            begin.elapsed(),
            orders.touched.len(),
            orders.memo_len(),
            rss_gb()
        );
        return Ok(());
    }
    let (mut terms, mut next) = (0usize, 10);
    for g in &gens {
        let n = gen_degree(g) - g.0;
        while n >= next {
            eprintln!(
                "stem {next}: {:.1?}, {} cells touched, {} D_m memoised, {terms} terms, rss {:.1} GB",
                begin.elapsed(),
                orders.touched.len(),
                orders.memo_len(),
                rss_gb()
            );
            next += 10;
        }
        terms += orders
            .total(*g)
            .values()
            .map(|c| c.values().map(|v| v.iter_nonzero().count()).sum::<usize>())
            .sum::<usize>();
    }
    eprintln!(
        "done: {} generators, {:.1?}, {} cells touched, {} D_m memoised, {terms} terms, rss {:.1} GB",
        gens.len(),
        begin.elapsed(),
        orders.touched.len(),
        orders.memo_len(),
        rss_gb()
    );
    Ok(())
}
