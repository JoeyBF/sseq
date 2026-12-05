//! The $\tau$-Bockstein $d_3$ by tridegree, from the first-order lift.

use std::{cell::RefCell, time::Instant};

use ext::{
    koszul_lift::{Build, CocycleInputs, D1Source, D1Terms, KoszulLift},
    motivic_sphere::SavedBackbone,
};
use rustc_hash::FxHashMap;

/// The resident set size in GB.
fn rss() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        })
        .map_or(0.0, |kb| kb / 1e6)
}

/// Usage: `motivic_delta1_probe <save copy> <max stem> <out csv>`. Writes `n,s,w,e1,rank` per
/// tridegree, the rank of $d_3$ out of $E_1$.
///
/// By default from the first-order lift of the whole box. With `COCYCLES=1`, at the cocycle
/// level ([`KoszulLift::d3_by_cocycles`]) with $D_1$ computed on demand, and with the cost
/// columns too. With `REFERENCE=<file>`, writes $\delta_1$ by generator to that file, or
/// compares against it if it exists.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let box_n = max_n + 3;
    let max_h = max_n + 2;
    let max_t = box_n + max_h + 1;
    let cocycles = std::env::var("COCYCLES").is_ok();
    let start = Instant::now();
    let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min((box_n + a) / 2 + 2))?;
    let build = if cocycles { Build::Gens } else { Build::Full };
    let lift = KoszulLift::new_box(&bb, max_h, max_t, box_n, build);
    eprintln!(
        "{build:?} box: {:.1?}, rss {:.2} GB",
        start.elapsed(),
        rss()
    );
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(&args[3])?);
    if cocycles {
        let t = Instant::now();
        let source = D1Source::new(&bb, max_h, max_t);
        let cache: RefCell<FxHashMap<_, D1Terms>> = RefCell::default();
        let d1 = |g| {
            if let Some(v) = cache.borrow().get(&g) {
                return D1Terms::clone(v);
            }
            let mut v = Vec::new();
            source.terms(g, false, &mut |r, g2| v.push((r, g2)));
            let v: D1Terms = v.into();
            cache.borrow_mut().insert(g, D1Terms::clone(&v));
            v
        };
        let spent = std::cell::Cell::new(std::time::Duration::ZERO);
        let constants = |g| {
            let t0 = Instant::now();
            let c = source.constants(g);
            spent.set(spent.get() + t0.elapsed());
            c
        };
        let classical_up = source.classical_up(max_h + 1, max_t / 2);
        let input = CocycleInputs {
            d1: &d1,
            constants: &constants,
            classical_up: &classical_up,
        };
        let d3 = lift.d3_by_cocycles(max_n, &input);
        writeln!(f, "n,s,w,e1,rank,support,sources,d2,d3,products,d1_cells")?;
        let mut sum = [0usize; 4];
        for ((n, s, w), e) in &d3 {
            writeln!(
                f,
                "{n},{s},{w},{},{},{},{},{},{},{},{}",
                e.e1,
                e.rank,
                e.cells[0],
                e.cells[1],
                e.counts[0],
                e.counts[1],
                e.counts[2],
                e.counts[3]
            )?;
            for i in 0..4 {
                sum[i] += e.counts[i];
            }
        }
        let cells: usize = lift
            .gens
            .iter()
            .flat_map(|b| b.values())
            .map(Vec::len)
            .sum();
        eprintln!(
            "cocycle-level d_3: {:.1?} ({:.1?} in delta_0); D_2 {} D_3 {} terms, {} products; D_1 \
             on {} of {cells} cells; total {:.1?}, rss {:.2} GB",
            t.elapsed(),
            spent.get(),
            sum[0],
            sum[1],
            sum[2],
            cache.borrow().len(),
            start.elapsed(),
            rss()
        );
        return Ok(());
    }
    if let Ok(path) = std::env::var("REFERENCE") {
        let mut lines: Vec<String> = lift
            .full_delta1()
            .iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(g, v)| format!("{g:?} -> {v:?}"))
            .collect();
        lines.sort();
        let text = lines.join("\n");
        match std::fs::read_to_string(&path) {
            Ok(old) => {
                let old: std::collections::BTreeSet<&str> = old.lines().collect();
                let new: std::collections::BTreeSet<&str> = text.lines().collect();
                eprintln!(
                    "delta_1 against {path}: {} vs {} generators, {} differ",
                    old.len(),
                    new.len(),
                    old.symmetric_difference(&new).count()
                );
            }
            Err(_) => std::fs::write(&path, text)?,
        }
        return Ok(());
    }
    let t = Instant::now();
    let pages = lift.pages();
    writeln!(f, "n,s,w,e1,rank")?;
    for ((n, s, w), (e1, rank)) in pages {
        if n <= max_n {
            writeln!(f, "{n},{s},{w},{e1},{rank}")?;
        }
    }
    eprintln!("pages {:.1?}; total {:.1?}", t.elapsed(), start.elapsed());
    Ok(())
}
