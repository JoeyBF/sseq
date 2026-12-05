//! The $\tau$-Bockstein $d_3$ from the first-order lift, by tridegree.

use std::time::Instant;

use ext::{
    koszul_lift::{Build, KoszulLift},
    motivic_sphere::SavedBackbone,
};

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
/// tridegree, the rank of $d_3$ out of $E_1$. With `REFERENCE=<file>`, instead writes $\delta_1$
/// by generator to that file, or compares against it if it exists.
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
    eprintln!(
        "first-order lift: {:.1?}, rss {:.2} GB",
        start.elapsed(),
        rss()
    );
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
    let mut f = std::io::BufWriter::new(std::fs::File::create(&args[3])?);
    use std::io::Write;
    writeln!(f, "n,s,w,e1,rank")?;
    for ((n, s, w), (e1, rank)) in pages {
        if n <= max_n {
            writeln!(f, "{n},{s},{w},{e1},{rank}")?;
        }
    }
    eprintln!("pages {:.1?}; total {:.1?}", t.elapsed(), start.elapsed());
    Ok(())
}
