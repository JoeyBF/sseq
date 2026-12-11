//! The C-motivic Adams $E_2$ page of the sphere as an $\mathbb{F}_2[\tau]$-module, from the saved
//! classical resolution.

use std::{collections::BTreeMap, io::Write, time::Instant};

use ext::{
    koszul_lift::{Build, KoszulLift},
    motivic_sphere::{SavedBackbone, TauExt},
};

/// Usage: `motivic_ext <save copy> <max stem> <margin> <out dir>`.
///
/// Lifts the box of stems up to `max stem + margin`, all filtrations up to `max stem + 2`, and
/// writes the generators in stems up to `max stem` to `<out dir>/generators.csv` as
/// `n,s,w,order` (`order` empty for τ-free).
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
    ext::utils::init_logging()?;
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let margin: i32 = args[3].parse()?;
    let out = std::path::PathBuf::from(&args[4]);
    std::fs::create_dir_all(&out)?;
    let box_n = max_n + margin;
    let max_h = max_n + 2;
    let max_t = box_n + max_h + 1;
    let start = Instant::now();
    let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min((box_n + a) / 2 + 2))?;
    eprintln!("backbone: {} terms, {:.1?}", bb.num_terms, start.elapsed());
    let lean = if let Ok(path) = std::env::var("LOAD_LIFT") {
        let lean = ext::motivic_sphere::load_lift(std::path::Path::new(&path))?;
        eprintln!(
            "loaded {path}: {} generators, {} terms, {:.1?}, rss {:.2} GB",
            lean.gens.len(),
            lean.num_terms(),
            start.elapsed(),
            rss()
        );
        lean
    } else {
        let mut lift = KoszulLift::new_box(&bb, max_h, max_t, box_n, Build::Lean);
        eprintln!(
            "generators and D_1: {:.1?}, rss {:.2} GB",
            start.elapsed(),
            rss()
        );
        let lean = lift.lean();
        eprintln!(
            "D: {} generators, {} terms, {:.1?}, rss {:.2} GB",
            lean.gens.len(),
            lean.num_terms(),
            start.elapsed(),
            rss()
        );
        if let Ok(path) = std::env::var("SAVE_LIFT") {
            ext::motivic_sphere::save_lift(&lean, std::path::Path::new(&path))?;
            eprintln!("saved {path}: {:.1?}", start.elapsed());
        }
        lean
    };
    let d1: usize = lean.d.iter().map(|v| v.first().map_or(0, Vec::len)).sum();
    let d0: usize = lean.d0.iter().map(Vec::len).sum();
    let vecs: usize = lean.d.iter().map(Vec::len).sum();
    eprintln!("D_1 terms {d1}, D_0 terms {d0}, D_m vectors {vecs}");
    let ext = TauExt::new(&lean, max_h);
    eprintln!(
        "Ext: {} generators, {:.1?}",
        ext.classes.len(),
        start.elapsed()
    );

    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("generators.csv"))?);
    writeln!(f, "n,s,w,order")?;
    let mut free: BTreeMap<(i32, i32), usize> = BTreeMap::new();
    let mut torsion: BTreeMap<u32, usize> = BTreeMap::new();
    for c in &ext.classes {
        if c.n() > max_n || c.h > max_n + 1 {
            continue;
        }
        match c.order {
            None => {
                *free.entry((c.n(), c.h)).or_default() += 1;
                writeln!(f, "{},{},{},", c.n(), c.h, c.w)?;
            }
            Some(o) => {
                *torsion.entry(o).or_default() += 1;
                writeln!(f, "{},{},{},{o}", c.n(), c.h, c.w)?;
            }
        }
    }
    // The τ-free rank is classical Ext: the ranks of the saved resolution, from its rank.csv.
    let ranks: BTreeMap<(i32, i32), usize> = match std::env::var("RANKS") {
        Ok(path) => std::fs::read_to_string(path)?
            .lines()
            .skip(1)
            .map(|l| {
                let v: Vec<i64> = l.split(',').map(|x| x.parse().unwrap()).collect();
                ((v[0] as i32, v[1] as i32), v[2] as usize)
            })
            .collect(),
        Err(_) => BTreeMap::new(),
    };
    let mut bad = 0;
    let mut classical = 0;
    for n in 0..=max_n {
        for s in 0..=max_n + 1 {
            let want = ranks.get(&(n, s)).copied().unwrap_or(0);
            let got = free.get(&(n, s)).copied().unwrap_or(0);
            classical += want;
            if got != want {
                bad += 1;
                eprintln!("free rank at ({n}, {s}): {got}, classical {want}");
            }
        }
    }
    eprintln!(
        "τ-free: {} generators against {classical} classical, {bad} bidegrees differ; torsion by order: {torsion:?}",
        free.values().sum::<usize>()
    );
    eprintln!("total {:.1?}", start.elapsed());
    Ok(())
}
