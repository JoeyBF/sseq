//! The images of the generators of $\mathrm{Ext}_{A_\mathbb{C}}$ in classical $\mathrm{Ext}$ at $\tau = 1$.

use std::{
    collections::{BTreeMap, HashSet},
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

use ext::{
    koszul_lift::{Build, KoszulLift},
    motivic_products::Ktilde,
    motivic_sphere::{SavedBackbone, TauExt, load_lift},
};

/// Usage: `motivic_to_classical <save copy> <max stem> <out file>`, with `LOAD_LIFT=<file>` to
/// read the lifted differential saved for the same range instead of lifting.
///
/// Writes `stem,filtration,weight,index,classical` for each generator, named as by `motivic_ring`:
/// `classical` lists the generators of the saved resolution in that stem and filtration whose
/// duals the image is the sum of.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let (box_n, max_h) = (max_n + 3, max_n + 2);
    let max_t = box_n + max_h + 1;
    let max_s = max_n + 1;
    let start = Instant::now();
    let lean = match std::env::var("LOAD_LIFT") {
        Ok(path) => load_lift(Path::new(&path))?,
        Err(_) => {
            let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min((box_n + a) / 2 + 2))?;
            KoszulLift::new_box(&bb, max_h, max_t, box_n, Build::Lean).lean()
        }
    };
    eprintln!("D: {:.1?}", start.elapsed());
    let ext = TauExt::new(&lean, max_h);
    eprintln!("Ext: {:.1?}", start.elapsed());
    let k = Ktilde::new(&lean, max_t, box_n - 2).with_koszul();
    eprintln!("{} generators, {:.1?}", ext.classes.len(), start.elapsed());
    let classical = SavedBackbone::read(&dir, max_s + 1, |a| max_n + a + 1)?;
    let maps = k.from_classical(&classical, max_n, max_s);
    eprintln!(
        "equivalence: {} generators, {} terms, {:.1?}",
        maps.iter().map(BTreeMap::len).sum::<usize>(),
        maps.iter()
            .flat_map(BTreeMap::values)
            .map(Vec::len)
            .sum::<usize>(),
        start.elapsed()
    );

    let mut f = std::io::BufWriter::new(std::fs::File::create(&args[3])?);
    writeln!(f, "stem,filtration,weight,index,classical")?;
    let mut count: BTreeMap<(i32, i32, i32), usize> = BTreeMap::new();
    for c in &ext.classes {
        if c.n() > max_n || c.h > max_s {
            continue;
        }
        let index = count.entry((c.n(), c.h, c.w)).or_default();
        let rep: HashSet<u32> = c.rep.iter().copied().collect();
        let image: Vec<String> = maps[c.h as usize]
            .range((c.t, 0)..(c.t + 1, 0))
            .filter(|(_, v)| {
                let hits = |&&(g, _): &&(u32, u32)| lean.deg[g as usize] == c.t && rep.contains(&g);
                v.iter().filter(hits).count() % 2 == 1
            })
            .map(|((_, z), _)| z.to_string())
            .collect();
        writeln!(f, "{},{},{},{index},{}", c.n(), c.h, c.w, image.join(" "))?;
        *index += 1;
    }
    eprintln!("total {:.1?}", start.elapsed());
    Ok(())
}
