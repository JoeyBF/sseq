//! The images of the generators of $\mathrm{Ext}_{A_\mathbb{C}}$ in classical $\mathrm{Ext}$ at $\tau = 1$.

use std::{
    collections::BTreeMap,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

use ext::{
    koszul_lift::{Build, KoszulLift},
    motivic_products::Ktilde,
    motivic_sphere::{PagedLift, SavedBackbone, TauExt},
};

/// Usage: `motivic_to_classical <save copy> <max stem> <out file>`, with `LOAD_LIFT=<file>` to
/// read the lifted differential saved for the same range instead of lifting, a few levels at a
/// time.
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
    let (ext, k) = match std::env::var("LOAD_LIFT") {
        Ok(path) => {
            let (lift, paged, delta) = PagedLift::open(Path::new(&path))?;
            eprintln!("D: {:.1?}", start.elapsed());
            let ext = TauExt::with_delta(&lift, delta, max_h);
            eprintln!("Ext: {:.1?}", start.elapsed());
            (ext, Ktilde::paged(lift, paged, max_t, box_n - 2))
        }
        Err(_) => {
            let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min((box_n + a) / 2 + 2))?;
            let lean = KoszulLift::new_box(&bb, max_h, max_t, box_n, Build::Lean).lean();
            eprintln!("D: {:.1?}", start.elapsed());
            let ext = TauExt::new(&lean, max_h);
            eprintln!("Ext: {:.1?}", start.elapsed());
            (ext, Ktilde::owning(lean, max_t, box_n - 2))
        }
    };
    let mut k = k.with_koszul();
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
    let images = k.classical_images(&ext, &maps);
    let mut count: BTreeMap<(i32, i32, i32), usize> = BTreeMap::new();
    for (c, image) in ext.classes.iter().zip(&images) {
        if c.n() > max_n || c.h > max_s {
            continue;
        }
        let index = count.entry((c.n(), c.h, c.w)).or_default();
        let image: Vec<String> = image.iter().map(u32::to_string).collect();
        writeln!(f, "{},{},{},{index},{}", c.n(), c.h, c.w, image.join(" "))?;
        *index += 1;
    }
    eprintln!("total {:.1?}", start.elapsed());
    Ok(())
}
