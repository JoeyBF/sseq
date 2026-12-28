//! Exports the C-motivic Adams $E_2$ page of the sphere as an $\mathbb{F}_2[\tau]$-algebra.

use std::{
    collections::BTreeMap,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

use ext::{
    ext_algebra::lin::{Lin, LinRange},
    koszul_lift::{Build, KoszulLift},
    motivic_products::{Ktilde, LiftedProducts},
    motivic_sphere::{SavedBackbone, TauExt, load_lift},
};
use fp::{prime::TWO, vector::FpVector};
use sseq::coordinates::{MultiDegree, MultiDegreeGenerator};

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

/// Usage: `motivic_ring <save copy> <max stem> <out dir>`, with `LOAD_LIFT=<file>` to read the
/// lifted differential that `motivic_ext` saved for the same range instead of lifting.
///
/// The box is stems up to `max stem + 3` and filtrations up to `max stem + 2`, as in
/// `motivic_ext`. Files, with generators named by `(stem, filtration, weight, index)` and
/// indexed within their tridegree in the order of the reduction:
/// * `generators.csv`: `stem,filtration,weight,index,tau_order` (`tau_order` empty for
///   τ-free);
/// * `indecomposables.csv`: the same columns, for the algebra generators;
/// * `generator_products.csv`: `stem_1,..,index_1,stem_2,..,index_2,product` for every product
///   with an indecomposable factor, each unordered pair once; `product` lists the terms
///   `weight:index:power` of the product, `τ^power` times the generator of that weight and
///   index in the product's stem and filtration, separated by spaces;
/// * `classical.csv`: `stem,filtration,weight,index,classical`, the image of each generator in
///   classical Ext at τ = 1 as the generators of the saved resolution whose duals it is the sum
///   of.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let out = PathBuf::from(&args[3]);
    std::fs::create_dir_all(&out)?;
    let box_n = max_n + 3;
    let max_h = max_n + 2;
    let max_t = box_n + max_h + 1;
    let start = Instant::now();
    let lean = match std::env::var("LOAD_LIFT") {
        Ok(path) => load_lift(Path::new(&path))?,
        Err(_) => {
            let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min((box_n + a) / 2 + 2))?;
            KoszulLift::new_box(&bb, max_h, max_t, box_n, Build::Lean).lean()
        }
    };
    eprintln!(
        "D: {} generators, {} terms, {:.1?}, rss {:.2} GB",
        lean.gens.len(),
        lean.num_terms(),
        start.elapsed(),
        rss()
    );
    let ext = TauExt::new(&lean, max_h);
    eprintln!(
        "Ext: {} generators, {:.1?}",
        ext.classes.len(),
        start.elapsed()
    );
    let k = Ktilde::new(&lean, max_t, box_n - 2);
    let ring_start = Instant::now();
    let range = LinRange {
        min_n: 0,
        max_n,
        max_s: max_n + 1,
    };
    let mut ring = Lin::ring(LiftedProducts::new(&k, &ext, range));
    ring.extend(range, None)?;
    // The generators over F_2[tau] that are indecomposable, by their number in the ring.
    let class = |g: MultiDegreeGenerator<3>| ring.products().basis(g.degree())[g.idx()].0;
    let indecomposables: BTreeMap<usize, u32> = (ring.gens.iter().enumerate())
        .filter(|(_, g)| g.s() > 0)
        .map(|(j, &g)| (j, class(g)))
        .collect();
    // Each unordered pair once.
    let number: BTreeMap<u32, usize> = indecomposables.iter().map(|(&j, &c)| (c, j)).collect();
    let mut products = Vec::new();
    for (&j, &a) in &indecomposables {
        for (c, class) in (0..).zip(&ext.classes) {
            let d = MultiDegree::new([class.n(), class.h, class.w]);
            let to = d + ring.gens[j].degree();
            if class.h == 0 || !range.contains(to) || number.get(&c).is_some_and(|&i| i > j) {
                continue;
            }
            let basis = ring.products().basis(d);
            let mut x = FpVector::new(TWO, basis.len());
            x.set_entry(basis.iter().position(|&b| b == (c, 0)).unwrap(), 1);
            let y = ring.mul_vec(j, d, &x);
            let basis = ring.products().basis(to);
            let mut terms: Vec<_> = y.iter_nonzero().map(|(i, _)| basis[i]).collect();
            terms.sort_unstable();
            products.push((a, c, terms));
        }
    }
    let (blocks, cols) = k.block_sizes();
    eprintln!(
        "ring: {} indecomposables, {} products, {} chain maps; sigma {blocks} blocks, {cols} columns, {} non-unit pivots; {:.1?}, rss {:.2} GB",
        indecomposables.len(),
        products.len(),
        ring.maps(),
        k.non_unit_pivots(),
        ring_start.elapsed(),
        rss()
    );

    // Names: index within the tridegree, in the order of the reduction.
    let mut name: BTreeMap<u32, (i32, i32, i32, usize)> = BTreeMap::new();
    let mut count: BTreeMap<(i32, i32, i32), usize> = BTreeMap::new();
    for (i, c) in ext.classes.iter().enumerate() {
        if c.n() > max_n || c.h > max_n + 1 {
            continue;
        }
        let e = count.entry((c.n(), c.h, c.w)).or_default();
        name.insert(i as u32, (c.n(), c.h, c.w, *e));
        *e += 1;
    }
    let order = |i: u32| {
        ext.classes[i as usize]
            .order
            .map_or(String::new(), |o| o.to_string())
    };
    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("generators.csv"))?);
    writeln!(f, "stem,filtration,weight,index,tau_order")?;
    let mut sorted: Vec<(&(i32, i32, i32, usize), u32)> =
        name.iter().map(|(i, n)| (n, *i)).collect();
    sorted.sort();
    for ((n, s, w, j), i) in &sorted {
        writeln!(f, "{n},{s},{w},{j},{}", order(*i))?;
    }
    drop(f);
    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("indecomposables.csv"))?);
    writeln!(f, "stem,filtration,weight,index,tau_order")?;
    let mut ind: Vec<_> = indecomposables.values().map(|i| (name[i], *i)).collect();
    ind.sort();
    for ((n, s, w, j), i) in &ind {
        writeln!(f, "{n},{s},{w},{j},{}", order(*i))?;
    }
    drop(f);
    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("generator_products.csv"))?);
    writeln!(
        f,
        "stem_1,filtration_1,weight_1,index_1,stem_2,filtration_2,weight_2,index_2,product"
    )?;
    let mut rows: Vec<String> = products
        .iter()
        .map(|(x, y, v)| {
            let (a, b) = (name[x], name[y]);
            let (a, b) = if a <= b { (a, b) } else { (b, a) };
            let terms: Vec<String> = v
                .iter()
                .map(|&(g, p)| {
                    let (_, _, w, j) = name[&g];
                    format!("{w}:{j}:{p}")
                })
                .collect();
            format!(
                "{},{},{},{},{},{},{},{},{}",
                a.0,
                a.1,
                a.2,
                a.3,
                b.0,
                b.1,
                b.2,
                b.3,
                terms.join(" ")
            )
        })
        .collect();
    rows.sort();
    for r in rows {
        writeln!(f, "{r}")?;
    }
    drop(f);
    reduction(&dir, &out, max_n, &lean, &ext, &name)?;
    drop(ring);
    drop(k);
    // The images at tau = 1, through the comparison from the classical resolution.
    let mut k = Ktilde::new(&lean, max_t, box_n - 2).with_koszul();
    let classical = SavedBackbone::read(&dir, max_n + 2, |a| max_n + a + 1)?;
    let maps = k.from_classical(&classical, max_n, max_n + 1);
    let images = k.classical_images(&ext, &maps);
    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("classical.csv"))?);
    writeln!(f, "stem,filtration,weight,index,classical")?;
    for ((n, s, w, j), i) in &sorted {
        let image: Vec<String> = images[*i as usize].iter().map(u32::to_string).collect();
        writeln!(f, "{n},{s},{w},{j},{}", image.join(" "))?;
    }
    drop(f);
    eprintln!("images at tau = 1: {:.1?}", start.elapsed());
    eprintln!("total {:.1?}", start.elapsed());
    Ok(())
}

/// Writes `Ctau_towers.csv`, the towers of $\mathrm{Ext}_{A/\tau}$ through `max_n` as
/// `ctau_scale` numbers them, and `tau_reduction.csv`: `stem,filtration,weight,index,towers`,
/// the image of each generator under $\mathrm{Ext}_{A_\mathbb{C}} \to \mathrm{Ext}_{A_\mathbb{C}/\tau}$
/// as the towers whose classes it is the sum of, separated by spaces.
fn reduction(
    dir: &Path,
    out: &Path,
    max_n: i32,
    lean: &ext::koszul_lift::LeanLift,
    ext: &TauExt,
    name: &BTreeMap<u32, (i32, i32, i32, usize)>,
) -> anyhow::Result<()> {
    use ext::{
        ctau::Q_VARS,
        ctau_scale::{NEVER, ScaledExt},
        koszul_lift::gen_weight,
        save::ZarrSaveStore,
    };
    use fp::matrix::SparseWorkspace;

    let start = Instant::now();
    let (q, bb, ctau) = ScaledExt::read_sphere(&ZarrSaveStore::create(dir)?, max_n)?;
    eprintln!(
        "Ctau: {} towers, {:.1?}",
        ctau.num_towers(),
        start.elapsed()
    );

    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("Ctau_towers.csv"))?);
    writeln!(f, "id,stem,filtration,weight,length")?;
    for &(a, u) in ctau.keys() {
        let red = ctau.reduced(a, u).unwrap();
        for i in 0..red.towers.len() {
            let (birth, length) = red.tower(i);
            let length = if length == NEVER {
                "inf".to_string()
            } else {
                length.to_string()
            };
            writeln!(
                f,
                "{},{},{},{u},{length}",
                ctau.tower_id(a, u, i as u32),
                2 * u - a,
                a + birth as i32
            )?;
        }
    }
    drop(f);

    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("tau_reduction.csv"))?);
    writeln!(f, "stem,filtration,weight,index,towers")?;
    let mut missing = 0;
    for (&i, &(n, s, w, j)) in name {
        let c = &ext.classes[i as usize];
        let a = 2 * w - n;
        let Some(red) = ctau.reduced(a, w) else {
            missing += 1;
            continue;
        };
        let space = ctau.space(&q, &bb, a, w);
        let entries: Vec<u32> = c
            .rep
            .iter()
            .filter(|&&g| gen_weight(&lean.gens[g as usize]) == w)
            .map(|&g| {
                let (ga, (t, z), k) = lean.gens[g as usize];
                assert_eq!(ga, a, "a cell of {:?} is off filtration {a}", (n, s, w));
                assert!(k[Q_VARS + 1..].iter().all(|&e| e == 0));
                let mut m = [0u16; Q_VARS];
                m.copy_from_slice(&k[1..=Q_VARS]);
                space.pos(&q, 0, t as u16, z, &m)
            })
            .collect();
        let mut ws = SparseWorkspace::new(space.dim());
        let towers = red.class(&mut ws, entries, (s - a) as u16);
        let towers: Vec<String> = towers
            .iter()
            .map(|&t| ctau.tower_id(a, w, t).to_string())
            .collect();
        writeln!(f, "{n},{s},{w},{j},{}", towers.join(" "))?;
    }
    eprintln!(
        "tau reduction: {} generators, {missing} outside the Ctau range, {:.1?}",
        name.len(),
        start.elapsed()
    );
    Ok(())
}
