//! The C-motivic Adams $E_2$ page as an $\mathbb{F}_2[\tau]$-module, by perturbation from $E_1$.

use std::{
    collections::{BTreeMap, BTreeSet},
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use algebra::MilnorAlgebra;
use anyhow::Context;
use ext::{
    ctau::{OpTable, QAlgebra},
    ctau_dual::{DualOptions, Maps},
    ctau_scale::{
        BackboneSource, Complex, OpTables, ScaledExt, StreamedBackbone, needed_operations,
        set_keep_combos,
    },
    koszul_lift::D1Source,
    motivic::{
        partial::PartialComplex,
        tensored::theta::Thetas,
        transfer::{Elements, Transfer},
    },
    motivic_sphere::{SavedBackbone, TauExt},
    save::ZarrSaveStore,
};
use rustc_hash::FxHashMap;

/// The resident memory of this process, in GB.
fn rss_gb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    let pages: f64 = s
        .split_whitespace()
        .nth(1)
        .and_then(|x| x.parse().ok())
        .unwrap_or(0.0);
    pages * 4096.0 / 1e9
}

/// CPU seconds this process has used, user and system, from `/proc/self/stat`.
fn cpu_secs() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    // The fields after the command name, which is in parentheses and may hold spaces.
    let rest = stat.rsplit_once(')').map_or("", |x| x.1);
    let f: Vec<&str> = rest.split_whitespace().collect();
    let ticks: f64 = [11, 12]
        .iter()
        .filter_map(|&i| f.get(i)?.parse::<f64>().ok())
        .sum();
    ticks / 100.0
}

/// What to compute, from the arguments and the environment.
struct Options {
    /// The copy of the classical resolution.
    save: PathBuf,
    /// The largest stem.
    max_n: i32,
    /// The power of $\tau$ to compute the whole transferred differential through.
    first: u32,
    /// Where the page and the transferred complex go.
    out: PathBuf,
    /// `RANKS=<rank.csv>`: the classical ranks by stem and filtration.
    ranks: Option<FxHashMap<(i32, i32), usize>>,
    /// `HPL_CX=Ceta`: the cofiber of $\eta$ in place of the sphere.
    cx: Complex,
    /// `HPL_THETA_MARGIN=<m>`: solves for the starting values this many stems further, which rules
    /// out more of the choices that do not come from the lift over the whole algebra.
    margin: i32,
    /// `HPL_SHARD=i/k`: only the motivic degrees congruent to `i` mod `k`. The transferred complex is
    /// a sum over these, so the generators of the shards together are those of one run.
    shard: Option<(i32, i32)>,
    /// `HPL_COMPLEX=<dir>`: the homology of the complex saved there, and nothing else.
    complex: Option<PathBuf>,
    /// `HPL_RESUME=<dir>`: the rounds from the complex saved there.
    resume: Option<PathBuf>,
    /// `HPL_D3=<file>`: $\delta_1$ from the `DELTA_OUT` of `motivic_d3_ctau`.
    d3: Option<PathBuf>,
    /// `HPL_PRODUCTS=1`: keeps the tower export in `<out dir>/ctau_export` and writes the
    /// products by $h_1, \dots, h_4$ on the $\tau$-torsion ([`bockstein_h`]).
    products: bool,
}

impl Options {
    /// Reads them.
    fn read() -> anyhow::Result<Self> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let [save, max_n, first, out] = &args[..] else {
            anyhow::bail!("usage: motivic_hpl <save copy> <max stem> <first power> <out dir>");
        };
        let path = |name| std::env::var_os(name).map(PathBuf::from);
        let max_n = max_n.parse()?;
        Ok(Self {
            save: save.into(),
            max_n,
            first: first.parse()?,
            out: out.into(),
            ranks: path("RANKS").map(|p| read_ranks(&p, max_n)).transpose()?,
            cx: match std::env::var("HPL_CX").as_deref() {
                Ok("Ceta") => Complex::hopf("Ceta", 0),
                Ok(other) => anyhow::bail!("HPL_CX={other}: only Ceta is known"),
                Err(_) => Complex::sphere(),
            },
            margin: match std::env::var("HPL_THETA_MARGIN") {
                Ok(m) => m.parse()?,
                Err(_) => 0,
            },
            shard: match std::env::var("HPL_SHARD") {
                Ok(v) => {
                    let (i, k) = v.split_once('/').context("HPL_SHARD=i/k")?;
                    Some((i.parse()?, k.parse()?))
                }
                Err(_) => None,
            },
            complex: path("HPL_COMPLEX"),
            resume: path("HPL_RESUME"),
            d3: path("HPL_D3"),
            products: std::env::var("HPL_PRODUCTS").is_ok(),
        })
    }

    /// Whether motivic degree `t` is in the shard.
    fn in_shard(&self, t: i32) -> bool {
        self.shard.is_none_or(|(i, k)| t.rem_euclid(k) == i)
    }
}

/// The classical ranks in a `rank.csv`, which must reach stem `max_n` and filtration `max_n + 1`:
/// it lists every nonzero rank in its range, and beyond that a rank is unknown.
fn read_ranks(path: &Path, max_n: i32) -> anyhow::Result<FxHashMap<(i32, i32), usize>> {
    let mut ranks = FxHashMap::default();
    for l in std::fs::read_to_string(path)?.lines().skip(1) {
        let v: Vec<i32> = l.split(',').map(str::parse).collect::<Result<_, _>>()?;
        ranks.insert((v[0], v[1]), v[2] as usize);
    }
    let max_s = ranks.keys().map(|&(_, s)| s).max().unwrap_or(0);
    let max_stem = ranks.keys().map(|&(n, _)| n).max().unwrap_or(0);
    anyhow::ensure!(
        max_n < max_s && max_n <= max_stem,
        "{} covers stems to {max_stem} and filtrations to {max_s}, short of ({max_n}, {})",
        path.display(),
        max_n + 1
    );
    Ok(ranks)
}

/// Reads $\delta_1$ into `complex` from the `DELTA_OUT` of `motivic_d3_ctau`: tower `i` of `(a, u)`
/// at level `k` to tower `j` of `(a + 3, u + 1)` at level `k - 2`.
fn read_d3(path: &Path, elements: &Elements, complex: &mut PartialComplex) -> anyhow::Result<()> {
    let (mut read, mut missing) = (0usize, 0usize);
    for l in std::fs::read_to_string(path)?.lines() {
        let v: Vec<i32> = l.split(',').map(str::parse).collect::<Result<_, _>>()?;
        let [a, u, i, k, j] = v[..] else {
            anyhow::bail!("{}: {l}", path.display());
        };
        let x = elements.index(&(a, u, i as u32, k));
        let y = elements.index(&(a + 3, u + 1, j as u32, k - 2));
        if let (Some(x), Some(y)) = (x, y) {
            complex.columns[x as usize].push((y, 1));
            read += 1;
        } else {
            missing += 1;
        }
    }
    eprintln!("delta_1: {read} entries, {missing} between other elements");
    Ok(())
}

/// Usage: `motivic_hpl <save copy> <max stem> <first power> <out dir>`. Computes the
/// transferred differential to $\tau^{\mathtt{first\ power}}$ everywhere and, with
/// [`Options::ranks`], raises the power by [`PartialComplex::refine`] next to each $(n, s)$ whose
/// classes free or of order above it outnumber classical Ext, until none do. Writes
/// `<out dir>/generators.csv` by [`report`], and the transferred complex beside it after every
/// round.
fn main() -> anyhow::Result<()> {
    let options = Options::read()?;
    std::fs::create_dir_all(&options.out)?;
    let begin = Instant::now();
    if let Some(dir) = &options.complex {
        let complex = PartialComplex::load(dir, options.first)?;
        let (_, excess) = report(&options, &complex)?;
        eprintln!("{} bidegrees unresolved", excess.len());
        return Ok(());
    }
    let n_e1 = options.max_n + 1;
    let max_s = options.max_n + 2;
    // The coboundary's operations, and each with a cell action taken off, and those of the products
    // that the functionals of the towers are exported with.
    let mut shifts: Vec<u128> = std::iter::once(0)
        .chain(options.cx.actions.iter().map(|x| x.0))
        .collect();
    shifts.extend([1, 2, 3, 4, 5, 6, 8, 9, 10, 12]);

    // E_1 with the source combination of every column.
    set_keep_combos(true);
    let store = ZarrSaveStore::create(&options.save)?;
    let algebra = Arc::new(MilnorAlgebra::new(fp::prime::TWO, false));
    let ops = OpTable::new(Arc::clone(&algebra));
    let (max_a, max_t) = ScaledExt::backbone_range(n_e1);
    let bb = StreamedBackbone::read(&store, &algebra, &ops, max_a, &max_t)?;
    let q_degree = n_e1 / 2 + 2;
    let mut q = QAlgebra::new(q_degree, q_degree as u32);
    q.set_memo_limit(1 << 31);
    let tables = OpTables::new(
        &q,
        Some(&needed_operations(
            bb.operations(ScaledExt::reach(n_e1)),
            &shifts,
        )),
        q_degree,
    );
    q.clear_memo();
    let ext = ScaledExt::new(&q, &bb, &tables, options.cx.clone(), n_e1);
    eprintln!(
        "E_1: {} towers, {:.1?}, rss {:.1} GB",
        ext.num_towers(),
        begin.elapsed(),
        rss_gb()
    );

    let max_stem = n_e1 + 3;
    let max_h = n_e1 + 2;
    let max_t = max_stem + max_h + 1;
    let solved = max_stem + options.margin;
    let sbb = SavedBackbone::read(&options.save, max_h + 1, |a| {
        max_t.min((solved + a) / 2 + 2)
    })?;
    let source = D1Source::new(&sbb, max_h, max_t);
    let thetas = Thetas::new(&source, &sbb, max_t / 2, solved);
    let elements = Elements::new(&ext, max_s, |t| options.in_shard(t));
    let mut complex = PartialComplex::new(
        elements.weights(),
        elements.filtrations(),
        elements.degrees(),
        options.first,
    );
    eprintln!("E_1 elements: {}", elements.len());
    let dual = {
        let (max_a, max_t) = ScaledExt::backbone_range(n_e1);
        let bsource = BackboneSource::open(&store, &algebra, &ops, max_a, &max_t, None)?;
        let scratch = if options.products {
            options.out.join("ctau_export")
        } else {
            std::env::temp_dir().join(format!("motivic_hpl_chain_{}", std::process::id()))
        };
        std::fs::create_dir_all(&scratch)?;
        let (dual, _) = ext::ctau_dual::export(
            &q,
            &bsource,
            &tables,
            &options.cx,
            n_e1,
            &Maps::Products,
            &|_| true,
            &scratch,
            &DualOptions {
                in_flight: 8,
                products: Vec::new(),
            },
        )?;
        if !options.products {
            std::fs::remove_dir_all(&scratch)?;
        }
        dual
    };
    eprintln!("functionals: {:.1?}", begin.elapsed());
    let mut transfer = Transfer::new((&q, &bb, &options.cx, &ext), &source, &thetas, &dual);
    // Computes the differential of the elements `xs` from the power `low` to those known.
    let mut compute = |complex: &mut PartialComplex, xs: &[usize], low: u32| {
        let (start, cpu) = (Instant::now(), cpu_secs());
        for (x, column) in transfer.columns(&elements, xs, low, &complex.known) {
            complex.columns[x].retain(|&(_, e)| e < low);
            complex.columns[x].extend(column);
        }
        eprintln!(
            "  transfer: {:.1?}, {:.0} s CPU; {}",
            start.elapsed(),
            cpu_secs() - cpu,
            transfer.report()
        );
    };
    if let Some(dir) = &options.resume {
        let saved = PartialComplex::load(dir, options.first)?;
        anyhow::ensure!(
            saved.same_cells(&complex),
            "{} was saved from other E_1 elements",
            dir.display()
        );
        complex = saved;
    } else if let Some(path) = &options.d3 {
        read_d3(path, &elements, &mut complex)?;
    } else {
        let all: Vec<usize> = (0..elements.len()).collect();
        compute(&mut complex, &all, 1);
    }
    for round in 0.. {
        let mut by_power: BTreeMap<u32, usize> = Default::default();
        for (_, _, e) in complex.terms() {
            *by_power.entry(e).or_default() += 1;
        }
        eprintln!(
            "round {round}: transferred differential {by_power:?} entries by power, {:.1?}, rss \
             {:.1} GB",
            begin.elapsed(),
            rss_gb()
        );
        complex.save(&options.out)?;
        let (homology, excess) = report(&options, &complex)?;
        if excess.is_empty() {
            if options.products {
                // ∂x = [τ^{-1} δ^E x] needs the terms τ^e y with e - 1 below the orders of the
                // classes it can land on, which the rounds need not have reached.
                let mut by_known: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
                for (x, need) in bockstein_powers(&complex, &homology) {
                    by_known.entry(complex.known[x]).or_default().push(x);
                    complex.known[x] = need;
                }
                let raised: usize = by_known.values().map(Vec::len).sum();
                for (known, xs) in by_known {
                    compute(&mut complex, &xs, known + 1);
                }
                eprintln!("raised {raised} elements for the Bockstein");
                let homology = complex.homology(options.max_n + 2);
                bockstein_h(&options, &elements, &complex, &homology, &mut transfer)?;
            }
            break;
        }
        let raised = complex.refine(&homology, &excess);
        anyhow::ensure!(
            !raised.is_empty(),
            "excess at {:?} with every cocycle next to it known to every power",
            &excess[..excess.len().min(20)]
        );
        eprintln!(
            "raising {} elements, up to tau^{}",
            raised.len(),
            raised.iter().map(|&x| complex.known[x]).max().unwrap()
        );
        compute(&mut complex, &raised, 2);
    }
    eprintln!("done, {:.1?}", begin.elapsed());
    Ok(())
}

/// Writes the homology of `complex` to `generators.csv`, as `n,s,w,order,count`: `order` is `free`,
/// or `>P` where nothing hits the class through $\tau^P$ and more is not known, and `count` is
/// `matches` where the classes with either are as many as classical Ext, which makes each of them
/// free. Returns it with the $(n, s)$ where they outnumber classical Ext.
///
/// Inverting $\tau$ gives classical Ext, so an excess is a differential not computed, and fewer is
/// an error.
#[allow(clippy::type_complexity)]
fn report(
    options: &Options,
    complex: &PartialComplex,
) -> anyhow::Result<(TauExt, Vec<(i32, i32)>)> {
    let max_n = options.max_n;
    let homology = complex.homology(max_n + 2);
    let mut orders: BTreeMap<String, usize> = Default::default();
    let mut free: FxHashMap<(i32, i32), usize> = FxHashMap::default();
    let mut rows = Vec::new();
    for c in &homology.classes {
        if c.n() > max_n || c.h > max_n + 1 || c.n() < 0 {
            continue;
        }
        let order = match (c.order, c.known) {
            (Some(o), _) => o.to_string(),
            (None, u32::MAX) => "free".to_string(),
            (None, p) => format!(">{p}"),
        };
        if c.order.is_none() {
            *free.entry((c.n(), c.h)).or_default() += 1;
        }
        *orders.entry(order.clone()).or_default() += 1;
        rows.push((c.n(), c.h, c.w, order));
    }
    eprintln!("generators by order: {orders:?}");
    let count = |of: &FxHashMap<(i32, i32), usize>, b| of.get(&b).copied().unwrap_or(0);
    let mut excess = Vec::new();
    if let Some(ranks) = &options.ranks {
        for n in 0..=max_n {
            for s in (0..=max_n + 1).filter(|&s| options.in_shard(n + s)) {
                let (got, want) = (count(&free, (n, s)), count(ranks, (n, s)));
                anyhow::ensure!(
                    got >= want,
                    "{got} classes free or of order above the power computed at ({n}, {s}), fewer \
                     than the {want} of classical Ext"
                );
                if got > want {
                    excess.push((n, s));
                }
            }
        }
        eprintln!(
            "against classical: excess at {} bidegrees {:?}",
            excess.len(),
            &excess[..excess.len().min(20)]
        );
    }
    let path = options.out.join("generators.csv");
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(f, "n,s,w,order,count")?;
    for (n, s, w, order) in rows {
        let matches = (options.ranks.as_ref())
            .is_some_and(|ranks| count(&free, (n, s)) == count(ranks, (n, s)));
        let count = if matches { "matches" } else { "" };
        writeln!(f, "{n},{s},{w},{order},{count}")?;
    }
    f.flush()?;
    Ok((homology, excess))
}

/// The elements whose $\partial$ needs more powers of $\tau$ than known, with the power: the
/// largest order of a class in the bidegree $\partial$ lands in, or the power to which an
/// undecided one there is known.
fn bockstein_powers(complex: &PartialComplex, homology: &TauExt) -> Vec<(usize, u32)> {
    let mut order: FxHashMap<(i32, i32), u32> = FxHashMap::default();
    for c in &homology.classes {
        let o = match (c.order, c.known) {
            (Some(o), _) => o,
            (None, u32::MAX) => continue,
            (None, p) => p,
        };
        let slot = order.entry((c.h, c.t)).or_default();
        *slot = (*slot).max(o);
    }
    (0..complex.known.len())
        .filter_map(|x| {
            let need = *order.get(&(complex.hdeg[x] + 1, complex.deg[x]))?;
            (complex.known[x] < need).then_some((x, need))
        })
        .collect()
}

/// The products by $h_1, \dots, h_4$ on the kernel of $\tau$, which is the image of the Bockstein
/// $\partial[u] = [\tau^{-1} \delta^E u]$ of $u \in E_1$. As $\partial$ is a map of modules,
/// $h_j \partial(u) = \partial(h_j u)$ with $h_j u$ the product in $\mathrm{Ext}$ over
/// $A_\mathbb{C}/\tau$ that the tower export wrote, so no correction in $\tau$ enters.
///
/// Writes `bockstein_h.csv` as `n,s,w,j,kernel,rank,inconsistent` by the tridegree of the source
/// in the kernel of $\tau$: its dimension, the rank of $h_j$ on it, and the combinations whose
/// $\partial$ vanishes while that of their product does not, which the module identity forbids.
fn bockstein_h(
    options: &Options,
    elements: &Elements,
    complex: &PartialComplex,
    homology: &TauExt,
    transfer: &mut Transfer<'_, SavedBackbone>,
) -> anyhow::Result<()> {
    use std::io::BufRead;
    let dir = options.out.join("ctau_export");
    let path = std::fs::read_dir(&dir)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.to_string_lossy().ends_with("_h.csv"))
        .context("no h.csv in the tower export")?;
    let id = |s: &str| -> anyhow::Result<(i32, i32, u32)> {
        let v: Vec<&str> = s.split('_').collect();
        Ok((v[0].parse()?, v[1].parse()?, v[2].parse()?))
    };
    type Tower = (i32, i32, u32);
    let mut h: [FxHashMap<Tower, Vec<Tower>>; 5] = Default::default();
    for line in std::io::BufReader::new(std::fs::File::open(&path)?)
        .lines()
        .skip(1)
    {
        let line = line?;
        let mut parts = line.splitn(3, ',');
        let j: u8 = parts.next().context("j")?.parse()?;
        let source = id(parts.next().context("source")?)?;
        let targets = parts.next().unwrap_or("");
        let v = targets.split(' ').filter(|t| !t.is_empty()).map(id);
        h[j as usize].insert(source, v.collect::<anyhow::Result<_>>()?);
    }
    // ∂ of a sum of elements, as (class, power) sorted, or None if it does not classify.
    let boundary = |xs: &[u32]| -> Option<Vec<(u32, u32)>> {
        let Some(&x0) = xs.first() else {
            return Some(Vec::new());
        };
        let mut ys: Vec<u32> = Vec::new();
        for &x in xs {
            for &(y, e) in &complex.columns[x as usize] {
                debug_assert!(e >= 1);
                ys.push(y);
            }
        }
        ys.sort_unstable();
        let mut odd = Vec::with_capacity(ys.len());
        for run in ys.chunk_by(|a, b| a == b) {
            if run.len() % 2 == 1 {
                odd.push(run[0]);
            }
        }
        let mut v = homology.classify(&odd, complex.weight[x0 as usize] + 1)?;
        v.sort_unstable();
        Some(v)
    };
    type Key = (i32, i32, i32, u8);
    // By source tridegree and j: the pairs (∂u, ∂(h_j u)).
    let mut pairs: BTreeMap<Key, Vec<(Vec<(u32, u32)>, Vec<(u32, u32)>)>> = BTreeMap::new();
    let mut unread = 0usize;
    for x in 0..elements.len() as u32 {
        let (a, u, i, k) = elements.get(x);
        let Some(dx) = boundary(&[x]) else {
            unread += 1;
            continue;
        };
        let (t, s, w) = (
            complex.deg[x as usize],
            complex.hdeg[x as usize] + 1,
            complex.weight[x as usize] + 1,
        );
        for j in 1..=4u8 {
            let targets = transfer.product(elements, &h[j as usize], (a, u, i, k));
            let Some(dhx) = boundary(&targets) else {
                unread += 1;
                continue;
            };
            pairs
                .entry((t - s, s, w, j))
                .or_default()
                .push((dx.clone(), dhx));
        }
    }
    let out = options.out.join("bockstein_h.csv");
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "n,s,w,j,kernel,rank,inconsistent")?;
    let (mut total_rank, mut total_bad) = (0usize, 0usize);
    for ((n, s, w, j), list) in pairs {
        // Eliminate on ∂u carrying ∂(h_j u) along; a zero ∂u left with a nonzero product is an
        // inconsistency, and the products left on pivots span the image.
        let mut pivots: Vec<(BTreeSet<(u32, u32)>, BTreeSet<(u32, u32)>)> = Vec::new();
        let mut bad = 0;
        for (dx, dhx) in list {
            let mut l: BTreeSet<(u32, u32)> = dx.into_iter().collect();
            let mut r: BTreeSet<(u32, u32)> = dhx.into_iter().collect();
            for (pl, pr) in &pivots {
                if l.contains(pl.last().unwrap()) {
                    l = l.symmetric_difference(pl).copied().collect();
                    r = r.symmetric_difference(pr).copied().collect();
                }
            }
            if l.is_empty() {
                bad += usize::from(!r.is_empty());
            } else {
                pivots.push((l, r));
            }
        }
        let kernel = pivots.len();
        let mut image: Vec<BTreeSet<(u32, u32)>> = Vec::new();
        for (_, mut r) in pivots {
            for p in &image {
                if r.contains(p.last().unwrap()) {
                    r = r.symmetric_difference(p).copied().collect();
                }
            }
            if !r.is_empty() {
                image.push(r);
            }
        }
        if kernel > 0 && n <= options.max_n {
            writeln!(f, "{n},{s},{w},{j},{kernel},{},{bad}", image.len())?;
        }
        total_rank += image.len();
        total_bad += bad;
    }
    f.flush()?;
    eprintln!(
        "Bockstein h_j products: rank {total_rank} in all, {total_bad} inconsistent, {unread} unread"
    );
    Ok(())
}
