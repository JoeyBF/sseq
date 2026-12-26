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
    ctau::{BarComparison, ChainMapTerms, OpTable, QAlgebra, QPoly, Tri, TwistedChainMap},
    ctau_dual::{BarProduct, DualOptions, Maps},
    ctau_scale::{
        BackboneSource, ChainBackbone, Complex, OpTables, ScaledExt, StreamedBackbone,
        needed_operations, pullback_column, set_keep_combos,
    },
    koszul_lift::D1Source,
    motivic::{
        partial::PartialComplex,
        tensored::theta::Thetas,
        transfer::{Element, Elements, Transfer},
    },
    motivic_sphere::{SavedBackbone, TauExt},
    save::ZarrSaveStore,
};
use rustc_hash::FxHashMap;

/// The weight below which the factors' towers are decided in the first round of bar exports.
const FIRST_ROUND_END: i32 = 4;

/// Each round of bar exports reaches `1 / ROUND_GROWTH_DIVISOR` further in weight than the last.
const ROUND_GROWTH_DIVISOR: i32 = 2;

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
    /// `HPL_FACTOR_N=<n>` (the largest stem by default): with [`Self::products`], the largest
    /// stem of the generators that the kernel of $\tau$ is multiplied by.
    factor_n: i32,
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
            factor_n: match std::env::var("HPL_FACTOR_N") {
                Ok(n) => n.parse()?,
                Err(_) => max_n,
            },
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
    // with HPL_PRODUCTS=1, the products by every h_j of weight in range
    let h_count = if options.products {
        (0..ext::ctau::XI_BITS)
            .take_while(|&j| 1 << j <= n_e1)
            .count() as u32
    } else {
        4
    };
    shifts.extend((0..h_count).map(|j| 1u128 << j));
    shifts.sort_unstable();
    shifts.dedup();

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
                max_h: h_count,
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
                let h = read_h(&options.out.join("ctau_export"))?;
                let factors = factors(&elements, &complex, &homology, options.factor_n);
                let res = Arc::new(ext::utils::construct_from_save(&options.save)?);
                let (max_a, max_t) = ScaledExt::backbone_range(n_e1);
                let classical = std::env::var("HPL_CHAINS")
                    .map_or(true, |v| v != "0")
                    .then(|| {
                        let max_t: Vec<i32> = (0..=max_a).map(&max_t).collect();
                        let max_n = (0..=max_a).map(|a| max_t[a as usize] - a).max().unwrap();
                        res.compute_through_stem(sseq::coordinates::Bidegree::n_s(max_n, max_a));
                        Classical {
                            res: Arc::clone(&res),
                            ops: &ops,
                            max_t,
                        }
                    });
                let mut reductions: Vec<Tower> = (factors.iter())
                    .flat_map(|f| &f.reduction)
                    .filter(|e| e.0 >= 1)
                    .map(|&(a, u, i, _)| (a, u, i))
                    .collect::<BTreeSet<Tower>>()
                    .into_iter()
                    .collect();
                reductions.sort_by_key(|t| (t.1, t.0, t.2));
                let bsource = BackboneSource::open(&store, &algebra, &ops, max_a, &max_t, None)?;
                // An export of products by bar cocycles reduces level by level, which needs its
                // own tables sorted by levels dropped and holding the letters of the cocycles.
                let export = |round: usize, products: Vec<BarProduct>| {
                    let mut shifts = shifts.clone();
                    shifts.extend(
                        products
                            .iter()
                            .flat_map(|p| p.gamma.values.keys().flatten()),
                    );
                    shifts.sort_unstable();
                    shifts.dedup();
                    let mut tables = OpTables::new(
                        &q,
                        Some(&needed_operations(
                            bb.operations(ScaledExt::reach(n_e1)),
                            &shifts,
                        )),
                        q_degree,
                    );
                    tables.reorder_by_drop(&q);
                    let dir = options.out.join(format!("ctau_products_{round}"));
                    std::fs::create_dir_all(&dir)?;
                    let (dual, _) = ext::ctau_dual::export(
                        &q,
                        &bsource,
                        &tables,
                        &options.cx,
                        n_e1,
                        &Maps::Products,
                        &|_| true,
                        &dir,
                        &DualOptions {
                            in_flight: 8,
                            products,
                            max_h: h_count,
                        },
                    )?;
                    anyhow::Ok((dual, dir))
                };
                let cmp = BarComparison::new(&*res, &ops);
                let (base, _) = export(0, Vec::new())?;
                let mut bar_transfer =
                    Transfer::new((&q, &bb, &options.cx, &ext), &source, &thetas, &base);
                let mut mul = Multiplier::new(
                    (&elements, &ext, &q, &bb, &options.cx),
                    classical,
                    &mut transfer,
                    &h,
                    &mut bar_transfer,
                    &cmp,
                );
                // Rounds by weight: a product by a bar cocycle is known from the round after its
                // export, so the towers of a round can be written with those of earlier rounds.
                // Wider rounds take fewer exports and leave more towers to bar cocycles.
                let (mut end, mut round, mut next) = (FIRST_ROUND_END, 1, 0);
                while next < reductions.len() {
                    while next < reductions.len() && reductions[next].1 < end {
                        mul.decide(reductions[next]);
                        next += 1;
                    }
                    let towers = mul.pending_bar();
                    if !towers.is_empty() {
                        let products = bar_products(&q, &bb, &ext, &ops, &res, &towers)?;
                        let (dual, dir) = export(round, products)?;
                        anyhow::ensure!(
                            dual.same_towers(&base),
                            "an export of bar products found other towers"
                        );
                        mul.add_bar(&towers, read_maps(&export_file(&dir, "_products.csv")?)?);
                        eprintln!(
                            "round {round}: weights below {end}, bar cocycles of {:?} \
                             (filtration, weight, birth): {:.1?}",
                            (towers.iter())
                                .map(|&t| (t.0, t.1, mul.birth(t)))
                                .collect::<Vec<_>>(),
                            begin.elapsed()
                        );
                        round += 1;
                    }
                    end += (end + ROUND_GROWTH_DIVISOR - 1) / ROUND_GROWTH_DIVISOR;
                }
                eprintln!(
                    "{} factors, {} towers, {} by bar cocycles: {:.1?}",
                    factors.len(),
                    mul.via.len(),
                    mul.exported.len(),
                    begin.elapsed()
                );
                bockstein_products(&options, &elements, &complex, &homology, &mut mul, &factors)?;
                eprintln!(
                    "products: {} by classical chain maps, {} by chain maps into P ⊗ Q: {:.1?}",
                    mul.chains.len(),
                    mul.twisted.len(),
                    begin.elapsed()
                );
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

/// The products by the $h_j$ on the kernel of $\tau$, which is the image of the Bockstein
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
    let h = read_h(&options.out.join("ctau_export"))?;
    let boundary = |xs: &[u32]| boundary(complex, homology, xs);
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
        for j in 1..h.len() as u8 {
            let targets = transfer.product(elements, &h[j as usize], (a, u, i, k), 0);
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

/// A tower of an export: filtration, weight and number.
type Tower = (i32, i32, u32);

/// The file of the export in `dir` whose name ends in `suffix`.
fn export_file(dir: &Path, suffix: &str) -> anyhow::Result<PathBuf> {
    std::fs::read_dir(dir)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.to_string_lossy().ends_with(suffix))
        .with_context(|| format!("no {suffix} in {}", dir.display()))
}

/// The maps of an export file of lines `map,source,targets`, the towers given as `a_u_i` and
/// the targets separated by spaces: by map, each source tower to its targets.
fn read_maps(path: &Path) -> anyhow::Result<FxHashMap<String, FxHashMap<Tower, Vec<Tower>>>> {
    use std::io::BufRead;
    let id = |s: &str| -> anyhow::Result<Tower> {
        let v: Vec<&str> = s.split('_').collect();
        anyhow::ensure!(v.len() == 3, "not a tower id: {s:?}");
        Ok((v[0].parse()?, v[1].parse()?, v[2].parse()?))
    };
    let mut out: FxHashMap<String, FxHashMap<Tower, Vec<Tower>>> = FxHashMap::default();
    for line in std::io::BufReader::new(std::fs::File::open(path)?)
        .lines()
        .skip(1)
    {
        let line = line?;
        let mut parts = line.splitn(3, ',');
        let map = parts.next().context("map")?.to_string();
        let source = id(parts.next().context("source")?)?;
        let targets = parts.next().unwrap_or("");
        let v = targets.split(' ').filter(|t| !t.is_empty()).map(id);
        out.entry(map)
            .or_default()
            .insert(source, v.collect::<anyhow::Result<_>>()?);
    }
    Ok(out)
}

/// The products by the $h_j$ that the tower export in `dir` wrote, by $j$ from 0 to the
/// largest written; those not written are empty.
fn read_h(dir: &Path) -> anyhow::Result<Vec<FxHashMap<Tower, Vec<Tower>>>> {
    let maps = read_maps(&export_file(dir, "_h.csv")?)?;
    let last = (maps.keys().map(|j| j.parse::<usize>()))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .max()
        .unwrap_or(0);
    Ok((0..=last)
        .map(|j| maps.get(&j.to_string()).cloned().unwrap_or_default())
        .collect())
}

/// $\partial$ of a sum of elements of one bidegree, as `(class, power)` sorted, or `None` if it
/// does not classify.
fn boundary(complex: &PartialComplex, homology: &TauExt, xs: &[u32]) -> Option<Vec<(u32, u32)>> {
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
}

/// The rank of a list of vectors given by their sorted supports, by elimination on the largest
/// entry.
fn rank<T: Ord + Copy>(vectors: impl IntoIterator<Item = Vec<T>>) -> usize {
    let mut pivots: Vec<BTreeSet<T>> = Vec::new();
    for v in vectors {
        let mut r: BTreeSet<T> = v.into_iter().collect();
        for p in &pivots {
            if r.contains(p.last().unwrap()) {
                r = r.symmetric_difference(p).copied().collect();
            }
        }
        if !r.is_empty() {
            pivots.push(r);
        }
    }
    pivots.len()
}

/// A generator of $\mathrm{Ext}$ over $A_\mathbb{C}$ as a factor of products, by its number in
/// [`TauExt::classes`], and its reduction mod $\tau$ as elements of $E_1$: the cells of its
/// cocycle of its own weight.
struct Factor {
    class: u32,
    reduction: Vec<Element>,
}

/// The generators of positive filtration and of stem at most `max_n` as factors.
fn factors(
    elements: &Elements,
    complex: &PartialComplex,
    homology: &TauExt,
    max_n: i32,
) -> Vec<Factor> {
    (homology.classes.iter().zip(0..))
        .filter(|(c, _)| c.h >= 1 && (0..=max_n).contains(&c.n()))
        .map(|(c, class)| Factor {
            class,
            reduction: (c.rep.iter())
                .filter(|&&x| complex.weight[x as usize] == c.w)
                .map(|&x| elements.get(x))
                .collect(),
        })
        .collect()
}

/// The name an export writes the product by the generator of a tower under.
fn tower_name((a, u, i): Tower) -> String {
    format!("{a}_{u}_{i}")
}

/// The generator of a tower as a cochain on $P_a$: its values on generators by degree and index.
fn cochain(
    q: &QAlgebra,
    bb: &StreamedBackbone,
    ext: &ScaledExt,
    (a, u, i): Tower,
) -> FxHashMap<(i32, u32), QPoly> {
    let space = ext.space(q, bb, a, u);
    let mut g: FxHashMap<(i32, u32), QPoly> = FxHashMap::default();
    for &pos in ext.reduced(a, u).unwrap().generator(i as usize) {
        let (_, t, x, m, _) = space.decode(q, pos);
        g.entry((t as i32, x)).or_default().push(m);
    }
    g
}

/// The products by the generators of `towers`, each by its cocycle on the bar resolution,
/// pulled back from the classical resolution `res`.
fn bar_products(
    q: &QAlgebra,
    bb: &StreamedBackbone,
    ext: &ScaledExt,
    ops: &OpTable,
    res: &ext::utils::QueryModuleResolution,
    towers: &BTreeSet<Tower>,
) -> anyhow::Result<Vec<BarProduct>> {
    use sseq::coordinates::Bidegree;
    let Some(max_n) = towers.iter().map(|&(a, u, _)| u - a).max() else {
        return Ok(Vec::new());
    };
    let max_a = towers.iter().map(|t| t.0).max().unwrap();
    res.compute_through_stem(Bidegree::n_s(max_n, max_a));
    let cmp = BarComparison::new(res, ops);
    let mut out = Vec::new();
    for &(a, u, i) in towers {
        let g = cochain(q, bb, ext, (a, u, i));
        let birth = ext.reduced(a, u).unwrap().tower(i as usize).0 as i32;
        let gamma = cmp.cocycle_of(q, Tri::new(a, u, birth), &g);
        out.push(BarProduct {
            name: tower_name((a, u, i)),
            gamma,
        });
    }
    Ok(out)
}

/// Eliminates pairs $(\partial u, \partial(\beta u))$ on $\partial u$: the dimension of the
/// span of the $\partial u$, the products left on its pivots, which span the image of the
/// product on it, and the pairs whose $\partial u$ reduces to zero while the product does not,
/// which the module identity forbids.
#[allow(clippy::type_complexity)]
fn eliminate(
    pairs: Vec<(Vec<(u32, u32)>, Vec<(u32, u32)>)>,
) -> (usize, Vec<Vec<(u32, u32)>>, usize) {
    let mut pivots: Vec<(BTreeSet<(u32, u32)>, BTreeSet<(u32, u32)>)> = Vec::new();
    let mut bad = 0;
    for (dx, dbx) in pairs {
        let mut l: BTreeSet<(u32, u32)> = dx.into_iter().collect();
        let mut r: BTreeSet<(u32, u32)> = dbx.into_iter().collect();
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
    let image = pivots
        .into_iter()
        .map(|(_, r)| r.into_iter().collect())
        .collect();
    (kernel, image, bad)
}

/// The products by every generator of `factors` on the kernel of $\tau$, by
/// $\partial(u) \cdot g = \partial(r(g) \cdot u)$, with $r(g) \cdot u$ the product in
/// $\mathrm{Ext}$ over $A_\mathbb{C}/\tau$ of [`Multiplier`].
///
/// Writes `bockstein_products.csv` as `nf,sf,wf,n,s,w,kernel,rank,inconsistent` by the
/// tridegree of the factors and that of the kernel of $\tau$: its dimension, the rank of the
/// products by all the factors there on it, and the inconsistent pairs as in [`eliminate`].
fn bockstein_products(
    options: &Options,
    elements: &Elements,
    complex: &PartialComplex,
    homology: &TauExt,
    mul: &mut Multiplier,
    factors: &[Factor],
) -> anyhow::Result<()> {
    type Tri3 = (i32, i32, i32);
    // By factor tridegree and source tridegree: the images, and the inconsistent pairs.
    let mut images: BTreeMap<(Tri3, Tri3), (usize, Vec<Vec<(u32, u32)>>, usize)> = BTreeMap::new();
    let mut unread = 0usize;
    let dxs: Vec<Option<Vec<(u32, u32)>>> = (0..elements.len() as u32)
        .map(|x| boundary(complex, homology, &[x]))
        .collect();
    for f in factors {
        let c = &homology.classes[f.class as usize];
        let tf = (c.n(), c.h, c.w);
        let mut pairs: BTreeMap<Tri3, Vec<(Vec<(u32, u32)>, Vec<(u32, u32)>)>> = BTreeMap::new();
        for x in 0..elements.len() as u32 {
            let Some(dx) = &dxs[x as usize] else {
                continue;
            };
            let (t, s, w) = (
                complex.deg[x as usize],
                complex.hdeg[x as usize] + 1,
                complex.weight[x as usize] + 1,
            );
            if t - s + tf.0 > options.max_n {
                continue;
            }
            let mut targets: Vec<u32> = Vec::new();
            for e in &f.reduction {
                targets.extend(mul.mul(x, elements.index(e).unwrap()));
            }
            let Some(dfx) = boundary(complex, homology, &odd(targets)) else {
                unread += 1;
                continue;
            };
            pairs
                .entry((t - s, s, w))
                .or_default()
                .push((dx.clone(), dfx));
        }
        for (ts, list) in pairs {
            let (kernel, image, bad) = eliminate(list);
            if kernel == 0 {
                continue;
            }
            let slot = images.entry((tf, ts)).or_insert((kernel, Vec::new(), 0));
            slot.1.extend(image);
            slot.2 += bad;
        }
    }
    let out = options.out.join("bockstein_products.csv");
    let mut w = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(w, "nf,sf,wf,n,s,w,kernel,rank,inconsistent")?;
    let (mut total_rank, mut total_bad) = (0usize, 0usize);
    for (((nf, sf, wf), (n, s, wt)), (kernel, image, bad)) in images {
        let r = rank(image);
        writeln!(w, "{nf},{sf},{wf},{n},{s},{wt},{kernel},{r},{bad}")?;
        total_rank += r;
        total_bad += bad;
    }
    w.flush()?;
    eprintln!(
        "Bockstein products by {} factors: rank {total_rank} in all, {total_bad} inconsistent, \
         {unread} unread",
        factors.len()
    );
    Ok(())
}

/// The odd entries of a list: a sum over $\mathbb{F}_2$.
fn odd(mut v: Vec<u32>) -> Vec<u32> {
    v.sort_unstable();
    let mut out = Vec::with_capacity(v.len());
    for run in v.chunk_by(|p, q| p == q) {
        if run.len() % 2 == 1 {
            out.push(run[0]);
        }
    }
    out
}

/// What multiplies an element in a term of [`Via::Sum`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Part {
    /// Nothing: the element is of an older tower of the same filtration, weight and level.
    Older,
    /// $h_j$.
    H(u8),
    /// The birth element of a tower whose products are known: of [`Via::Chain`], or of
    /// [`Via::Bar`] and exported.
    Tower(Tower),
}

/// How the product by the birth element of a tower of positive filtration is computed.
enum Via {
    /// By its cocycle on the bar resolution, in the export of [`Multiplier::bar`].
    Bar,
    /// Born at level zero, by pulling back along the classical chain map lifting its generator.
    Chain,
    /// By the chain map into $P_\bullet \otimes Q$ lifting its generator.
    Twisted,
    /// As the sum of the elements times their parts.
    Sum(Vec<(Part, u32)>),
}

/// The classical resolution, for the chain maps of [`Via::Chain`], and the range they are
/// lifted through: the generators of $P_a$ with `a <= max_a` in degrees up to `max_t[a]`.
struct Classical<'a> {
    res: Arc<ext::utils::QueryModuleResolution>,
    ops: &'a OpTable,
    max_t: Vec<i32>,
}

impl Classical<'_> {
    /// The chain map lifting the classical cocycle that is the generator of `(a, u, i)`, born at
    /// level zero.
    fn chain_map(
        &self,
        q: &QAlgebra,
        bb: &StreamedBackbone,
        ext: &ScaledExt,
        (a, u, i): Tower,
    ) -> ChainBackbone {
        use ext::{
            chain_complex::{ChainComplex, FreeChainComplex},
            resolution_homomorphism::ResolutionHomomorphism,
        };
        use sseq::coordinates::Bidegree;
        let res = &self.res;
        let max_a = self.max_t.len() as i32 - 1;
        let max_n = (0..=max_a)
            .map(|a| self.max_t[a as usize] - a)
            .max()
            .unwrap();
        let red = ext.reduced(a, u).unwrap();
        let space = ext.space(q, bb, a, u);
        let mut class = vec![0u32; res.number_of_gens_in_bidegree(Bidegree::s_t(a, u))];
        for &pos in red.generator(i as usize) {
            let (_, t, x, m, _) = space.decode(q, pos);
            assert!(
                t as i32 == u && m.iter().all(|&e| e == 0),
                "a generator born at level zero that is not a classical cocycle"
            );
            class[x as usize] ^= 1;
        }
        let hom = ResolutionHomomorphism::from_class(
            String::new(),
            Arc::clone(res),
            Arc::clone(res),
            Bidegree::s_t(a, u),
            &class,
        );
        hom.extend_through_stem(Bidegree::n_s(max_n, max_a));
        let mut values = FxHashMap::default();
        for a2 in a..=max_a {
            let map = hom.get_map(a2);
            let target = res.module(a2 - a);
            for t in u.max(a2)..=self.max_t[a2 as usize] {
                let gens = res.number_of_gens_in_bidegree(Bidegree::s_t(a2, t));
                let rows = (0..gens)
                    .map(|l| self.ops.terms(&target, t - u, map.output(t, l).as_slice()))
                    .collect();
                values.insert((a2, t), rows);
            }
        }
        ChainBackbone::new(&ChainMapTerms { s: a, t: u, values })
    }
}

/// Products in $\mathrm{Ext}$ over $A_\mathbb{C}/\tau$ of elements of $E_1$, using that the ring
/// is commutative: the birth element of a tower is written where it can be as a sum of $h_j$
/// times elements, of older towers, and of birth elements of towers of lower weight whose
/// products are known times elements, and $h_0$ raises the level. A tower born at level zero
/// that is no such sum multiplies by its classical chain map, any other by its chain map into
/// $P_\bullet \otimes Q$ (or its bar cocycle).
struct Multiplier<'a, 'b> {
    elements: &'a Elements,
    ext: &'a ScaledExt,
    q: &'a QAlgebra,
    bb: &'a StreamedBackbone,
    cx: &'a Complex,
    /// With `HPL_CHAINS=0`, none: every tower that is no sum of $h_j$ multiples and older
    /// towers goes by its bar cocycle.
    classical: Option<Classical<'a>>,
    chains: FxHashMap<Tower, Arc<ChainBackbone>>,
    /// Sections of the classical differentials, for the chain maps of [`Via::Twisted`].
    cmp: &'a BarComparison<'a, ext::utils::QueryModuleResolution>,
    /// Whether towers that are no sum go by [`Via::Twisted`] rather than [`Via::Bar`].
    twisted_on: bool,
    /// Whether towers born at level zero go by [`Via::Twisted`] too.
    twisted_all: bool,
    twisted: FxHashMap<Tower, Arc<TwistedChainMap>>,
    /// The transfer that reads the export of the $h_j$, and those products.
    h_transfer: &'a mut Transfer<'b, SavedBackbone>,
    h: &'a [FxHashMap<Tower, Vec<Tower>>],
    /// The transfer that reads the exports of the bar products, which all have the towers of
    /// one, and those products by name.
    bar_transfer: &'a mut Transfer<'b, SavedBackbone>,
    bar: FxHashMap<String, FxHashMap<Tower, Vec<Tower>>>,
    /// The towers of [`Via::Bar`] whose products have been exported.
    exported: rustc_hash::FxHashSet<Tower>,
    /// The products of a tower the export of bar products has no line for.
    empty: FxHashMap<Tower, Vec<Tower>>,
    via: FxHashMap<Tower, Via>,
    /// The products of elements by birth elements of towers.
    memo: FxHashMap<(u32, Tower), Arc<Vec<u32>>>,
}

impl<'a, 'b> Multiplier<'a, 'b> {
    /// A multiplier by the $h_j$ of the export `h_transfer` reads and by the chain maps of
    /// `classical`, with no bar products yet: those are read with `bar_transfer`.
    fn new(
        (elements, ext, q, bb, cx): (
            &'a Elements,
            &'a ScaledExt,
            &'a QAlgebra,
            &'a StreamedBackbone,
            &'a Complex,
        ),
        classical: Option<Classical<'a>>,
        h_transfer: &'a mut Transfer<'b, SavedBackbone>,
        h: &'a [FxHashMap<Tower, Vec<Tower>>],
        bar_transfer: &'a mut Transfer<'b, SavedBackbone>,
        cmp: &'a BarComparison<'a, ext::utils::QueryModuleResolution>,
    ) -> Self {
        Self {
            elements,
            ext,
            q,
            bb,
            cx,
            classical,
            chains: FxHashMap::default(),
            h_transfer,
            h,
            bar_transfer,
            cmp,
            twisted_on: std::env::var("HPL_BAR").map_or(true, |v| v != "1"),
            twisted_all: std::env::var("HPL_TWISTED_ALL").is_ok_and(|v| v == "1"),
            twisted: FxHashMap::default(),
            bar: FxHashMap::default(),
            exported: Default::default(),
            empty: FxHashMap::default(),
            via: FxHashMap::default(),
            memo: FxHashMap::default(),
        }
    }

    /// The level at which tower `t` is born.
    fn birth(&self, (a, u, i): Tower) -> i32 {
        self.ext.reduced(a, u).unwrap().tower(i as usize).0 as i32
    }

    /// The elements at filtration `a`, weight `u` and level `k`.
    fn at(&self, a: i32, u: i32, k: i32) -> Vec<u32> {
        let Some(red) = self.ext.reduced(a, u) else {
            return Vec::new();
        };
        (0..red.towers.len() as u32)
            .filter_map(|i| self.elements.index(&(a, u, i, k)))
            .collect()
    }

    /// The product of `x` by $h_j$.
    fn h_product(&mut self, x: u32, j: u8) -> Vec<u32> {
        let (elements, h) = (self.elements, self.h);
        let e = elements.get(x);
        self.h_transfer.product(elements, &h[j as usize], e, 0)
    }

    /// The product of the element `x` by a part.
    fn part_product(&mut self, x: u32, part: Part) -> Vec<u32> {
        match part {
            Part::Older => vec![x],
            Part::H(j) => self.h_product(x, j),
            Part::Tower(y) => self.by_birth(x, y).to_vec(),
        }
    }

    /// Decides [`Via`] for `t` and for every tower its sum reaches.
    fn decide(&mut self, t: Tower) {
        if self.via.contains_key(&t) {
            return;
        }
        let (a, u, i) = t;
        let b = self.birth(t);
        let target = self.elements.index(&(a, u, i, b)).expect("a birth element");
        // the towers of lower weight whose products are known: born at level zero and going by
        // chain maps, or exported
        let mut known: Vec<Tower> = (self.exported.iter())
            .copied()
            .filter(|&(ay, uy, _)| (1..a).contains(&ay) && uy < u)
            .collect();
        if self.classical.is_some() {
            let keys: Vec<(i32, i32)> = (self.ext.keys().iter())
                .copied()
                .filter(|&(ay, uy)| (1..a).contains(&ay) && uy < u)
                .collect();
            for (ay, uy) in keys {
                for iy in 0..self.ext.reduced(ay, uy).unwrap().towers.len() as u32 {
                    let y = (ay, uy, iy);
                    if self.birth(y) == 0 {
                        self.decide(y);
                        if matches!(self.via[&y], Via::Chain) {
                            known.push(y);
                        }
                    }
                }
            }
        }
        // the span, as reduced vectors with their labels
        let mut rows: Vec<(BTreeSet<u32>, Vec<(Part, u32)>)> = Vec::new();
        let add = |rows: &mut Vec<(BTreeSet<u32>, Vec<(Part, u32)>)>, v: Vec<u32>, l| {
            let mut v: BTreeSet<u32> = v.into_iter().collect();
            let mut labels = vec![l];
            for (r, rl) in rows.iter() {
                if v.contains(r.last().unwrap()) {
                    v = v.symmetric_difference(r).copied().collect();
                    labels.extend(rl.iter().copied());
                }
            }
            if !v.is_empty() {
                rows.push((v, labels));
            }
        };
        for w in self.at(a, u, b) {
            let (_, _, iw, _) = self.elements.get(w);
            if self.birth((a, u, iw)) < b {
                add(&mut rows, vec![w], (Part::Older, w));
            }
        }
        for j in 1..self.h.len() as u8 {
            let (a1, u1) = (a - 1, u - (1 << (j - 1)));
            if a1 < 0 || u1 < 0 {
                continue;
            }
            for z in self.at(a1, u1, b) {
                let v = self.h_product(z, j);
                add(&mut rows, v, (Part::H(j), z));
            }
        }
        known.sort_unstable();
        for y in known {
            let by = self.birth(y);
            if by > b {
                continue;
            }
            for z in self.at(a - y.0, u - y.1, b - by) {
                let v = self.by_birth(z, y).to_vec();
                add(&mut rows, v, (Part::Tower(y), z));
            }
        }
        let mut v = BTreeSet::from([target]);
        let mut labels = Vec::new();
        for (r, rl) in &rows {
            if v.contains(r.last().unwrap()) {
                v = v.symmetric_difference(r).copied().collect();
                labels.extend(rl.iter().copied());
            }
        }
        if !v.is_empty() {
            let via = match &self.classical {
                Some(_) if b == 0 && !self.twisted_all => Via::Chain,
                Some(_) if self.twisted_on => Via::Twisted,
                _ => Via::Bar,
            };
            self.via.insert(t, via);
            return;
        }
        // labels that occur an even number of times cancel
        labels.sort_unstable();
        let mut sum = Vec::new();
        for run in labels.chunk_by(|p, q| p == q) {
            if run.len() % 2 == 1 {
                sum.push(run[0]);
            }
        }
        for &(_, z) in &sum {
            let (az, uz, iz, _) = self.elements.get(z);
            if az >= 1 {
                self.decide((az, uz, iz));
            }
        }
        self.via.insert(t, Via::Sum(sum));
    }

    /// The towers whose products need a bar cocycle and have not been exported.
    fn pending_bar(&self) -> BTreeSet<Tower> {
        (self.via.iter())
            .filter(|(t, v)| matches!(v, Via::Bar) && !self.exported.contains(t))
            .map(|(&t, _)| t)
            .collect()
    }

    /// Takes in the products by the bar cocycles of `towers` that an export wrote, by name.
    fn add_bar(
        &mut self,
        towers: &BTreeSet<Tower>,
        maps: FxHashMap<String, FxHashMap<Tower, Vec<Tower>>>,
    ) {
        self.bar.extend(maps);
        self.exported.extend(towers.iter().copied());
    }

    /// The product of the elements `x` and `e`, as elements.
    fn mul(&mut self, x: u32, e: u32) -> Vec<u32> {
        let (a, u, i, k) = self.elements.get(x);
        let (ae, ue, ie, ke) = self.elements.get(e);
        if ae == 0 {
            assert_eq!(
                (ue, ie),
                (0, 0),
                "a tower of filtration zero besides the unit"
            );
            return self
                .elements
                .index(&(a, u, i, k + ke))
                .into_iter()
                .collect();
        }
        let t = (ae, ue, ie);
        let b = self.birth(t);
        // e is q_0^{ke - b} times the birth element
        let Some(x) = self.elements.index(&(a, u, i, k + ke - b)) else {
            return Vec::new();
        };
        self.by_birth(x, t).to_vec()
    }

    /// The product of `x` by the birth element of `t`.
    fn by_birth(&mut self, x: u32, t: Tower) -> Arc<Vec<u32>> {
        if let Some(hit) = self.memo.get(&(x, t)) {
            return Arc::clone(hit);
        }
        let out = match self.via.get(&t).expect("a tower not decided") {
            Via::Bar => {
                let b = self.birth(t);
                assert!(self.exported.contains(&t), "a bar product not exported");
                let Self {
                    elements,
                    bar_transfer,
                    bar,
                    empty,
                    ..
                } = self;
                let map = bar.get(&tower_name(t)).unwrap_or(empty);
                bar_transfer.product(elements, map, elements.get(x), b)
            }
            Via::Chain => {
                let (q, bb, cx, ext) = (self.q, self.bb, self.cx, self.ext);
                if !self.chains.contains_key(&t) {
                    let classical = self.classical.as_ref().unwrap();
                    let chain = classical.chain_map(q, bb, ext, t);
                    self.chains.insert(t, Arc::new(chain));
                }
                let chain = Arc::clone(&self.chains[&t]);
                let (a, u, i, k) = self.elements.get(x);
                let src = ext.space(q, bb, a, u);
                let tgt = ext.space(q, bb, a + t.0, u + t.1);
                let mut cocycle = Vec::new();
                for &pos in ext.reduced(a, u).unwrap().generator(i as usize) {
                    pullback_column(q, &*chain, cx, &src, &tgt, pos, 0, &mut cocycle);
                }
                let elements = self.elements;
                self.h_transfer
                    .classify(elements, (a + t.0, u + t.1, k), &odd(cocycle))
            }
            Via::Twisted => {
                let (q, bb, ext) = (self.q, self.bb, self.ext);
                if !self.twisted.contains_key(&t) {
                    let max_t = &self.classical.as_ref().unwrap().max_t;
                    let max_p = (ext.keys().iter())
                        .filter(|k| k.0 >= t.0 && k.1 >= t.1)
                        .map(|k| k.1 - t.1)
                        .max()
                        .unwrap_or(0);
                    let g = cochain(q, bb, ext, t);
                    let map = TwistedChainMap::new(
                        self.cmp,
                        q,
                        (t.0, t.1),
                        &g,
                        max_t.len() as i32 - 1 - t.0,
                        max_t,
                        max_p,
                    );
                    self.twisted.insert(t, Arc::new(map));
                }
                let map = Arc::clone(&self.twisted[&t]);
                let b = self.birth(t);
                let (a, u, i, k) = self.elements.get(x);
                let c = cochain(q, bb, ext, (a, u, i));
                let tgt = ext.space(q, bb, a + t.0, u + t.1);
                let cocycle: Vec<u32> = (map.product(self.cmp, q, a, &c).iter())
                    .flat_map(|(&(tz, l), f)| f.iter().map(move |m| (tz, l, *m)))
                    .map(|(tz, l, m)| tgt.pos(q, 0, tz as u16, l, &m))
                    .collect();
                let elements = self.elements;
                self.h_transfer
                    .classify(elements, (a + t.0, u + t.1, k + b), &odd(cocycle))
            }
            Via::Sum(sum) => {
                let mut out = Vec::new();
                for (part, z) in sum.clone() {
                    for y in self.mul(x, z) {
                        out.extend(self.part_product(y, part));
                    }
                }
                odd(out)
            }
        };
        let out = Arc::new(out);
        self.memo.insert((x, t), Arc::clone(&out));
        out
    }
}
