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
use ext::ext_algebra::lin::{Lin, LinRange, RingCell, YonedaProducts};
use ext::{
    ctau::{OpTable, QAlgebra, QPoly, Sections, TwistedChainMap},
    ctau_dual::{DualOptions, Maps},
    ctau_scale::{
        BackboneSource, Complex, OpTables, ScaledExt, StreamedBackbone, needed_operations,
        set_keep_combos,
    },
    koszul_lift::D1Source,
    motivic::{
        partial::PartialComplex,
        tau_one::{Lazy, TauOne, unpack_exponents},
        tensored::{
            map::{CellMap, choose_thetas},
            theta::Thetas,
        },
        transfer::{Element, Elements, Transfer},
    },
    motivic_sphere::{SavedBackbone, TauClass, TauExt},
    save::{SaveKind, ZarrSaveStore},
};
use fp::{matrix::Matrix, prime::ValidPrime, vector::FpVector};
use rustc_hash::FxHashMap;
use sseq::coordinates::{Bidegree, MultiDegree, MultiDegreeGenerator};

/// A concurrent map hashed with Fx.
type DashMap<K, V> = dashmap::DashMap<K, V, std::hash::BuildHasherDefault<rustc_hash::FxHasher>>;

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
    /// `HPL_TAU_ONE=<n>`: checks through stem `n` that the projection of the classical classes
    /// through the comparison at $\tau = 1$ is a basis of the homology at $\tau = 1`
    /// ([`tau_one_check`]).
    tau_one: Option<i32>,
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
            tau_one: std::env::var("HPL_TAU_ONE")
                .ok()
                .map(|n| n.parse())
                .transpose()?,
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
    // HPL_THETA_MAPS=<cap>: theta chosen so that the maps of the E_1 cocycles of level at most
    // one extend, before anything reads it.
    if let Ok(cap) = std::env::var("HPL_THETA_MAPS") {
        let cap: i32 = cap.parse()?;
        let begin = Instant::now();
        let max_s = options.max_n + 2;
        let maps: Vec<CellMap<'_, SavedBackbone>> = (0..elements.len() as u32)
            .filter(|&x| {
                let (a, u, _, k) = elements.get(x);
                k <= 1 && a + k >= 1 && 2 * (2 * u - a) <= options.max_n
            })
            .filter_map(|x| {
                let cells = transfer.element_cells(&elements, x);
                let top = cells.iter().map(|g| g.0).max()?;
                Some(CellMap::new(&thetas, cells, max_s.min(top + 2 * cap)))
            })
            .collect();
        let max_p = cap as u32;
        for c in choose_thetas(&thetas, &maps, max_p, solved) {
            eprintln!("  {c:?}");
        }
        eprintln!(
            "theta chosen for {} maps of level at most one: {:.1?}",
            maps.len(),
            begin.elapsed()
        );
    }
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
                // classes it can land on, which the rounds need not have reached; raising
                // decides orders further, which may ask for more, up to RAISE_PASSES times
                let mut homology = homology;
                let mut need = homology.powers_needed();
                for pass in 0..RAISE_PASSES {
                    let mut by_known: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
                    for (x, need) in bockstein_powers(&complex, &need) {
                        by_known.entry(complex.known[x]).or_default().push(x);
                        complex.known[x] = need;
                    }
                    if by_known.is_empty() {
                        break;
                    }
                    let raised: usize = by_known.values().map(Vec::len).sum();
                    for (known, xs) in by_known {
                        compute(&mut complex, &xs, known + 1);
                    }
                    eprintln!("pass {pass}: raised {raised} elements for the Bockstein");
                    homology = complex.homology(options.max_n + 2);
                    need = homology.powers_needed();
                }
                let short = bockstein_powers(&complex, &need).len();
                eprintln!("{short} elements short of the powers their ∂ needs, left unread");
                free_by_count(&options, &mut homology);
                let (homology, need) = (homology, need);
                let mut table = ProductTable::new(&options, &complex, &homology, &need)?;
                bockstein_h(
                    &options,
                    &elements,
                    &complex,
                    &homology,
                    &need,
                    &mut transfer,
                    &mut table,
                )?;
                let h = read_h(&options.out.join("ctau_export"))?;
                // HPL_H_TRANSFER=<cap>: the products by h_1..h_4 that perturbation transfers to
                // E_1 through tau^cap, checked against the export's products mod tau and as chain
                // maps of the transferred complex; nothing after
                // HPL_MAP_TRANSFER=<cap>: the products by h_1..h_4 again, through the chain maps
                // of their cocycles over the classical algebra, against those of HPL_H_TRANSFER
                // HPL_MAP_RING=<cap>: the products by every class of level at most one
                // (HPL_MAP_LEVEL) through the chain map of its cocycle, checked against
                // h_1..h_4 and each other; the maps are solved HPL_MAP_MARGIN stems past the
                // range, theta HPL_THETA_MARGIN, which must be more
                let map_margin: i32 =
                    std::env::var("HPL_MAP_MARGIN").map_or(0, |v| v.parse().expect("a margin"));
                // HPL_H_RING_OUT=<file>: the class of h_j x for every j >= 1 and class x; nothing
                // after
                if let Ok(path) = std::env::var("HPL_H_RING_OUT") {
                    h_ring_out(&options, (&elements, &homology), &transfer, &path)?;
                    break;
                }
                if let Ok(cap) = std::env::var("HPL_MAP_RING") {
                    map_ring_check(
                        &options,
                        (cap.parse()?, max_stem + map_margin),
                        (&elements, &complex, &homology),
                        &transfer,
                        &thetas,
                    )?;
                    break;
                }
                if let Ok(cap) = std::env::var("HPL_MAP_TRANSFER") {
                    map_transfer_check(
                        &options,
                        (cap.parse()?, solved),
                        (&elements, &complex, &homology),
                        &transfer,
                        &thetas,
                    )?;
                    break;
                }
                if let Ok(cap) = std::env::var("HPL_H_TRANSFER") {
                    h_transfer_check(
                        &options,
                        cap.parse()?,
                        (&elements, &complex, &homology, &need),
                        &transfer,
                        &h,
                    );
                    break;
                }
                let mut factors = factors(&elements, &complex, &homology, options.factor_n);
                // HPL_MAX_LEVEL=K: only the factors reducing mod tau to levels at most K, which
                // generate a subring; at level 0 these are classical classes, whose chain maps are
                // the classical ones, and the chain maps carry more of Q as K grows
                if let Ok(k) = std::env::var("HPL_MAX_LEVEL") {
                    let k: i32 = k.parse().context("HPL_MAX_LEVEL is a level")?;
                    factors.retain(|f| f.reduction.iter().all(|e| e.3 <= k));
                }
                let res = ext::utils::construct_from_save(&options.save)?;
                let (max_a, max_t) = ScaledExt::backbone_range(n_e1);
                let max_t: Vec<i32> = (0..=max_a).map(&max_t).collect();
                let max_n = (0..=max_a).map(|a| max_t[a as usize] - a).max().unwrap();
                res.compute_through_stem(sseq::coordinates::Bidegree::n_s(max_n, max_a));
                eprintln!("classical resolution: rss {:.1} GB", rss_gb());
                // the resolution's own quasi-inverses, batched; HPL_SECTIONS=rref row reduces
                let sections = if std::env::var("HPL_SECTIONS").is_ok_and(|v| v == "rref") {
                    Sections::new(&res, &ops)
                } else {
                    Sections::native(&res, &ops)
                };
                // the products by Lin's ring, unless HPL_LIN=0 asks for Multiplier
                if std::env::var("HPL_LIN").map_or(true, |v| v != "0") {
                    let ring = lin_ring(
                        &options,
                        (&elements, &ext, &q, &bb),
                        &sections,
                        max_t.into(),
                        &transfer,
                        &h,
                    )?;
                    let mut products = LinTimes::new(ring, &elements);
                    let chosen = indecomposables(&mut products, &elements, &homology, &factors);
                    write_factors(&options, &homology, &factors, &chosen)?;
                    bockstein_products(
                        &options, &elements, &complex, &homology, &need, &products, &chosen,
                        &mut table,
                    )?;
                    free_products(
                        &options, &complex, &homology, &products, &chosen, &elements, &mut table,
                    )?;
                    table.finish(&options)?;
                    // HPL_LEIBNIZ=1: whether the transferred differential is a derivation of the
                    // product of E_1
                    if std::env::var_os("HPL_LEIBNIZ").is_some() {
                        leibniz_check(&options, &elements, &complex, &products);
                    }
                    // HPL_PLAIN_RING_OUT=<file>: the class of the product of the cocycles of
                    // g and x in E_1, for g of level at most one as in HPL_MAP_RING_OUT
                    if let Ok(path) = std::env::var("HPL_PLAIN_RING_OUT") {
                        plain_ring(&options, &elements, &homology, &products, &path)?;
                    }
                    eprintln!(
                        "{} factors by Lin's ring: {:.1?}, rss {:.1} GB",
                        factors.len(),
                        begin.elapsed(),
                        rss_gb()
                    );
                    break;
                }
                let mut reductions: Vec<Tower> = (factors.iter())
                    .flat_map(|f| &f.reduction)
                    .filter(|e| e.0 >= 1)
                    .map(|&(a, u, i, _)| (a, u, i))
                    .collect::<BTreeSet<Tower>>()
                    .into_iter()
                    .collect();
                // by weight, so that a tower can be written with the chain maps of lighter ones
                reductions.sort_by_key(|t| (t.1, t.0, t.2));
                // the chain maps are lifted while the towers are decided and multiplied
                maybe_rayon::in_place_scope(|scope| {
                    let mut mul = Multiplier::new(
                        (&elements, &ext, &q, &bb),
                        &sections,
                        max_t.into(),
                        scope,
                        &transfer,
                        &h,
                    );
                    // HPL_ALL_FACTORS=1: every factor, else the indecomposable ones
                    let chosen: Vec<&Factor> =
                        if std::env::var("HPL_ALL_FACTORS").is_ok_and(|v| v == "1") {
                            for &t in &reductions {
                                mul.decide(t);
                            }
                            factors.iter().collect()
                        } else {
                            indecomposables(&mut mul, &elements, &homology, &factors)
                        };
                    eprintln!(
                        "decided {} towers, {} by chain maps: {:.1?}, rss {:.1} GB",
                        mul.via.len(),
                        mul.chains.len(),
                        begin.elapsed(),
                        rss_gb()
                    );
                    write_factors(&options, &homology, &factors, &chosen)?;
                    bockstein_products(
                        &options, &elements, &complex, &homology, &need, &mul, &chosen, &mut table,
                    )?;
                    free_products(
                        &options, &complex, &homology, &mul, &chosen, &elements, &mut table,
                    )?;
                    table.finish(&options)?;
                    let (bytes, terms) = (mul.chains.values())
                        .map(|m| m.footprint())
                        .fold((0, 0), |x, y| (x.0 + y.0, x.1 + y.1));
                    eprintln!(
                        "chain maps: {:.1} GB of coefficients, {terms} indexed terms; {} products \
                         memoized; rss {:.1} GB",
                        bytes as f64 / 1e9,
                        mul.memo.len(),
                        rss_gb()
                    );
                    eprintln!(
                        "{} factors, {} towers, {} by chain maps: {:.1?}",
                        factors.len(),
                        mul.via.len(),
                        mul.chains.len(),
                        begin.elapsed()
                    );
                    anyhow::Ok(())
                })?;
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
    if let Some(n) = options.tau_one {
        tau_one_check(
            &options, n, &transfer, &elements, &complex, &source, &thetas,
        )?;
    }
    eprintln!("done, {:.1?}", begin.elapsed());
    Ok(())
}

/// Checks the products by $h_j$, $1 \leq j \leq 4$, that [`Transfer::h_columns`] transfers
/// through $\tau^{\mathrm{cap}}$: modulo $\tau$ against the export's products, and as chain maps,
/// $\delta^E H + H \delta^E = 0$ in each power where every term it reads is known. On the
/// kernel of $\tau$, against the Bockstein: $h_j \partial u = \partial (h_j u)$, the class of $H$
/// on the cocycles of $\partial u$ against $\partial$ of the product mod $\tau$.
/// The products by $h_1, \ldots, h_4$ by [`Transfer::map_columns`], on the chain maps
/// ([`CellMap`]) of their cocycles, checked as chain maps of the transferred complex and against
/// [`Transfer::h_columns`] on every class whose cocycle they reach: the two are chain maps for the
/// same product, so they agree on classes.
fn map_transfer_check(
    options: &Options,
    (cap, max_n): (u32, i32),
    (elements, complex, homology): (&Elements, &PartialComplex, &TauExt),
    transfer: &Transfer<'_, SavedBackbone>,
    thetas: &Thetas<'_, SavedBackbone>,
) -> anyhow::Result<()> {
    let max_s = options.max_n + 2;
    for j in 1..=4u32 {
        let hw = 1i32 << (j - 1);
        let stem = |(a, u, _, _): Element| 2 * u - a;
        let filtration = |(a, _, _, k): Element| a + k;
        let keep = |x: Element| stem(x) + (1 << j) <= options.max_n && filtration(x) + 2 <= max_s;
        let start = Instant::now();
        let by_h: FxHashMap<u32, Vec<(u32, u32)>> = transfer
            .h_columns(elements, j, cap, keep)
            .into_iter()
            .collect();
        let h_time = start.elapsed();
        let Some(g) = (0..4).find_map(|t| elements.index(&(1, hw, t, 0))) else {
            anyhow::bail!("no element h_{j}");
        };
        let start = Instant::now();
        // The powers of tau through cap only, as the columns are read.
        let map = CellMap::new(
            thetas,
            transfer.element_cells(elements, g),
            max_s.min(1 + 2 * cap as i32),
        );
        map.prepare_through_stem(max_n)
            .map_err(|e| anyhow::anyhow!("no chain map for h_{j}: {e:?}"))?;
        let by_map: FxHashMap<u32, Vec<(u32, u32)>> = transfer
            .map_columns(elements, map.lift(), (1, 2 * hw, 0), cap, keep)
            .into_iter()
            .collect();
        let map_time = start.elapsed();
        let (checked, bad, skipped) = chain_map_check(complex, &by_map, cap);
        // On each class whose cocycle both reach.
        let (mut classes, mut differ, mut unread) = (0usize, 0usize, 0usize);
        for c in &homology.classes {
            if c.rep.is_empty() || !c.rep.iter().all(|x| by_h.contains_key(x)) {
                continue;
            }
            let of = |cols: &FxHashMap<u32, Vec<(u32, u32)>>| {
                let cells = odd(c
                    .rep
                    .iter()
                    .flat_map(|x| cols[x].iter().map(|t| t.0))
                    .collect());
                homology.classify(&cells, c.w + hw)
            };
            let (a, b) = (of(&by_h), of(&by_map));
            classes += 1;
            if a.is_none() || b.is_none() {
                unread += 1;
            } else if a != b {
                if differ < 5 {
                    eprintln!(
                        "  h_{j} on {:?}: by D {a:?}, by the map {b:?}",
                        (c.h, c.t, c.w)
                    );
                }
                differ += 1;
            }
        }
        eprintln!(
            "h_{j} by its chain map: {classes} classes, {differ} differ from h_columns, {unread} \
             not read; chain map {checked} checked, {bad} bad, {skipped} not known; map {:.1?}, \
             h_columns {h_time:.1?}",
            map_time
        );
    }
    Ok(())
}

/// Columns of a map of the transferred complex, by element.
type Columns = FxHashMap<u32, Vec<(u32, u32)>>;

/// The image of a cocycle (elements, each with its power of $\tau$ implicit in its weight) by
/// the map with `cols`, if they reach all of it.
fn apply(cols: &Columns, cocycle: &[u32]) -> Option<Vec<u32>> {
    let mut out = Vec::new();
    for x in cocycle {
        out.extend(cols.get(x)?.iter().map(|t| t.0));
    }
    Some(odd(out))
}

/// Writes to `path` the class of $h_j x$ for every $j \geq 1$ with $h_j$ in range and every class
/// $x$ with the product in range, as `j x class` with the class as [`TauExt::classify`] gives it,
/// by [`Transfer::h_columns`], which needs no chain map.
fn h_ring_out(
    options: &Options,
    (elements, homology): (&Elements, &TauExt),
    transfer: &Transfer<'_, SavedBackbone>,
    path: &str,
) -> anyhow::Result<()> {
    let max_s = options.max_n + 2;
    let stem = |(a, u, _, _): Element| 2 * u - a;
    let filtration = |(a, _, _, k): Element| a + k;
    let cap = (options.max_n + 2) as u32;
    let start = Instant::now();
    let mut lines = Vec::new();
    for j in (1u32..).take_while(|&j| (1 << j) - 1 <= options.max_n) {
        let keep = |x: Element| stem(x) + (1 << j) - 1 <= options.max_n && filtration(x) < max_s;
        let cols: Columns = transfer
            .h_columns(elements, j, cap, keep)
            .into_iter()
            .collect();
        for (i, c) in homology.classes.iter().enumerate() {
            if c.rep.is_empty() || c.t - c.h + (1 << j) - 1 > options.max_n || c.h + 1 > max_s {
                continue;
            }
            let Some(v) = apply(&cols, &c.rep) else {
                continue;
            };
            let w = c.w + (1 << (j - 1));
            lines.push(format!("{j} {i} {:?}", homology.classify(&v, w)));
        }
    }
    std::fs::write(path, lines.join("\n") + "\n")?;
    eprintln!(
        "{} products by h_j written, {:.1?}",
        lines.len(),
        start.elapsed()
    );
    Ok(())
}

/// The products by every class $g$ of level at most one, or `HPL_MAP_LEVEL` (whose cocycle is
/// one of the tensored complex with no corrections from $\iota_\infty$), by
/// [`Transfer::map_columns`] on the chain map of its cocycle ([`CellMap`]) solved through stem
/// `max_n`, checked as chain maps of the transferred complex, against
/// $h_1, \ldots, h_4$ ($g (h_j x) = h_j (g x)$ on every class $x$ both reach) and against each
/// other ($g g' = g' g$).
fn map_ring_check(
    options: &Options,
    (cap, max_n): (u32, i32),
    (elements, complex, homology): (&Elements, &PartialComplex, &TauExt),
    transfer: &Transfer<'_, SavedBackbone>,
    thetas: &Thetas<'_, SavedBackbone>,
) -> anyhow::Result<()> {
    let max_s = options.max_n + 2;
    let stem = |(a, u, _, _): Element| 2 * u - a;
    let filtration = |(a, _, _, k): Element| a + k;
    let classes = &homology.classes;
    let class_stem = |c: &TauClass| c.t - c.h;
    let keep_for = |n: i32, s: i32| {
        move |x: Element| stem(x) + n <= options.max_n && filtration(x) + s <= max_s
    };
    // h_1..h_4.
    let mut h: Vec<(Columns, i32)> = Vec::new();
    for j in 1..=4u32 {
        let cols = transfer.h_columns(elements, j, cap, keep_for(1 << j, 2));
        h.push((cols.into_iter().collect(), 1 << (j - 1)));
    }
    // HPL_MAP_LEVEL=<k>: the classes of level at most k (default one), of stem at most half the
    // range.
    let max_level: i32 = std::env::var("HPL_MAP_LEVEL").map_or(1, |v| v.parse().expect("a level"));
    let start = Instant::now();
    // HPL_MAP_CLASSES=<i,j,...>: only these classes.
    let only: Option<Vec<usize>> = std::env::var("HPL_MAP_CLASSES")
        .ok()
        .map(|v| v.split(',').map(|i| i.parse().expect("a class")).collect());
    let chosen: Vec<usize> = (0..classes.len())
        .filter(|&i| only.as_ref().is_none_or(|o| o.contains(&i)))
        .filter(|&c| {
            let c = &classes[c];
            c.h >= 1
                && c.t - 2 * c.w <= max_level
                && 2 * class_stem(c) <= options.max_n
                && !c.rep.is_empty()
        })
        .collect();
    let mut maps: Vec<(usize, Columns)> = Vec::new();
    let (mut checked, mut bad, mut skipped) = (0usize, 0usize, 0usize);
    for &c in &chosen {
        let cl = &classes[c];
        let mut cells: Vec<ext::tau_lift::Gen> = (cl.rep.iter())
            .flat_map(|&x| transfer.element_cells(elements, x))
            .collect();
        cells.sort_unstable();
        let mut odd_cells = Vec::new();
        for run in cells.chunk_by(|a, b| a == b) {
            if run.len() % 2 == 1 {
                odd_cells.push(run[0]);
            }
        }
        let top = odd_cells.iter().map(|g| g.0).max().unwrap();
        let map = CellMap::new(thetas, odd_cells, max_s.min(top + 2 * cap as i32));
        let k = cl.t - 2 * cl.w;
        // The default solution, one with no solution left unknown. One of level at least two
        // need not extend up the resolution either, which the solve finds only as it reads the
        // cells above: such a map is left unknown too.
        let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // Through the largest degree of a cell read; of level at most one, through stem
            // max_n, which reads no further.
            let prepared = if k <= 1 {
                map.prepare_through_stem_with(max_n, |_, _| false)
                    .1
                    .map_or(Ok(()), Err)
            } else {
                let keep = keep_for(class_stem(cl), cl.h + 1);
                let top = (0..elements.len() as u32)
                    .filter(|&x| keep(elements.get(x)))
                    .flat_map(|x| transfer.element_cells(elements, x))
                    .map(|g| ext::koszul_lift::gen_degree(&g))
                    .max()
                    .unwrap_or(0);
                map.prepare_through_degree(top)
            };
            if let Err(e) = prepared {
                return Err(format!("{e:?}"));
            }
            Ok(transfer.map_columns(
                elements,
                map.lift(),
                (cl.h, cl.t, k),
                cap,
                keep_for(class_stem(cl), cl.h + 1),
            ))
        }));
        let read = match read {
            Ok(Ok(read)) => read,
            Ok(Err(e)) => {
                eprintln!("  no chain map for {:?}: {e}", (cl.h, cl.t, cl.w));
                continue;
            }
            Err(payload) => {
                let why = (payload.downcast_ref::<String>().map(String::as_str))
                    .or_else(|| payload.downcast_ref::<&str>().copied())
                    .unwrap_or("?");
                eprintln!("  no chain map for {:?}: {why}", (cl.h, cl.t, cl.w));
                continue;
            }
        };
        let cols: Columns = read.into_iter().collect();
        let (a, b, s) = chain_map_check(complex, &cols, cap);
        (checked, bad, skipped) = (checked + a, bad + b, skipped + s);
        maps.push((c, cols));
    }
    eprintln!(
        "{} classes of level at most {max_level}: maps {:.1?}; chain map {checked} checked, \
         {bad} bad, {skipped} not known",
        maps.len(),
        start.elapsed()
    );
    // g (h_j x) = h_j (g x).
    let (mut same, mut differ, mut unread) = (0usize, 0usize, 0usize);
    for (c, cols) in &maps {
        let wg = classes[*c].w;
        for (hj, wh) in &h {
            for x in classes.iter().filter(|x| x.h >= 1) {
                let (Some(a), Some(b)) = (
                    apply(hj, &x.rep).and_then(|v| apply(cols, &v)),
                    apply(cols, &x.rep).and_then(|v| apply(hj, &v)),
                ) else {
                    unread += 1;
                    continue;
                };
                let w = x.w + wg + wh;
                let (a, b) = (homology.classify(&a, w), homology.classify(&b, w));
                if a.is_some() && a == b {
                    same += 1;
                } else {
                    if differ < 5 {
                        eprintln!(
                            "  g {:?} h_j {wh} x {:?}: g(hx) {a:?}, h(gx) {b:?}",
                            (classes[*c].h, classes[*c].t, wg),
                            (x.h, x.t, x.w)
                        );
                    }
                    differ += 1;
                }
            }
        }
    }
    eprintln!("g h_j = h_j g: {same} agree, {differ} differ, {unread} not reached");
    // HPL_REPS_OUT=<file>: the cocycle of every class, by cell.
    if let Ok(path) = std::env::var("HPL_REPS_OUT") {
        let lines: Vec<String> = (classes.iter().enumerate())
            .map(|(i, c)| format!("{i} {:?}", c.rep))
            .collect();
        std::fs::write(&path, lines.join("\n") + "\n")?;
    }
    // HPL_MAP_RING_OUT=<file>: the class of g x for every class g with a map and every class x.
    if let Ok(path) = std::env::var("HPL_MAP_RING_OUT") {
        let lines: Vec<String> = (maps.iter())
            .flat_map(|(c, cols)| {
                (0..classes.len()).filter_map(move |x| {
                    let (g, y) = (&classes[*c], &classes[x]);
                    let v = apply(cols, &y.rep)?;
                    Some(format!("{c} {x} {:?}", homology.classify(&v, g.w + y.w)))
                })
            })
            .collect();
        std::fs::write(&path, lines.join("\n") + "\n")?;
        eprintln!("{} products by the maps written", lines.len());
    }
    // g g' = g' g.
    let (mut same, mut differ, mut unread) = (0usize, 0usize, 0usize);
    for (i, (c, cols)) in maps.iter().enumerate() {
        for (c2, cols2) in &maps[i + 1..] {
            let (g, g2) = (&classes[*c], &classes[*c2]);
            let (Some(a), Some(b)) = (apply(cols, &g2.rep), apply(cols2, &g.rep)) else {
                unread += 1;
                continue;
            };
            let w = g.w + g2.w;
            let (a, b) = (homology.classify(&a, w), homology.classify(&b, w));
            if a.is_some() && a == b {
                same += 1;
            } else {
                if differ < 5 {
                    eprintln!(
                        "  {:?} {:?}: {a:?} against {b:?}",
                        (g.h, g.t, g.w),
                        (g2.h, g2.t, g2.w)
                    );
                }
                differ += 1;
            }
        }
    }
    eprintln!("g g' = g' g: {same} agree, {differ} differ, {unread} not reached");
    Ok(())
}

/// The terms $(\delta H + H \delta)(x)$ of each power of $\tau$ through `cap` of the columns `hx`
/// of a map of the transferred complex, wherever they are known: how many are checked, not
/// zero, and not known.
fn chain_map_check(
    complex: &PartialComplex,
    hx: &FxHashMap<u32, Vec<(u32, u32)>>,
    cap: u32,
) -> (usize, usize, usize) {
    let (mut checked, mut bad, mut skipped) = (0usize, 0usize, 0usize);
    for (&x, hcol) in hx {
        let dcol = &complex.columns[x as usize];
        for e in 1..=cap {
            let mut sum: Vec<u32> = Vec::new();
            let mut known = complex.known[x as usize] >= e;
            for &(z, f) in dcol.iter().filter(|t| t.1 <= e) {
                match hx.get(&z) {
                    Some(hz) => sum.extend(hz.iter().filter(|t| t.1 == e - f).map(|t| t.0)),
                    None => known = false,
                }
            }
            for &(z, f) in hcol.iter().filter(|t| t.1 < e) {
                known &= complex.known[z as usize] >= e - f;
                let dz = &complex.columns[z as usize];
                sum.extend(dz.iter().filter(|t| t.1 == e - f).map(|t| t.0));
            }
            if !known {
                skipped += 1;
                continue;
            }
            checked += 1;
            if !odd(sum).is_empty() {
                bad += 1;
            }
        }
    }
    (checked, bad, skipped)
}

fn h_transfer_check(
    options: &Options,
    cap: u32,
    (elements, complex, homology, need): (
        &Elements,
        &PartialComplex,
        &TauExt,
        &FxHashMap<(i32, i32), u32>,
    ),
    transfer: &Transfer<'_, SavedBackbone>,
    h: &[FxHashMap<Tower, Vec<Tower>>],
) {
    let max_s = options.max_n + 2;
    for j in 1..h.len().min(5) as u32 {
        let start = Instant::now();
        let stem = |(a, u, _, _): Element| 2 * u - a;
        let filtration = |(a, _, _, k): Element| a + k;
        // The source of a term of the check is two filtrations below its target.
        let keep = |x: Element| stem(x) + (1 << j) <= options.max_n && filtration(x) + 2 <= max_s;
        let cols = transfer.h_columns(elements, j, cap, keep);
        let mut hx: FxHashMap<u32, Vec<(u32, u32)>> = cols.into_iter().collect();
        // HPL_H_CONTROL=1: the corrections dropped, which the chain map check must catch
        if std::env::var("HPL_H_CONTROL").is_ok() {
            hx.values_mut().for_each(|c| c.retain(|t| t.1 == 0));
        }
        let (mut leading, mut leading_bad) = (0usize, 0usize);
        let mut corrections: BTreeMap<u32, usize> = BTreeMap::new();
        for (&x, col) in &hx {
            let mut got: Vec<u32> = col.iter().filter(|t| t.1 == 0).map(|t| t.0).collect();
            got.sort_unstable();
            let mut want = transfer.product(elements, &h[j as usize], elements.get(x), 0);
            want.sort_unstable();
            leading += 1;
            if got != want {
                if leading_bad < 5 {
                    eprintln!(
                        "  h_{j} mod tau on {:?}: transferred {got:?}, export {want:?}",
                        elements.get(x)
                    );
                }
                leading_bad += 1;
            }
            for &(_, e) in col.iter().filter(|t| t.1 > 0) {
                *corrections.entry(e).or_default() += 1;
            }
        }
        // (delta H + H delta)(x) in power e.
        let (mut checked, mut bad, mut skipped) = (0usize, 0usize, 0usize);
        for (&x, hcol) in &hx {
            let dcol = &complex.columns[x as usize];
            for e in 1..=cap {
                let mut sum: Vec<u32> = Vec::new();
                let mut known = complex.known[x as usize] >= e;
                for &(z, f) in dcol.iter().filter(|t| t.1 <= e) {
                    match hx.get(&z) {
                        Some(hz) => sum.extend(hz.iter().filter(|t| t.1 == e - f).map(|t| t.0)),
                        None => known = false,
                    }
                }
                for &(z, f) in hcol.iter().filter(|t| t.1 < e) {
                    known &= complex.known[z as usize] >= e - f;
                    let dz = &complex.columns[z as usize];
                    sum.extend(dz.iter().filter(|t| t.1 == e - f).map(|t| t.0));
                }
                if !known {
                    skipped += 1;
                    continue;
                }
                let sum = odd(sum);
                checked += 1;
                if !sum.is_empty() {
                    if bad < 5 {
                        eprintln!(
                            "  h_{j} not a chain map at {:?}, tau^{e}: {sum:?}",
                            elements.get(x)
                        );
                    }
                    bad += 1;
                }
            }
        }
        // h_j on the classes of the boundaries, against the boundaries of the products.
        let (mut bock, mut bock_bad, mut bock_unread, mut bock_short) = (0usize, 0, 0, 0);
        let hw = 1i32 << (j - 1);
        for &x in hx.keys() {
            let (Some(dx), Some(dhx)) = (
                boundary(complex, homology, need, &[x]),
                boundary(
                    complex,
                    homology,
                    need,
                    &transfer.product(elements, &h[j as usize], elements.get(x), 0),
                ),
            ) else {
                bock_unread += 1;
                continue;
            };
            if dx.is_empty() {
                continue;
            }
            let mut cells: Vec<u32> = Vec::new();
            for &(c, _) in &dx {
                cells.extend(&homology.classes[c as usize].rep);
            }
            // The cocycle is closed through the least power its cells' differentials are known
            // to, each shifted by the power it enters with; its product is read below that.
            let wx = complex.weight[x as usize] + 1;
            let cells = odd(cells);
            let below = (cells.iter())
                .map(|&z| complex.known[z as usize] as i32 + complex.weight[z as usize] - wx)
                .min()
                .unwrap_or(i32::MAX)
                .max(0) as u32;
            let mut product: Vec<u32> = Vec::new();
            let mut whole = true;
            for &z in &cells {
                match hx.get(&z) {
                    Some(col) => product.extend(col.iter().map(|t| t.0)),
                    None => whole = false,
                }
            }
            if !whole {
                bock_unread += 1;
                continue;
            }
            let w = complex.weight[x as usize] + 1 + hw;
            let product = odd(product);
            let got = if product.is_empty() {
                Some(Vec::new())
            } else {
                homology.classify_below(&product, w, below).map(|mut v| {
                    v.retain(|t| t.1 < below);
                    v.sort_unstable();
                    v
                })
            };
            let mut dhx = dhx;
            if dhx.iter().any(|t| t.1 >= below) {
                bock_short += 1;
            }
            dhx.retain(|t| t.1 < below);
            bock += 1;
            if got.as_ref() != Some(&dhx) {
                if bock_bad < 8 {
                    let info = |c: u32| {
                        let k = &homology.classes[c as usize];
                        (c, k.order, k.known, k.known_out)
                    };
                    let terms: Vec<_> = (got.iter().flatten().chain(&dhx))
                        .map(|&(c, _)| info(c))
                        .collect();
                    let sources: Vec<_> = dx.iter().map(|&(c, _)| info(c)).collect();
                    eprintln!(
                        "  h_{j} on the boundary of {:?}: transferred {got:?}, Bockstein {dhx:?}; \
                         dx {dx:?} {sources:?}; targets {terms:?}",
                        elements.get(x)
                    );
                }
                bock_bad += 1;
            }
        }
        eprintln!(
            "h_{j}: on boundaries {bock_bad} of {bock} differ from the Bockstein below the powers \
             known ({bock_unread} unread, {bock_short} with Bockstein terms at or above them)"
        );
        eprintln!(
            "h_{j}: {} elements, mod tau {leading_bad} of {leading} differ from the export; \
             corrections by power {corrections:?}; chain map: {bad} of {checked} fail \
             ({skipped} not known); {:.1?}",
            hx.len(),
            start.elapsed()
        );
    }
}

/// Adds the sorted list `v` to the reduced rows `rows`, keyed by their first entry; false if it is
/// in their span.
fn insert_sparse(rows: &mut FxHashMap<u32, Vec<u32>>, mut v: Vec<u32>) -> bool {
    while let Some(&p) = v.first() {
        match rows.get(&p) {
            Some(r) => v = xor_sorted(&v, r),
            None => {
                rows.insert(p, v);
                return true;
            }
        }
    }
    false
}

/// Exclusive or of sorted lists.
fn xor_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut v: Vec<u32> = a.iter().chain(b).copied().collect();
    v.sort_unstable();
    let mut out = Vec::with_capacity(v.len());
    for run in v.chunk_by(|x, y| x == y) {
        if run.len() % 2 == 1 {
            out.push(run[0]);
        }
    }
    out
}

/// Checks through stem `max_n` the comparison at $\tau = 1$: for each generator $z$ of the
/// classical resolution $F$, the cochain $\psi^* z$ on the tensored resolution (the cells whose
/// image under [`TauOne`] has the constant term $z$) is projected to $E_1$ by the perturbed
/// projection of [`Transfer::projection_cells`]. At $\tau = 1$ the transferred complex has the
/// homology of the classical $\mathrm{Ext}$, and the projections must be cycles there whose classes
/// are a basis, in each stem and filtration.
fn tau_one_check(
    options: &Options,
    max_n: i32,
    transfer: &Transfer<'_, SavedBackbone>,
    elements: &Elements,
    complex: &PartialComplex,
    source: &D1Source<'_, SavedBackbone>,
    thetas: &Thetas<'_, SavedBackbone>,
) -> anyhow::Result<()> {
    let begin = Instant::now();
    let max_s = (0..elements.len() as u32)
        .map(|i| elements.get(i))
        .filter(|e| 2 * e.1 - e.0 <= max_n)
        .map(|e| e.0 + e.3)
        .max()
        .unwrap_or(0);
    // HPL_TAU_ONE_CAP=0 projects by p alone, which the perturbation must correct.
    let full = (max_s / 2 + 1) as u32;
    let cap = match std::env::var("HPL_TAU_ONE_CAP") {
        Ok(c) if !c.is_empty() => c.parse()?,
        _ => full,
    };
    // psi moves a cell down in level at the same degree, so it needs F through the top degree at
    // every level.
    let classical = SavedBackbone::read(&options.save, max_s + 1, |_| max_n + max_s + 2)?;
    thetas.prepare(full);
    let lazy = Lazy::new(source, thetas, full);
    let mut tau_one = TauOne::new(&classical, &lazy, max_n + max_s + 2);
    // HPL_TAU_ONE_RANDOM=<seed>: the free choices of the corrections at random.
    if let Ok(d) = std::env::var("HPL_TAU_ONE_DEPTH") {
        tau_one.depth = d.parse()?;
    }
    if let Ok(seed) = std::env::var("HPL_TAU_ONE_RANDOM") {
        tau_one.random = seed.parse()?;
    }
    let mut keys: Vec<(i32, i32, i32)> = (0..elements.len() as u32)
        .map(|i| elements.get(i))
        .filter(|e| 2 * e.1 - e.0 <= max_n && e.0 + e.3 >= 1)
        .map(|e| (e.0, e.1, e.3))
        .collect();
    keys.sort_unstable();
    keys.dedup();
    let chains: Vec<((i32, i32, i32), Vec<Vec<ext::tau_lift::Gen>>)> = keys
        .iter()
        .map(|&key| (key, transfer.projection_cells(key, cap)))
        .collect();
    let mut seeds: Vec<ext::tau_lift::Gen> = chains.iter().flat_map(|c| c.1.concat()).collect();
    seeds.sort_unstable();
    seeds.dedup();
    eprintln!(
        "tau = 1: {} keys, {} cells in the projections, {:.1?}",
        keys.len(),
        seeds.len(),
        begin.elapsed()
    );
    // HPL_TAU_ONE_SEED=a,t,i,k_0,...: first lifts on that cell alone.
    if let Ok(v) = std::env::var("HPL_TAU_ONE_SEED") {
        let x: Vec<i32> = v.split(',').map(|e| e.parse().unwrap()).collect();
        let mut g: ext::tau_lift::Gen = (x[0], (x[1], x[2] as u32), Default::default());
        for (j, &e) in x[3..].iter().enumerate() {
            g.2[j] = e as u16;
        }
        let mut alone = TauOne::new(&classical, &lazy, max_n + max_s + 2);
        alone.extend(&[g]);
        eprintln!(
            "tau = 1, {g:?} alone: psi on {} cells, {} classes left, {} not cycles",
            alone.psi.len(),
            alone.left,
            alone.not_cycles
        );
    }
    // HPL_TAU_ONE_ALL=<m>: psi on every cell of stem at most m too.
    if let Some(m) = std::env::var("HPL_TAU_ONE_ALL")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        let all = ext::motivic::tau_one::cells_through(&classical, m, max_s + 1);
        eprintln!("tau = 1: {} cells of stem at most {m}", all.len());
        seeds.extend(all);
        seeds.sort_unstable();
        seeds.dedup();
    }
    tau_one.extend(&seeds);
    eprintln!(
        "tau = 1: psi on {} cells, {} corrections, carried choices used at {} levels, {} classes \
         left, {} not cycles, {:.1?}",
        tau_one.psi.len(),
        tau_one.corrections,
        tau_one.carried_used,
        tau_one.left,
        tau_one.not_cycles,
        begin.elapsed()
    );
    eprintln!(
        "tau = 1: seconds in reductions, psi(Theta g), forced changes, level equations: {:.1?}; \
         {} backtracks",
        tau_one.seconds, tau_one.backtracks
    );
    // the projection of each classical generator, as sorted elements
    let mut projected: FxHashMap<(i32, (i32, u32)), Vec<u32>> = FxHashMap::default();
    for ((a, u, k), cells) in &chains {
        let s = a + k;
        let mut vals: FxHashMap<(i32, u32), Vec<bool>> = FxHashMap::default();
        for (j, chain) in cells.iter().enumerate() {
            for &g in chain {
                for z in tau_one.constants(g) {
                    let v = vals.entry(z).or_insert_with(|| vec![false; cells.len()]);
                    v[j] ^= true;
                }
            }
        }
        for (z, v) in vals {
            let found = transfer.elements_of(elements, (*a, *u, *k), &v);
            let entry = projected.entry((s, z)).or_default();
            *entry = xor_sorted(entry, &{
                let mut f = found;
                f.sort_unstable();
                f
            });
        }
    }
    let boundary = |v: &[u32]| -> Vec<u32> {
        let ys: Vec<u32> = v
            .iter()
            .flat_map(|&x| complex.columns[x as usize].iter().map(|&(y, _)| y))
            .collect();
        xor_sorted(&ys, &[])
    };
    let mut by_ns: FxHashMap<(i32, i32), Vec<u32>> = FxHashMap::default();
    for i in 0..elements.len() as u32 {
        let e = elements.get(i);
        by_ns.entry((2 * e.1 - e.0, e.0 + e.3)).or_default().push(i);
    }
    let mut tau_ext = complex.homology(max_n + 2);
    free_by_count(options, &mut tau_ext);
    let mut classes_at: FxHashMap<(i32, i32), Vec<usize>> = FxHashMap::default();
    for (i, c) in tau_ext.classes.iter().enumerate() {
        classes_at.entry((c.n(), c.h)).or_default().push(i);
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(options.out.join("tau_one.csv"))?);
    writeln!(out, "n,s,w,class,order,image")?;
    // T on the classes: free ones a basis of classical Ext, the others zero
    let (mut t_good, mut t_bad, mut undecided) = (0, 0, 0);
    // by (n, s): T of each free class, with its index
    let mut free_t: FxHashMap<(i32, i32), Vec<(usize, Vec<u32>)>> = FxHashMap::default();
    let (mut good, mut bad, mut classes) = (0, 0, 0);
    for s in 1..=max_s {
        for n in 0..=max_n {
            let gens = ext::tau_lift::Backbone::num_gens(&classical, s, n + s) as u32;
            let here = by_ns.get(&(n, s)).map_or(&[][..], |v| &v[..]);
            let above = by_ns.get(&(n + 1, s - 1)).map_or(&[][..], |v| &v[..]);
            let min_known = (here.iter().chain(above))
                .map(|&x| complex.known[x as usize])
                .min()
                .unwrap_or(u32::MAX);
            let mut image = FxHashMap::default();
            for &x in above {
                insert_sparse(&mut image, boundary(&[x]));
            }
            let mut kernel_rows = FxHashMap::default();
            let rank_d = here
                .iter()
                .filter(|&&x| insert_sparse(&mut kernel_rows, boundary(&[x])))
                .count();
            let homology = here.len() - rank_d - image.len();
            let (mut cycles, mut independent) = (0, 0);
            // the boundaries, then the projections tagged by their generator
            let mut tagged: FxHashMap<u32, (Vec<u32>, Vec<u32>)> = (image.iter())
                .map(|(&p, v)| (p, (v.clone(), Vec::new())))
                .collect();
            for z in 0..gens {
                let v = projected.remove(&(s, (n + s, z))).unwrap_or_default();
                cycles += usize::from(boundary(&v).is_empty());
                independent += usize::from(insert_sparse(&mut image, v.clone()));
                insert_tagged(&mut tagged, v, vec![z]);
            }
            let (mut free_images, mut wrong) = (Vec::new(), 0);
            for &i in classes_at.get(&(n, s)).map_or(&[][..], |v| &v[..]) {
                let c = &tau_ext.classes[i];
                let mut v = c.rep.clone();
                v.sort_unstable();
                let Some(t) = reduce_tagged(&tagged, v) else {
                    wrong += 1;
                    continue;
                };
                let order = match (c.order, c.known) {
                    (Some(o), _) => o.to_string(),
                    (None, u32::MAX) => {
                        free_images.push(t.clone());
                        free_t.entry((n, s)).or_default().push((i, t.clone()));
                        "free".to_string()
                    }
                    (None, p) => {
                        undecided += 1;
                        format!(">{p}")
                    }
                };
                if c.order.is_some() && !t.is_empty() {
                    wrong += 1;
                }
                let image: Vec<String> = t.iter().map(|z| z.to_string()).collect();
                writeln!(out, "{n},{s},{},{i},{order},{}", c.w, image.join(" "))?;
            }
            let mut rank_rows = FxHashMap::default();
            let rank = (free_images.iter())
                .filter(|t| insert_sparse(&mut rank_rows, (*t).clone()))
                .count();
            if wrong == 0 && free_images.len() == gens as usize && rank == gens as usize {
                t_good += usize::from(gens > 0);
            } else {
                t_bad += 1;
                eprintln!(
                    "tau = 1 at ({n}, {s}): T of {} free classes of rank {rank} for {gens} \
                     classical, {wrong} wrong",
                    free_images.len()
                );
            }
            let ok = cycles == gens as usize
                && independent == gens as usize
                && homology == gens as usize;
            if ok {
                good += usize::from(gens > 0);
                classes += gens as usize;
            } else {
                bad += 1;
                eprintln!(
                    "tau = 1 at ({n}, {s}): {gens} classical, homology {homology}, {cycles} \
                     cycles, {independent} independent, known through tau^{min_known}"
                );
            }
        }
    }
    eprintln!(
        "tau = 1: the projections are a basis of the homology at {good} of {} nonzero (n, s) \
         ({classes} classes), and it is wrong at {bad}, {:.1?}",
        good + bad,
        begin.elapsed()
    );
    // h_j c for the free classes c: h_j T(c) in the free classes of its degree, each with weight at
    // least that of h_j c, as a sum of tau-multiples requires
    let mut hj =
        std::io::BufWriter::new(std::fs::File::create(options.out.join("tau_one_hj.csv"))?);
    writeln!(hj, "j,class,n,s,w,product")?;
    let (mut products, mut low_weight, mut with_multiples) = (0, 0, 0);
    for (&(n, s), cs) in &free_t {
        for j in 0..4 {
            let (n2, s2) = (n + (1 << j) - 1, s + 1);
            if n2 > max_n || s2 > max_s {
                continue;
            }
            let wj = if j == 0 { 0 } else { 1 << (j - 1) };
            let mut basis: FxHashMap<u32, (Vec<u32>, Vec<u32>)> = FxHashMap::default();
            for (i, t) in free_t.get(&(n2, s2)).into_iter().flatten() {
                insert_tagged(&mut basis, t.clone(), vec![*i as u32]);
            }
            // h_j x_z: the z' whose differential has Sq(2^j) z
            let mut hz: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
            let t2 = n2 + s2;
            for z2 in 0..ext::tau_lift::Backbone::num_gens(&classical, s2, t2) as u32 {
                for (r, (tz, z)) in ext::tau_lift::Backbone::terms(&classical, s2, t2, z2) {
                    if tz == n + s && unpack_exponents(r) == [1 << j] {
                        hz.entry(z).or_default().push(z2);
                    }
                }
            }
            for (c, t) in cs {
                let w = tau_ext.classes[*c].w + wj;
                let v: Vec<u32> = xor_sorted(
                    &t.iter()
                        .flat_map(|z| hz.get(z).into_iter().flatten().copied())
                        .collect::<Vec<_>>(),
                    &[],
                );
                let Some(classes) = reduce_tagged(&basis, v) else {
                    low_weight += 1;
                    continue;
                };
                products += 1;
                let terms: Vec<String> = (classes.iter())
                    .map(|&i| {
                        let wi = tau_ext.classes[i as usize].w;
                        if wi < w {
                            low_weight += 1;
                        }
                        if wi > w {
                            with_multiples += 1;
                        }
                        format!("{i}:{}", wi - w)
                    })
                    .collect();
                writeln!(hj, "{j},{c},{n},{s},{w},{}", terms.join(" "))?;
            }
        }
    }
    eprintln!(
        "tau = 1: {products} products h_j c of free classes, {with_multiples} terms tau^k y with k > \
         0, {low_weight} terms of too low a weight (must be 0)"
    );
    eprintln!(
        "tau = 1: T takes the free classes to a basis of classical Ext and the others to zero at \
         {t_good} nonzero (n, s), not at {t_bad}; {undecided} classes undecided"
    );
    Ok(())
}

/// Adds the sorted list `v`, tagged by the sorted list `tags`, to the reduced rows `rows`.
fn insert_tagged(
    rows: &mut FxHashMap<u32, (Vec<u32>, Vec<u32>)>,
    mut v: Vec<u32>,
    mut tags: Vec<u32>,
) {
    while let Some(&p) = v.first() {
        match rows.get(&p) {
            Some((r, t)) => {
                v = xor_sorted(&v, r);
                tags = xor_sorted(&tags, t);
            }
            None => {
                rows.insert(p, (v, tags));
                return;
            }
        }
    }
}

/// The tags of the combination of `rows` that gives `v`, if any.
fn reduce_tagged(rows: &FxHashMap<u32, (Vec<u32>, Vec<u32>)>, mut v: Vec<u32>) -> Option<Vec<u32>> {
    let mut tags = Vec::new();
    while let Some(&p) = v.first() {
        let (r, t) = rows.get(&p)?;
        v = xor_sorted(&v, r);
        tags = xor_sorted(&tags, t);
    }
    Some(tags)
}

/// Marks free the classes of undecided order at the $(n, s)$ where the classes free or of undecided
/// order are as many as classical Ext (`RANKS`): inverting $\tau$ takes the free classes to a basis
/// of classical Ext, so each of them is free there.
fn free_by_count(options: &Options, homology: &mut TauExt) {
    let Some(ranks) = &options.ranks else {
        return;
    };
    let max_n = options.max_n;
    let in_range = |c: &TauClass| c.n() <= max_n && c.h <= max_n + 1 && c.n() >= 0;
    let mut free: FxHashMap<(i32, i32), usize> = FxHashMap::default();
    for c in homology
        .classes
        .iter()
        .filter(|c| in_range(c) && c.order.is_none())
    {
        *free.entry((c.n(), c.h)).or_default() += 1;
    }
    let mut decided = 0;
    for c in homology.classes.iter_mut().filter(|c| in_range(c)) {
        let b = (c.n(), c.h);
        let matches = free.get(&b).copied().unwrap_or(0) == ranks.get(&b).copied().unwrap_or(0);
        if c.order.is_none() && c.known != u32::MAX && matches {
            c.known = u32::MAX;
            decided += 1;
        }
    }
    eprintln!("against classical: {decided} classes of undecided order free by the count");
}

/// Writes the homology of `complex` to `generators.csv`, as `n,s,w,order,count`: `order` is `free`,
/// or `>P` where nothing hits the class through $\tau^P$ and more is not known, and `count` is
/// `matches` where the classes with either are as many as classical Ext, which makes each of them
/// free, and they are returned free. Returns it with the $(n, s)$ where they outnumber classical
/// Ext.
///
/// Inverting $\tau$ gives classical Ext, so an excess is a differential not computed, and fewer is
/// an error.
#[allow(clippy::type_complexity)]
fn report(
    options: &Options,
    complex: &PartialComplex,
) -> anyhow::Result<(TauExt, Vec<(i32, i32)>)> {
    let max_n = options.max_n;
    let mut homology = complex.homology(max_n + 2);
    let in_range = |c: &TauClass| c.n() <= max_n && c.h <= max_n + 1 && c.n() >= 0;
    let mut free: FxHashMap<(i32, i32), usize> = FxHashMap::default();
    for c in homology.classes.iter().filter(|c| in_range(c)) {
        if c.order.is_none() {
            *free.entry((c.n(), c.h)).or_default() += 1;
        }
    }
    let count = |of: &FxHashMap<(i32, i32), usize>, b| of.get(&b).copied().unwrap_or(0);
    free_by_count(options, &mut homology);
    let mut orders: BTreeMap<String, usize> = Default::default();
    let mut rows = Vec::new();
    for c in homology.classes.iter().filter(|c| in_range(c)) {
        let order = match (c.order, c.known) {
            (Some(o), _) => o.to_string(),
            (None, u32::MAX) => "free".to_string(),
            (None, p) => format!(">{p}"),
        };
        *orders.entry(order.clone()).or_default() += 1;
        rows.push((c.n(), c.h, c.w, order));
    }
    eprintln!("generators by order: {orders:?}");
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

/// The most times the elements are raised for the Bockstein, each pass deciding orders further,
/// which may ask for more: the rest is left unread.
const RAISE_PASSES: usize = 32;

/// The elements whose $\partial$ needs more powers of $\tau$ than known, with the power, by
/// [`TauExt::powers_needed`].
fn bockstein_powers(
    complex: &PartialComplex,
    need: &FxHashMap<(i32, i32), u32>,
) -> Vec<(usize, u32)> {
    (0..complex.known.len())
        .filter_map(|x| {
            let need = *need.get(&(complex.hdeg[x] + 1, complex.deg[x]))?;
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
    need: &FxHashMap<(i32, i32), u32>,
    transfer: &mut Transfer<'_, SavedBackbone>,
    table: &mut ProductTable,
) -> anyhow::Result<()> {
    let h = read_h(&options.out.join("ctau_export"))?;
    let boundary = |xs: &[u32]| boundary(complex, homology, need, xs);
    type Key = (i32, i32, i32, u8);
    // By source tridegree and j: the pairs (∂u, ∂(h_j u)).
    let mut pairs: BTreeMap<Key, Vec<(Vec<(u32, u32)>, Vec<(u32, u32)>)>> = BTreeMap::new();
    let mut unread: Vec<(u32, String, String)> = Vec::new();
    for x in 0..elements.len() as u32 {
        let (a, u, i, k) = elements.get(x);
        let Some(dx) = boundary(&[x]) else {
            unread.push((
                x,
                String::new(),
                unread_reason(complex, homology, need, &[x]),
            ));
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
                let reason = unread_reason(complex, homology, need, &targets);
                unread.push((x, format!("h{j}"), reason));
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
        let (pivots, bad) = eliminate(list);
        let rank = rank(pivots.iter().map(|p| p.1.clone()));
        if !pivots.is_empty() && n <= options.max_n {
            writeln!(f, "{n},{s},{w},{j},{},{rank},{bad}", pivots.len())?;
            table.write(&format!("h{j}"), (n, s, w), &pivots)?;
        }
        total_rank += rank;
        total_bad += bad;
    }
    f.flush()?;
    write_unread(options, complex, "unread_h.csv", &unread)?;
    eprintln!(
        "Bockstein h_j products: rank {total_rank} in all, {total_bad} inconsistent, {} unread",
        unread.len()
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
/// does not classify or an element's $\delta$ is not known through the power `need` asks.
/// Why [`boundary`] gives `None` on `xs`: an element known to too few powers of $\tau$, or a
/// coboundary that is not classified.
fn unread_reason(
    complex: &PartialComplex,
    homology: &TauExt,
    need: &FxHashMap<(i32, i32), u32>,
    xs: &[u32],
) -> String {
    let Some(&x0) = xs.first() else {
        return String::new();
    };
    let n = *need
        .get(&(complex.hdeg[x0 as usize] + 1, complex.deg[x0 as usize]))
        .unwrap_or(&0);
    if let Some(&x) = xs.iter().find(|&&x| complex.known[x as usize] < n) {
        return format!(
            "element {x} known to {} of {n} powers",
            complex.known[x as usize]
        );
    }
    let ys: Vec<u32> = odd(xs
        .iter()
        .flat_map(|&x| complex.columns[x as usize].iter().map(|&(y, _)| y))
        .collect());
    let w = complex.weight[x0 as usize] + 1;
    let below = need
        .get(&(complex.hdeg[x0 as usize] + 1, complex.deg[x0 as usize]))
        .copied()
        .unwrap_or(u32::MAX);
    (homology.unclassified(&ys, w, below)).unwrap_or_else(|| "classified".into())
}

/// Writes the unread pairs `(x, factor, reason)` to `name` in the output directory, `x` by its
/// tridegree and the factor as given.
fn write_unread(
    options: &Options,
    complex: &PartialComplex,
    name: &str,
    unread: &[(u32, String, String)],
) -> anyhow::Result<()> {
    let mut w = std::io::BufWriter::new(std::fs::File::create(options.out.join(name))?);
    writeln!(w, "n,s,w,factor,reason")?;
    for (x, factor, reason) in unread {
        let x = *x as usize;
        let (t, s, wt) = (complex.deg[x], complex.hdeg[x] + 1, complex.weight[x] + 1);
        writeln!(w, "{},{s},{wt},{factor},\"{reason}\"", t - s)?;
    }
    w.flush()?;
    Ok(())
}

fn boundary(
    complex: &PartialComplex,
    homology: &TauExt,
    need: &FxHashMap<(i32, i32), u32>,
    xs: &[u32],
) -> Option<Vec<(u32, u32)>> {
    let Some(&x0) = xs.first() else {
        return Some(Vec::new());
    };
    let n = *need
        .get(&(complex.hdeg[x0 as usize] + 1, complex.deg[x0 as usize]))
        .unwrap_or(&0);
    if xs.iter().any(|&x| complex.known[x as usize] < n) {
        return None;
    }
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
    // the classes here are read below the power needed, which is all δ is known to
    let below = need
        .get(&(complex.hdeg[x0 as usize] + 1, complex.deg[x0 as usize]))
        .copied()
        .unwrap_or(u32::MAX);
    let mut v = homology.classify_below(&odd, complex.weight[x0 as usize] + 1, below)?;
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

/// Factors whose reductions mod $\tau$ span those of all factors modulo the products
/// $r(g) r(C)$, $g$ a factor chosen in a lower tridegree and $C$ any factor, chosen tridegree by
/// tridegree in order of stem and filtration, with the towers of their reductions decided as they
/// are found.
///
/// On the kernel of $\tau$ a factor acts as any class with its reduction, since $\tau$-multiples
/// act as zero there: so if $r(B) = \sum r(g_i) r(C_i)$, then $B$ acts as $\sum g_i C_i$, and the
/// products by the factors chosen determine those by the rest. Factors have positive filtration,
/// so the products landing in a tridegree come from lower ones.
fn indecomposables<'f>(
    mul: &mut impl Products,
    elements: &Elements,
    homology: &TauExt,
    factors: &'f [Factor],
) -> Vec<&'f Factor> {
    use maybe_rayon::prelude::*;
    type Tri3 = (i32, i32, i32);
    let tri = |f: &Factor| {
        let c = &homology.classes[f.class as usize];
        (c.n(), c.h, c.w)
    };
    let indices = |f: &Factor| -> Vec<u32> {
        odd((f.reduction.iter())
            .map(|e| elements.index(e).unwrap())
            .collect())
    };
    let mut by_tri: BTreeMap<Tri3, Vec<&Factor>> = BTreeMap::new();
    for f in factors {
        by_tri.entry(tri(f)).or_default().push(f);
    }
    for fs in by_tri.values_mut() {
        fs.sort_by_key(|f| f.class);
    }
    let mut chosen: Vec<&Factor> = Vec::new();
    for (&t, fs) in &by_tri {
        let pairs: Vec<(&Factor, &Factor)> = (chosen.iter())
            .filter_map(|&g| {
                let tg = tri(g);
                Some((g, by_tri.get(&(t.0 - tg.0, t.1 - tg.1, t.2 - tg.2))?))
            })
            .flat_map(|(g, cs)| cs.iter().map(move |&c| (g, c)))
            .collect();
        let m = &*mul;
        let products: Vec<Vec<u32>> = (pairs.into_maybe_par_iter())
            .map(|(g, c)| {
                let rg = indices(g);
                let mut v = Vec::new();
                for x in indices(c) {
                    v.extend(m.times(x, &rg));
                }
                odd(v)
            })
            .collect();
        // echelon on the largest entry
        let mut rows: Vec<BTreeSet<u32>> = Vec::new();
        let reduce = |v: Vec<u32>, rows: &mut Vec<BTreeSet<u32>>| {
            let mut r: BTreeSet<u32> = v.into_iter().collect();
            for p in rows.iter() {
                if r.contains(p.last().unwrap()) {
                    r = r.symmetric_difference(p).copied().collect();
                }
            }
            let new = !r.is_empty();
            if new {
                rows.push(r);
            }
            new
        };
        for v in products {
            reduce(v, &mut rows);
        }
        for &b in fs {
            if !reduce(indices(b), &mut rows) {
                continue;
            }
            mul.chosen(b);
            chosen.push(b);
        }
    }
    chosen
}

/// Writes `factors.csv` as `n,s,w,chosen,classes` by tridegree: how many of the factors there
/// are multiplied by, of how many; and `indecomposables.csv`, each factor chosen with the levels
/// of the elements of $E_1$ in its reduction mod $\tau$.
fn write_factors(
    options: &Options,
    homology: &TauExt,
    factors: &[Factor],
    chosen: &[&Factor],
) -> anyhow::Result<()> {
    let mut counts: BTreeMap<(i32, i32, i32), (usize, usize)> = BTreeMap::new();
    let tri = |f: &Factor| {
        let c = &homology.classes[f.class as usize];
        (c.n(), c.h, c.w)
    };
    for f in factors {
        counts.entry(tri(f)).or_default().1 += 1;
    }
    for f in chosen {
        counts.entry(tri(f)).or_default().0 += 1;
    }
    let mut w = std::io::BufWriter::new(std::fs::File::create(options.out.join("factors.csv"))?);
    writeln!(w, "n,s,w,chosen,classes")?;
    for ((n, s, wt), (c, all)) in counts {
        writeln!(w, "{n},{s},{wt},{c},{all}")?;
    }
    w.flush()?;
    // each factor chosen, with the levels of the elements of E_1 in its reduction mod tau
    let out = options.out.join("indecomposables.csv");
    let mut w = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(w, "n,s,w,class,levels")?;
    for f in chosen {
        let (n, s, wt) = tri(f);
        let levels: BTreeSet<i32> = f.reduction.iter().map(|e| e.3).collect();
        let levels: Vec<String> = levels.iter().map(|k| k.to_string()).collect();
        writeln!(w, "{n},{s},{wt},{},{}", f.class, levels.join(" "))?;
    }
    w.flush()?;
    Ok(())
}

/// Products of elements of $E_1$ in $\mathrm{Ext}$ over $A_\mathbb{C}/\tau$, as the factors
/// of products are chosen.
trait Products: Sync {
    /// The product of `x` with the sum of the elements `ys` of one degree, sorted.
    fn times(&self, x: u32, ys: &[u32]) -> Vec<u32>;

    /// Readies the products by `f`, before any are asked for.
    fn chosen(&mut self, f: &Factor);
}

impl Products for Multiplier<'_, '_, '_> {
    fn times(&self, x: u32, ys: &[u32]) -> Vec<u32> {
        odd(ys.iter().flat_map(|&y| self.mul(x, y)).collect())
    }

    /// Decides the towers of the reduction of `f`, in order of weight.
    fn chosen(&mut self, f: &Factor) {
        let mut towers: Vec<Tower> = (f.reduction.iter())
            .filter(|e| e.0 >= 1)
            .map(|&(a, u, i, _)| (a, u, i))
            .collect();
        towers.sort_by_key(|t| (t.1, t.0, t.2));
        for t in towers {
            self.decide(t);
        }
    }
}

/// The products of the ring by Lin's method, which reads them off its basis monomials, from any
/// thread.
struct LinTimes<'a, 'b> {
    ring: Lin<3, CtauProducts<'a, 'b>>,
    elements: &'a Elements,
    /// The basis of the ring in the degrees asked, by [`Lin::ring_cell`].
    cells: dashmap::DashMap<[i32; 3], Arc<RingCell>>,
}

impl<'a, 'b> LinTimes<'a, 'b> {
    /// The products of `ring`, whose basis is that of `elements`.
    fn new(ring: Lin<3, CtauProducts<'a, 'b>>, elements: &'a Elements) -> Self {
        Self {
            ring,
            elements,
            cells: Default::default(),
        }
    }

    /// The ring's basis at `c`.
    fn cell(&self, c: MultiDegree<3>) -> Arc<RingCell> {
        if let Some(cell) = self.cells.get(&c.coords()) {
            return Arc::clone(&cell);
        }
        let cell = Arc::new(
            self.ring
                .ring_cell(c)
                .expect("a factor in the range of the ring"),
        );
        Arc::clone(self.cells.entry(c.coords()).or_insert(cell).value())
    }
}

impl Products for LinTimes<'_, '_> {
    fn times(&self, x: u32, ys: &[u32]) -> Vec<u32> {
        let Some(&y0) = ys.first() else {
            return Vec::new();
        };
        let b = MultiDegree::new(element_degree(self.elements.get(x)));
        let c = MultiDegree::new(element_degree(self.elements.get(y0)));
        let products = self.ring.products();
        // no elements there, as above the filtrations kept
        if products.dimension(b + c) == 0 {
            return Vec::new();
        }
        let cell = self.cell(c);
        let mut v = FpVector::new(fp::prime::TWO, products.dimension(b));
        v.set_entry(products.position[&x], 1);
        let matrix = (self.ring.right_products(b, &v, c, &cell))
            .expect("a product in the range of the ring");
        let mut out = FpVector::new(fp::prime::TWO, matrix.columns());
        for y in ys {
            out.add(&matrix.row(products.position[y]).to_owned(), 1);
        }
        let to = products.elements_in(b + c);
        let mut xs: Vec<u32> = out.iter_nonzero().map(|(i, _)| to[i]).collect();
        xs.sort_unstable();
        xs
    }

    fn chosen(&mut self, _: &Factor) {}
}

/// The format of the products store and the method its data is made by; changed whenever either
/// is, so that a store is only extended the way it was made.
const STORE_VERSION: u32 = 1;

/// The highest stem and filtration of the differentials in [`resolution_fingerprint`].
const FINGERPRINT_STEM: i32 = 20;

/// The filtration beyond the stem that [`ProductTable`] stores: every stem but 0 has nothing
/// beyond it, and the tower of $h_0$ in stem 0, which reaches as far as the run, is cut where every
/// store reaches, a store being through stem [`FINGERPRINT_STEM`] at least.
const STORE_EXCESS: i32 = FINGERPRINT_STEM + 2;
const FINGERPRINT_S: i32 = 4;

/// The sources of the method the products store is made by, which [`code_fingerprint`] hashes.
const METHOD_SOURCES: [&str; 5] = [
    include_str!("motivic_hpl.rs"),
    include_str!("../src/ext_algebra/lin.rs"),
    include_str!("../src/ctau.rs"),
    include_str!("../src/ctau_scale.rs"),
    include_str!("../src/motivic_sphere.rs"),
];

/// The 64-bit FNV-1a hash of `bytes`, fixed by its definition, unlike the hashers of std.
fn fnv1a(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// A hash of the differentials of `res` through [`FINGERPRINT_STEM`] and [`FINGERPRINT_S`]: two
/// resolutions of one module, say one minimal and one by Nassau's algorithm, differ in it.
fn resolution_fingerprint(res: &ext::utils::QueryModuleResolution) -> anyhow::Result<String> {
    use ext::chain_complex::{ChainComplex, FreeChainComplex};
    let mut bytes = Vec::new();
    for s in 1..=FINGERPRINT_S {
        let d = res.differential(s);
        for t in s..=s + FINGERPRINT_STEM {
            for l in 0..res.number_of_gens_in_bidegree(Bidegree::s_t(s, t)) {
                bytes.extend([s, t, l as i32].map(i32::to_le_bytes).concat());
                d.output(t, l).to_bytes(&mut bytes)?;
            }
        }
    }
    Ok(format!("{:016x}", fnv1a(bytes)))
}

/// A hash of [`METHOD_SOURCES`] without comments or whitespace, so that only changes to the code
/// itself change it.
fn code_fingerprint() -> String {
    let code = METHOD_SOURCES.iter().flat_map(|src| {
        src.lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .flat_map(|l| l.bytes().filter(|b| !b.is_ascii_whitespace()))
    });
    format!("{:016x}", fnv1a(code))
}

/// Binds `store` to the recipe of this run and logs the run in it. The recipe is everything the
/// data depends on but the range: the complex, the resolution, the sections, the windows and
/// [`STORE_VERSION`]; a store made by another is refused. The code must also be that of the last
/// run logged, unless HPL_STORE_SAME_METHOD=1 vouches that a change leaves the data as it was, which
/// the log records.
fn bind_store(
    options: &Options,
    sections: &Sections<ext::utils::QueryModuleResolution>,
    store: &ZarrSaveStore,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        options.max_n >= FINGERPRINT_STEM,
        "a products store needs the resolution through stem {FINGERPRINT_STEM}"
    );
    let saved = ZarrSaveStore::read_root_attributes(&options.save)?;
    let resolution: serde_json::Map<String, serde_json::Value> = (saved.into_iter())
        .filter(|(k, _)| ["prime", "algebra_prefix", "module_spec"].contains(&k.as_str()))
        .collect();
    let recipe = serde_json::json!({
        "version": STORE_VERSION,
        "complex": options.cx.name,
        "resolution": resolution,
        "resolution_fingerprint": resolution_fingerprint(sections.resolution())?,
        "sections": if sections.is_native() { "native" } else { "rref" },
        "windows": if std::env::var("HPL_LIN_T").is_ok_and(|v| v == "1") { "t" } else { "stems" },
        "theta_margin": options.margin,
    });
    store.bind_recipe(&recipe)?;
    let code = code_fingerprint();
    let vouched = std::env::var("HPL_STORE_SAME_METHOD").is_ok_and(|v| v == "1");
    if let Some(last) = store.runs()?.last()
        && last["code"] != code.as_str()
    {
        anyhow::ensure!(
            vouched,
            "the store at {:?} was last extended by other code ({}, commit {}) than this ({code}); \
             use a new store, or set HPL_STORE_SAME_METHOD=1 if the change leaves the data as it was",
            store.path(),
            last["code"],
            last["commit"],
        );
    }
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .args(["-C", env!("CARGO_MANIFEST_DIR")])
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    let since_epoch = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs();
    store.log_run(serde_json::json!({
        "max_n": options.max_n,
        "code": code,
        "commit": git(&["rev-parse", "HEAD"]),
        "dirty": git(&["status", "--porcelain", "--", "."]).map(|s| !s.is_empty()),
        "vouched": vouched,
        "unix_time": since_epoch,
    }))?;
    Ok(())
}

/// Writes `maps.csv`: for each chain map of the ring, the degree `[n, s, w]` of its class, its
/// filtration `a`, weight `u` and level `k` (the degree in the $q_i$, $s = a + k$), the components
/// lifted, the highest degree kept in each, the bytes of its coefficients, and the degrees of the
/// indecomposable factors of its basis monomial.
fn write_maps(options: &Options, ring: &Lin<3, CtauProducts>) -> anyhow::Result<()> {
    let products = ring.products();
    let mut factors: Vec<String> = vec![String::new(); products.maps.len()];
    for mono in &ring.basis {
        if let Some(i) = mono.map() {
            let degrees: Vec<String> = (mono.factors.iter())
                .map(|&j| {
                    let [n, s, w] = ring.gens[j as usize].degree().coords();
                    format!("{n}:{s}:{w}")
                })
                .collect();
            factors[i] = degrees.join(" ");
        }
    }
    let mut w = std::io::BufWriter::new(std::fs::File::create(options.out.join("maps.csv"))?);
    writeln!(w, "n,s,w,a,u,k,components,max_p,bytes,factors")?;
    for (m, factors) in products.maps.iter().zip(&factors) {
        let Some(map) = &m.map else { continue };
        let max_p: Vec<String> = map.max_p().iter().map(|p| p.to_string()).collect();
        let (n, s) = (2 * m.u - m.a, m.a + m.k);
        writeln!(
            w,
            "{n},{s},{},{},{},{},{},{},{},{factors}",
            m.u,
            m.a,
            m.u,
            m.k,
            max_p.len(),
            max_p.join(" "),
            map.footprint().0
        )?;
    }
    w.flush()?;
    Ok(())
}

/// The ring $\mathrm{Ext}$ over $A_\mathbb{C}/\tau$ by Lin's method through the stem past those
/// of `options`, checked against [`Multiplier`] on the products by the generators that are not read
/// off, for the elements of up to `HPL_LIN_CHECK` degrees each.
/// Where the products are kept: HPL_STORE, by default `products.zarr` in the output directory;
/// none with HPL_LIN=0, whose [`Multiplier`] keeps nothing.
fn products_store(options: &Options) -> Option<PathBuf> {
    if std::env::var("HPL_LIN").is_ok_and(|v| v == "0") {
        return None;
    }
    Some(
        std::env::var("HPL_STORE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| options.out.join("products.zarr")),
    )
}

fn lin_ring<'a, 'b>(
    options: &Options,
    (elements, ext, q, bb): (
        &'a Elements,
        &'a ScaledExt,
        &'a QAlgebra,
        &'a StreamedBackbone,
    ),
    sections: &'a Sections<'a, ext::utils::QueryModuleResolution>,
    max_t: Arc<[i32]>,
    transfer: &'a Transfer<'b, SavedBackbone>,
    h: &'a [FxHashMap<Tower, Vec<Tower>>],
) -> anyhow::Result<Lin<3, CtauProducts<'a, 'b>>> {
    let begin = Instant::now();
    let path = products_store(options).context("Lin's ring keeps a store")?;
    let store = ZarrSaveStore::create(&path)?;
    bind_store(options, sections, &store)?;
    let mut products = CtauProducts::new(
        (elements, ext, q, bb),
        sections,
        Arc::clone(&max_t),
        transfer,
        h,
        Some(store.subgroup("ctau_lin")?),
    );
    products.open()?;
    let max_s = products.basis.keys().map(|c| c[1]).max().unwrap_or(0);
    // through the stem past those of options, where the boundaries of products land
    let range = LinRange {
        min_n: 0,
        max_n: options.max_n + 1,
        max_s,
    };
    // HPL_LIN_T=1: windows of t, else of stems
    let mut ring = if std::env::var("HPL_LIN_T").is_ok_and(|v| v == "1") {
        Lin::ring(products)
    } else {
        Lin::ring(products)
            .by_stem()
            .with_store(store.subgroup("lin")?)?
    };
    ring.extend(range, None)?;
    write_maps(options, &ring)?;
    let gens = &ring.gens;
    eprintln!(
        "Lin: {} generators ({} not read off), {} basis monomials, {} maps ({} extended, {} read), {} \
         relations: {:.1?}, rss {:.1} GB",
        gens.len(),
        gens.iter().filter(|g| g.s() != 1).count(),
        ring.basis.len(),
        ring.maps(),
        ring.products().extended,
        ring.products().loaded,
        ring.relations,
        begin.elapsed(),
        rss_gb()
    );
    let per_gen: usize = std::env::var("HPL_LIN_CHECK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if per_gen == 0 {
        return Ok(ring);
    }
    let degrees: Vec<MultiDegree<3>> = ring
        .products()
        .basis
        .keys()
        .map(|&c| MultiDegree::new(c))
        .collect();
    let gens: Vec<MultiDegreeGenerator<3>> =
        ring.gens.iter().copied().filter(|g| g.s() != 1).collect();
    let (mut checked, mut wrong) = (0usize, 0usize);
    maybe_rayon::in_place_scope(|scope| {
        let mut mul = Multiplier::new((elements, ext, q, bb), sections, max_t, scope, transfer, h);
        let basis = &ring.products().basis.clone();
        for g in gens {
            let c = g.degree();
            let Some(cell) = ring.ring_cell(c) else {
                continue;
            };
            let es: Vec<u32> = basis[&c.coords()].clone();
            let mut towers: Vec<Tower> = es
                .iter()
                .map(|&e| elements.get(e))
                .filter(|e| e.0 >= 1)
                .map(|(a, u, i, _)| (a, u, i))
                .collect();
            towers.sort_by_key(|t| (t.1, t.0, t.2));
            for t in towers {
                mul.decide(t);
            }
            // spread over the range: every so many degrees
            let fit: Vec<&MultiDegree<3>> = (degrees.iter())
                .filter(|&&b| range.contains(b + c) && b.s() >= 1)
                .collect();
            let step = (fit.len() / per_gen).max(1);
            for &&b in fit.iter().step_by(step) {
                for (xi, &x) in basis[&b.coords()].iter().enumerate() {
                    let mut v = FpVector::new(fp::prime::TWO, basis[&b.coords()].len());
                    v.set_entry(xi, 1);
                    let Some(lin) = ring.right_products(b, &v, c, &cell) else {
                        continue;
                    };
                    let to = &basis.get(&(b + c).coords());
                    for (y, &e) in es.iter().enumerate() {
                        let theirs = odd(mul.mul(x, e));
                        let mut ours: Vec<u32> = (lin.row(y).iter_nonzero())
                            .map(|(i, _)| to.unwrap()[i])
                            .collect();
                        ours.sort_unstable();
                        checked += 1;
                        if ours != theirs {
                            if wrong < 10 {
                                eprintln!(
                                    "Lin differs: {x} {:?} . {e} {:?}: {ours:?} against {theirs:?}",
                                    elements.get(x),
                                    elements.get(e)
                                );
                            }
                            wrong += 1;
                        }
                    }
                }
            }
        }
    });
    eprintln!("Lin against the chain maps of the towers: {checked} products, {wrong} differ");
    Ok(ring)
}

/// The size a part of a round of saved chain maps is cut at, below the 4 GiB a stored element can
/// hold; a single map larger than this has a part to itself.
const ROUND_PART_BYTES: usize = 1 << 30;

/// Reads into `saved` the chain maps of one part of a round, each a name and its bytes, both
/// prefixed by their lengths.
fn read_part(saved: &mut FxHashMap<String, Vec<u8>>, mut r: &[u8]) -> anyhow::Result<()> {
    while !r.is_empty() {
        let mut chunk = || -> anyhow::Result<Vec<u8>> {
            let (len, rest) = r.split_at(4);
            let len = u32::from_le_bytes(len.try_into()?) as usize;
            let (chunk, rest) = rest.split_at(len);
            r = rest;
            Ok(chunk.to_vec())
        };
        let name = String::from_utf8(chunk()?)?;
        let map = chunk()?;
        saved.insert(name, map);
    }
    Ok(())
}

/// $\mathrm{Ext}$ over $A_\mathbb{C}/\tau$ as an algebra for [`Lin`], graded by stem, filtration
/// and weight: its basis in a degree is the elements of $E_1$ there, which share their filtration,
/// weight and level; the products by the $h_j$ are read off the tower export, and the chain maps
/// are [`TwistedChainMap`]s of the classes.
struct CtauProducts<'a, 'b> {
    elements: &'a Elements,
    ext: &'a ScaledExt,
    q: &'a QAlgebra,
    bb: &'a StreamedBackbone,
    sections: &'a Sections<'a, ext::utils::QueryModuleResolution>,
    max_t: Arc<[i32]>,
    h_transfer: &'a Transfer<'b, SavedBackbone>,
    h: &'a [FxHashMap<Tower, Vec<Tower>>],
    /// The elements in each degree `[n, s, w]`, and the position of each in its degree.
    basis: BTreeMap<[i32; 3], Vec<u32>>,
    position: FxHashMap<u32, usize>,
    maps: Vec<CtauMap>,
    /// The number of times a map was lifted over a larger corner.
    extended: usize,
    /// Where the maps are saved: [`SaveKind::ChainMap`] at the bidegrees `(round, part)` holds the
    /// maps lifted further in that round of [`YonedaProducts::lift`], each written whole into one
    /// part, so that the last round holding a map has all of it. A round is cut into parts of about
    /// [`ROUND_PART_BYTES`], since a stored element holds less than 4 GiB. A store is written by
    /// one run at a time.
    store: Option<ZarrSaveStore>,
    /// The rounds written, the maps found in them by name, and the number of maps read.
    rounds: i32,
    saved: FxHashMap<String, Vec<u8>>,
    loaded: usize,
}

/// The chain map of a class of [`CtauProducts`]: its name in the store, its filtration, weight and
/// level, its cochain on $P_a$, the weights it is read to on each component, and the map lifted
/// that far.
struct CtauMap {
    name: String,
    a: i32,
    u: i32,
    k: i32,
    cochain: FxHashMap<(i32, u32), QPoly>,
    reads: Vec<i32>,
    map: Option<TwistedChainMap>,
}

/// The degree `[n, s, w]` of an element of $E_1$.
fn element_degree((a, u, _, k): Element) -> [i32; 3] {
    [2 * u - a, a + k, u]
}

impl<'a, 'b> CtauProducts<'a, 'b> {
    /// Reads the maps of every round in the store.
    fn open(&mut self) -> anyhow::Result<()> {
        let Some(store) = &self.store else {
            return Ok(());
        };
        let part = |round, part| store.read(SaveKind::ChainMap, Bidegree::n_s(round, part));
        while part(self.rounds, 0)?.is_some() {
            let mut parts = 0;
            while let Some(data) = part(self.rounds, parts)? {
                parts += 1;
                read_part(&mut self.saved, &data)?;
            }
            self.rounds += 1;
        }
        Ok(())
    }

    /// The algebra of the elements `elements`, with the products by the $h_j$ of `h`.
    fn new(
        (elements, ext, q, bb): (
            &'a Elements,
            &'a ScaledExt,
            &'a QAlgebra,
            &'a StreamedBackbone,
        ),
        sections: &'a Sections<'a, ext::utils::QueryModuleResolution>,
        max_t: Arc<[i32]>,
        h_transfer: &'a Transfer<'b, SavedBackbone>,
        h: &'a [FxHashMap<Tower, Vec<Tower>>],
        store: Option<ZarrSaveStore>,
    ) -> Self {
        let mut basis: BTreeMap<[i32; 3], Vec<u32>> = BTreeMap::new();
        for x in 0..elements.len() as u32 {
            basis
                .entry(element_degree(elements.get(x)))
                .or_default()
                .push(x);
        }
        let position = (basis.values())
            .flat_map(|xs| xs.iter().enumerate().map(|(i, &x)| (x, i)))
            .collect();
        Self {
            elements,
            ext,
            q,
            bb,
            sections,
            max_t,
            h_transfer,
            h,
            basis,
            position,
            maps: Vec::new(),
            extended: 0,
            store,
            rounds: 0,
            saved: FxHashMap::default(),
            loaded: 0,
        }
    }

    /// The elements of a degree.
    fn elements_in(&self, d: MultiDegree<3>) -> &[u32] {
        self.basis.get(&d.coords()).map_or(&[], Vec::as_slice)
    }

    /// Adds the elements `xs` of degree `d` to `out`.
    fn add_elements(&self, d: MultiDegree<3>, xs: &[u32], mut out: fp::vector::FpSliceMut) {
        for &x in xs {
            debug_assert_eq!(element_degree(self.elements.get(x)), d.coords());
            out.add_basis_element(self.position[&x], 1);
        }
    }
}

impl YonedaProducts<3> for CtauProducts<'_, '_> {
    fn prime(&self) -> ValidPrime {
        fp::prime::TWO
    }

    fn dimension(&self, d: MultiDegree<3>) -> usize {
        self.elements_in(d).len()
    }

    fn degrees(&self, t: std::ops::Range<i32>, max_s: i32) -> Vec<MultiDegree<3>> {
        let mut out: Vec<MultiDegree<3>> = (self.basis.keys())
            .filter(|&&[n, s, _]| t.contains(&(n + s)) && s <= max_s)
            .map(|&c| MultiDegree::new(c))
            .collect();
        out.sort_by_key(|d| (d.t(), d.s(), d.coords()[2]));
        out
    }

    /// Those by the $h_j$: $h_0$ raises the level, and the others are in the tower export.
    fn reads_off(&self, g: MultiDegreeGenerator<3>) -> bool {
        g.s() == 1
    }

    fn read_off(&self, g: MultiDegreeGenerator<3>, d: MultiDegree<3>) -> Matrix {
        let to = d + g.degree();
        let xs = self.elements_in(d);
        let mut out = Matrix::new(fp::prime::TWO, xs.len(), self.dimension(to));
        for (r, &x) in xs.iter().enumerate() {
            let (a, u, i, k) = self.elements.get(x);
            let products: Vec<u32> = if g.n() == 0 {
                self.elements.index(&(a, u, i, k + 1)).into_iter().collect()
            } else {
                let j = (g.n() + 1).trailing_zeros() as usize;
                self.h_transfer
                    .product(self.elements, &self.h[j], (a, u, i, k), 0)
            };
            self.add_elements(to, &products, out.row_mut(r));
        }
        out
    }

    fn add_map(&mut self, d: MultiDegree<3>, class: &FpVector) {
        let xs = self.elements_in(d);
        // A store extended past this run's range holds windows whose generators lie outside it.
        let &first = xs.first().unwrap_or_else(|| {
            panic!(
                "a chain map at {:?}, where E_1 has nothing in this run: the store reaches past \
                 this range, so run it at the largest range it was extended to",
                d.coords()
            )
        });
        let (a, u, _, k) = self.elements.get(first);
        let mut sum: FxHashMap<(i32, u32), std::collections::HashSet<_>> = FxHashMap::default();
        for (i, _) in class.iter_nonzero() {
            let (_, _, tower, _) = self.elements.get(xs[i]);
            for (key, poly) in cochain(self.q, self.bb, self.ext, (a, u, tower)) {
                let slot = sum.entry(key).or_default();
                for m in poly {
                    if !slot.remove(&m) {
                        slot.insert(m);
                    }
                }
            }
        }
        let cochain = (sum.into_iter())
            .filter(|(_, v)| !v.is_empty())
            .map(|(key, v)| (key, v.into_iter().collect()))
            .collect();
        let [n, s, w] = d.coords();
        let bits: Vec<String> = class.iter_nonzero().map(|(i, _)| i.to_string()).collect();
        self.maps.push(CtauMap {
            name: format!("{n}_{s}_{w}_{}", bits.join("-")),
            a,
            u,
            k,
            cochain,
            reads: Vec::new(),
            map: None,
        });
    }

    fn lift(&mut self, maps: &BTreeMap<usize, Vec<MultiDegree<3>>>) -> anyhow::Result<()> {
        use maybe_rayon::prelude::*;
        let (sections, q, max_t) = (self.sections, self.q, &*self.max_t);
        let mut extended = 0;
        let todo: Vec<&mut CtauMap> = (self.maps.iter_mut().enumerate())
            .filter_map(|(i, m)| {
                let mut grew = false;
                // a map added but not lifted is lifted, as far as it was saved
                if m.map.is_none() && !maps.contains_key(&i) {
                    return Some(m);
                }
                for d in maps.get(&i)? {
                    // a product with an element of filtration j and weight w reads F_j to w
                    let [n, _, w] = d.coords();
                    let j = (2 * w - n) as usize;
                    if m.reads.len() <= j {
                        m.reads.resize(j + 1, -1);
                    }
                    if m.reads[j] < w {
                        m.reads[j] = w;
                        grew = true;
                    }
                }
                extended += usize::from(grew && m.map.is_some());
                (grew || m.map.is_none()).then_some(m)
            })
            .collect();
        self.extended += extended;
        let saved = &self.saved;
        let keep = self.store.is_some();
        // each map with whether it was read, and its bytes if it grew
        let done: anyhow::Result<Vec<(bool, Option<(&str, Vec<u8>)>)>> = (todo
            .into_maybe_par_iter())
        .map(|m| {
            let mut loaded = false;
            if m.map.is_none()
                && let Some(data) = saved.get(&m.name)
            {
                m.map = Some(TwistedChainMap::from_bytes(
                    sections,
                    (m.a, m.u),
                    &m.cochain,
                    max_t,
                    &mut &data[..],
                )?);
                loaded = true;
                // it reads at least what it was lifted for
                let kept = m.map.as_ref().unwrap().max_p();
                if m.reads.len() < kept.len() {
                    m.reads.resize(kept.len(), -1);
                }
                for (r, &p) in m.reads.iter_mut().zip(kept) {
                    *r = (*r).max(p);
                }
            }
            let before = m.map.as_ref().map(|map| map.footprint().1);
            match &mut m.map {
                Some(map) => map.extend(sections, q, &m.reads),
                None => {
                    let map =
                        TwistedChainMap::new(sections, (m.a, m.u), &m.cochain, max_t, &m.reads);
                    map.lift_all(sections, q);
                    m.map = Some(map);
                }
            }
            let map = m.map.as_ref().unwrap();
            let grew = !loaded || before != Some(map.footprint().1);
            let bytes = if keep && grew {
                let mut buf = Vec::new();
                map.to_bytes(&mut buf)?;
                Some((m.name.as_str(), buf))
            } else {
                None
            };
            Ok((loaded, bytes))
        })
        .collect();
        let done = done?;
        self.loaded += done.iter().filter(|d| d.0).count();
        let mut parts = vec![Vec::new()];
        for (name, bytes) in done.into_iter().filter_map(|d| d.1) {
            let part = parts.last_mut().unwrap();
            if !part.is_empty() && part.len() + name.len() + bytes.len() + 8 > ROUND_PART_BYTES {
                parts.push(Vec::new());
            }
            let part = parts.last_mut().unwrap();
            for chunk in [name.as_bytes(), &bytes] {
                let len = u32::try_from(chunk.len()).context("a chain map of 4 GiB or more")?;
                part.extend(len.to_le_bytes());
                part.extend(chunk);
            }
        }
        if let Some(store) = &self.store
            && !parts[0].is_empty()
        {
            for (i, part) in parts.iter().enumerate() {
                store.write(
                    SaveKind::ChainMap,
                    Bidegree::n_s(self.rounds, i as i32),
                    part,
                )?;
            }
            self.rounds += 1;
        }
        Ok(())
    }

    fn product(&self, map: usize, g: MultiDegreeGenerator<3>, out: &mut FpVector) {
        let m = &self.maps[map];
        let lifted = m.map.as_ref().expect("a map lifted");
        let (ag, ug, ig, kg) = self.elements.get(self.elements_in(g.degree())[g.idx()]);
        let (q, bb, ext) = (self.q, self.bb, self.ext);
        let tgt = ext.space(q, bb, m.a + ag, m.u + ug);
        let product = lifted.product(self.sections, q, ag, &cochain(q, bb, ext, (ag, ug, ig)));
        let cocycle: Vec<u32> = (product.iter())
            .flat_map(|(&(tz, l), f)| f.iter().map(move |mono| (tz, l, *mono)))
            .map(|(tz, l, mono)| tgt.pos(q, 0, tz as u16, l, &mono))
            .collect();
        let xs = (self.h_transfer).classify(
            self.elements,
            (m.a + ag, m.u + ug, m.k + kg),
            &odd(cocycle),
        );
        let to = g.degree() + MultiDegree::new([2 * m.u - m.a, m.a + m.k, m.u]);
        self.add_elements(to, &xs, out.as_slice_mut());
    }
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

/// A sum of $\tau^e c$ over classes $c$ of a [`TauExt`], as sorted pairs `(c, e)`.
type TauVector = Vec<(u32, u32)>;

/// Eliminates pairs $(\partial u, \partial(\beta u))$ on $\partial u$: the pivots, each a
/// reduced $\partial u$ with the product carried along, which together give the product on the
/// span of the $\partial u$, and the pairs whose $\partial u$ reduces to zero while the product
/// does not, which the module identity forbids.
///
/// The pivots depend on the $\partial u$ alone and their order, so lists of pairs over the same
/// $\partial u$ reduce them to the same [`torsion_basis`].
fn eliminate(pairs: Vec<(TauVector, TauVector)>) -> (Vec<(TauVector, TauVector)>, usize) {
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
    let pivots = (pivots.into_iter())
        .map(|(l, r)| (l.into_iter().collect(), r.into_iter().collect()))
        .collect();
    (pivots, bad)
}

/// The basis of the kernel of $\tau$ in each tridegree `(n, s, w)` of the products: the
/// $\partial x$ of the elements readable, in order, reduced by [`eliminate`].
fn torsion_basis(
    complex: &PartialComplex,
    homology: &TauExt,
    need: &FxHashMap<(i32, i32), u32>,
) -> BTreeMap<(i32, i32, i32), Vec<TauVector>> {
    let mut dxs: BTreeMap<(i32, i32, i32), Vec<(TauVector, TauVector)>> = BTreeMap::new();
    for x in 0..complex.deg.len() as u32 {
        if let Some(dx) = boundary(complex, homology, need, &[x]) {
            let (t, s, w) = (
                complex.deg[x as usize],
                complex.hdeg[x as usize] + 1,
                complex.weight[x as usize] + 1,
            );
            dxs.entry((t - s, s, w)).or_default().push((dx, Vec::new()));
        }
    }
    (dxs.into_iter())
        .map(|(tri, list)| (tri, eliminate(list).0.into_iter().map(|p| p.0).collect()))
        .collect()
}

/// The products of the motivic ring on the kernel of $\tau$, written as they are found to
/// `classes.csv`, `torsion.csv` and `products.csv` in the output directory.
///
/// `classes.csv` is `id,n,s,w,order,cell`, each class of the [`TauExt`] the vectors refer to by
/// its number, with its order as in `generators.csv` and the cell it is born at. `torsion.csv`
/// is `n,s,w,index,source`, the [`torsion_basis`]. `products.csv` is
/// `factor,n,s,w,index,product`: the factor (`h<j>`, or `#<id>` for a class), the tridegree of
/// the source, its index in the basis, or `-1` with the source written in place of the index
/// where the elements read for this factor reduce to another basis, and the product; products
/// that vanish are not written. A vector is written as `c^e` separated by spaces.
///
/// Most of the kernel of $\tau$ is in the image of $h_1$, so the table is written modulo it:
/// `h1` is written on the whole basis, and every other factor $g$ only on the indices of
/// `h1_indecomposables.csv` (`n,s,w,index`), those basis vectors that span a complement of the
/// image of $h_1$; the rest follow from $g \cdot h_1 y = h_1 \cdot g y$, the kernel of $\tau$
/// being an ideal.
struct ProductTable {
    /// The basis of the kernel of $\tau$ by tridegree.
    basis: BTreeMap<(i32, i32, i32), Vec<TauVector>>,
    /// The products by $h_1$ written, by the tridegree they land in.
    h1: FxHashMap<(i32, i32, i32), Vec<TauVector>>,
    /// The indices of the basis spanning a complement of the image of $h_1$, by tridegree, as
    /// they are asked for, which is once every product by $h_1$ landing there is written.
    complement: BTreeMap<(i32, i32, i32), BTreeSet<usize>>,
    /// `products.csv`.
    out: std::io::BufWriter<std::fs::File>,
    /// Each class as `(n, s, w, i)`, the `i`-th class of its tridegree by number, which names it
    /// the same in every run.
    names: Vec<(i32, i32, i32, u32)>,
    /// The stems stored: through the stem of the run.
    max_n: i32,
    /// The lines of the table by the stem they are about, for the store: `c,s,w,i,order` for a
    /// class, `t,s,w,index,source` for the basis, `i,s,w,index` for
    /// `h1_indecomposables.csv`, `p,factor,n,s,w,index,product` for a product on the kernel of
    /// $\tau$ and `f,factor,class,exact,product` for one of [`free_products`], each with the
    /// classes named as `n.s.w.i`, a product under the stem it lands in.
    lines: BTreeMap<i32, Vec<String>>,
}

impl ProductTable {
    /// Writes `classes.csv` and `torsion.csv` through stem `max_n`, and opens `products.csv`.
    fn new(
        options: &Options,
        complex: &PartialComplex,
        homology: &TauExt,
        need: &FxHashMap<(i32, i32), u32>,
    ) -> anyhow::Result<Self> {
        let file = |name: &str| -> anyhow::Result<_> {
            Ok(std::io::BufWriter::new(std::fs::File::create(
                options.out.join(name),
            )?))
        };
        let mut lines: BTreeMap<i32, Vec<String>> = BTreeMap::new();
        let mut count: FxHashMap<(i32, i32, i32), u32> = FxHashMap::default();
        let mut names = Vec::with_capacity(homology.classes.len());
        let mut w = file("classes.csv")?;
        writeln!(w, "id,n,s,w,order,cell")?;
        for (id, c) in homology.classes.iter().enumerate() {
            let order = match (c.order, c.known) {
                (Some(o), _) => o.to_string(),
                (None, u32::MAX) => "free".to_string(),
                (None, p) => format!(">{p}"),
            };
            writeln!(w, "{id},{},{},{},{order},{}", c.n(), c.h, c.w, c.cell)?;
            let i = count.entry((c.n(), c.h, c.w)).or_default();
            names.push((c.n(), c.h, c.w, *i));
            if Self::stored(options.max_n, c.n(), c.h) {
                (lines.entry(c.n()).or_default()).push(format!("c,{},{},{i},{order}", c.h, c.w));
            }
            *i += 1;
        }
        w.flush()?;
        let mut basis = torsion_basis(complex, homology, need);
        basis.retain(|tri, _| tri.0 <= options.max_n);
        let mut w = file("torsion.csv")?;
        writeln!(w, "n,s,w,index,source")?;
        for (&(n, s, wt), vs) in &basis {
            for (i, v) in vs.iter().enumerate() {
                writeln!(w, "{n},{s},{wt},{i},{}", Self::show(v))?;
            }
        }
        w.flush()?;
        let mut out = file("products.csv")?;
        writeln!(out, "factor,n,s,w,index,product")?;
        let mut table = Self {
            basis,
            h1: FxHashMap::default(),
            complement: BTreeMap::new(),
            out,
            names,
            max_n: options.max_n,
            lines,
        };
        let basis: Vec<_> = (table.basis.iter())
            .flat_map(|(&(n, s, w), vs)| {
                vs.iter()
                    .enumerate()
                    .map(move |(i, v)| ((n, s, w), i, v.clone()))
            })
            .collect();
        for ((n, s, w), i, v) in basis {
            let v = table.named(&v);
            table.line(n, s, format!("t,{s},{w},{i},{v}"));
        }
        Ok(table)
    }

    /// Whether the tridegrees of stem `n` and filtration `s` are stored by a run through stem
    /// `max_n`.
    fn stored(max_n: i32, n: i32, s: i32) -> bool {
        n <= max_n && s <= n + STORE_EXCESS
    }

    /// Keeps `line` for the store under stem `n`, if stem `n` and filtration `s` are stored.
    fn line(&mut self, n: i32, s: i32, line: String) {
        if Self::stored(self.max_n, n, s) {
            self.lines.entry(n).or_default().push(line);
        }
    }

    /// A vector with its classes named as `n.s.w.i`.
    fn named(&self, v: &TauVector) -> String {
        let terms: Vec<String> = (v.iter())
            .map(|&(c, e)| {
                let (n, s, w, i) = self.names[c as usize];
                format!("{n}.{s}.{w}.{i}^{e}")
            })
            .collect();
        terms.join(" ")
    }

    /// The name of class `c` as `n.s.w.i`.
    fn name(&self, c: u32) -> String {
        let (n, s, w, i) = self.names[c as usize];
        format!("{n}.{s}.{w}.{i}")
    }

    /// The stem and filtration a nonzero vector lies in.
    fn target(&self, v: &TauVector) -> (i32, i32) {
        let (n, s, _, _) = self.names[v[0].0 as usize];
        (n, s)
    }

    /// Writes the table of each stem stored to `store` as [`SaveKind::MotivicTable`], its lines
    /// sorted; a stem already there must be as this run found it, which makes extending a store
    /// check every stem it recomputes.
    fn store(&self, store: &ZarrSaveStore) -> anyhow::Result<(usize, usize)> {
        let (mut written, mut checked) = (0, 0);
        for n in 0..=self.max_n {
            let mut lines = self.lines.get(&n).cloned().unwrap_or_default();
            lines.sort_unstable();
            let mut data = lines.join("\n").into_bytes();
            data.push(b'\n');
            let at = Bidegree::n_s(n, 0);
            match store.read(SaveKind::MotivicTable, at)? {
                Some(old) => {
                    anyhow::ensure!(
                        old == data,
                        "stem {n} of the motivic table in {:?} differs from this run's",
                        store.path()
                    );
                    checked += 1;
                }
                None => {
                    store.write(SaveKind::MotivicTable, at, &data)?;
                    written += 1;
                }
            }
        }
        Ok((written, checked))
    }

    /// Flushes `products.csv`, writes `h1_indecomposables.csv` into the output directory, and the
    /// table to the store of the products.
    fn finish(mut self, options: &Options) -> anyhow::Result<()> {
        let out = &options.out;
        self.out.flush()?;
        let tris: Vec<_> = self.basis.keys().copied().collect();
        let mut w =
            std::io::BufWriter::new(std::fs::File::create(out.join("h1_indecomposables.csv"))?);
        writeln!(w, "n,s,w,index")?;
        for (n, s, wt) in tris {
            for i in self.complement((n, s, wt)) {
                writeln!(w, "{n},{s},{wt},{i}")?;
                self.line(n, s, format!("i,{s},{wt},{i}"));
            }
        }
        w.flush()?;
        // the store of the products, if the run keeps one
        if let Some(path) = products_store(options) {
            let store = ZarrSaveStore::create(&path)?.subgroup("motivic")?;
            let (written, checked) = self.store(&store)?;
            eprintln!(
                "motivic table: {written} stems written to the store, {checked} found there as \
                 this run has them"
            );
        }
        Ok(())
    }

    /// The indices of the basis vectors in `tri` outside the span of the image of $h_1$ and of
    /// the vectors before them.
    fn complement(&mut self, tri: (i32, i32, i32)) -> BTreeSet<usize> {
        if let Some(c) = self.complement.get(&tri) {
            return c.clone();
        }
        let mut pivots: Vec<BTreeSet<(u32, u32)>> = Vec::new();
        let mut reduce = |v: &TauVector| -> bool {
            let mut v: BTreeSet<(u32, u32)> = v.iter().copied().collect();
            for p in &pivots {
                if v.contains(p.last().unwrap()) {
                    v = v.symmetric_difference(p).copied().collect();
                }
            }
            let new = !v.is_empty();
            if new {
                pivots.push(v);
            }
            new
        };
        for v in self.h1.get(&tri).into_iter().flatten() {
            reduce(v);
        }
        let c: BTreeSet<usize> = (self.basis.get(&tri).into_iter().flatten())
            .enumerate()
            .filter(|(_, v)| reduce(v))
            .map(|(i, _)| i)
            .collect();
        self.complement.insert(tri, c.clone());
        c
    }

    /// A vector as `c^e` separated by spaces.
    fn show(v: &TauVector) -> String {
        let terms: Vec<String> = v.iter().map(|(c, e)| format!("{c}^{e}")).collect();
        terms.join(" ")
    }

    /// Writes the products by `factor` on the source tridegree `tri`, from the pivots of
    /// [`eliminate`].
    fn write(
        &mut self,
        factor: &str,
        (n, s, w): (i32, i32, i32),
        pivots: &[(TauVector, TauVector)],
    ) -> anyhow::Result<()> {
        let basis = self.basis.get(&(n, s, w));
        let same = basis.is_some_and(|b| b.len() == pivots.len())
            && pivots.iter().zip(basis.unwrap()).all(|(p, b)| &p.0 == b);
        let is_h1 = factor == "h1";
        if is_h1 {
            let to = self.h1.entry((n + 1, s + 1, w + 1)).or_default();
            to.extend(pivots.iter().map(|p| p.1.clone()).filter(|v| !v.is_empty()));
        }
        let keep = (same && !is_h1).then(|| self.complement((n, s, w)));
        for (i, (source, product)) in pivots.iter().enumerate() {
            if product.is_empty() || keep.as_ref().is_some_and(|k| !k.contains(&i)) {
                continue;
            }
            let index = if same {
                i.to_string()
            } else {
                format!("-1 {}", Self::show(source))
            };
            writeln!(
                self.out,
                "{factor},{n},{s},{w},{index},{}",
                Self::show(product)
            )?;
            let factor = match factor.strip_prefix('#') {
                Some(c) => self.name(c.parse()?),
                None => factor.to_string(),
            };
            let index = if same {
                i.to_string()
            } else {
                format!("-1 {}", self.named(source))
            };
            let (tn, ts) = self.target(product);
            let line = format!("p,{factor},{n},{s},{w},{index},{}", self.named(product));
            self.line(tn, ts, line);
        }
        Ok(())
    }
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
    need: &FxHashMap<(i32, i32), u32>,
    mul: &impl Products,
    factors: &[&Factor],
    table: &mut ProductTable,
) -> anyhow::Result<()> {
    type Tri3 = (i32, i32, i32);
    // By factor tridegree and source tridegree: the images, and the inconsistent pairs.
    let dxs: Vec<Option<Vec<(u32, u32)>>> = (0..elements.len() as u32)
        .map(|x| boundary(complex, homology, need, &[x]))
        .collect();
    use maybe_rayon::prelude::*;
    // each factor on its own: its images by source tridegree, and the sources unread
    #[allow(clippy::type_complexity)]
    let by_factor: Vec<(
        Tri3,
        Vec<(Tri3, Vec<(TauVector, TauVector)>, usize)>,
        Vec<(u32, String, String)>,
    )> = factors
        .iter()
        .collect::<Vec<_>>()
        .into_maybe_par_iter()
        .map(|f| {
            let c = &homology.classes[f.class as usize];
            let tf = (c.n(), c.h, c.w);
            let mut unread: Vec<(u32, String, String)> = Vec::new();
            let mut pairs: BTreeMap<Tri3, Vec<(Vec<(u32, u32)>, Vec<(u32, u32)>)>> =
                BTreeMap::new();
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
                let reduction: Vec<u32> = (f.reduction.iter())
                    .map(|e| elements.index(e).unwrap())
                    .collect();
                let targets = mul.times(x, &reduction);
                let Some(dfx) = boundary(complex, homology, need, &targets) else {
                    let reason = unread_reason(complex, homology, need, &targets);
                    unread.push((
                        x,
                        format!("{} {} {} #{}", tf.0, tf.1, tf.2, f.class),
                        reason,
                    ));
                    continue;
                };
                pairs
                    .entry((t - s, s, w))
                    .or_default()
                    .push((dx.clone(), dfx));
            }
            let images = (pairs.into_iter())
                .map(|(ts, list)| {
                    let (pivots, bad) = eliminate(list);
                    (ts, pivots, bad)
                })
                .filter(|x| !x.1.is_empty())
                .collect();
            (tf, images, unread)
        })
        .collect();
    let mut images: BTreeMap<(Tri3, Tri3), (usize, Vec<Vec<(u32, u32)>>, usize)> = BTreeMap::new();
    let mut unread: Vec<(u32, String, String)> = Vec::new();
    for ((tf, list, u), f) in by_factor.into_iter().zip(factors) {
        unread.extend(u);
        for (ts, pivots, bad) in list {
            table.write(&format!("#{}", f.class), ts, &pivots)?;
            let slot = images
                .entry((tf, ts))
                .or_insert((pivots.len(), Vec::new(), 0));
            slot.1.extend(pivots.into_iter().map(|p| p.1));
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
    write_unread(options, complex, "unread_products.csv", &unread)?;
    eprintln!(
        "Bockstein products by {} factors: rank {total_rank} in all, {total_bad} inconsistent, \
         {} unread",
        factors.len(),
        unread.len()
    );
    Ok(())
}

/// The products of the $\tau$-free classes among `factors` with every $\tau$-free class, read
/// modulo $\tau$: $r(g y) = r(g) r(y)$ is a product over $A_\mathbb{C}/\tau$ of `mul`, and
/// reduction is injective on $\mathrm{Ext}/\tau$, so it gives $g y$ modulo $\tau$-multiples, and
/// $g y$ itself where the target has none. Classes whose order is not decided are left out.
///
/// Writes to `path` the class of $r(g) r(x)$, the product in $E_1$ of the cocycles of the classes
/// $g$ and $x$, for $g$ of level at most one and stem at most half the range and every $x$ with the
/// product in range, as `g x class` with the class as [`TauExt::classify`] gives it: `None` where the
/// product is not a cocycle.
fn plain_ring(
    options: &Options,
    elements: &Elements,
    homology: &TauExt,
    mul: &impl Products,
    path: &str,
) -> anyhow::Result<()> {
    use maybe_rayon::prelude::*;
    let classes = &homology.classes;
    let stem = |c: &TauClass| c.t - c.h;
    let gs: Vec<usize> = (0..classes.len())
        .filter(|&i| {
            let c = &classes[i];
            c.h >= 1 && c.t - 2 * c.w <= 1 && 2 * stem(c) <= options.max_n && !c.rep.is_empty()
        })
        .collect();
    let start = Instant::now();
    let lines: Vec<String> = gs
        .into_maybe_par_iter()
        .flat_map(|gi| {
            let g = &classes[gi];
            let mut out = Vec::new();
            for (xi, x) in classes.iter().enumerate() {
                if x.rep.is_empty()
                    || stem(g) + stem(x) > options.max_n
                    || g.h + x.h > options.max_n + 2
                {
                    continue;
                }
                let product = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    odd(g.rep.iter().flat_map(|&a| mul.times(a, &x.rep)).collect())
                }));
                let Ok(v) = product else { continue };
                out.push(format!("{gi} {xi} {:?}", homology.classify(&v, g.w + x.w)));
            }
            out
        })
        .collect();
    std::fs::write(path, lines.join("\n") + "\n")?;
    let none = lines.iter().filter(|l| l.ends_with("None")).count();
    eprintln!(
        "{} plain products written, {none} not cocycles, {:.1?}",
        lines.len(),
        start.elapsed()
    );
    let _ = elements;
    Ok(())
}

/// Whether $\delta = \sum_e \tau^e \delta_e$ of the transferred complex is a derivation of the
/// product of $E_1$: $\delta(x y) = \delta(x) y + x \delta(y)$ at each power of $\tau$ through which
/// every differential involved is known, for every element $x$ of positive filtration and stem at
/// most half the range and every $y$ whose product with it is in the range. Prints the pairs that
/// agree, those that differ by the power of their first difference, and those with a product out of
/// the range of `mul`.
fn leibniz_check(
    options: &Options,
    elements: &Elements,
    complex: &PartialComplex,
    mul: &impl Products,
) {
    use maybe_rayon::prelude::*;
    let (max_n, max_s) = (options.max_n, options.max_n + 2);
    let stem = |(a, u, _, _): Element| 2 * u - a;
    let filtration = |(a, _, _, k): Element| a + k;
    let n = elements.len() as u32;
    // HPL_LEIBNIZ=control leaves out delta(x) y, which the check must then catch
    let control = std::env::var("HPL_LEIBNIZ").is_ok_and(|v| v == "control");
    // HPL_LEIBNIZ=dump prints every pair that differs
    let dump = std::env::var("HPL_LEIBNIZ").is_ok_and(|v| v == "dump");
    let times = |x: u32, y: u32| -> Option<Vec<u32>> {
        let (ex, ey) = (elements.get(x), elements.get(y));
        if stem(ex) + stem(ey) > max_n || filtration(ex) + filtration(ey) > max_s {
            return None;
        }
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| mul.times(x, &[y]))).ok()
    };
    let xs: Vec<u32> = (0..n)
        .filter(|&x| {
            let e = elements.get(x);
            filtration(e) >= 1 && 2 * stem(e) <= max_n
        })
        .collect();
    let start = Instant::now();
    #[allow(clippy::type_complexity)]
    let results: Vec<(
        usize,
        usize,
        usize,
        BTreeMap<u32, usize>,
        Vec<(u32, u32, u32)>,
    )> = xs
        .into_maybe_par_iter()
        .map(|x| {
            let (mut agree, mut out, mut trivial) = (0, 0, 0);
            let mut differ: BTreeMap<u32, usize> = BTreeMap::new();
            let mut examples = Vec::new();
            let ex = elements.get(x);
            for y in 0..n {
                let ey = elements.get(y);
                if stem(ex) + stem(ey) > max_n || filtration(ex) + filtration(ey) + 1 > max_s {
                    continue;
                }
                let Some(xy) = times(x, y) else {
                    out += 1;
                    continue;
                };
                let mut known = complex.known[x as usize].min(complex.known[y as usize]);
                let mut lhs: BTreeMap<(u32, u32), bool> = BTreeMap::new();
                let toggle = |m: &mut BTreeMap<(u32, u32), bool>, k: (u32, u32)| {
                    let v = m.entry(k).or_insert(false);
                    *v = !*v;
                };
                for &z in &xy {
                    known = known.min(complex.known[z as usize]);
                    for &(w, e) in &complex.columns[z as usize] {
                        toggle(&mut lhs, (w, e));
                    }
                }
                let mut rhs: BTreeMap<(u32, u32), bool> = BTreeMap::new();
                let mut missing = false;
                for &(x2, e) in complex.columns[x as usize].iter().filter(|_| !control) {
                    match times(x2, y) {
                        Some(v) => v.into_iter().for_each(|z| toggle(&mut rhs, (z, e))),
                        None => missing = true,
                    }
                }
                for &(y2, e) in &complex.columns[y as usize] {
                    match times(x, y2) {
                        Some(v) => v.into_iter().for_each(|z| toggle(&mut rhs, (z, e))),
                        None => missing = true,
                    }
                }
                if missing {
                    out += 1;
                    continue;
                }
                let odd = |m: BTreeMap<(u32, u32), bool>| -> BTreeMap<(u32, u32), bool> {
                    m.into_iter()
                        .filter(|&((_, e), v)| v && e <= known)
                        .collect()
                };
                let (lhs, rhs) = (odd(lhs), odd(rhs));
                if lhs.is_empty() && rhs.is_empty() {
                    trivial += 1;
                } else if lhs == rhs {
                    agree += 1;
                } else {
                    let first = (lhs.keys().chain(rhs.keys()))
                        .filter(|k| lhs.contains_key(k) != rhs.contains_key(k))
                        .map(|k| k.1)
                        .min()
                        .unwrap();
                    *differ.entry(first).or_default() += 1;
                    if examples.len() < 3 {
                        examples.push((x, y, first));
                    }
                    if dump {
                        let only = |a: &BTreeMap<(u32, u32), bool>, b: &BTreeMap<(u32, u32), bool>| {
                            a.keys().filter(|k| !b.contains_key(k)).copied().collect::<Vec<_>>()
                        };
                        eprintln!(
                            "LZ x {x} {ex:?} y {y} {ey:?} known {known} lhs-only {:?} rhs-only {:?} dx {:?} dy {:?}",
                            only(&lhs, &rhs),
                            only(&rhs, &lhs),
                            complex.columns[x as usize],
                            complex.columns[y as usize]
                        );
                    }
                }
            }
            (agree, trivial, out, differ, examples)
        })
        .collect();
    let (mut agree, mut trivial, mut out) = (0, 0, 0);
    let mut differ: BTreeMap<u32, usize> = BTreeMap::new();
    let mut examples = Vec::new();
    for (a, t, o, d, ex) in results {
        (agree, trivial, out) = (agree + a, trivial + t, out + o);
        d.into_iter()
            .for_each(|(e, c)| *differ.entry(e).or_default() += c);
        examples.extend(ex);
    }
    eprintln!(
        "Leibniz: {agree} pairs agree, {trivial} with both sides zero, differing by first power \
         {differ:?}, {out} with a product out of range, {:.1?}",
        start.elapsed()
    );
    for (x, y, e) in examples.iter().take(12) {
        eprintln!(
            "  differs at tau^{e}: x {x} {:?}, y {y} {:?}",
            elements.get(*x),
            elements.get(*y)
        );
    }
}

/// Writes `free_products.csv` as `factor,class,exact,product`: the factor and the class by
/// number, whether the target has no $\tau$-multiples, and the classes of $g y$ modulo
/// $\tau$-multiples, written as in [`ProductTable`] (all of power 0); products that vanish are not
/// written. A factor not chosen agrees with its decomposition by the chosen ones only modulo
/// $\tau$-multiples, which act on $\tau$-free classes, so these products generate the rest only
/// up to those.
fn free_products(
    options: &Options,
    complex: &PartialComplex,
    homology: &TauExt,
    mul: &impl Products,
    factors: &[&Factor],
    elements: &Elements,
    table: &mut ProductTable,
) -> anyhow::Result<()> {
    use maybe_rayon::prelude::*;
    let is_free = |c: &TauClass| c.order.is_none() && c.known == u32::MAX;
    // by (n, s): the weight and order of each class, for the τ-multiples of a target
    let mut by_ns: FxHashMap<(i32, i32), Vec<(i32, Option<u32>)>> = FxHashMap::default();
    for c in &homology.classes {
        by_ns.entry((c.n(), c.h)).or_default().push((c.w, c.order));
    }
    let has_tau_multiples = |n: i32, s: i32, w: i32| {
        (by_ns.get(&(n, s)).into_iter().flatten()).any(|&(wc, order)| match order {
            None => wc > w,
            Some(o) => wc > w && ((wc - w) as u32) < o,
        })
    };
    let free: Vec<u32> = (0..homology.classes.len() as u32)
        .filter(|&y| {
            let c = &homology.classes[y as usize];
            is_free(c) && c.h >= 1 && c.n() <= options.max_n
        })
        .collect();
    let undecided = (homology.classes.iter())
        .filter(|c| c.order.is_none() && !is_free(c) && c.n() <= options.max_n)
        .count();
    let reduction = |c: &TauClass| -> Vec<u32> {
        (c.rep.iter())
            .filter(|&&x| complex.weight[x as usize] == c.w)
            .copied()
            .collect()
    };
    #[allow(clippy::type_complexity)]
    let rows: Vec<Vec<(u32, u32, bool, TauVector)>> = (factors.iter())
        .filter(|f| is_free(&homology.classes[f.class as usize]))
        .collect::<Vec<_>>()
        .into_maybe_par_iter()
        .map(|f| {
            let g = &homology.classes[f.class as usize];
            let rg: Vec<u32> = (f.reduction.iter())
                .map(|e| elements.index(e).unwrap())
                .collect();
            let mut out = Vec::new();
            for &y in &free {
                let c = &homology.classes[y as usize];
                let (n, s, w) = (g.n() + c.n(), g.h + c.h, g.w + c.w);
                if n > options.max_n {
                    continue;
                }
                let product = odd(reduction(c)
                    .into_iter()
                    .flat_map(|x| mul.times(x, &rg))
                    .collect());
                let Some(mut v) = homology.classify_below(&product, w, 1) else {
                    continue;
                };
                v.sort_unstable();
                out.push((f.class, y, !has_tau_multiples(n, s, w), v));
            }
            out
        })
        .collect();
    let mut w = std::io::BufWriter::new(std::fs::File::create(
        options.out.join("free_products.csv"),
    )?);
    writeln!(w, "factor,class,exact,product")?;
    let (mut pairs, mut exact, mut nonzero) = (0usize, 0usize, 0usize);
    for (g, y, e, v) in rows.into_iter().flatten() {
        pairs += 1;
        exact += usize::from(e);
        if v.is_empty() {
            continue;
        }
        nonzero += 1;
        writeln!(w, "{g},{y},{},{}", u8::from(e), ProductTable::show(&v))?;
        let (tn, ts) = table.target(&v);
        let line = format!(
            "f,{},{},{},{}",
            table.name(g),
            table.name(y),
            u8::from(e),
            table.named(&v)
        );
        table.line(tn, ts, line);
    }
    w.flush()?;
    eprintln!(
        "tau-free products: {pairs} pairs, {exact} exact, {nonzero} nonzero; {undecided} classes \
         of undecided order left out"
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
    /// The birth element of a tower of [`Via::Chain`].
    Tower(Tower),
}

/// How the product by the birth element of a tower of positive filtration is computed.
enum Via {
    /// By the [`TwistedChainMap`] lifting its generator.
    Chain,
    /// As the sum of the elements times their parts.
    Sum(Vec<(Part, u32)>),
}

/// The chain map lifting the generator of `t`, through the products in range: on the
/// generators of $P_a$ of degree up to `max_t[a]`, lifted as it is asked for.
fn lift(
    sections: &Sections<ext::utils::QueryModuleResolution>,
    q: &QAlgebra,
    bb: &StreamedBackbone,
    ext: &ScaledExt,
    max_t: &[i32],
    t: Tower,
) -> TwistedChainMap {
    // a product with an element of filtration j and weight w reads F_j in degrees up to w
    let occupied = |(a, u): (i32, i32)| ext.reduced(a, u).is_some_and(|r| !r.towers.is_empty());
    let mut reads: Vec<i32> = Vec::new();
    for &(j, w) in ext.keys().iter() {
        if occupied((j, w)) && occupied((t.0 + j, t.1 + w)) {
            if reads.len() <= j as usize {
                reads.resize(j as usize + 1, -1);
            }
            reads[j as usize] = reads[j as usize].max(w);
        }
    }
    TwistedChainMap::new(sections, (t.0, t.1), &cochain(q, bb, ext, t), max_t, &reads)
}

/// Products in $\mathrm{Ext}$ over $A_\mathbb{C}/\tau$ of elements of $E_1$, using that the ring
/// is commutative: the birth element of a tower is written where it can be as a sum of $h_j$
/// times elements, of older towers, and of birth elements of lighter towers that have chain
/// maps times elements, and $h_0$ raises the level. Any other tower multiplies by the chain map
/// into $P_\bullet \otimes Q$ lifting its generator.
struct Multiplier<'a, 'b, 's> {
    elements: &'a Elements,
    ext: &'a ScaledExt,
    q: &'a QAlgebra,
    bb: &'a StreamedBackbone,
    sections: &'a Sections<'a, ext::utils::QueryModuleResolution>,
    /// The chain maps are lifted on the generators of $P_a$ of degree up to `max_t[a]`.
    max_t: Arc<[i32]>,
    /// The scope the chain maps are lifted in, each from when its tower is decided; a product
    /// lifts the components it needs that are not yet.
    scope: &'s maybe_rayon::Scope<'a>,
    /// The transfer that reads the export of the $h_j$, and those products.
    h_transfer: &'a Transfer<'b, SavedBackbone>,
    h: &'a [FxHashMap<Tower, Vec<Tower>>],
    chains: FxHashMap<Tower, Arc<TwistedChainMap>>,
    via: FxHashMap<Tower, Via>,
    /// The products of elements by birth elements of towers.
    memo: DashMap<(u32, Tower), Arc<[u32]>>,
    /// The empty product, shared by every vanishing entry of `memo`.
    zero: Arc<[u32]>,
}

impl<'a, 'b, 's> Multiplier<'a, 'b, 's> {
    /// A multiplier by the $h_j$ of the export `h_transfer` reads and by chain maps lifted with
    /// `sections` on the generators of $P_a$ of degree up to `max_t[a]`, in `scope`.
    fn new(
        (elements, ext, q, bb): (
            &'a Elements,
            &'a ScaledExt,
            &'a QAlgebra,
            &'a StreamedBackbone,
        ),
        sections: &'a Sections<'a, ext::utils::QueryModuleResolution>,
        max_t: Arc<[i32]>,
        scope: &'s maybe_rayon::Scope<'a>,
        h_transfer: &'a Transfer<'b, SavedBackbone>,
        h: &'a [FxHashMap<Tower, Vec<Tower>>],
    ) -> Self {
        Self {
            elements,
            ext,
            q,
            bb,
            sections,
            max_t,
            scope,
            h_transfer,
            h,
            chains: FxHashMap::default(),
            via: FxHashMap::default(),
            memo: DashMap::default(),
            zero: Arc::from([]),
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
    fn h_product(&self, x: u32, j: u8) -> Vec<u32> {
        let (elements, h) = (self.elements, self.h);
        let e = elements.get(x);
        self.h_transfer.product(elements, &h[j as usize], e, 0)
    }

    /// The product of the element `x` by a part.
    fn part_product(&self, x: u32, part: Part) -> Vec<u32> {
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
        // the target reduced by the span, with the labels of the rows used
        let reduce = |rows: &[(BTreeSet<u32>, Vec<(Part, u32)>)]| {
            let mut v = BTreeSet::from([target]);
            let mut labels = Vec::new();
            for (r, rl) in rows {
                if v.contains(r.last().unwrap()) {
                    v = v.symmetric_difference(r).copied().collect();
                    labels.extend(rl.iter().copied());
                }
            }
            (v, labels)
        };
        // the lighter towers' products are dearer: only if the rest does not span the target
        let (mut v, mut labels) = reduce(&rows);
        if !v.is_empty() {
            let mut lighter: Vec<Tower> = (self.via.iter())
                .filter(|&(&(ay, uy, _), v)| {
                    (1..a).contains(&ay) && uy < u && matches!(v, Via::Chain)
                })
                .map(|(&y, _)| y)
                .collect();
            lighter.sort_unstable();
            for y in lighter {
                let by = self.birth(y);
                if by > b {
                    continue;
                }
                for z in self.at(a - y.0, u - y.1, b - by) {
                    let v = self.by_birth(z, y).to_vec();
                    add(&mut rows, v, (Part::Tower(y), z));
                }
            }
            (v, labels) = reduce(&rows);
        }
        if !v.is_empty() {
            self.via.insert(t, Via::Chain);
            let (sections, q) = (self.sections, self.q);
            let map = Arc::new(lift(sections, q, self.bb, self.ext, &self.max_t, t));
            self.chains.insert(t, Arc::clone(&map));
            self.scope.spawn(move |_| map.lift_all(sections, q));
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

    /// The product of the elements `x` and `e`, as elements.
    fn mul(&self, x: u32, e: u32) -> Vec<u32> {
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
    fn by_birth(&self, x: u32, t: Tower) -> Arc<[u32]> {
        if let Some(hit) = self.memo.get(&(x, t)) {
            return Arc::clone(&hit);
        }
        let out = match self.via.get(&t).expect("a tower not decided") {
            Via::Chain => {
                let map = Arc::clone(&self.chains[&t]);
                let (q, bb, ext) = (self.q, self.bb, self.ext);
                let (a, u, i, k) = self.elements.get(x);
                let tgt = ext.space(q, bb, a + t.0, u + t.1);
                let product = map.product(self.sections, q, a, &cochain(q, bb, ext, (a, u, i)));
                let cocycle: Vec<u32> = (product.iter())
                    .flat_map(|(&(tz, l), f)| f.iter().map(move |m| (tz, l, *m)))
                    .map(|(tz, l, m)| tgt.pos(q, 0, tz as u16, l, &m))
                    .collect();
                let elements = self.elements;
                let level = k + self.birth(t);
                self.h_transfer
                    .classify(elements, (a + t.0, u + t.1, level), &odd(cocycle))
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
        let out: Arc<[u32]> = if out.is_empty() {
            Arc::clone(&self.zero)
        } else {
            out.into()
        };
        self.memo.insert((x, t), Arc::clone(&out));
        out
    }
}
