//! The tower export of the $C\tau$ Adams $E_2$ page from the transposed coboundaries, taken from the top filtration down.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::Arc,
};

use fp::matrix::{SparseEchelon, SparseWorkspace};
use rustc_hash::FxHashMap;

use crate::{
    ctau::{BarCocycle, PackedXi, QAlgebra, QMono, xi_degree},
    ctau_scale::{
        BackboneSource, BandCache, Complex, NEVER, OpTables, Phase, Resolved, Space, cancel_pairs,
        pullback_bands, pullback_rows, timed,
    },
};

/// A functional on the cochains of one filtration and weight, found by the transposed
/// reduction of the coboundary into them: the coordinate of the cochain at `pos` plus those of
/// some later cochains.
///
/// Composed with the coboundary it vanishes on the cochains of level below `death`, so between
/// `birth` (the level of `pos`) and `death` it is a functional on the cohomology of that
/// polynomial degree. With `birth < death` it is a tower, and the towers alive at a level are
/// a basis of the dual of the cohomology there.
struct Functional {
    pos: u32,
    /// The positions of the coordinates summed, sorted; the first is `pos`.
    psi: Vec<u32>,
    birth: u16,
    death: u16,
}

/// The functionals on the cochains at one filtration and weight, one for each cochain that is
/// not the first source of a reduced row out of them, in the order found (from the last
/// position to the first).
#[derive(Default)]
struct Functionals {
    list: Vec<Functional>,
    /// The members of `list` that are towers.
    towers: Vec<u32>,
}

/// A tower of an exported complex, as a functional: see [`Functional`].
pub struct Tower {
    psi: Vec<u32>,
    death: u16,
}

impl Tower {
    /// The positions of the coordinates summed, sorted; the first is the tower's own.
    pub fn psi(&self) -> &[u32] {
        &self.psi
    }

    /// The level from which the functional no longer vanishes on coboundaries, or [`NEVER`].
    pub fn death(&self) -> u16 {
        self.death
    }
}

/// A complex that has been exported, as what a later export reads of it: its towers by
/// filtration and weight.
pub struct Exported {
    pub cx: Complex,
    towers: FxHashMap<(i32, i32), Arc<Vec<Tower>>>,
}

impl Exported {
    /// The towers at filtration `a` and weight `u`.
    pub fn towers_at(&self, a: i32, u: i32) -> &[Tower] {
        self.towers.get(&(a, u)).map_or(&[], |t| t.as_slice())
    }

    /// Whether `other` has the same towers, with the same functionals: then the maps either
    /// export writes are in the same numbering.
    pub fn same_towers(&self, other: &Self) -> bool {
        let nonempty = |e: &Self| e.towers.values().filter(|t| !t.is_empty()).count();
        nonempty(self) == nonempty(other)
            && self.towers.iter().all(|(&(a, u), mine)| {
                let theirs = other.towers_at(a, u);
                mine.len() == theirs.len()
                    && mine
                        .iter()
                        .zip(theirs)
                        .all(|(x, y)| x.psi == y.psi && x.death == y.death)
            })
    }
}

/// The maps an export computes.
pub enum Maps<'a> {
    /// The towers and $h_1, \dots, h_4$.
    Products,
    /// Those, and the top cell of a two-cell complex into the sphere, already exported.
    WithTopCell(&'a Exported),
    /// Only the bottom cell, out of the sphere into a two-cell complex already exported: no
    /// tower of the sphere is written. A map within a filtration needs the rows out of its
    /// source and the towers of its target, which the two exports find a step apart, so the
    /// sphere is reduced again for this one.
    BottomCell(&'a Exported),
}

/// The index of the top cell map among the maps of [`Pulled::map`], after those of the $h_j$,
/// one for each bit of the exponent of $\xi_1$.
const TOP_CELL: u16 = crate::ctau::XI_BITS as u16;

/// The index of the bottom cell map.
const BOTTOM_CELL: u16 = TOP_CELL + 1;

/// The index of the first product of [`DualOptions::products`] among the maps of
/// [`Pulled::map`].
const FIRST_PRODUCT: u16 = TOP_CELL + 2;

/// A product an export computes besides the $h_j$: by the class of `gamma`, written under
/// `name`.
#[derive(Debug, Clone)]
pub struct BarProduct {
    pub name: String,
    pub gamma: BarCocycle,
}

/// The image of a tower functional under the transpose of a cochain map, reduced by the rows
/// out of its source space: what is left for the functionals of that space to account for.
struct Pulled {
    /// The map: $h_{j+1}$ for `j` below [`TOP_CELL`], [`TOP_CELL`], [`BOTTOM_CELL`], or a
    /// product from [`FIRST_PRODUCT`] on.
    map: u16,
    /// The filtration, weight and index of the tower pulled back.
    target: (i32, i32, u32),
    death: u16,
    /// Positions of the source space below `cut`, sorted.
    entries: Vec<u32>,
    /// One past the last position of level below `death`: where the functional stops being
    /// one on cohomology, and nothing later is computed.
    cut: u32,
}

/// What an export did.
#[derive(Debug, Default, Clone, Copy)]
pub struct DualStats {
    /// The cochains over the spaces reduced into.
    pub cochains: usize,
    /// The largest of those spaces.
    pub largest: usize,
    /// The rows reduced, and those of them that needed no addition.
    pub rows: usize,
    pub apparent: usize,
    /// The entries built for the coboundaries and for the maps, before those that repeat
    /// cancel: the work of reading them off the tables.
    pub built_entries: usize,
    pub map_built_entries: usize,
    /// The entries of the rows reduced, of the rows added during reduction, and of the reduced
    /// rows.
    pub input_entries: usize,
    pub additions: usize,
    pub reduced_entries: usize,
    pub towers: usize,
    /// The entries of the tower functionals pulled back by the $h_j$, and of the rows added
    /// to reduce them.
    pub map_entries: usize,
    pub map_additions: usize,
    /// The nonzero coefficients of the $h_j$, and of the products of
    /// [`DualOptions::products`].
    pub products: usize,
    pub bar_products: usize,
}

impl DualStats {
    /// The totals of two runs.
    pub fn merge(self, o: Self) -> Self {
        Self {
            cochains: self.cochains + o.cochains,
            largest: self.largest.max(o.largest),
            rows: self.rows + o.rows,
            apparent: self.apparent + o.apparent,
            built_entries: self.built_entries + o.built_entries,
            map_built_entries: self.map_built_entries + o.map_built_entries,
            input_entries: self.input_entries + o.input_entries,
            additions: self.additions + o.additions,
            reduced_entries: self.reduced_entries + o.reduced_entries,
            towers: self.towers + o.towers,
            map_entries: self.map_entries + o.map_entries,
            map_additions: self.map_additions + o.map_additions,
            products: self.products + o.products,
            bar_products: self.bar_products + o.bar_products,
        }
    }
}

/// How an export bounds its memory.
#[derive(Debug, Clone)]
pub struct DualOptions {
    /// The weights of one filtration reduced at the same time: the peak is that many of the
    /// largest coboundaries, so lowering it trades time for memory.
    pub in_flight: usize,
    /// The products by the classes of these cocycles on the bar resolution, of the sphere
    /// alone: they need the reduction level by level.
    pub products: Vec<BarProduct>,
    /// The products by $h_1, \dots, h_{\mathtt{max\_h}}$ are written, unless only a cell map
    /// is wanted. The tables must hold their letters $\xi_1^{2^j}$.
    pub max_h: u32,
}

/// The id of tower `i` at filtration `a` and weight `u`.
fn tower_id(a: i32, u: i32, i: usize) -> String {
    format!("{a}_{u}_{i}")
}

/// Everything a step reads that is fixed while it runs.
struct Step<'a> {
    q: &'a QAlgebra,
    tables: &'a OpTables,
    cx: &'a Complex,
    max_n: i32,
    maps: &'a Maps<'a>,
    /// The source filtration of the coboundary reduced.
    a: i32,
    /// The differentials of the backbone out of filtration `a + 1`, resolved for the shift of
    /// each map computed and its sums with the cell actions.
    plans: &'a FxHashMap<PackedXi, Resolved>,
    bb: &'a dyn crate::ctau_scale::Backbone,
    products: &'a [BarProduct],
    /// The number of $h_j$ whose products are written ([`DualOptions::max_h`]).
    max_h: u32,
    /// For the products, the differentials out of filtration `a + 1 + j` resolved for the
    /// letters of their words that a lift takes there, by `j`.
    bar_plans: Vec<FxHashMap<PackedXi, Resolved>>,
    /// The towers two filtrations up and more, which the products of length two and more land
    /// in.
    far: FxHashMap<(i32, i32), Arc<Vec<Tower>>>,
}

/// Whether callers should reduce the coboundaries a level of the source at a time
/// ([`Step::reduce_levels`]), building each row only as deep as it is read, rather than built
/// whole first: `CTAU_BY_LEVELS=1`. An export reduces by levels exactly when its tables are
/// sorted by levels dropped.
static BY_LEVELS: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("CTAU_BY_LEVELS").is_ok_and(|v| v == "1"));

/// How many levels past the one asked for a row of the coboundary is built when it is built
/// level by level, `CTAU_LEVELS_AHEAD` (0 by default). More builds fewer bands, each a search
/// per term of the differential, against building entries no row reads.
static LEVELS_AHEAD: std::sync::LazyLock<u16> = std::sync::LazyLock::new(|| {
    std::env::var("CTAU_LEVELS_AHEAD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
});

/// Whether a reduction level by level builds every row on its own level before the first level,
/// `CTAU_OWN_FIRST` (1 by default): fewer visits of each block for no more entries.
static OWN_FIRST: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("CTAU_OWN_FIRST").map_or(true, |v| v != "0"));

/// Whether the caller asks for the reduction level by level (`CTAU_BY_LEVELS=1`), by sorting the
/// tables of its exports by levels dropped ([`OpTables::reorder_by_drop`]).
pub fn by_levels() -> bool {
    *BY_LEVELS
}

/// The reduced rows of a coboundary, as functionals on its source space.
enum Rows {
    /// Whole, with positions counted from the end of the source space.
    Whole(SparseEchelon),
    /// Each on the level of its pivot.
    Levels(Levels),
}

/// The reduction of a coboundary level by level: the rows of the coboundary as far as they have
/// been built, and each reduced row on the level of its pivot with its functional ψ, which
/// gives the rest of it.
struct Levels {
    /// The row of each position of the target, on the sources of level below `bound`: positions
    /// of the source space, sorted.
    raw: Vec<Vec<u32>>,
    bound: Vec<u16>,
    /// The reduced row whose pivot is each position of the source space that is one.
    pivot_row: FxHashMap<u32, u32>,
    /// The reduced rows on the level of their pivot, sorted, and their ψ.
    rows: Vec<(Vec<u32>, Vec<u32>)>,
    cache: BandCache,
}

impl Levels {
    /// Nothing built, on the target space `tgt`.
    fn new(tgt: &Space) -> Self {
        Self {
            raw: vec![Vec::new(); tgt.dim()],
            bound: vec![0; tgt.dim()],
            pivot_row: FxHashMap::default(),
            rows: Vec::new(),
            cache: BandCache::new(tgt),
        }
    }

    /// Builds the rows `needs` names, pairs of a position of `tgt` and a level, through that
    /// level, and empties `needs`. Returns the entries built.
    fn ensure(
        &mut self,
        step: &Step,
        src: &Space,
        tgt: &Space,
        needs: &mut Vec<(u32, u16)>,
    ) -> usize {
        needs.sort_unstable();
        let mut requests = Vec::new();
        for run in needs.chunk_by(|x, y| x.0 == y.0) {
            let (x, level) = run[run.len() - 1];
            let lo = self.bound[x as usize];
            if lo <= level {
                requests.push((x, lo, level + 1 + *LEVELS_AHEAD));
            }
        }
        needs.clear();
        if requests.is_empty() {
            return 0;
        }
        let (bands, built) = pullback_bands(
            step.q,
            step.plans,
            step.tables,
            step.cx,
            src,
            tgt,
            0,
            &self.cache,
            &requests,
        );
        for (&(x, _, hi), band) in requests.iter().zip(bands) {
            self.raw[x as usize].extend_from_slice(&band);
            self.bound[x as usize] = hi;
        }
        built
    }
}

/// The entries of the sorted `v` from `begin` to before `end`.
fn band(v: &[u32], begin: u32, end: u32) -> &[u32] {
    let lo = v.partition_point(|&x| x < begin);
    let hi = lo + v[lo..].partition_point(|&x| x < end);
    &v[lo..hi]
}

/// Adds the sorted `w` to the sorted `v` from index `from` on, over $\mathbb{F}_2$; every entry
/// of `w` is at least `v[from]`.
fn xor_from(v: &mut Vec<u32>, from: usize, w: &[u32], scratch: &mut Vec<u32>) {
    use std::cmp::Ordering::*;
    scratch.clear();
    let (mut i, mut j) = (from, 0);
    while i < v.len() && j < w.len() {
        match v[i].cmp(&w[j]) {
            Less => {
                scratch.push(v[i]);
                i += 1;
            }
            Greater => {
                scratch.push(w[j]);
                j += 1;
            }
            Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    scratch.extend_from_slice(&v[i..]);
    scratch.extend_from_slice(&w[j..]);
    v.truncate(from);
    v.extend_from_slice(scratch);
}

/// A tower functional pulled back along a map, before it is reduced by the rows out of the
/// source space: [`Pulled`] with its positions as they come.
struct Pending {
    map: u16,
    target: (i32, i32, u32),
    death: u16,
    /// Positions of the source space below `cut`, sorted.
    init: Vec<u32>,
    cut: u32,
}

/// What reducing one coboundary leaves.
struct Reduction {
    u: i32,
    rows: Rows,
    /// The towers one filtration up.
    towers: Arc<Vec<Tower>>,
    /// The positions of the source space that are pivots, as a bit set.
    pivots: Vec<u64>,
    towers_csv: String,
    h_csv: String,
    cell_csv: String,
    bar_csv: String,
    stats: DualStats,
}

impl Step<'_> {
    /// Whether the classes at filtration `a` and weight `u` are in the export.
    fn in_range(&self, a: i32, u: i32) -> bool {
        (0..=self.max_n).contains(&(2 * u - a))
    }

    /// Reduces the transposed coboundary into filtration `a + 1` at weight `u`, skipping the
    /// rows `cleared` marks (the pivots of the coboundary out of that space), and finishes the
    /// products `pulled` into that space with the functionals found.
    fn reduce(
        &self,
        u: i32,
        cleared: Option<&Vec<u64>>,
        pulled: Option<&Vec<Pulled>>,
    ) -> anyhow::Result<Reduction> {
        let a = self.a;
        let src = Space::new(self.bb, self.q, self.cx, a, u);
        let tgt = Space::new(self.bb, self.q, self.cx, a + 1, u);
        let is_cleared =
            |pos: u32| cleared.is_some_and(|bits| bits[pos as usize / 64] >> (pos % 64) & 1 == 1);
        let mut stats = DualStats {
            cochains: tgt.dim(),
            largest: tgt.dim(),
            ..DualStats::default()
        };
        let (functionals, rows, pivots) = if self.tables.is_by_drop() {
            let (functionals, levels) = timed(Phase::Solve, || {
                self.reduce_levels(&src, &tgt, &is_cleared, &mut stats)
            });
            let mut pivots = vec![0u64; src.dim().div_ceil(64)];
            for &p in levels.pivot_row.keys() {
                pivots[p as usize / 64] |= 1 << (p % 64);
            }
            (functionals, Rows::Levels(levels), pivots)
        } else {
            let (functionals, rows, pivots) =
                self.reduce_whole(&src, &tgt, &is_cleared, &mut stats);
            (functionals, Rows::Whole(rows), pivots)
        };
        self.conclude(u, &tgt, functionals, rows, pivots, pulled, stats)
    }

    /// Reduces the transposed coboundary into `tgt`, its rows built whole before any is reduced:
    /// the functionals of `tgt`, the reduced rows and the pivots among the positions of `src`.
    fn reduce_whole(
        &self,
        src: &Space,
        tgt: &Space,
        is_cleared: &(impl Fn(u32) -> bool + Sync),
        stats: &mut DualStats,
    ) -> (Functionals, SparseEchelon, Vec<u64>) {
        let (mut built, built_entries) = timed(Phase::Build, || {
            pullback_rows(
                self.q,
                self.plans,
                self.tables,
                self.cx,
                src,
                tgt,
                0,
                |pos| if is_cleared(pos) { 0 } else { u16::MAX },
            )
        });
        stats.built_entries += built_entries;
        let flip = |pos: u32| src.dim() as u32 - 1 - pos;
        let mut rows = SparseEchelon::new(src.dim());
        let mut ws = SparseWorkspace::new(src.dim());
        let mut pivots = vec![0u64; src.dim().div_ceil(64)];
        let mut functionals = Functionals::default();
        // the functional of each reduced row
        let mut of_row: Vec<u32> = Vec::new();
        timed(Phase::Solve, || {
            for pos in (0..tgt.dim() as u32).rev() {
                if is_cleared(pos) {
                    continue;
                }
                let row = std::mem::take(&mut built[pos as usize]);
                stats.rows += 1;
                stats.input_entries += row.len();
                let mut used = Vec::new();
                let rest = match row.last() {
                    Some(&first) if rows.pivot_column(first as usize).is_some() => {
                        let rest = rows.reduce(&mut ws, row, Some(&mut used));
                        stats.additions += ws.take_additions();
                        rest
                    }
                    _ => {
                        stats.apparent += 1;
                        row
                    }
                };
                let psi = if used.is_empty() {
                    vec![pos]
                } else {
                    let mut psi = vec![pos];
                    for c in used {
                        psi.extend(&functionals.list[of_row[c as usize] as usize].psi);
                    }
                    crate::ctau_scale::cancel_pairs(&mut psi);
                    psi
                };
                let birth = tgt.level(pos);
                let death = match rest.last() {
                    Some(&first) => {
                        let first = flip(first);
                        pivots[first as usize / 64] |= 1 << (first % 64);
                        stats.reduced_entries += rest.len();
                        of_row.push(functionals.list.len() as u32);
                        rows.insert(rest);
                        src.level(first)
                    }
                    None => NEVER,
                };
                if birth < death {
                    functionals.towers.push(functionals.list.len() as u32);
                }
                functionals.list.push(Functional {
                    pos,
                    psi,
                    birth,
                    death,
                });
            }
        });
        (functionals, rows, pivots)
    }

    /// Reduces the transposed coboundary into `tgt` one level of the source at a time, from the
    /// lowest: what [`Self::reduce_whole`] finds, building each row only as deep as its pivot.
    ///
    /// A row's pivot is its first entry once reduced, and a reduction adds rows by their pivot
    /// only, so what is added to a row depends on its entries up to its pivot and nothing
    /// beyond. At each level, every row that has not found its pivot (those that start there,
    /// then those from below, each from the last position to the first, as the whole reduction
    /// takes them) is summed over its functional ψ on that level alone, and reduced by the rows
    /// whose pivot is on that level. A row added has its pivot there, so its entries before are
    /// zero, and those after are accounted for by ψ on the levels above: a reduced row is kept
    /// on its pivot's level only, and the rows of the coboundary are built a level at a time, as
    /// far as some row needs them ([`Levels`]).
    fn reduce_levels(
        &self,
        src: &Space,
        tgt: &Space,
        is_cleared: &(impl Fn(u32) -> bool + Sync),
        stats: &mut DualStats,
    ) -> (Functionals, Levels) {
        let mut lv = Levels::new(tgt);
        // (position, ψ, death)
        let mut found: Vec<(u32, Vec<u32>, u16)> = Vec::new();
        let mut active: Vec<(u32, Vec<u32>)> = Vec::new();
        let mut needs = Vec::new();
        let (mut v, mut scratch) = (Vec::new(), Vec::new());
        let joining = |level: usize| {
            (tgt.level_begin(level)..tgt.level_end(level))
                .rev()
                .map(|p| p as u32)
                .filter(|&p| !is_cleared(p))
        };
        // Every row is read on its own level, and a block of the target has rows on many: so
        // those are built at once, each block's terms walked once, and the levels then build
        // only for the rows that go deeper.
        if *OWN_FIRST {
            needs.extend(
                (0..src.levels().min(tgt.levels()))
                    .flat_map(|level| joining(level).map(move |p| (p, level as u16))),
            );
            stats.built_entries += timed(Phase::Build, || lv.ensure(self, src, tgt, &mut needs));
        }
        for level in 0..src.levels() {
            let l = level as u16;
            let mut now: Vec<(u32, Vec<u32>)> = joining(level).map(|p| (p, vec![p])).collect();
            stats.rows += now.len();
            now.append(&mut active);
            for (_, psi) in &now {
                needs.extend(psi.iter().filter(|&&x| tgt.level(x) <= l).map(|&x| (x, l)));
            }
            stats.built_entries += timed(Phase::Build, || lv.ensure(self, src, tgt, &mut needs));
            let (begin, end) = (src.level_begin(level) as u32, src.level_end(level) as u32);
            for (pos, mut psi) in now {
                v.clear();
                for &x in psi.iter().filter(|&&x| tgt.level(x) <= l) {
                    v.extend_from_slice(band(&lv.raw[x as usize], begin, end));
                }
                crate::ctau_scale::cancel_pairs(&mut v);
                stats.input_entries += v.len();
                let mut added = false;
                let mut pivot = None;
                while let Some(&p) = v.first() {
                    let Some(&c) = lv.pivot_row.get(&p) else {
                        pivot = Some(p);
                        break;
                    };
                    let (row, row_psi) = &lv.rows[c as usize];
                    stats.additions += row.len();
                    xor_from(&mut v, 0, row, &mut scratch);
                    psi.extend_from_slice(row_psi);
                    added = true;
                }
                if added {
                    crate::ctau_scale::cancel_pairs(&mut psi);
                }
                match pivot {
                    Some(p) => {
                        if !added && tgt.level(pos) == l {
                            stats.apparent += 1;
                        }
                        stats.reduced_entries += v.len();
                        lv.pivot_row.insert(p, lv.rows.len() as u32);
                        lv.rows.push((std::mem::take(&mut v), psi.clone()));
                        found.push((pos, psi, l));
                    }
                    None => active.push((pos, psi)),
                }
            }
        }
        for level in src.levels()..tgt.levels() {
            let joined: Vec<u32> = joining(level).collect();
            stats.rows += joined.len();
            found.extend(joined.into_iter().map(|p| (p, vec![p], NEVER)));
        }
        found.extend(active.into_iter().map(|(p, psi)| (p, psi, NEVER)));
        // the order of the whole reduction, which numbers the towers
        found.sort_unstable_by_key(|f| std::cmp::Reverse(f.0));
        let mut functionals = Functionals::default();
        for (pos, psi, death) in found {
            let birth = tgt.level(pos);
            if birth < death {
                functionals.towers.push(functionals.list.len() as u32);
            }
            functionals.list.push(Functional {
                pos,
                psi,
                birth,
                death,
            });
        }
        (functionals, lv)
    }

    /// Writes the towers of `functionals` and finishes the products `pulled` into `tgt` with
    /// them.
    #[allow(clippy::too_many_arguments)]
    fn conclude(
        &self,
        u: i32,
        tgt: &Space,
        functionals: Functionals,
        rows: Rows,
        pivots: Vec<u64>,
        pulled: Option<&Vec<Pulled>>,
        mut stats: DualStats,
    ) -> anyhow::Result<Reduction> {
        use std::fmt::Write;
        let a = self.a;
        let mut towers_csv = String::new();
        let mut h_csv = String::new();
        let mut cell_csv = String::new();
        let mut bar_csv = String::new();
        let mut towers = Vec::new();
        if self.in_range(a + 1, u) {
            stats.towers = functionals.towers.len();
            for (i, &f) in functionals.towers.iter().enumerate() {
                let f = &functionals.list[f as usize];
                let length = match (f.death, self.cx.max_k) {
                    (NEVER, _) if self.cx.quotient > 0 => "1".to_string(),
                    // a tower still standing at the bound: its length is at least this
                    (NEVER, Some(k)) if (a + 1, u) != (0, 0) => {
                        format!("{}+", k as i32 + 1 - f.birth as i32)
                    }
                    (NEVER, _) => "inf".to_string(),
                    (death, _) => (death - f.birth).to_string(),
                };
                writeln!(
                    towers_csv,
                    "{},{},{},{u},{length}",
                    tower_id(a + 1, u, i),
                    2 * u - a - 1,
                    a + 1 + f.birth as i32
                )?;
                towers.push(Tower {
                    psi: f.psi.clone(),
                    death: f.death,
                });
            }
            if let Some(pulled) = pulled {
                timed(Phase::Maps, || {
                    self.finish(
                        u,
                        &tgt,
                        &functionals,
                        pulled,
                        &mut h_csv,
                        &mut cell_csv,
                        &mut bar_csv,
                        &mut stats,
                    )
                })?;
            }
        }
        Ok(Reduction {
            u,
            rows,
            towers: Arc::new(towers),
            pivots,
            towers_csv,
            h_csv,
            cell_csv,
            bar_csv,
            stats,
        })
    }

    /// Writes each of `pulled`, functionals on the space `space` at filtration `a + 1` and
    /// weight `u`, in the functionals of that space, and the coefficients on towers as rows of
    /// the products.
    ///
    /// Below the level at which the tower pulled back dies its image is a functional on
    /// cohomology, so it involves no functional that has died by then: this is checked, and it
    /// is what makes the coefficients products.
    #[allow(clippy::too_many_arguments)]
    fn finish(
        &self,
        u: i32,
        space: &Space,
        functionals: &Functionals,
        pulled: &[Pulled],
        h_csv: &mut String,
        cell_csv: &mut String,
        bar_csv: &mut String,
        stats: &mut DualStats,
    ) -> anyhow::Result<()> {
        use std::fmt::Write;
        const NONE: u32 = u32::MAX;
        let a = self.a + 1;
        let mut at = vec![NONE; space.dim()];
        for (i, f) in functionals.list.iter().enumerate() {
            at[f.pos as usize] = i as u32;
        }
        let mut tower_of = vec![NONE; functionals.list.len()];
        for (i, &f) in functionals.towers.iter().enumerate() {
            tower_of[f as usize] = i as u32;
        }
        // (map, source tower) -> target ids
        let mut products: BTreeMap<(u16, u32), Vec<String>> = BTreeMap::new();
        for p in pulled {
            let mut rest: std::collections::BTreeSet<u32> = p.entries.iter().copied().collect();
            while let Some(first) = rest.pop_first() {
                let i = at[first as usize];
                anyhow::ensure!(
                    i != NONE,
                    "({a}, {u}): position {first} is a pivot and no functional starts there"
                );
                let f = &functionals.list[i as usize];
                anyhow::ensure!(
                    f.death >= p.death && f.birth < f.death,
                    "({a}, {u}): a functional that dies at level {} in the image of a tower \
                     that dies at {}",
                    f.death,
                    p.death
                );
                products
                    .entry((p.map, tower_of[i as usize]))
                    .or_default()
                    .push(tower_id(p.target.0, p.target.1, p.target.2 as usize));
                for &x in &f.psi[1..] {
                    if x < p.cut && !rest.remove(&x) {
                        rest.insert(x);
                    }
                }
            }
        }
        for ((map, source), targets) in products {
            let source = tower_id(a, u, source as usize);
            if map < TOP_CELL {
                stats.products += targets.len();
                writeln!(h_csv, "{},{source},{}", map + 1, targets.join(" "))?;
            } else if map >= FIRST_PRODUCT {
                stats.bar_products += targets.len();
                let name = &self.products[(map - FIRST_PRODUCT) as usize].name;
                writeln!(bar_csv, "{name},{source},{}", targets.join(" "))?;
            } else {
                writeln!(cell_csv, "{source},{}", targets.join(" "))?;
            }
        }
        Ok(())
    }

    /// Reduces a functional on the source space of `rows`, held in `bits` at the positions
    /// from `keep_from` on (counted from the end), by `rows`, and returns the positions left,
    /// which are those where a functional of the source space starts. `high` is one past the
    /// last word of `bits` that may be nonzero; `bits` is left zero.
    fn eliminate(
        rows: &SparseEchelon,
        bits: &mut [u64],
        mut high: usize,
        keep_from: u32,
        stats: &mut DualStats,
    ) -> Vec<u32> {
        let dim = rows.rows() as u32;
        let mut entries = Vec::new();
        let low = keep_from as usize / 64;
        while high > low {
            let word = bits[high - 1];
            if word == 0 {
                high -= 1;
                continue;
            }
            let r = (high - 1) * 64 + 63 - word.leading_zeros() as usize;
            if (r as u32) < keep_from {
                bits[high - 1] = 0;
                high -= 1;
                continue;
            }
            match rows.pivot_column(r) {
                Some(c) => {
                    let row = rows.column(c);
                    let from = row.partition_point(|&x| x < keep_from);
                    stats.map_additions += row.len() - from;
                    for &x in &row[from..] {
                        bits[x as usize / 64] ^= 1 << (x % 64);
                    }
                }
                None => {
                    bits[r / 64] ^= 1 << (r % 64);
                    entries.push(dim - 1 - r as u32);
                }
            }
        }
        entries
    }

    /// Pulls towers back to the source space of `red` along the maps of `self.maps`: those one
    /// filtration up (in `above`, by weight) along $h_1, \dots, h_4$, and those of another
    /// complex in the same filtration along a cell map. Each is reduced by the rows of `red`
    /// as far as the tower lives; what is left is on the positions where a functional of the
    /// source space starts, for [`Self::finish`] one step later.
    fn pull(
        &self,
        red: &mut Reduction,
        above: &FxHashMap<i32, Arc<Vec<Tower>>>,
        stats: &mut DualStats,
    ) -> Vec<Pulled> {
        let (a, u) = (self.a, red.u);
        let mut out = Vec::new();
        if a < self.cx.min_a() || !self.in_range(a, u) {
            return out;
        }
        let src = Space::new(self.bb, self.q, self.cx, a, u);
        let dim = src.dim() as u32;
        let mut pending = Vec::new();
        // Keeps the functional with the given positions of `src`, counted from the end (a
        // repeated one cancels), below the level at which the tower `target` dies.
        let mut pull_one = |map: u16,
                            target: (i32, i32, u32),
                            death: u16,
                            positions: &mut dyn Iterator<Item = u32>,
                            stats: &mut DualStats| {
            let cut = if death == NEVER {
                dim
            } else {
                src.level_end(death as usize - 1) as u32
            };
            // positions from the end at which the image is kept
            let keep_from = dim - cut;
            let mut init: Vec<u32> = positions
                .filter(|&r| r >= keep_from)
                .map(|r| dim - 1 - r)
                .collect();
            stats.map_entries += init.len();
            crate::ctau_scale::cancel_pairs(&mut init);
            pending.push(Pending {
                map,
                target,
                death,
                init,
                cut,
            });
        };
        let products = !matches!(self.maps, Maps::BottomCell(_));
        for j in (0..self.max_h as u16).filter(|_| products) {
            let weight = u + (1 << j);
            let Some(towers) = above.get(&weight).filter(|_| self.in_range(a + 1, weight)) else {
                continue;
            };
            if towers.is_empty() {
                continue;
            }
            let tgt = Space::new(self.bb, self.q, self.cx, a + 1, weight);
            // each row is read as far as the towers that use it live
            let mut depth = vec![0u16; tgt.dim()];
            for tower in towers.iter() {
                for &p in &tower.psi {
                    depth[p as usize] = depth[p as usize].max(tower.death);
                }
            }
            let shift: PackedXi = 1 << j;
            assert!(j < TOP_CELL, "h_{} past the exponents of xi_1", j + 1);
            let (rows, built_entries) = timed(Phase::MapBuild, || {
                if self.tables.is_by_drop() {
                    self.map_rows_by_levels(&src, &tgt, shift, &depth)
                } else {
                    pullback_rows(
                        self.q,
                        self.plans,
                        self.tables,
                        self.cx,
                        &src,
                        &tgt,
                        shift,
                        |pos| depth[pos as usize],
                    )
                }
            });
            stats.map_built_entries += built_entries;
            for (i, tower) in towers.iter().enumerate() {
                let mut positions = tower
                    .psi
                    .iter()
                    .flat_map(|&p| rows[p as usize].iter().copied());
                pull_one(
                    j,
                    (a + 1, weight, i as u32),
                    tower.death,
                    &mut positions,
                    stats,
                );
            }
        }
        for (b, product) in self.products.iter().enumerate() {
            let beta = product.gamma.degree;
            let (a2, u2) = (a + beta.a, u + beta.u);
            if !self.in_range(a2, u2) {
                continue;
            }
            let towers = if beta.a == 1 {
                above.get(&u2)
            } else {
                self.far.get(&(a2, u2))
            };
            let Some(towers) = towers.filter(|t| !t.is_empty()) else {
                continue;
            };
            // The product raises the level by that of the class: a tower that dies at level
            // `d` is a functional on cohomology below `d - k` of the source.
            let deaths: Vec<u16> = towers
                .iter()
                .map(|t| match t.death {
                    NEVER => NEVER,
                    d => d.saturating_sub(beta.k as u16),
                })
                .collect();
            let (images, built) = timed(Phase::MapBuild, || {
                self.bar_pullback(&product.gamma, u, towers, &deaths)
            });
            stats.map_built_entries += built;
            for (i, (&death, image)) in deaths.iter().zip(images).enumerate() {
                if death == 0 {
                    continue;
                }
                pull_one(
                    FIRST_PRODUCT + b as u16,
                    (a2, u2, i as u32),
                    death,
                    &mut image.into_iter().map(|x| dim - 1 - x),
                    stats,
                );
            }
        }
        match self.maps {
            Maps::Products => {}
            // the coordinates on the top cell are a cochain of the sphere
            Maps::WithTopCell(base) => {
                let top = self.cx.cells.len() - 1;
                let weight = u - self.cx.cells[top][1];
                if let Some(towers) = base
                    .towers
                    .get(&(a, weight))
                    .filter(|_| self.in_range(a, weight))
                {
                    let down = Space::new(self.bb, self.q, &base.cx, a, weight);
                    for (i, tower) in towers.iter().enumerate() {
                        let mut positions = tower.psi.iter().map(|&p| {
                            let (_, t, x, m, _) = down.decode(self.q, p);
                            dim - 1 - src.pos(self.q, top, t, x, &m)
                        });
                        pull_one(
                            TOP_CELL,
                            (a, weight, i as u32),
                            tower.death,
                            &mut positions,
                            stats,
                        );
                    }
                }
            }
            // a cochain of the sphere is one on the bottom cell
            Maps::BottomCell(cofiber) => {
                if let Some(towers) = cofiber.towers.get(&(a, u)) {
                    let up = Space::new(self.bb, self.q, &cofiber.cx, a, u);
                    for (i, tower) in towers.iter().enumerate() {
                        let mut positions = tower.psi.iter().filter_map(|&p| {
                            let (cell, t, x, m, _) = up.decode(self.q, p);
                            (cell == 0).then(|| dim - 1 - src.pos(self.q, 0, t, x, &m))
                        });
                        pull_one(
                            BOTTOM_CELL,
                            (a, u, i as u32),
                            tower.death,
                            &mut positions,
                            stats,
                        );
                    }
                }
            }
        }
        match &mut red.rows {
            Rows::Whole(rows) => {
                let mut bits = vec![0u64; src.dim().div_ceil(64)];
                for p in pending {
                    let mut high = 0;
                    for &x in &p.init {
                        let r = dim - 1 - x;
                        bits[r as usize / 64] ^= 1 << (r % 64);
                        high = high.max(r as usize / 64 + 1);
                    }
                    let entries = Self::eliminate(rows, &mut bits, high, dim - p.cut, stats);
                    if !entries.is_empty() {
                        out.push(Pulled {
                            map: p.map,
                            target: p.target,
                            death: p.death,
                            entries,
                            cut: p.cut,
                        });
                    }
                }
            }
            Rows::Levels(lv) => {
                let tgt = Space::new(self.bb, self.q, self.cx, a + 1, u);
                out = self.eliminate_levels(lv, &src, &tgt, pending, stats);
            }
        }
        out
    }

    /// The transpose of the product by the class of `gamma` out of filtration `self.a` and
    /// weight `u`, applied to each of `towers`: for each, the positions of the source space (not
    /// counted from the end) of its image, sorted, at least on the levels below its entry of
    /// `deaths`; and the entries built.
    ///
    /// The product is the lift of a cocycle along the contracting homotopy of the bar
    /// resolution followed by $\Gamma \otimes 1$ (see [`BarCocycle`]): a sum over the words of
    /// $\Gamma$ of a step per letter, each the cup product of [`pullback_bands`] with the letter
    /// as its shift, and then the multiplication by the value of $\Gamma$ on the word. Its
    /// transpose divides by the value and then pulls back a letter at a time, from the last
    /// step to the first; the images of words that have the same letters left to go are
    /// summed, since the steps after that are the same.
    fn bar_pullback(
        &self,
        gamma: &BarCocycle,
        u: i32,
        towers: &[Tower],
        deaths: &[u16],
    ) -> (Vec<Vec<u32>>, usize) {
        let q = self.q;
        let a = self.a;
        // the cochains a lift has reached when the letters `rest` are left to go
        let space = |rest: &[PackedXi]| {
            let du: i32 = rest.iter().map(|&r| xi_degree(r)).sum();
            Space::new(self.bb, q, self.cx, a + rest.len() as i32, u + du)
        };
        let top = Space::new(self.bb, q, self.cx, a + gamma.degree.a, u + gamma.degree.u);
        let decoded: Vec<Vec<(usize, u16, u32, QMono)>> = towers
            .iter()
            .map(|t| {
                t.psi
                    .iter()
                    .map(|&p| {
                        let (cell, t, i, m, _) = top.decode(q, p);
                        (cell, t, i, m)
                    })
                    .collect()
            })
            .collect();
        // the image of each tower so far, by the letters left to go
        let mut state: FxHashMap<Vec<PackedXi>, Vec<Vec<u32>>> = FxHashMap::default();
        for (word, value) in &gamma.values {
            let inner = space(word);
            let images = state
                .entry(word.clone())
                .or_insert_with(|| vec![Vec::new(); towers.len()]);
            for x in value {
                for (image, psi) in images.iter_mut().zip(&decoded) {
                    for (cell, t, i, m) in psi {
                        if let Some(y) = mono_div(m, x) {
                            image.push(inner.pos(q, *cell, *t, *i, &y));
                        }
                    }
                }
            }
        }
        let mut built = 0;
        for len in (1..=gamma.degree.a as usize).rev() {
            let mut keys: Vec<Vec<PackedXi>> =
                state.keys().filter(|k| k.len() == len).cloned().collect();
            keys.sort_unstable();
            for rho in keys {
                let mut images = state.remove(&rho).unwrap();
                // the depth each row is read to: the latest death of a tower that reads it
                let mut depth: FxHashMap<u32, u16> = FxHashMap::default();
                for (image, &death) in images.iter_mut().zip(deaths) {
                    cancel_pairs(image);
                    for &p in image.iter() {
                        let d = depth.entry(p).or_insert(0);
                        *d = (*d).max(death);
                    }
                }
                let requests: Vec<(u32, u16, u16)> = depth
                    .into_iter()
                    .filter(|x| x.1 > 0)
                    .map(|(p, d)| (p, 0, d))
                    .collect();
                if requests.is_empty() {
                    continue;
                }
                let (src, tgt) = (space(&rho[1..]), space(&rho));
                let (rows, n) = pullback_bands(
                    q,
                    &self.bar_plans[len - 1],
                    self.tables,
                    self.cx,
                    &src,
                    &tgt,
                    rho[0],
                    &BandCache::new(&tgt),
                    &requests,
                );
                built += n;
                let row_of: FxHashMap<u32, usize> =
                    requests.iter().enumerate().map(|(k, x)| (x.0, k)).collect();
                let out = state
                    .entry(rho[1..].to_vec())
                    .or_insert_with(|| vec![Vec::new(); towers.len()]);
                for (image, out) in images.iter().zip(out) {
                    for p in image {
                        if let Some(&k) = row_of.get(p) {
                            out.extend_from_slice(&rows[k]);
                        }
                    }
                }
            }
        }
        let mut images = state
            .remove(&Vec::new())
            .unwrap_or_else(|| vec![Vec::new(); towers.len()]);
        for image in &mut images {
            cancel_pairs(image);
        }
        (images, built)
    }

    /// [`pullback_rows`] for the map `shift` into `tgt`, read by levels dropped
    /// ([`pullback_bands`]): each row as far as `depth` of it.
    fn map_rows_by_levels(
        &self,
        src: &Space,
        tgt: &Space,
        shift: PackedXi,
        depth: &[u16],
    ) -> (Vec<Vec<u32>>, usize) {
        let requests: Vec<(u32, u16, u16)> = depth
            .iter()
            .enumerate()
            .filter(|x| *x.1 > 0)
            .map(|(pos, &d)| (pos as u32, 0, d))
            .collect();
        let (bands, built) = pullback_bands(
            self.q,
            self.plans,
            self.tables,
            self.cx,
            src,
            tgt,
            shift,
            &BandCache::new(tgt),
            &requests,
        );
        let last = src.dim() as u32 - 1;
        let mut rows = vec![Vec::new(); tgt.dim()];
        for (&(pos, _, _), band) in requests.iter().zip(bands) {
            let mut row: Vec<u32> = band.into_iter().map(|x| last - x).collect();
            row.reverse();
            rows[pos as usize] = row;
        }
        (rows, built)
    }

    /// [`Self::eliminate`] for every functional of `pending` at once, a level of the source at a
    /// time as in [`Self::reduce_levels`]: on each level a functional is its own entries there
    /// and the rows of the coboundary of the ψ of the rows added to it so far, and those are
    /// built as far as some functional reads them.
    fn eliminate_levels(
        &self,
        lv: &mut Levels,
        src: &Space,
        tgt: &Space,
        pending: Vec<Pending>,
        stats: &mut DualStats,
    ) -> Vec<Pulled> {
        let top = pending
            .iter()
            .filter(|p| p.cut > 0)
            .map(|p| src.level(p.cut - 1) as usize + 1)
            .max()
            .unwrap_or(0);
        let mut psi: Vec<Vec<u32>> = vec![Vec::new(); pending.len()];
        let mut left: Vec<Vec<u32>> = vec![Vec::new(); pending.len()];
        let mut needs = Vec::new();
        let (mut v, mut scratch) = (Vec::new(), Vec::new());
        for level in 0..top {
            let l = level as u16;
            let (begin, end) = (src.level_begin(level) as u32, src.level_end(level) as u32);
            for (p, psi) in pending.iter().zip(&psi) {
                if begin < p.cut {
                    needs.extend(psi.iter().filter(|&&x| tgt.level(x) <= l).map(|&x| (x, l)));
                }
            }
            stats.map_built_entries +=
                timed(Phase::MapBuild, || lv.ensure(self, src, tgt, &mut needs));
            for ((p, psi), left) in pending.iter().zip(&mut psi).zip(&mut left) {
                if begin >= p.cut {
                    continue;
                }
                v.clear();
                v.extend_from_slice(band(&p.init, begin, end));
                for &x in psi.iter().filter(|&&x| tgt.level(x) <= l) {
                    v.extend_from_slice(band(&lv.raw[x as usize], begin, end));
                }
                crate::ctau_scale::cancel_pairs(&mut v);
                let mut added = false;
                let mut i = 0;
                while i < v.len() {
                    match lv.pivot_row.get(&v[i]) {
                        Some(&c) => {
                            let (row, row_psi) = &lv.rows[c as usize];
                            stats.map_additions += row.len();
                            xor_from(&mut v, i, row, &mut scratch);
                            psi.extend_from_slice(row_psi);
                            added = true;
                        }
                        None => {
                            left.push(v[i]);
                            i += 1;
                        }
                    }
                }
                if added {
                    crate::ctau_scale::cancel_pairs(psi);
                }
            }
        }
        pending
            .into_iter()
            .zip(left)
            .filter(|(_, left)| !left.is_empty())
            .map(|(p, entries)| Pulled {
                map: p.map,
                target: p.target,
                death: p.death,
                entries,
                cut: p.cut,
            })
            .collect()
    }
}

/// Exports the towers of `cx` in stems `0..=max_n` into `dir`, with `h_1, ..., h_4`, in the
/// files and formats of [`crate::ctau_lazy::export`].
///
/// The coboundary $C^a \to C^{a+1}$ is reduced by rows, which are functionals on $C^a$: the
/// rows are taken from the last cochain of $C^{a+1}$ to the first and the pivot of a row is its
/// first source. The pairs of a pivot and the cochain its row started from are those of the
/// reduction by columns, so the towers are the same, and the work is far less: most rows are
/// reduced as they stand. Filtrations go from the top down, since the pivots of one
/// coboundary are the rows the coboundary below it need not reduce.
///
/// What this finds in place of cocycles is functionals ([`Functional`]): a tower is a
/// functional on the cohomology of the polynomial degrees it lives in, and the towers alive in
/// a degree are a basis of the dual. A class is known by its values on them, and the products
/// are computed on them, transposed: a tower functional composed with $h_j$ is written in the
/// tower functionals one filtration down. The basis of the cohomology dual to the towers is
/// therefore not that of the reduction by columns, though the towers correspond, and no
/// cocycle representing a class is produced.
///
/// # Panics
///
/// If a cell of `cx` is shifted in filtration or polynomial degree.
#[allow(clippy::too_many_arguments)]
pub fn export(
    q: &QAlgebra,
    source: &BackboneSource,
    tables: &OpTables,
    cx: &Complex,
    max_n: i32,
    maps: &Maps,
    keep: &(dyn Fn(PackedXi) -> bool + Sync),
    dir: &Path,
    options: &DualOptions,
) -> anyhow::Result<(Exported, DualStats)> {
    use maybe_rayon::prelude::*;
    assert!(
        cx.cells.iter().all(|c| c[0] == 0 && c[2] == 0),
        "cells shifted in filtration or polynomial degree"
    );
    let name = &cx.name;
    let open = |file: &str, header: &str| -> anyhow::Result<BufWriter<File>> {
        let mut w = BufWriter::new(File::create(dir.join(format!("{name}_{file}.csv")))?);
        writeln!(w, "{header}")?;
        Ok(w)
    };
    let mut w_own = match maps {
        Maps::BottomCell(_) => None,
        _ => Some((
            open("towers", "id,stem,filtration,weight,length")?,
            open("h", "j,source,targets")?,
        )),
    };
    anyhow::ensure!(
        options.products.is_empty() || (matches!(maps, Maps::Products) && tables.is_by_drop()),
        "products by bar cocycles need the sphere alone and tables sorted by levels dropped"
    );
    anyhow::ensure!(
        options.products.iter().all(|p| p.gamma.degree.a >= 1),
        "a product by a class of filtration zero lands in the filtration being reduced"
    );
    let mut w_bar = if options.products.is_empty() {
        None
    } else {
        Some(open("products", "product,source,targets")?)
    };
    let max_len = options
        .products
        .iter()
        .map(|p| p.gamma.degree.a)
        .max()
        .unwrap_or(0);
    let mut w_cell = match maps {
        Maps::Products => None,
        Maps::WithTopCell(_) => Some(open("pstar", "source,targets")?),
        Maps::BottomCell(cofiber) => {
            let path = dir.join(format!("{}_istar.csv", cofiber.cx.name));
            let mut w = BufWriter::new(File::create(path)?);
            writeln!(w, "source,targets")?;
            Some(w)
        }
    };
    let mut exported = Exported {
        cx: cx.clone(),
        towers: FxHashMap::default(),
    };
    let cpu_start = cpu_secs();
    let min_a = cx.min_a();
    // the lowest source filtration read at weight u
    let a_lo = |u: i32| (2 * u - max_n - 1).max(min_a);
    let mut stats = DualStats::default();
    // by weight, for the space one filtration above the source of the step
    let mut cleared: FxHashMap<i32, Vec<u64>> = FxHashMap::default();
    let mut pulled: FxHashMap<i32, Vec<Pulled>> = FxHashMap::default();
    // The step below the lowest filtration has no coboundary: every cochain of the lowest
    // filtration that is no pivot is a functional there.
    for a in (min_a - 1..max_n).rev() {
        let mut weights: Vec<i32> = (0..=max_n)
            .filter(|&u| {
                if a < min_a {
                    a_lo(u) == min_a
                } else {
                    // at u = a there is nothing above to reduce into, and products out of
                    a_lo(u) <= a && a <= u
                }
            })
            .collect();
        if weights.is_empty() {
            continue;
        }
        // the coboundary, the products unless only a cell map is wanted, and each with the
        // cell actions
        let mut shifts: Vec<PackedXi> = vec![0];
        if !matches!(maps, Maps::BottomCell(_)) {
            shifts.extend((0..options.max_h).map(|j| 1 << j));
        }
        for s in shifts.clone() {
            shifts.extend(cx.actions.iter().map(|x| s + x.0));
        }
        shifts.sort_unstable();
        shifts.dedup();
        let plans = timed(Phase::Slices, || {
            source.resolved(a + 1, keep, tables, &shifts)
        })?;
        // the letters a lift takes into each filtration above
        let mut bar_plans = Vec::new();
        for len in 1..=max_len {
            let mut letters: Vec<PackedXi> = options
                .products
                .iter()
                .flat_map(|p| p.gamma.values.keys())
                .filter(|w| w.len() >= len as usize)
                .map(|w| w[w.len() - len as usize])
                .collect();
            letters.sort_unstable();
            letters.dedup();
            bar_plans.push(if a + len <= source.max_a() && !letters.is_empty() {
                timed(Phase::Slices, || {
                    source.resolved(a + len, keep, tables, &letters)
                })?
            } else {
                FxHashMap::default()
            });
        }
        let far: FxHashMap<(i32, i32), Arc<Vec<Tower>>> = exported
            .towers
            .iter()
            .filter(|((a2, _), _)| (a + 2..=a + max_len).contains(a2))
            .map(|(&k, v)| (k, Arc::clone(v)))
            .collect();
        // the spaces read the generators of the backbone and nothing else of it
        let window = source.window(Vec::new());
        let step = Step {
            q,
            tables,
            cx,
            max_n,
            maps,
            a,
            plans: &plans,
            bb: &window,
            products: &options.products,
            max_h: options.max_h,
            bar_plans,
            far,
        };
        // A product into weight u + 2^j is pulled back to weight u, so the higher weights go
        // first.
        weights.sort_unstable_by_key(|&u| std::cmp::Reverse(u));
        let mut above: FxHashMap<i32, Arc<Vec<Tower>>> = FxHashMap::default();
        let mut next_cleared: FxHashMap<i32, Vec<u64>> = FxHashMap::default();
        let mut next_pulled: FxHashMap<i32, Vec<Pulled>> = FxHashMap::default();
        for group in weights.chunks(options.in_flight.max(1)) {
            let reduced: Vec<anyhow::Result<Reduction>> = group
                .to_vec()
                .into_maybe_par_iter()
                .map(|u| step.reduce(u, cleared.get(&u), pulled.get(&u)))
                .collect();
            let reduced: Vec<Reduction> = reduced.into_iter().collect::<anyhow::Result<_>>()?;
            for red in &reduced {
                above.insert(red.u, Arc::clone(&red.towers));
                if !red.towers.is_empty() {
                    exported
                        .towers
                        .insert((a + 1, red.u), Arc::clone(&red.towers));
                }
                if let Some((w_towers, w_h)) = w_own.as_mut() {
                    w_towers.write_all(red.towers_csv.as_bytes())?;
                    w_h.write_all(red.h_csv.as_bytes())?;
                }
                if let Some(w) = w_cell.as_mut() {
                    w.write_all(red.cell_csv.as_bytes())?;
                }
                if let Some(w) = w_bar.as_mut() {
                    w.write_all(red.bar_csv.as_bytes())?;
                }
                stats = stats.merge(red.stats);
            }
            let maps: Vec<(i32, Vec<u64>, Vec<Pulled>, DualStats)> = reduced
                .into_maybe_par_iter()
                .map(|mut red| {
                    let mut local = DualStats::default();
                    let out = timed(Phase::Maps, || step.pull(&mut red, &above, &mut local));
                    (red.u, red.pivots, out, local)
                })
                .collect();
            for (u, pivots, out, local) in maps {
                next_cleared.insert(u, pivots);
                next_pulled.insert(u, out);
                stats = stats.merge(local);
            }
        }
        cleared = next_cleared;
        pulled = next_pulled;
    }
    eprintln!("{name}: {:.0} CPU seconds", cpu_secs() - cpu_start);
    Ok((exported, stats))
}

/// The CPU seconds the process has used, user and system.
fn cpu_secs() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    // the fields after the command name, which is in parentheses and may hold spaces
    let rest = stat.rsplit_once(')').map_or("", |x| x.1);
    let f: Vec<&str> = rest.split_whitespace().collect();
    let ticks: f64 = [11, 12]
        .iter()
        .filter_map(|&i| f.get(i)?.parse::<f64>().ok())
        .sum();
    ticks / 100.0
}

/// The monomial `m / x`, if `x` divides `m`.
fn mono_div(m: &QMono, x: &QMono) -> Option<QMono> {
    let mut out = *m;
    for (o, &e) in out.iter_mut().zip(x) {
        *o = o.checked_sub(e)?;
    }
    Some(out)
}
