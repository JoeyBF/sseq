//! The C-motivic Adams $E_2$ page of the sphere, $\mathrm{Ext}_{A_\mathbb{C}}(M_2, M_2)$, from the
//! saved classical resolution: the untwisted cochains $C^\vee \otimes Q$ of [`crate::ctau`] over
//! $\mathbb{F}_2[\tau]$, with the coboundary $\delta = \sum_e \tau^e \delta_e$ of the Koszul-gauge
//! lift ([`crate::koszul_lift`]).

use std::{path::Path, sync::Arc};

use algebra::MilnorAlgebra;
use fp::prime::TWO;
use rustc_hash::FxHashMap;

use crate::{
    ctau::{OpTable, PackedXi},
    ctau_scale::BackboneSource,
    koszul_lift::{self, LeanLift, gen_weight},
    save::ZarrSaveStore,
    tau_lift,
    tau_lift::Gen,
};

/// The saved minimal resolution of the sphere read as a [`tau_lift::Backbone`]: the
/// differentials of each generator as a list of terms, filed by the generator they belong to.
///
/// Stem 0 is synthesised, as in [`BackboneSource`]: $d x_a = Sq^1 x_{a-1}$.
pub struct SavedBackbone {
    /// `gens[a][t]`.
    gens: Vec<Vec<u32>>,
    /// The terms $P(R)\, x$ of $d z$, by `(a, t, z)`.
    terms: FxHashMap<(i32, i32, u32), Vec<(PackedXi, (i32, u32))>>,
    /// The number of terms held.
    pub num_terms: usize,
}

impl SavedBackbone {
    /// Reads $P_a$ for `a <= max_a` in degrees up to `max_t(a)` from the save at `dir`, which
    /// must be a copy (the store is opened writable). Fails rather than resolve if a bidegree is
    /// missing.
    pub fn read(dir: &Path, max_a: i32, max_t: impl Fn(i32) -> i32 + Sync) -> anyhow::Result<Self> {
        let store = ZarrSaveStore::create(dir)?;
        let algebra = Arc::new(MilnorAlgebra::new(TWO, false));
        let ops = OpTable::new(Arc::clone(&algebra));
        let source = BackboneSource::open(&store, &algebra, &ops, max_a, &max_t, None)?;
        let mut terms: FxHashMap<(i32, i32, u32), Vec<(PackedXi, (i32, u32))>> =
            FxHashMap::default();
        let mut num_terms = 0;
        for a in 1..=max_a {
            let slice = source.slice(a, &|_| true)?;
            for (&(tx, ix), g) in &slice {
                for (op, _, targets) in g.ops(i32::MAX) {
                    for &(tz, l) in targets {
                        terms
                            .entry((a, tz as i32, l))
                            .or_default()
                            .push((op, (tx as i32, ix)));
                        num_terms += 1;
                    }
                }
            }
        }
        for v in terms.values_mut() {
            v.sort_unstable();
        }
        let gens = (0..=max_a)
            .map(|a| {
                (0..=max_t(a + 1))
                    .map(|t| source.gens(a, t) as u32)
                    .collect()
            })
            .collect();
        Ok(Self {
            gens,
            terms,
            num_terms,
        })
    }
}

impl tau_lift::Backbone for SavedBackbone {
    fn num_gens(&self, a: i32, t: i32) -> usize {
        if a < 0 || t < 0 {
            return 0;
        }
        self.gens
            .get(a as usize)
            .and_then(|g| g.get(t as usize))
            .map_or(0, |&n| n as usize)
    }

    fn terms(&self, a: i32, t: i32, z: u32) -> Vec<(PackedXi, (i32, u32))> {
        self.terms.get(&(a, t, z)).cloned().unwrap_or_default()
    }

    fn top(&self) -> Option<i32> {
        Some(self.gens.len() as i32 - 1)
    }
}

/// The homological degree $a + |K|$ of a generator of the untwisted resolution.
pub fn gen_h(g: &Gen) -> i32 {
    g.0 + crate::algebraic_novikov::qmono_len(&g.2) as i32
}

/// A generator of $\mathrm{Ext}_{A_\mathbb{C}}$ as an $\mathbb{F}_2[\tau]$-module.
#[derive(Clone, Debug)]
pub struct TauClass {
    /// Homological degree, motivic degree and weight.
    pub h: i32,
    pub t: i32,
    pub w: i32,
    /// The $\tau$-torsion order, `None` for $\tau$-free.
    pub order: Option<u32>,
    /// For a class with no order, the power of $\tau$ through which that is decided:
    /// `u32::MAX` if it is $\tau$-free, else $P$ for a class that is $\tau$-free or of order
    /// above $P$, the differentials out of it or into it being known only to $\tau^P$.
    pub known: u32,
    /// For a class with no order, the power of $\tau$ through which the differential out of
    /// its cocycle is known to vanish, `u32::MAX` for every power it can have.
    pub known_out: u32,
    /// The cell (generator number) at which the class is born.
    pub cell: u32,
    /// A cocycle: the cells of weight at least `w`, each with $\tau^{w(c) - w}$.
    pub rep: Vec<u32>,
    /// For a class with no order, every cell whose differential entered the reduction of its
    /// cocycle, cancelled or not: the powers [`Self::known_out`] is limited by are theirs.
    pub touched: Vec<u32>,
}

impl TauClass {
    /// Stem.
    pub fn n(&self) -> i32 {
        self.t - self.h
    }
}

/// How a cell of $C^h$ ended the reduction of one $(h, t)$.
#[derive(Clone, Copy, Debug)]
enum Fate {
    /// The pivot of a coboundary column: not a cocycle.
    Negative,
    /// Born a class: its number in [`TauExt::classes`].
    Class(u32),
}

/// One bidegree $(h, t)$: the cells in filtration order, their fates, and for each pivot the
/// cocycle that ends at it.
#[derive(Default)]
struct Bidegree {
    /// The cells, by weight descending then number.
    cells: Vec<u32>,
    /// The position of each cell in `cells`.
    pos: FxHashMap<u32, u32>,
    /// For each cell, its fate once the bidegree is reduced.
    fate: Vec<Option<Fate>>,
    /// For each cell that is the last cell of a cocycle used in reduction: that cocycle, as
    /// sorted positions.
    pivot_cocycle: FxHashMap<u32, Vec<u32>>,
}

/// $\mathrm{Ext}_{A_\mathbb{C}}$ as an $\mathbb{F}_2[\tau]$-module from the cochains and
/// $\delta$ of a [`LeanLift`], by persistent cohomology of the weight filtration.
pub struct TauExt {
    /// The generators, by $(h, t, w)$.
    pub classes: Vec<TauClass>,
    bidegrees: FxHashMap<(i32, i32), Bidegree>,
    /// The weight of each cell.
    weight: Vec<i32>,
    /// The homological degree of each cell.
    hdeg: Vec<i32>,
    /// The motivic degree of each cell.
    deg: Vec<i32>,
}

/// Reduces a sparse column (sorted positions, pivot its largest), known at the positions from
/// `first` on, against `pivots`, each known from its own first position: a sum is known where
/// both terms are, and the positions not known are dropped after each addition. Returns the
/// reduced column, the columns added and the first position it is known at.
fn reduce(
    mut col: Vec<u32>,
    pivots: &FxHashMap<u32, (Vec<u32>, u32, u32)>,
    track: bool,
    mut first: u32,
) -> (Vec<u32>, Vec<u32>, u32) {
    let mut added = Vec::new();
    col.retain(|&p| p >= first);
    while let Some(&low) = col.last() {
        let Some((other, src, other_first)) = pivots.get(&low) else {
            break;
        };
        col = xor_sorted(&col, other);
        first = first.max(*other_first);
        col.retain(|&p| p >= first);
        if track {
            added.push(*src);
        }
    }
    (col, added, first)
}

/// The symmetric difference of two sorted lists.
pub fn xor_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

impl TauExt {
    /// Reduces every $(h, t)$ with $h \leq$ `max_h` of the cochains of `lift`.
    ///
    /// # Panics
    ///
    /// If a term of $\delta$ is not homogeneous in weight.
    pub fn new(lift: &LeanLift, max_h: i32) -> Self {
        Self::with_delta(lift, lift.delta(), max_h)
    }

    /// As [`Self::new`], with the constant terms of $D$ given (as [`LeanLift::delta`]), so that
    /// `lift` need hold only its generators.
    ///
    /// # Panics
    ///
    /// If a term of $\delta$ is not homogeneous in weight.
    pub fn with_delta(lift: &LeanLift, delta: Vec<(u32, u32, u8)>, max_h: i32) -> Self {
        let weight: Vec<i32> = lift.gens.iter().map(gen_weight).collect();
        let hdeg: Vec<i32> = lift.gens.iter().map(gen_h).collect();
        let delta = delta.into_iter().map(|(g, g2, e)| (g, g2, e as u32));
        Self::from_complex(weight, hdeg, lift.deg.clone(), delta, max_h)
    }

    /// Reduces every $(h, t)$ with $h \leq$ `max_h` of a cochain complex of free
    /// $\mathbb{F}_2[\tau]$-modules, given by each cell's weight, homological degree and motivic
    /// degree and by its differential as `(g, g', e)`: $\tau^e g$ in the coboundary of $g'$.
    ///
    /// # Panics
    ///
    /// If a term of $\delta$ is not homogeneous in weight.
    pub fn from_complex(
        weight: Vec<i32>,
        hdeg: Vec<i32>,
        deg: Vec<i32>,
        delta: impl IntoIterator<Item = (u32, u32, u32)>,
        max_h: i32,
    ) -> Self {
        Self::reduce(weight, hdeg, deg, delta, max_h, None)
    }

    /// [`Self::from_complex`] with $\delta$ of each cell `c` known only modulo $\tau^{P + 1}$
    /// for $P$ = `max_pow(c)`. Every column carries the power it is known to: a sum of columns
    /// is known to the lesser, the terms above it are dropped, and an order is read off only
    /// where it is known. A cocycle not hit within the powers known has
    /// [`TauClass::known`] below `u32::MAX`. The differential preserves $t$ and raises $h$ by
    /// one, so each $(h, t)$ is reduced on its own.
    ///
    /// # Panics
    ///
    /// If a term of $\delta$ is not homogeneous in weight.
    pub fn from_complex_truncated(
        weight: Vec<i32>,
        hdeg: Vec<i32>,
        deg: Vec<i32>,
        delta: impl IntoIterator<Item = (u32, u32, u32)>,
        max_h: i32,
        max_pow: &(dyn Fn(u32) -> u32 + Sync),
    ) -> Self {
        Self::reduce(weight, hdeg, deg, delta, max_h, Some(max_pow))
    }

    /// [`Self::from_complex_truncated`], with $\delta$ known in full if `max_pow` is `None`: no
    /// class is then known only to a power, and [`TauClass::touched`] is left empty.
    fn reduce(
        weight: Vec<i32>,
        hdeg: Vec<i32>,
        deg: Vec<i32>,
        delta: impl IntoIterator<Item = (u32, u32, u32)>,
        max_h: i32,
        truncation: Option<&(dyn Fn(u32) -> u32 + Sync)>,
    ) -> Self {
        use maybe_rayon::prelude::*;
        let max_pow = |c: u32| truncation.map_or(u32::MAX, |f| f(c));
        let n = weight.len();
        // δ on cochains: the column of cell g' lists the cells g with τ^e g' in D g.
        let mut cols: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (g, g2, e) in delta {
            assert_eq!(
                weight[g as usize] - weight[g2 as usize],
                e as i32,
                "δ is not homogeneous at cell {g2} -> {g}",
            );
            cols[g2 as usize].push(g);
        }
        let mut by_ht: FxHashMap<(i32, i32), Vec<u32>> = FxHashMap::default();
        for g in 0..n {
            if hdeg[g] <= max_h + 1 {
                by_ht.entry((hdeg[g], deg[g])).or_default().push(g as u32);
            }
        }
        let mut bidegrees: FxHashMap<(i32, i32), Bidegree> = by_ht
            .into_iter()
            .map(|(k, mut cells)| {
                cells.sort_by_key(|&c| (-weight[c as usize], c));
                let pos = cells
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| (c, i as u32))
                    .collect();
                let fate = vec![None; cells.len()];
                (
                    k,
                    Bidegree {
                        cells,
                        pos,
                        fate,
                        pivot_cocycle: FxHashMap::default(),
                    },
                )
            })
            .collect();
        // The coboundary out of each (h, t), as columns of positions in (h + 1, t), sources in
        // filtration order; pairs (low, source) and the cocycles of the zero columns.
        struct Reduced {
            /// (low position in (h+1, t), source position in (h, t), reduced column).
            pairs: Vec<(u32, u32, Vec<u32>)>,
            /// Zero columns: (source position, cocycle as positions in (h, t), the power of tau
            /// above its weight through which it is known to be a cocycle).
            zeros: Vec<(u32, Vec<u32>, u32, Vec<u32>)>,
        }
        let keys: Vec<(i32, i32)> = bidegrees.keys().copied().collect();
        let reduced: FxHashMap<(i32, i32), Reduced> = keys
            .into_maybe_par_iter()
            .filter(|&(h, _)| h <= max_h)
            .map(|(h, t)| {
                let here = &bidegrees[&(h, t)];
                let next = bidegrees.get(&(h + 1, t));
                let mut pivots: FxHashMap<u32, (Vec<u32>, u32, u32)> = FxHashMap::default();
                // For zero columns, the additions made, to recover the cocycle.
                let mut sources_of: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
                // For the same columns, the union of the positions whose columns were added.
                let mut touched_of: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
                let mut out = Reduced {
                    pairs: Vec::new(),
                    zeros: Vec::new(),
                };
                for (i, &c) in here.cells.iter().enumerate() {
                    let mut col: Vec<u32> = match next {
                        Some(nb) => cols[c as usize]
                            .iter()
                            .filter_map(|g| nb.pos.get(g).copied())
                            .collect(),
                        None => Vec::new(),
                    };
                    col.sort_unstable();
                    // The targets within tau^max_pow of c: next is sorted by decreasing weight.
                    let first = match next {
                        Some(nb) if max_pow(c) != u32::MAX => {
                            let top = weight[c as usize] as i64 + max_pow(c) as i64;
                            nb.cells
                                .partition_point(|&g| weight[g as usize] as i64 > top)
                                as u32
                        }
                        _ => 0,
                    };
                    let (col, added, first) = reduce(col, &pivots, true, first);
                    // The cocycle V_i = i + Σ V of the columns added.
                    let mut v = vec![i as u32];
                    let mut touched = vec![i as u32];
                    for s in added {
                        v = xor_sorted(&v, &sources_of[&s]);
                        if truncation.is_some() {
                            touched.extend_from_slice(&touched_of[&s]);
                        }
                    }
                    touched.sort_unstable();
                    touched.dedup();
                    match col.last() {
                        Some(&low) => {
                            out.pairs.push((low, i as u32, col.clone()));
                            pivots.insert(low, (col, i as u32, first));
                            sources_of.insert(i as u32, v);
                            if truncation.is_some() {
                                touched_of.insert(i as u32, touched);
                            }
                        }
                        None => {
                            // Known through the weight below the first position not known.
                            let known = match next {
                                Some(nb) if first > 0 => {
                                    (weight[nb.cells[first as usize - 1] as usize]
                                        - weight[c as usize]
                                        - 1) as u32
                                }
                                _ => u32::MAX,
                            };
                            // A differential of tau^e lowers the level t - 2w by 2e, to at
                            // least 0.
                            let reach = ((t - 2 * weight[c as usize]).max(0) / 2) as u32;
                            let known = if known >= reach { u32::MAX } else { known };
                            out.zeros.push((i as u32, v, known, touched));
                        }
                    }
                }
                ((h, t), out)
            })
            .collect();
        let mut classes = Vec::new();
        let mut keys: Vec<(i32, i32)> = reduced.keys().copied().collect();
        keys.sort();
        for &(h, t) in &keys {
            let r = &reduced[&(h, t)];
            // The cells of (h, t) hit as lows from (h - 1, t): torsion or cancelled.
            let incoming: FxHashMap<u32, (u32, &Vec<u32>)> = reduced
                .get(&(h - 1, t))
                .map(|p| p.pairs.iter().map(|(l, s, c)| (*l, (*s, c))).collect())
                .unwrap_or_default();
            let prev_cells: Option<Vec<u32>> = bidegrees.get(&(h - 1, t)).map(|b| b.cells.clone());
            // The cocycles of (h - 1, t) not hit and known only to a power: (weight, power,
            // reach). One may yet hit a cell of (h, t) above that power and within its reach.
            let open: Vec<(i32, u32, u32)> = match (reduced.get(&(h - 1, t)), &prev_cells) {
                (Some(p), Some(cells)) => {
                    let hit: rustc_hash::FxHashSet<u32> = reduced
                        .get(&(h - 2, t))
                        .map(|q| q.pairs.iter().map(|(l, _, _)| *l).collect())
                        .unwrap_or_default();
                    p.zeros
                        .iter()
                        .filter(|(pos, _, known, _)| *known != u32::MAX && !hit.contains(pos))
                        .map(|(pos, _, known, _)| {
                            let w = weight[cells[*pos as usize] as usize];
                            (w, *known, ((t - 2 * w).max(0) / 2) as u32)
                        })
                        .collect()
                }
                _ => Vec::new(),
            };
            let b = bidegrees.get_mut(&(h, t)).unwrap();
            for &(_, src, _) in &r.pairs {
                b.fate[src as usize] = Some(Fate::Negative);
            }
            for (pos, v, known_out, touched) in &r.zeros {
                let c = b.cells[*pos as usize];
                let w = weight[c as usize];
                let (order, rep_pos) = match incoming.get(pos) {
                    Some(&(src, col)) => {
                        let wsrc = weight[prev_cells.as_ref().unwrap()[src as usize] as usize];
                        ((w - wsrc) as u32, col.clone())
                    }
                    None => (u32::MAX, v.clone()),
                };
                b.pivot_cocycle.insert(*pos, rep_pos.clone());
                if order == 0 {
                    continue;
                }
                let rep: Vec<u32> = rep_pos.iter().map(|&p| b.cells[p as usize]).collect();
                b.fate[*pos as usize] = Some(Fate::Class(classes.len() as u32));
                let mut known = u32::MAX;
                if order == u32::MAX {
                    known = *known_out;
                    for &(w2, k2, reach) in &open {
                        let e = w - w2;
                        if e > k2 as i32 && e <= reach as i32 {
                            known = known.min(k2);
                        }
                    }
                }
                classes.push(TauClass {
                    h,
                    t,
                    w,
                    order: (order != u32::MAX).then_some(order),
                    known,
                    known_out: if order == u32::MAX {
                        *known_out
                    } else {
                        u32::MAX
                    },
                    cell: c,
                    rep,
                    touched: if order == u32::MAX && truncation.is_some() {
                        touched.iter().map(|&p| b.cells[p as usize]).collect()
                    } else {
                        Vec::new()
                    },
                });
            }
        }
        Self {
            classes,
            bidegrees,
            weight,
            hdeg,
            deg,
        }
    }

    /// By bidegree $(h, t)$, the power of $\tau$ through which $\delta$ into it must be known for
    /// $\partial = \tau^{-1} \delta$ to classify: the largest order of a class there, or one more
    /// than the power through which an undecided one is known, its coefficient at that power
    /// counting.
    pub fn powers_needed(&self) -> FxHashMap<(i32, i32), u32> {
        let mut need: FxHashMap<(i32, i32), u32> = FxHashMap::default();
        for c in &self.classes {
            let o = match (c.order, c.known) {
                (Some(o), _) => o,
                (None, u32::MAX) => continue,
                (None, p) => p + 1,
            };
            let slot = need.entry((c.h, c.t)).or_default();
            *slot = (*slot).max(o);
        }
        need
    }

    /// Why [`Self::classify_below`] gives `None` on `cells`: their bidegree has no homology
    /// computed, or they are not in the span of its cocycles, by the first cell outside it.
    pub fn unclassified(&self, cells: &[u32], w: i32, below: u32) -> Option<String> {
        let &c0 = cells.first()?;
        let (h, t) = (self.hdeg[c0 as usize], self.deg[c0 as usize]);
        let Some(b) = self.bidegrees.get(&(h, t)) else {
            return Some(format!("no homology at (h, t) = ({h}, {t})"));
        };
        let mut col: Vec<u32> = cells.iter().map(|c| b.pos[c]).collect();
        col.sort_unstable();
        while let Some(&low) = col.last() {
            let c = b.cells[low as usize];
            if (self.weight[c as usize] - w) as i64 >= below as i64 {
                break;
            }
            let Some(cocycle) = b.pivot_cocycle.get(&low) else {
                return Some(format!(
                    "at (h, t) = ({h}, {t}), cell {c} of power {} (below {below}) on no cocycle",
                    self.weight[c as usize] - w
                ));
            };
            col = xor_sorted(&col, cocycle);
        }
        None
    }

    /// The class of a cocycle of $C^h$ at weight `w`, given by its cells (each with
    /// $\tau^{w(c) - w}$), as `(class, τ-power)` over the generators; `None` if it is not a
    /// cocycle as far as the reduction can tell.
    pub fn classify(&self, cells: &[u32], w: i32) -> Option<Vec<(u32, u32)>> {
        self.classify_below(cells, w, u32::MAX)
    }

    /// [`Self::classify`] modulo $\tau^{\mathrm{below}}$: the cells of power `below` or more are
    /// not read, so a cochain known only modulo that power, whose higher terms need not be part of
    /// a cocycle, is classified by its terms known.
    pub fn classify_below(&self, cells: &[u32], w: i32, below: u32) -> Option<Vec<(u32, u32)>> {
        let Some(&c0) = cells.first() else {
            return Some(Vec::new());
        };
        let h = self.hdeg[c0 as usize];
        let t = self.deg[c0 as usize];
        let b = self.bidegrees.get(&(h, t))?;
        let mut col: Vec<u32> = cells.iter().map(|c| b.pos[c]).collect();
        col.sort_unstable();
        let mut out = Vec::new();
        while let Some(&low) = col.last() {
            let c = b.cells[low as usize];
            // the cells go by decreasing weight, so the rest are of higher power
            if (self.weight[c as usize] - w) as i64 >= below as i64 {
                break;
            }
            let cocycle = b.pivot_cocycle.get(&low)?;
            if let Some(Fate::Class(k)) = b.fate[low as usize] {
                let power = (self.weight[c as usize] - w) as u32;
                let cls = &self.classes[k as usize];
                if cls.order.is_none_or(|o| power < o) {
                    out.push((k, power));
                }
            }
            col = xor_sorted(&col, cocycle);
        }
        Some(out)
    }
}

/// Writes `lift` to `path`: the generators, then $D_0$ and each $D_m$ of each, as little-endian
/// words.
pub fn save_lift(lift: &LeanLift, path: &Path) -> anyhow::Result<()> {
    let mut w = LiftWriter::create(path, &lift.gens)?;
    for (g, dg) in lift.d.iter().enumerate() {
        w.push(&lift.d0[g], dg)?;
    }
    w.finish()
}

/// Writes a lift as [`save_lift`] does, one generator at a time in order, so that it need never
/// be held whole; [`Self::finish`] adds its index (see [`index_path`]).
pub struct LiftWriter {
    f: std::io::BufWriter<std::fs::File>,
    index: std::path::PathBuf,
    /// The bytes written.
    at: u64,
    /// The degree of each generator.
    deg: Vec<i32>,
    /// Where the terms of each generator pushed start.
    offsets: Vec<u64>,
    /// The constant terms of $D$ pushed, as [`LeanLift::delta`].
    delta: Vec<(u32, u32, u8)>,
}

/// The index of the lift at `path`: where the terms of each generator start, the constant terms
/// of $D$, and the length of the lift, so that [`PagedLift::open`] need not read the lift.
pub fn index_path(path: &Path) -> std::path::PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".index");
    name.into()
}

impl LiftWriter {
    /// Starts the file at `path` with the generators `gens`, removing any index of a lift there.
    pub fn create(path: &Path, gens: &[Gen]) -> anyhow::Result<Self> {
        let index = index_path(path);
        if index.exists() {
            std::fs::remove_file(&index)?;
        }
        let mut w = Self {
            f: std::io::BufWriter::with_capacity(1 << 24, std::fs::File::create(path)?),
            index,
            at: 0,
            deg: gens.iter().map(koszul_lift::gen_degree).collect(),
            offsets: Vec::with_capacity(gens.len()),
            delta: Vec::new(),
        };
        w.put(gens.len() as u32)?;
        for g in gens {
            w.put(g.0 as u32)?;
            w.put(g.1.0 as u32)?;
            w.put(g.1.1)?;
            for &e in &g.2 {
                w.bytes(&e.to_le_bytes())?;
            }
        }
        Ok(w)
    }

    /// Raw bytes.
    fn bytes(&mut self, b: &[u8]) -> anyhow::Result<()> {
        std::io::Write::write_all(&mut self.f, b)?;
        self.at += b.len() as u64;
        Ok(())
    }

    /// A word.
    fn put(&mut self, x: u32) -> anyhow::Result<()> {
        self.bytes(&x.to_le_bytes())
    }

    /// One list of terms.
    fn terms(&mut self, v: &[koszul_lift::Term]) -> anyhow::Result<()> {
        self.put(v.len() as u32)?;
        for &(g, i, e) in v {
            self.bytes(&g.to_le_bytes())?;
            self.bytes(&i.to_le_bytes())?;
            self.bytes(&[e])?;
        }
        Ok(())
    }

    /// The $D_0$ and the $D_m$ of the next generator.
    pub fn push(
        &mut self,
        d0: &[koszul_lift::Term],
        d: &[Vec<koszul_lift::Term>],
    ) -> anyhow::Result<()> {
        let g = self.offsets.len();
        self.offsets.push(self.at);
        for &(g2, idx, e) in d.iter().flatten() {
            if self.deg[g2 as usize] == self.deg[g] {
                debug_assert_eq!(idx, 0);
                self.delta.push((g as u32, g2, e));
            }
        }
        self.terms(d0)?;
        self.put(d.len() as u32)?;
        for dm in d {
            self.terms(dm)?;
        }
        Ok(())
    }

    /// Flushes the file and writes its index.
    pub fn finish(mut self) -> anyhow::Result<()> {
        use std::io::Write;
        anyhow::ensure!(
            self.offsets.len() == self.deg.len(),
            "not every generator pushed"
        );
        self.f.flush()?;
        let mut f = std::io::BufWriter::new(std::fs::File::create(&self.index)?);
        f.write_all(&self.at.to_le_bytes())?;
        for &o in &self.offsets {
            f.write_all(&o.to_le_bytes())?;
        }
        f.write_all(&(self.delta.len() as u64).to_le_bytes())?;
        for &(g, g2, e) in &self.delta {
            f.write_all(&g.to_le_bytes())?;
            f.write_all(&g2.to_le_bytes())?;
            f.write_all(&[e])?;
        }
        f.flush()?;
        Ok(())
    }
}

/// Little-endian words of a lift written by [`save_lift`].
mod lift_file {
    use std::io::Read;

    use crate::{algebraic_novikov::QDOWN_VARS, koszul_lift::Term, tau_lift::Gen};

    /// The bytes of one term.
    const TERM: usize = 7;

    /// A word.
    pub(super) fn word(f: &mut impl Read) -> anyhow::Result<u32> {
        let mut b = [0u8; 4];
        f.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    /// The generators that open the file, and the number of bytes they take.
    pub(super) fn gens(f: &mut impl Read) -> anyhow::Result<(Vec<Gen>, u64)> {
        let n = word(f)? as usize;
        let mut gens = Vec::with_capacity(n);
        for _ in 0..n {
            let a = word(f)? as i32;
            let t = word(f)? as i32;
            let i = word(f)?;
            let mut k = [0u16; QDOWN_VARS];
            for e in &mut k {
                let mut b = [0u8; 2];
                f.read_exact(&mut b)?;
                *e = u16::from_le_bytes(b);
            }
            gens.push((a, (t, i), k));
        }
        Ok((gens, 4 + n as u64 * (12 + 2 * QDOWN_VARS as u64)))
    }

    /// One list of terms, and the number of bytes it takes.
    fn terms(f: &mut impl Read) -> anyhow::Result<(Vec<Term>, u64)> {
        let len = word(f)? as usize;
        let mut raw = vec![0u8; len * TERM];
        f.read_exact(&mut raw)?;
        let terms = raw
            .chunks_exact(TERM)
            .map(|c| {
                (
                    u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    u16::from_le_bytes([c[4], c[5]]),
                    c[6],
                )
            })
            .collect();
        Ok((terms, 4 + (len * TERM) as u64))
    }

    /// The $D_0$ and the $D_m$ of one generator, and the number of bytes they take.
    pub(super) fn record(f: &mut impl Read) -> anyhow::Result<(Vec<Term>, Vec<Vec<Term>>, u64)> {
        let (d0, mut bytes) = terms(f)?;
        let m = word(f)? as usize;
        bytes += 4;
        let mut d = Vec::with_capacity(m);
        for _ in 0..m {
            let (dm, b) = terms(f)?;
            d.push(dm);
            bytes += b;
        }
        Ok((d0, d, bytes))
    }
}

/// The lift with its generators and no terms.
fn skeleton(gens: Vec<Gen>) -> LeanLift {
    let n = gens.len();
    let id = (gens.iter().enumerate())
        .map(|(i, g)| (*g, i as u32))
        .collect();
    let deg = gens.iter().map(koszul_lift::gen_degree).collect();
    LeanLift {
        gens,
        id,
        deg,
        d: vec![Vec::new(); n],
        d0: vec![Vec::new(); n],
    }
}

/// Reads what [`save_lift`] wrote.
pub fn load_lift(path: &Path) -> anyhow::Result<LeanLift> {
    let mut f = std::io::BufReader::with_capacity(1 << 24, std::fs::File::open(path)?);
    let mut lift = skeleton(lift_file::gens(&mut f)?.0);
    for g in 0..lift.gens.len() {
        (lift.d0[g], lift.d[g], _) = lift_file::record(&mut f)?;
    }
    Ok(lift)
}

/// A lift written by [`save_lift`], read a few levels $a + |K|$ at a time: the terms of $D$ on
/// the generators of a level are read only when it is asked for.
pub struct PagedLift {
    path: std::path::PathBuf,
    /// Where the terms of each generator start in the file.
    offsets: Vec<u64>,
    /// The generators of each level, as ranges of consecutive numbers.
    runs: Vec<Vec<std::ops::Range<u32>>>,
}

impl PagedLift {
    /// The lift at `path` with no terms held, a way to read its levels, and its constant terms
    /// (as [`LeanLift::delta`]): from its index if it has one, else in one pass over the file.
    pub fn open(path: &Path) -> anyhow::Result<(LeanLift, Self, Vec<(u32, u32, u8)>)> {
        let mut f = std::io::BufReader::with_capacity(1 << 24, std::fs::File::open(path)?);
        let (gens, at) = lift_file::gens(&mut f)?;
        let lift = skeleton(gens);
        let len = std::fs::metadata(path)?.len();
        let (offsets, delta) = match Self::read_index(path, lift.gens.len(), len)? {
            Some(index) => index,
            None => Self::scan(&mut f, &lift, at)?,
        };
        let mut runs: Vec<Vec<std::ops::Range<u32>>> = Vec::new();
        for g in 0..lift.gens.len() {
            let h = gen_h(&lift.gens[g]) as usize;
            if runs.len() <= h {
                runs.resize(h + 1, Vec::new());
            }
            match runs[h].last_mut() {
                Some(r) if r.end == g as u32 => r.end += 1,
                _ => runs[h].push(g as u32..g as u32 + 1),
            }
        }
        let paged = Self {
            path: path.to_path_buf(),
            offsets,
            runs,
        };
        Ok((lift, paged, delta))
    }

    /// The offsets and constant terms from the index of the lift at `path`, if it has one for
    /// `n` generators and `len` bytes.
    fn read_index(
        path: &Path,
        n: usize,
        len: u64,
    ) -> anyhow::Result<Option<(Vec<u64>, Vec<(u32, u32, u8)>)>> {
        use std::io::Read;
        let Ok(file) = std::fs::File::open(index_path(path)) else {
            return Ok(None);
        };
        let mut f = std::io::BufReader::with_capacity(1 << 24, file);
        let mut long = || -> anyhow::Result<u64> {
            let mut b = [0u8; 8];
            f.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        if long()? != len {
            return Ok(None);
        }
        let offsets = (0..n)
            .map(|_| long())
            .collect::<anyhow::Result<Vec<u64>>>()?;
        let m = long()? as usize;
        let mut raw = vec![0u8; m * 9];
        f.read_exact(&mut raw)?;
        let delta = raw
            .chunks_exact(9)
            .map(|c| {
                (
                    u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    u32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                    c[8],
                )
            })
            .collect();
        Ok(Some((offsets, delta)))
    }

    /// The offsets and constant terms of `lift`'s generators, reading `f` from the end of the
    /// generators, `at` bytes in.
    fn scan(
        f: &mut impl std::io::Read,
        lift: &LeanLift,
        mut at: u64,
    ) -> anyhow::Result<(Vec<u64>, Vec<(u32, u32, u8)>)> {
        let mut offsets = Vec::with_capacity(lift.gens.len());
        let mut delta = Vec::new();
        for g in 0..lift.gens.len() {
            offsets.push(at);
            let (_, d, bytes) = lift_file::record(f)?;
            at += bytes;
            for &(g2, idx, e) in d.iter().flatten() {
                if lift.deg[g2 as usize] == lift.deg[g] {
                    debug_assert_eq!(idx, 0);
                    delta.push((g as u32, g2, e));
                }
            }
        }
        Ok((offsets, delta))
    }

    /// Holds in `lift` the terms of the generators of the levels in `levels` and of no others.
    pub fn load(
        &self,
        lift: &mut LeanLift,
        levels: std::ops::RangeInclusive<i32>,
    ) -> anyhow::Result<()> {
        use std::io::{Seek, SeekFrom};
        for (h, runs) in self.runs.iter().enumerate() {
            if levels.contains(&(h as i32)) {
                continue;
            }
            for g in runs.iter().flat_map(Clone::clone) {
                lift.d[g as usize] = Vec::new();
                lift.d0[g as usize] = Vec::new();
            }
        }
        let mut f = std::io::BufReader::with_capacity(1 << 24, std::fs::File::open(&self.path)?);
        for h in levels {
            for run in self.runs.get(h.max(0) as usize).into_iter().flatten() {
                if !lift.d[run.start as usize].is_empty() || !lift.d0[run.start as usize].is_empty()
                {
                    continue;
                }
                f.seek(SeekFrom::Start(self.offsets[run.start as usize]))?;
                for g in run.clone() {
                    (lift.d0[g as usize], lift.d[g as usize], _) = lift_file::record(&mut f)?;
                }
            }
        }
        Ok(())
    }
}
