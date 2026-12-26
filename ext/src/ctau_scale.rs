//! The $C\tau$ Adams $E_2$ page at scale: one sparse reduction per filtration and weight.

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use algebra::{Algebra, MilnorAlgebra, module::FreeModule, module::Module};
use byteorder::{LittleEndian, ReadBytesExt};
use fp::{
    matrix::{SparseEchelon, SparseWorkspace},
    prime::TWO,
    vector::FpVector,
};
use rustc_hash::{FxHashMap, FxHashSet};
use sseq::coordinates::Bidegree;

use crate::{
    ctau::{
        BarCocycle, OpTable, PackedXi, QAlgebra, QMono, fits, milnor_sources, mono_degree,
        mono_len, xi_degree,
    },
    save::{SaveKind, ZarrSaveStore},
};

/// A part of the export whose time is measured; see [`timed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Reading the differentials of a filtration off the save.
    Slices,
    /// Building the coboundary columns.
    Build,
    /// Sorting them.
    Sort,
    /// Reducing them, all of it.
    Solve,
    /// The part of the reduction that is done in order on one thread.
    Ordered,
    /// The maps into the cocycles found, all of it.
    Maps,
    /// Building the columns of those maps.
    MapBuild,
}

impl Phase {
    pub const ALL: [Self; 7] = [
        Self::Slices,
        Self::Build,
        Self::Sort,
        Self::Solve,
        Self::Ordered,
        Self::Maps,
        Self::MapBuild,
    ];
}

/// The wall time of each [`Phase`] in nanoseconds, summed over the tasks that ran it. Tasks run
/// side by side, so the sum over phases is not the wall time of the run; it says where the
/// tasks spend theirs.
static PHASE_NANOS: [AtomicU64; Phase::ALL.len()] = [const { AtomicU64::new(0) }; Phase::ALL.len()];

/// Runs `f` and charges its wall time to `phase`.
pub fn timed<T>(phase: Phase, f: impl FnOnce() -> T) -> T {
    let start = std::time::Instant::now();
    let out = f();
    PHASE_NANOS[phase as usize].fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// The seconds charged to each phase since the last call.
pub fn take_phase_seconds() -> Vec<(Phase, f64)> {
    Phase::ALL
        .iter()
        .map(|&p| {
            (
                p,
                PHASE_NANOS[p as usize].swap(0, Ordering::Relaxed) as f64 / 1e9,
            )
        })
        .collect()
}

/// A term $P(R) x$ of $d z_l$, filed under the generator $x$ it lands on: `l` indexes $z_l$ among
/// the generators of degree `t`.
#[derive(Debug, Clone, Copy)]
pub struct InvTerm {
    pub op: PackedXi,
    pub t: u16,
    pub l: u32,
}

/// The terms of the differentials of $P_a$ that land on one generator $x$ of $P_{a-1}$, grouped
/// by operation.
#[derive(Default)]
pub struct GenTerms {
    /// Each operation $P(R)$ with its degree and its range of `targets`, sorted by degree.
    ops: Vec<(PackedXi, u16, u32, u32)>,
    /// The position in `ops` of each operation.
    by_op: FxHashMap<PackedXi, u32>,
    /// The generators $z_l$, as (degree, index), with $P(R) x$ in $d z_l$.
    targets: Vec<(u16, u32)>,
}

impl GenTerms {
    /// Groups `terms`, which land on a generator of degree `t`.
    fn new(mut terms: Vec<InvTerm>, t: u16) -> Self {
        terms.sort_unstable_by_key(|x| (x.t, x.op, x.l));
        let mut ops = Vec::new();
        let mut targets = Vec::with_capacity(terms.len());
        for run in terms.chunk_by(|x, y| x.t == y.t && x.op == y.op) {
            let lo = targets.len() as u32;
            targets.extend(run.iter().map(|x| (x.t, x.l)));
            ops.push((run[0].op, run[0].t - t, lo, targets.len() as u32));
        }
        let by_op = ops
            .iter()
            .enumerate()
            .map(|(i, x)| (x.0, i as u32))
            .collect();
        Self {
            ops,
            by_op,
            targets,
        }
    }

    /// The generators $z_l$ with $P(R) x$ in $d z_l$.
    pub fn targets(&self, op: PackedXi) -> &[(u16, u32)] {
        self.by_op.get(&op).map_or(&[], |&i| {
            let (_, _, lo, hi) = self.ops[i as usize];
            &self.targets[lo as usize..hi as usize]
        })
    }

    /// The operations of degree at most `degree`, each with its degree and its generators.
    pub fn ops(&self, degree: i32) -> impl Iterator<Item = (PackedXi, i32, &[(u16, u32)])> {
        self.ops
            .iter()
            .take_while(move |x| x.1 as i32 <= degree)
            .map(|&(op, d, lo, hi)| (op, d as i32, &self.targets[lo as usize..hi as usize]))
    }

    /// The number of distinct operations.
    pub fn num_ops(&self) -> usize {
        self.ops.len()
    }
}

/// A chain map $f\colon P_{\bullet + s} \to P_\bullet$ lifting a classical class, filed like the
/// differentials of a [`Backbone`] so that [`pullback_column`] pulls the cochains of $P_a$ back
/// along it to $P_{a+s}$: [`Backbone::inv`] at `a + 1` holds the terms of the images of the
/// generators of $P_{a+s}$ that land on a generator of $P_a$.
pub struct ChainBackbone {
    inv: FxHashMap<(i32, u16, u32), GenTerms>,
}

impl ChainBackbone {
    /// Files the terms of `map`. The degree of an operation is that of its generator less that
    /// of the one it lands on and of the class.
    pub fn new(map: &crate::ctau::ChainMapTerms) -> Self {
        let mut terms: FxHashMap<(i32, u16, u32), Vec<InvTerm>> = FxHashMap::default();
        for (&(a, t_z), rows) in &map.values {
            for (l, row) in rows.iter().enumerate() {
                for term in row {
                    terms
                        .entry((a - map.s, term.t as u16, term.i))
                        .or_default()
                        .push(InvTerm {
                            op: term.op,
                            t: t_z as u16,
                            l: l as u32,
                        });
                }
            }
        }
        let inv = terms
            .into_iter()
            .map(|(key, v)| (key, GenTerms::new(v, key.1 + map.t as u16)))
            .collect();
        Self { inv }
    }
}

impl Backbone for ChainBackbone {
    /// Unused: a chain map has the generators of the resolution it maps.
    fn gens(&self, _a: i32, _t: i32) -> usize {
        unimplemented!("the generators of a chain map are those of its resolution")
    }

    fn inv(&self, a: i32, t: i32, i: u32) -> Option<&GenTerms> {
        self.inv.get(&(a - 1, t as u16, i))
    }
}

/// What the cochains read of a minimal resolution: its generators, and the terms of its
/// differentials filed by the generator they land on.
pub trait Backbone: Sync {
    /// The number of generators of $P_a$ in degree `t`, zero outside the range read.
    fn gens(&self, a: i32, t: i32) -> usize;

    /// The terms of the differentials of $P_a$ that land on generator `i` of degree `t` of
    /// $P_{a-1}$, if there are any.
    ///
    /// # Panics
    ///
    /// If the differentials of $P_a$ are not held.
    fn inv(&self, a: i32, t: i32, i: u32) -> Option<&GenTerms>;
}

/// The terms of the differentials of one $P_a$, filed under the generators `(t, i)` of
/// $P_{a-1}$.
pub type Slice = FxHashMap<(u16, u32), GenTerms>;

/// The generators of a saved minimal resolution, and a way to read the differentials of one
/// filtration at a time straight off the save, keeping only sparse terms.
///
/// The resolution itself is never loaded: its loader holds every differential as a dense vector.
/// Bidegrees strictly between stem 0 and the Adams vanishing line are not read, and neither is
/// stem 0, where $P_a$ has the one generator $x_a$ with $d x_a = Sq^1 x_{a-1}$: the motivic
/// $h_1$-tower needs it far above the filtrations a save holds.
pub struct BackboneSource<'a> {
    store: &'a ZarrSaveStore,
    algebra: Arc<MilnorAlgebra>,
    ops: &'a OpTable,
    /// `gens[a][t]`.
    gens: Vec<Vec<u32>>,
    max_t: Box<dyn Fn(i32) -> i32 + Sync + 'a>,
    /// The operations worth reading, if only some are.
    filter: Option<OpFilter>,
    /// With [`Self::set_unconjugated`], the largest degree of an operation kept and the
    /// conjugates of the operations through it (see [`crate::algebraic_novikov::chi_table`]).
    chi: Option<(i32, Arc<FxHashMap<PackedXi, Vec<PackedXi>>>)>,
}

/// The operations that act on some monomial of a set of tables, or do so with a shift taken
/// off, as one bit for each basis element of the Steenrod algebra by degree and index.
///
/// Reading a differential meets every one of its terms, and with few monomials nearly none of
/// them acts: this answers from the degree and index of the operation as the save has them,
/// before the operation is unpacked into its exponents.
pub struct OpFilter {
    bits: Vec<Vec<u64>>,
}

impl OpFilter {
    /// The operations $P(R)$ of degree at most `max_degree` such that $P(R)$, or $P(R - S)$ for
    /// one of `shifts`, acts on a monomial of `tables`.
    pub fn new(ops: &OpTable, tables: &OpTables, shifts: &[PackedXi], max_degree: i32) -> Self {
        let mut bits: Vec<Vec<u64>> = vec![Vec::new(); max_degree as usize + 1];
        for &acting in tables.ids.keys() {
            for s in std::iter::once(0).chain(shifts.iter().copied()) {
                let r = acting + s;
                if xi_degree(r) > max_degree {
                    continue;
                }
                let (degree, idx) = ops.index(r);
                let row = &mut bits[degree as usize];
                if row.len() <= idx / 64 {
                    row.resize(idx / 64 + 1, 0);
                }
                row[idx / 64] |= 1 << (idx % 64);
            }
        }
        Self { bits }
    }

    /// Whether the basis element `idx` of degree `degree` is one of the operations.
    pub fn contains(&self, degree: i32, idx: usize) -> bool {
        self.bits
            .get(degree as usize)
            .and_then(|row| row.get(idx / 64))
            .is_some_and(|word| word >> (idx % 64) & 1 == 1)
    }
}

impl<'a> BackboneSource<'a> {
    /// Reads the generators of $P_a$ for `a <= max_a` in degrees up to `max_t(a + 1)`, where
    /// `max_t` must not decrease. Fails, rather than resolve, if the save lacks a bidegree.
    ///
    /// With `ranks`, the number of generators by (filtration, degree), nothing is read here:
    /// the save holds the count at the head of each differential, and a differential at a high
    /// stem is large. [`Self::slice`] checks the counts it meets.
    pub fn open(
        store: &'a ZarrSaveStore,
        algebra: &Arc<MilnorAlgebra>,
        ops: &'a OpTable,
        max_a: i32,
        max_t: impl Fn(i32) -> i32 + Sync + 'a,
        ranks: Option<&FxHashMap<(i32, i32), u32>>,
    ) -> anyhow::Result<Self> {
        use maybe_rayon::prelude::*;
        algebra.compute_basis(max_t(max_a + 1));
        let gens: Vec<anyhow::Result<Vec<u32>>> = (0..=max_a)
            .into_maybe_par_iter()
            .map(|a| {
                (0..=max_t(a + 1))
                    .map(|t| {
                        Ok(if a == 0 {
                            u32::from(t == 0)
                        } else if t < a || vanishes(a, t) {
                            0
                        } else if t == a {
                            1
                        } else if let Some(ranks) = ranks {
                            ranks.get(&(a, t)).copied().unwrap_or(0)
                        } else {
                            (&blob(store, a, t)?[..]).read_u64::<LittleEndian>()? as u32
                        })
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            store,
            algebra: Arc::clone(algebra),
            ops,
            gens: gens.into_iter().collect::<anyhow::Result<_>>()?,
            max_t: Box::new(max_t),
            filter: None,
            chi: None,
        })
    }

    /// Reads only the terms whose operation is in `filter` from now on. Whatever `keep` a
    /// reader passes still applies to those.
    pub fn set_filter(&mut self, filter: OpFilter) {
        self.filter = Some(filter);
    }

    /// Reads every differential in the basis $\chi(P(R))$ from now on, which is how a
    /// [`QAlgebra::unconjugated`] takes its operations, keeping the terms of degree at most
    /// `max_degree`. The filter of [`Self::set_filter`] is then not used, since it names
    /// operations of the Milnor basis.
    ///
    /// As $\chi$ is an involution, $\sum_R c_R P(R) = \sum_T c'_T \chi(P(T))$ with $c'_T$ the
    /// sum of the $c_R$ with $P(T)$ in $\chi(P(R))$. The Steenrod algebra is cocommutative, so
    /// $\chi(P(T))$ has the coproduct $\sum_S \chi(P(T - S)) \otimes \chi(P(S))$ and the
    /// shifts of [`Self::resolved`] read the same in either basis.
    pub fn set_unconjugated(&mut self, max_degree: i32) {
        self.chi = Some((
            max_degree,
            crate::algebraic_novikov::chi_table_shared(max_degree),
        ));
    }

    /// The largest degree of an operation in a differential read.
    pub fn max_operation_degree(&self) -> i32 {
        (self.max_t)(self.max_a())
    }

    /// The largest filtration held.
    pub fn max_a(&self) -> i32 {
        self.gens.len() as i32 - 1
    }

    /// The number of generators of $P_a$ in degree `t`, zero outside the range read.
    pub fn gens(&self, a: i32, t: i32) -> usize {
        if a < 0 || t < 0 {
            return 0;
        }
        self.gens
            .get(a as usize)
            .and_then(|g| g.get(t as usize))
            .map_or(0, |&n| n as usize)
    }

    /// The differentials of $P_a$, read off the save, keeping only the terms $P(R) x$ with
    /// `keep(R)`: a term whose operation acts by zero on everything it could meet need not be
    /// held, and at high stems most do.
    pub fn slice(&self, a: i32, keep: &(dyn Fn(PackedXi) -> bool + Sync)) -> anyhow::Result<Slice> {
        let mut by_gen: FxHashMap<(u16, u32), Vec<InvTerm>> = FxHashMap::default();
        for (t, terms) in self.terms(a, keep, &|t, terms| (t, terms))? {
            for (l, op, tx, i) in terms {
                by_gen
                    .entry((tx, i))
                    .or_default()
                    .push(InvTerm { op, t, l });
            }
        }
        Ok(by_gen
            .into_iter()
            .map(|(key, terms)| (key, GenTerms::new(terms, key.0)))
            .collect())
    }

    /// The differentials of [`Self::slice`], filed under the generators they are the
    /// differentials of, which is how the save holds them, and resolved for each of `shifts`
    /// (see [`Resolved`]): a term $P(R) x$ is held for the shift $S$ when $R \geq S$ and
    /// $P(R - S)$ acts on some monomial of `tables`, as the number of that operation there.
    ///
    /// The terms are resolved as each degree is read and nothing else of them is kept. A
    /// differential is walked once for every weight its generator has cochains in, and most of
    /// its terms act in none of the degrees met there: looking each up by number, and not at
    /// all when it never acts, is what makes the walk cheap.
    pub fn resolved(
        &self,
        a: i32,
        keep: &(dyn Fn(PackedXi) -> bool + Sync),
        tables: &OpTables,
        shifts: &[PackedXi],
    ) -> anyhow::Result<FxHashMap<PackedXi, Resolved>> {
        type Lists = Vec<((u16, u32), Vec<(u32, u16, u16, u32)>)>;
        let degrees: Vec<u16> = shifts.iter().map(|&s| xi_degree(s) as u16).collect();
        let read: Vec<Vec<Lists>> = self.terms(a, keep, &|t, terms| {
            let mut out: Vec<Lists> = vec![Vec::new(); shifts.len()];
            for run in terms.chunk_by(|x, y| x.0 == y.0) {
                for (k, &shift) in shifts.iter().enumerate() {
                    let acting: Vec<(u32, u16, u16, u32)> = run
                        .iter()
                        .filter(|x| fits(shift, x.1))
                        .filter_map(|&(_, op, tx, i)| {
                            Some((tables.id(op - shift)?, t - tx - degrees[k], tx, i))
                        })
                        .collect();
                    if !acting.is_empty() {
                        out[k].push(((t, run[0].0), acting));
                    }
                }
            }
            out
        })?;
        let mut plans: Vec<Resolved> = vec![Resolved::default(); shifts.len()];
        for by_shift in read {
            for (k, lists) in by_shift.into_iter().enumerate() {
                plans[k].extend(lists);
            }
        }
        Ok(shifts.iter().copied().zip(plans).collect())
    }

    /// The terms $P(R) x$ with `keep(R)` of the differentials of $P_a$, by the degree `t` of
    /// the generator, each degree passed to `each` as it is read: a term as the index of the
    /// generator, $R$, and the degree and index of $x$, in the order of the generators.
    #[allow(clippy::type_complexity)]
    fn terms<T: Send>(
        &self,
        a: i32,
        keep: &(dyn Fn(PackedXi) -> bool + Sync),
        each: &(dyn Fn(u16, Vec<(u32, PackedXi, u16, u32)>) -> T + Sync),
    ) -> anyhow::Result<Vec<T>> {
        use maybe_rayon::prelude::*;
        if a <= 0 || a > self.max_a() {
            return Ok(Vec::new());
        }
        let max_t = (self.max_t)(a);
        let target = FreeModule::new(Arc::clone(&self.algebra), format!("P{}", a - 1), 0);
        for (t, &n) in self.gens[a as usize - 1].iter().enumerate() {
            target.add_generators(t as i32, n as usize, None);
        }
        target.compute_basis(max_t);
        let read: Vec<anyhow::Result<T>> =
            (a..=max_t)
                .into_maybe_par_iter()
                .map(|t| {
                    let mut out = Vec::new();
                    if self.gens[a as usize][t as usize] == 0 {
                        return Ok(each(t as u16, out));
                    }
                    if t == a {
                        if keep(1) {
                            out.push((0, 1, a as u16 - 1, 0));
                        }
                        return Ok(each(t as u16, out));
                    }
                    let data = blob(self.store, a, t)?;
                    let mut cursor = &data[..];
                    let n = cursor.read_u64::<LittleEndian>()? as usize;
                    let dim = cursor.read_u64::<LittleEndian>()? as usize;
                    anyhow::ensure!(
                        n == self.gens[a as usize][t as usize] as usize,
                        "({a}, {t}): the save has {n} generators, the ranks {}",
                        self.gens[a as usize][t as usize]
                    );
                    anyhow::ensure!(
                        dim <= target.dimension(t),
                        "({a}, {t}): saved dimension {dim} exceeds {}",
                        target.dimension(t)
                    );
                    for l in 0..n {
                        let v = FpVector::from_bytes(TWO, dim, &mut cursor)?;
                        if let Some((max_degree, chi)) = &self.chi {
                            let mut by_x: FxHashMap<(u16, u32), FxHashSet<PackedXi>> =
                                FxHashMap::default();
                            for (idx, _) in v.iter_nonzero() {
                                let og = target.index_to_op_gen(t, idx);
                                if og.operation_degree > *max_degree {
                                    continue;
                                }
                                let op = self.ops.pack(og.operation_degree, og.operation_index);
                                let set = by_x
                                    .entry((og.generator_degree as u16, og.generator_index as u32))
                                    .or_default();
                                for &s in &chi[&op] {
                                    if !set.remove(&s) {
                                        set.insert(s);
                                    }
                                }
                            }
                            let mut terms: Vec<(u16, u32, PackedXi)> = by_x
                                .into_iter()
                                .flat_map(|(x, set)| set.into_iter().map(move |s| (x.0, x.1, s)))
                                .filter(|x| keep(x.2))
                                .collect();
                            terms.sort_unstable();
                            out.extend(terms.into_iter().map(|(tx, i, s)| (l as u32, s, tx, i)));
                            continue;
                        }
                        for (idx, _) in v.iter_nonzero() {
                            let og = target.index_to_op_gen(t, idx);
                            if self.filter.as_ref().is_some_and(|f| {
                                !f.contains(og.operation_degree, og.operation_index)
                            }) {
                                continue;
                            }
                            let op = self.ops.pack(og.operation_degree, og.operation_index);
                            if keep(op) {
                                out.push((
                                    l as u32,
                                    op,
                                    og.generator_degree as u16,
                                    og.generator_index as u32,
                                ));
                            }
                        }
                    }
                    Ok(each(t as u16, out))
                })
                .collect();
        read.into_iter().collect()
    }

    /// The backbone with the differentials of the given filtrations.
    pub fn window(&self, slices: Vec<(i32, Arc<Slice>)>) -> BackboneWindow<'_> {
        BackboneWindow {
            gens: &self.gens,
            slices: slices.into_iter().collect(),
        }
    }
}

/// $\mathrm{Ext}^{a, t}$ vanishes for $0 < t - a < 2a - 3$.
fn vanishes(a: i32, t: i32) -> bool {
    t - a > 0 && t - a < 2 * a - 3
}

/// The terms $P(R) x$ of the differentials of one $P_a$, filed under its own generators
/// `(t, l)`, whose operation with a shift taken off acts on some monomial: each as the number
/// of that operation in the tables, its degree, and the generator `(t, i)` of $x$.
pub type Resolved = FxHashMap<(u16, u32), Vec<(u32, u16, u16, u32)>>;

/// The saved differential of a bidegree, or an error rather than a resolution if it is missing.
fn blob(store: &ZarrSaveStore, a: i32, t: i32) -> anyhow::Result<Vec<u8>> {
    store
        .read(SaveKind::NassauDifferential, Bidegree::s_t(a, t))?
        .ok_or_else(|| anyhow::anyhow!("the save lacks ({a}, {t}); refusing to resolve"))
}

/// A [`BackboneSource`] with the differentials of a few filtrations in memory.
pub struct BackboneWindow<'a> {
    gens: &'a [Vec<u32>],
    slices: FxHashMap<i32, Arc<Slice>>,
}

impl Backbone for BackboneWindow<'_> {
    fn gens(&self, a: i32, t: i32) -> usize {
        if a < 0 || t < 0 {
            return 0;
        }
        self.gens
            .get(a as usize)
            .and_then(|g| g.get(t as usize))
            .map_or(0, |&n| n as usize)
    }

    fn inv(&self, a: i32, t: i32, i: u32) -> Option<&GenTerms> {
        self.slices
            .get(&a)
            .unwrap_or_else(|| panic!("the differentials of P_{a} are not held"))
            .get(&(t as u16, i))
    }
}

/// A backbone with every differential in memory, for small ranges.
pub struct StreamedBackbone {
    /// `gens[a][t]`.
    gens: Vec<Vec<u32>>,
    /// `inv[a]` files the terms of the differentials of the generators of $P_a$.
    inv: Vec<Slice>,
    terms: usize,
}

impl StreamedBackbone {
    /// Reads $P_a$ for `a <= max_a` in degrees up to `max_t(a)`; see [`BackboneSource`].
    pub fn read(
        store: &ZarrSaveStore,
        algebra: &Arc<MilnorAlgebra>,
        ops: &OpTable,
        max_a: i32,
        max_t: impl Fn(i32) -> i32 + Sync,
    ) -> anyhow::Result<Self> {
        use maybe_rayon::prelude::*;
        let source = BackboneSource::open(store, algebra, ops, max_a, max_t, None)?;
        let inv: Vec<anyhow::Result<Slice>> = (0..=max_a)
            .into_maybe_par_iter()
            .map(|a| source.slice(a, &|_| true))
            .collect();
        let inv: Vec<Slice> = inv.into_iter().collect::<anyhow::Result<_>>()?;
        let terms = inv
            .iter()
            .map(|m| m.values().map(|g| g.targets.len()).sum::<usize>())
            .sum();
        Ok(Self {
            gens: source.gens.clone(),
            inv,
            terms,
        })
    }

    /// The number of terms held.
    pub fn terms(&self) -> usize {
        self.terms
    }

    /// Every operation that occurs in a differential, with the largest of `reach(g, t)` over
    /// the generators of $P_g$ of degree `t` it lands on.
    pub fn operations(&self, reach: impl Fn(i32, i32) -> i32) -> FxHashMap<PackedXi, i32> {
        let mut out = FxHashMap::default();
        for (a, m) in self.inv.iter().enumerate() {
            add_operations(&mut out, m, a as i32, &reach);
        }
        out
    }
}

/// Adds the operations of the differentials of $P_a$ to `out`, each with the largest
/// `reach(a - 1, t)` over the generators of degree `t` it lands on.
pub fn add_operations(
    out: &mut FxHashMap<PackedXi, i32>,
    slice: &Slice,
    a: i32,
    reach: &impl Fn(i32, i32) -> i32,
) {
    for (&(t, _), g) in slice {
        let r = reach(a - 1, t as i32);
        for x in &g.ops {
            let slot = out.entry(x.0).or_insert(i32::MIN);
            *slot = (*slot).max(r);
        }
    }
}

impl Backbone for StreamedBackbone {
    fn gens(&self, a: i32, t: i32) -> usize {
        if a < 0 || t < 0 {
            return 0;
        }
        self.gens
            .get(a as usize)
            .and_then(|g| g.get(t as usize))
            .map_or(0, |&n| n as usize)
    }

    fn inv(&self, a: i32, t: i32, i: u32) -> Option<&GenTerms> {
        self.inv.get(a as usize)?.get(&(t as u16, i))
    }
}

/// The action of the operations that occur in a backbone on the monomials of each degree,
/// filed by operation.
///
/// The coboundary of a whole block of cochains (one generator, every monomial of one degree) is
/// read off these by walking the operations that land on the generator, so that building a
/// coboundary costs its number of entries rather than a search per cochain. The coaction on a
/// monomial has far more terms than the backbone has operations, and only the latter are kept,
/// and only in the degrees where a generator they land on carries monomials: the monomials of
/// high degree sit on the generators of low degree, which few operations reach.
pub struct OpTables {
    /// For each degree, the range of `pairs` of each operation that acts.
    index: Vec<FxHashMap<PackedXi, (u32, u32)>>,
    /// For each degree, the nonzero $P(R) \cdot m \ni m'$ as the positions of $m$ and $m'$ in
    /// their degrees, by operation, then by $m'$, then by $m$: the rows of a map are read
    /// one $m'$ at a time, and its columns read a whole list either way.
    pairs: Vec<Vec<[u16; 2]>>,
    /// The operations that act in some degree.
    acting: FxHashSet<PackedXi>,
    /// The number of each operation that acts, in `ranges`.
    ids: FxHashMap<PackedXi, u32>,
    /// For each operation that acts, the first degree in which it does and its range of
    /// `pairs` in each degree from there on.
    ranges: Vec<(u16, Vec<(u32, u32)>)>,
    entries: usize,
    /// The segments of the lists when they are sorted by levels dropped.
    by_drop: Option<ByDrop>,
    /// With [`Self::new_shallow`], the deepest drop the lists hold, and each operation by its
    /// number.
    shallow: Option<(u32, Vec<PackedXi>)>,
}

/// Where the segments of the lists of [`OpTables`] sorted by levels dropped start: the sources
/// of the rows at each depth.
struct ByDrop {
    /// For each degree, the starts of the segments of each list, one more than it has drops.
    starts: Vec<Vec<u32>>,
    /// Where the starts of each list are in `starts`, and how many, laid out as
    /// `OpTables::ranges`: by operation, then degree from its first.
    seg: Vec<Vec<(u32, u16)>>,
}

impl OpTables {
    /// The tables through `max_degree` for the operations `needed`, each kept in the degrees up
    /// to its value there: the largest degree of the monomials carried by a generator it lands
    /// on (see [`ScaledExt::reach`]).
    ///
    /// The coaction on each monomial is computed, filtered and dropped; nothing of it is kept
    /// but the table.
    ///
    /// Without `needed`, every operation that acts is kept: the tables then depend on the
    /// monomials alone, which is the cheaper side when they are few (a quotient of $Q$).
    pub fn new(q: &QAlgebra, needed: Option<&FxHashMap<PackedXi, i32>>, max_degree: i32) -> Self {
        Self::build(q, needed, max_degree, None)
    }

    /// [`Self::new`] holding only the entries $P(R) \cdot m \ni m'$ with $|m| - |m'|$ at most
    /// `max_drop`, for a [`QAlgebra::unconjugated`], where [`pullback_bands`] finds the deeper
    /// sources as Milnor products ([`milnor_sources`]). Every operation of `needed` is
    /// numbered in every degree it is kept in, whether or not it has shallow entries there.
    pub fn new_shallow(
        q: &QAlgebra,
        needed: &FxHashMap<PackedXi, i32>,
        max_degree: i32,
        max_drop: u32,
    ) -> Self {
        Self::build(q, Some(needed), max_degree, Some(max_drop))
    }

    /// [`Self::new`] or [`Self::new_shallow`].
    fn build(
        q: &QAlgebra,
        needed: Option<&FxHashMap<PackedXi, i32>>,
        max_degree: i32,
        max_drop: Option<u32>,
    ) -> Self {
        use maybe_rayon::prelude::*;
        let mut index = Vec::new();
        let mut pairs = Vec::new();
        let mut entries = 0;
        for e in 0..=max_degree {
            let monos = q.monomials(e);
            assert!(monos.len() <= u16::MAX as usize, "degree {e} overflows u16");
            let rows: Vec<Vec<(PackedXi, u16)>> = (0..monos.len())
                .into_maybe_par_iter()
                .map(|idx| {
                    q.coaction_shallow(
                        &monos[idx],
                        |r| needed.is_none_or(|n| n.get(&r).is_some_and(|&reach| e <= reach)),
                        max_drop.unwrap_or(u32::MAX),
                    )
                    .into_iter()
                    .map(|(r, g)| (r, q.index(&g) as u16))
                    .collect()
                })
                .collect();
            let mut all: Vec<(PackedXi, u16, u16)> = rows
                .into_iter()
                .enumerate()
                .flat_map(|(idx, row)| row.into_iter().map(move |(r, g)| (r, g, idx as u16)))
                .collect();
            all.sort_unstable();
            entries += all.len();
            let mut table = FxHashMap::default();
            let mut lo = 0u32;
            for run in all.chunk_by(|x, y| x.0 == y.0) {
                table.insert(run[0].0, (lo, lo + run.len() as u32));
                lo += run.len() as u32;
            }
            if let (Some(_), Some(needed)) = (max_drop, needed) {
                // deeper entries may exist where no shallow one does
                for (&r, &reach) in needed {
                    if xi_degree(r) <= e && e <= reach {
                        table.entry(r).or_insert((lo, lo));
                    }
                }
            }
            index.push(table);
            pairs.push(all.into_iter().map(|x| [x.2, x.1]).collect());
        }
        let acting = index.iter().flat_map(|t| t.keys().copied()).collect();
        let mut ids: FxHashMap<PackedXi, u32> = FxHashMap::default();
        let mut ranges: Vec<(u16, Vec<(u32, u32)>)> = Vec::new();
        for (e, table) in index.iter().enumerate() {
            for (&op, &range) in table {
                let id = *ids.entry(op).or_insert_with(|| {
                    ranges.push((e as u16, Vec::new()));
                    ranges.len() as u32 - 1
                });
                let (first, list) = &mut ranges[id as usize];
                list.resize(e - *first as usize, (0, 0));
                list.push(range);
            }
        }
        let shallow = max_drop.map(|d| {
            let mut ops = vec![0; ids.len()];
            for (&r, &id) in &ids {
                ops[id as usize] = r;
            }
            (d, ops)
        });
        Self {
            index,
            pairs,
            acting,
            ids,
            ranges,
            entries,
            by_drop: None,
            shallow,
        }
    }

    /// Sorts every list by the levels from $m'$ up to $m$, then by $m'$, then by $m$, in place,
    /// for [`pullback_bands`]: the sources of every row at one depth below it are then one run
    /// of one segment. What reads a list by $m'$ ([`Self::at`], [`pullback_rows`]) may not be
    /// used after.
    pub fn reorder_by_drop(&mut self, q: &QAlgebra) {
        use maybe_rayon::prelude::*;
        let lens: Vec<Vec<u8>> = (0..self.pairs.len())
            .map(|e| {
                q.monomials(e as i32)
                    .iter()
                    .map(|m| mono_len(m) as u8)
                    .collect()
            })
            .collect();
        let index = &self.index;
        let per_degree: Vec<(Vec<u32>, FxHashMap<u32, (u32, u16)>)> = self
            .pairs
            .iter_mut()
            .enumerate()
            .collect::<Vec<_>>()
            .into_maybe_par_iter()
            .map(|(e, pairs)| {
                let mut starts = Vec::new();
                let mut at = FxHashMap::default();
                let mut keys: Vec<(u16, u16, u16)> = Vec::new();
                for (&r, &(lo, hi)) in &index[e] {
                    if lo == hi {
                        continue;
                    }
                    let e2 = (e as i32 - xi_degree(r)) as usize;
                    let list = &mut pairs[lo as usize..hi as usize];
                    keys.clear();
                    keys.extend(list.iter().map(|x| {
                        let d = lens[e][x[0] as usize] as i32 - lens[e2][x[1] as usize] as i32;
                        assert!(d >= 0, "an operation shortens a monomial");
                        (d as u16, x[1], x[0])
                    }));
                    keys.sort_unstable();
                    for (x, k) in list.iter_mut().zip(&keys) {
                        *x = [k.2, k.1];
                    }
                    let top = keys.last().map_or(0, |k| k.0);
                    at.insert(lo, (starts.len() as u32, top + 2));
                    for d in 0..=top + 1 {
                        starts.push(keys.partition_point(|k| k.0 < d) as u32);
                    }
                }
                (starts, at)
            })
            .collect();
        let mut by_drop = ByDrop {
            starts: Vec::new(),
            seg: Vec::new(),
        };
        let mut ats = Vec::new();
        for (starts, at) in per_degree {
            by_drop.starts.push(starts);
            ats.push(at);
        }
        by_drop.seg = self
            .ranges
            .iter()
            .map(|(first, list)| {
                list.iter()
                    .enumerate()
                    .map(|(k, &(lo, hi))| {
                        let e = *first as usize + k;
                        if lo < hi { ats[e][&lo] } else { (0, 0) }
                    })
                    .collect()
            })
            .collect();
        self.by_drop = Some(by_drop);
    }

    /// Whether the lists are sorted by levels dropped ([`Self::reorder_by_drop`]).
    pub fn is_by_drop(&self) -> bool {
        self.by_drop.is_some()
    }

    /// The nonzero $P(R) \cdot m \ni m'$ for the monomials $m$ of degree `e`, as positions of
    /// $m$ and $m'$ in their degrees, sorted by $m'$ and then $m$.
    pub fn get(&self, e: i32, r: PackedXi) -> &[[u16; 2]] {
        self.index[e as usize].get(&r).map_or(&[], |&(lo, hi)| {
            &self.pairs[e as usize][lo as usize..hi as usize]
        })
    }

    /// The number of an operation, for [`Self::at`], if it acts in some degree.
    pub fn id(&self, r: PackedXi) -> Option<u32> {
        self.ids.get(&r).copied()
    }

    /// [`Self::get`] for the operation numbered `id`: no search.
    pub fn at(&self, e: i32, id: u32) -> &[[u16; 2]] {
        debug_assert!(
            self.by_drop.is_none(),
            "the lists are sorted by levels dropped"
        );
        let (first, list) = &self.ranges[id as usize];
        match usize::try_from(e - *first as i32)
            .ok()
            .and_then(|i| list.get(i))
        {
            Some(&(lo, hi)) => &self.pairs[e as usize][lo as usize..hi as usize],
            None => &[],
        }
    }

    /// The number of entries over every degree and operation.
    pub fn entries(&self) -> usize {
        self.entries
    }

    /// Whether $P(R)$, or $P(R - S)$ for one of `shifts`, acts on some monomial held.
    pub fn relevant(&self, r: PackedXi, shifts: &[PackedXi]) -> bool {
        self.acting.contains(&r)
            || shifts
                .iter()
                .any(|&s| fits(s, r) && self.acting.contains(&(r - s)))
    }
}

/// The operations `ops` (with their reach) and each of them with each of `shifts` taken off,
/// as the cell actions and cup products do, and the identity: what [`OpTables::new`] is to hold.
pub fn needed_operations(
    mut ops: FxHashMap<PackedXi, i32>,
    shifts: &[PackedXi],
) -> FxHashMap<PackedXi, i32> {
    for (op, r) in ops.clone() {
        for &s in shifts {
            if fits(s, op) {
                let slot = ops.entry(op - s).or_insert(i32::MIN);
                *slot = (*slot).max(r);
            }
        }
    }
    ops.insert(0, i32::MAX);
    ops
}

/// A finite complex smashed with $C\tau$, as cells on which the cochains of $C\tau$ are copied.
///
/// A cell shifts the cochains it carries: by `da` in Novikov filtration, `du` in weight and `dk`
/// in polynomial degree, so that a class on it sits where its motivic tridegree says.
#[derive(Debug, Clone)]
pub struct Complex {
    pub name: String,
    /// `(da, du, dk)` of each cell.
    pub cells: Vec<[i32; 3]>,
    /// $(R, c, c')$ for each $P(R) \cdot y_c \ni y_{c'}$ on the dual cells, $R \neq 0$.
    pub actions: Vec<(PackedXi, usize, usize)>,
    /// $(c, c')$ when the coboundary of a cochain on cell `c` contains the same cochain on `c'`:
    /// the cone of multiplication by $q_0$.
    pub attach: Vec<(usize, usize)>,
    /// The largest polynomial degree (Chow degree) computed, if bounded. The [`QAlgebra`] used
    /// must then hold the monomials of length up to this and no longer.
    ///
    /// Each polynomial degree is its own complex, so the bound is exact on what it keeps. A
    /// tower that would run past it shows up as a cocycle that never becomes a coboundary.
    pub max_k: Option<u32>,
    /// `n` when the [`QAlgebra`] used is the quotient by $q_0, \dots, q_{n-1}$, and 0 for all
    /// of $Q$. In a quotient no cochain is shorter than its source, so every class is a tower
    /// of length one.
    pub quotient: usize,
}

impl Complex {
    /// $C\tau$.
    pub fn sphere() -> Self {
        Self {
            name: "Ctau".into(),
            cells: vec![[0, 0, 0]],
            actions: Vec::new(),
            attach: Vec::new(),
            max_k: None,
            quotient: 0,
        }
    }

    /// $C\tau \wedge S/2$, as the cone of $q_0$. Its top cell is in stem 1, which is one Novikov
    /// filtration down and one polynomial degree up.
    pub fn moore() -> Self {
        Self {
            name: "C2".into(),
            cells: vec![[0, 0, 0], [1, 0, 1]],
            actions: Vec::new(),
            attach: vec![(1, 0)],
            max_k: None,
            quotient: 0,
        }
    }

    /// The lowest filtration with cochains: a cell shifted down in filtration carries the unit
    /// of the backbone below filtration 0.
    pub fn min_a(&self) -> i32 {
        -self.cells.iter().map(|c| c[0]).max().unwrap()
    }

    /// $C\tau$ smashed with the cofiber of the map detected by the motivic $h_{j+1}$.
    pub fn hopf(name: &str, j: u32) -> Self {
        Self {
            name: name.into(),
            cells: vec![[0, 0, 0], [0, 1 << j, 0]],
            actions: vec![(1 << j, 1, 0)],
            attach: Vec::new(),
            max_k: None,
            quotient: 0,
        }
    }
}

/// A generator of the backbone on a cell, carrying the monomials of one degree.
#[derive(Debug, Clone, Copy)]
struct Block {
    cell: u8,
    t: u16,
    i: u32,
    /// The degree of the monomials.
    e: u16,
}

/// The cochains of a [`Complex`] at one filtration and weight, numbered by level (the polynomial
/// degree at which a cochain first appears), then by block, then by monomial.
///
/// The level must come first for the reduction to find the towers. Within a level the order is
/// free, and it decides how much the elimination has to add: the coboundary raises the degree
/// of the generator (it is strictly triangular for the algebraic Atiyah–Hirzebruch filtration),
/// and blocks are ordered by decreasing generator degree so that the pivot of a coboundary is
/// its shortest Atiyah–Hirzebruch differential. `MOTIVIC_CTAU.md` has the measurements.
///
/// Positions are computed, not stored: the monomials of one degree and length are consecutive in
/// [`QAlgebra::monomials`].
pub struct Space {
    pub a: i32,
    pub u: i32,
    blocks: Vec<Block>,
    block_id: FxHashMap<(u8, u16, u32), u32>,
    /// The first position of each level, and the dimension.
    level_start: Vec<u32>,
    /// `base[level * blocks.len() + block]` is the first position of a block within a level.
    base: Vec<u32>,
    /// `dk` of each cell.
    dk: Vec<i32>,
}

impl Space {
    /// The cochains of `cx` on `bb` at filtration `a` and weight `u`.
    pub fn new(bb: &dyn Backbone, q: &QAlgebra, cx: &Complex, a: i32, u: i32) -> Self {
        let mut blocks = Vec::new();
        let mut levels = 0;
        for (c, &[da, du, dk]) in cx.cells.iter().enumerate() {
            for t in 0..=(u - du) {
                let e = u - du - t;
                let Some(top) = q.max_len(e) else { continue };
                let n = bb.gens(a + da, t);
                if n > 0 {
                    levels = levels.max((top as i32 + dk + 1) as usize);
                }
                for i in 0..n {
                    blocks.push(Block {
                        cell: c as u8,
                        t: t as u16,
                        i: i as u32,
                        e: e as u16,
                    });
                }
            }
        }
        // Later rows are preferred as pivots, so within a level the generators of lowest degree
        // come last: a coboundary is then cleared at the term of its lowest operation.
        blocks.sort_by_key(|b| (std::cmp::Reverse(b.t), b.cell, b.i));
        let block_id = blocks
            .iter()
            .enumerate()
            .map(|(b, x)| ((x.cell, x.t, x.i), b as u32))
            .collect();
        let dk: Vec<i32> = cx.cells.iter().map(|c| c[2]).collect();
        let mut base = Vec::with_capacity(levels * blocks.len());
        let mut level_start = Vec::with_capacity(levels + 1);
        let mut total = 0u64;
        for level in 0..levels {
            level_start.push(total as u32);
            for b in &blocks {
                base.push(total as u32);
                let len = level as i32 - dk[b.cell as usize];
                if len >= 0 {
                    let e = b.e as i32;
                    total += (q.shorter(e, len as u32 + 1) - q.shorter(e, len as u32)) as u64;
                }
            }
        }
        assert!(
            total < u32::MAX as u64,
            "cochains at ({a}, {u}) overflow u32"
        );
        level_start.push(total as u32);
        Self {
            a,
            u,
            blocks,
            block_id,
            level_start,
            base,
            dk,
        }
    }

    /// The dimension.
    pub fn dim(&self) -> usize {
        *self.level_start.last().unwrap() as usize
    }

    /// The level of a position.
    pub fn level(&self, pos: u32) -> u16 {
        (self.level_start.partition_point(|&s| s <= pos) - 1) as u16
    }

    /// The number of levels.
    pub fn levels(&self) -> usize {
        self.level_start.len() - 1
    }

    /// The first position of `level`.
    pub fn level_begin(&self, level: usize) -> usize {
        self.level_start[level.min(self.level_start.len() - 1)] as usize
    }

    /// The number of positions of level at most `level`.
    pub fn level_end(&self, level: usize) -> usize {
        self.level_start[(level + 1).min(self.level_start.len() - 1)] as usize
    }

    /// The block of the generator `i` of degree `t` on a cell.
    pub fn block(&self, cell: usize, t: u16, i: u32) -> usize {
        self.block_id[&(cell as u8, t, i)] as usize
    }

    /// The position in block `b` of the monomial of length `len` at `idx` in its degree.
    pub fn pos_in(&self, q: &QAlgebra, b: usize, idx: u32, len: u16) -> u32 {
        let block = self.blocks[b];
        let level = (len as i32 + self.dk[block.cell as usize]) as usize;
        self.base[level * self.blocks.len() + b] + idx
            - q.shorter(block.e as i32, len as u32) as u32
    }

    /// The position of $x \mapsto m$ on a cell, for the generator `i` of degree `t`.
    pub fn pos(&self, q: &QAlgebra, cell: usize, t: u16, i: u32, m: &QMono) -> u32 {
        self.pos_in(
            q,
            self.block(cell, t, i),
            q.index(m) as u32,
            mono_len(m) as u16,
        )
    }

    /// The block of a position and the position of its monomial in its degree.
    pub fn locate(&self, q: &QAlgebra, pos: u32) -> (usize, u32) {
        let level = self.level(pos) as usize;
        let row = &self.base[level * self.blocks.len()..(level + 1) * self.blocks.len()];
        let b = row.partition_point(|&s| s <= pos) - 1;
        let block = self.blocks[b];
        let len = (level as i32 - self.dk[block.cell as usize]) as u32;
        (b, pos - row[b] + q.shorter(block.e as i32, len) as u32)
    }

    /// The cell, generator and monomial at a position, and its level.
    pub fn decode(&self, q: &QAlgebra, pos: u32) -> (usize, u16, u32, QMono, u16) {
        let level = self.level(pos) as usize;
        let row = &self.base[level * self.blocks.len()..(level + 1) * self.blocks.len()];
        let b = row.partition_point(|&s| s <= pos) - 1;
        let block = self.blocks[b];
        let len = (level as i32 - self.dk[block.cell as usize]) as u32;
        let idx = (pos - row[b]) as usize + q.shorter(block.e as i32, len);
        let m = q.monomials(block.e as i32)[idx];
        (block.cell as usize, block.t, block.i, m, level as u16)
    }
}

/// Appends to `out` the entries of the cochain $z \mapsto \sum P(R - S) \cdot c(x)$ over the terms
/// $P(R) x$ of $dz$, for the basis cochain `c` at `pos` of `src`: the coboundary for `shift = 0`
/// (with the attaching terms of `cx`), the cup product with the classical $h_j$ for
/// $S = (2^j)$. A row may repeat, and then cancels.
#[allow(clippy::too_many_arguments)]
pub fn pullback_column(
    q: &QAlgebra,
    bb: &dyn Backbone,
    cx: &Complex,
    src: &Space,
    tgt: &Space,
    pos: u32,
    shift: PackedXi,
    out: &mut Vec<u32>,
) {
    let (cell, t, i, m, _) = src.decode(q, pos);
    let e = mono_degree(&m);
    let shift_degree = xi_degree(shift);
    let da = cx.cells[cell][0];
    // the cell stays, or an action moves it
    let mut moves = vec![(shift, shift_degree, cell)];
    for &(r, c, c2) in &cx.actions {
        if c == cell {
            moves.push((shift + r, shift_degree + xi_degree(r), c2));
        }
    }
    let most = moves.iter().map(|x| x.1).max().unwrap();
    if let Some(terms) = bb.inv(src.a + da + 1, t as i32, i) {
        let psi = q.coaction(&m);
        let mut emit = |c2: usize, gammas: &[(u32, u16)], targets: &[(u16, u32)]| {
            for &(t_l, l) in targets {
                let b = tgt.block(c2, t_l, l);
                for &(idx, len) in gammas {
                    out.push(tgt.pos_in(q, b, idx, len));
                }
            }
        };
        // Join the operations of the differentials with those of the coaction from the
        // smaller side.
        if psi.num_ops() * moves.len() < terms.num_ops() {
            for (r, gammas) in psi.iter() {
                for &(s, _, c2) in &moves {
                    emit(c2, gammas, terms.targets(r + s));
                }
            }
        } else {
            for (op, op_degree, targets) in terms.ops(e + most) {
                for &(s, s_degree, c2) in &moves {
                    if op_degree - s_degree <= e && fits(s, op) {
                        let gammas = psi.get(op - s);
                        if !gammas.is_empty() {
                            emit(c2, gammas, targets);
                        }
                    }
                }
            }
        }
    }
    if shift == 0 {
        for &(c, c2) in &cx.attach {
            if c == cell {
                out.push(tgt.pos(q, c2, t, i, &m));
            }
        }
    }
}

/// The cochain map of [`pullback_column`] on every basis cochain of `src` that `skip` does not
/// reject, as (position, entries of its image), sorted by position.
///
/// A block at a time: for each generator, the operations that land on it are walked once and
/// their action on every monomial of the block is read off `tables`, which must hold `shift`
/// and its sums with the cell actions of `cx`.
#[allow(clippy::too_many_arguments)]
pub fn pullback_columns(
    q: &QAlgebra,
    bb: &dyn Backbone,
    tables: &OpTables,
    cx: &Complex,
    src: &Space,
    tgt: &Space,
    shift: PackedXi,
    skip: impl Fn(u32) -> bool + Sync,
) -> Vec<(u32, Vec<u32>)> {
    use maybe_rayon::prelude::*;
    let shift_degree = xi_degree(shift);
    let built: Vec<Vec<(u32, Vec<u32>)>> = (0..src.blocks.len())
        .into_maybe_par_iter()
        .map(|b| {
            let block = src.blocks[b];
            let (e, cell) = (block.e as i32, block.cell as usize);
            let monos = q.monomials(e);
            // the position of each monomial of the block, unless it is cleared
            let positions: Vec<Option<u32>> = monos
                .iter()
                .enumerate()
                .map(|(idx, m)| {
                    let pos = src.pos_in(q, b, idx as u32, mono_len(m) as u16);
                    (!skip(pos)).then_some(pos)
                })
                .collect();
            let mut local: Vec<Vec<u32>> = vec![Vec::new(); monos.len()];
            let mut moves = vec![(shift, shift_degree, cell)];
            for &(r, c, c2) in &cx.actions {
                if c == cell {
                    moves.push((shift + r, shift_degree + xi_degree(r), c2));
                }
            }
            let most = moves.iter().map(|x| x.1).max().unwrap();
            let da = cx.cells[cell][0];
            if let Some(terms) = bb.inv(src.a + da + 1, block.t as i32, block.i) {
                for (op, op_degree, targets) in terms.ops(e + most) {
                    for &(s, s_degree, c2) in &moves {
                        if op_degree - s_degree > e || !fits(s, op) {
                            continue;
                        }
                        let list = tables.get(e, op - s);
                        if list.is_empty() {
                            continue;
                        }
                        // the degree of the monomials P(R - S) lands in
                        let below = e - (op_degree - s_degree);
                        for &(t_l, l) in targets {
                            let tb = tgt.block(c2, t_l, l);
                            for &[m, g] in list {
                                if positions[m as usize].is_some() {
                                    let len = q.len_at(below, g as u32);
                                    local[m as usize].push(tgt.pos_in(q, tb, g as u32, len));
                                }
                            }
                        }
                    }
                }
            }
            for &(c, c2) in &cx.attach {
                if c == cell && shift == 0 {
                    let tb = tgt.block(c2, block.t, block.i);
                    for (idx, m) in monos.iter().enumerate() {
                        if positions[idx].is_some() {
                            local[idx].push(tgt.pos_in(q, tb, idx as u32, mono_len(m) as u16));
                        }
                    }
                }
            }
            positions
                .into_iter()
                .zip(local)
                .filter_map(|(pos, column)| Some((pos?, column)))
                .collect()
        })
        .collect();
    let mut columns: Vec<(u32, Vec<u32>)> = built.into_iter().flatten().collect();
    columns.sort_unstable_by_key(|x| x.0);
    columns
}

/// A list of [`OpTables`] is searched for each row built, rather than read through, when it is
/// this many times longer than the rows built are.
const SEEK_RATIO: usize = 16;

/// Sorts `v` and removes its entries in pairs of equal ones: the support of a sum over
/// $\mathbb{F}_2$.
pub fn cancel_pairs(v: &mut Vec<u32>) {
    v.sort_unstable();
    let mut kept = 0;
    let mut i = 0;
    while i < v.len() {
        let mut j = i + 1;
        while j < v.len() && v[j] == v[i] {
            j += 1;
        }
        if (j - i) % 2 == 1 {
            v[kept] = v[i];
            kept += 1;
        }
        i = j;
    }
    v.truncate(kept);
}

/// The cochain map of [`pullback_column`] by rows: for each position of `tgt`, the positions
/// of `src` of level below `depth` of it whose image contains it, sorted, as distances from the
/// last position of `src`. A row of depth zero is not built and is empty. Also returns the
/// number of entries built, of which those that repeat cancel in pairs.
///
/// A block of `tgt` at a time: the differential of its generator is walked once, and the
/// action of each term on the monomials is read off `tables` as in [`pullback_columns`].
/// `plans` holds the differentials resolved for `shift` and for its sum with each cell action
/// of `cx` ([`BackboneSource::resolved`]). A list of the tables is sorted by row and then by the level of the
/// source, so a row is read as far as its depth and no further. The distances from the end put the first position of
/// `src` last in its row, where [`SparseEchelon`] takes its pivot.
///
/// # Panics
///
/// If `cx` has an attaching term.
#[allow(clippy::too_many_arguments)]
pub fn pullback_rows(
    q: &QAlgebra,
    plans: &FxHashMap<PackedXi, Resolved>,
    tables: &OpTables,
    cx: &Complex,
    src: &Space,
    tgt: &Space,
    shift: PackedXi,
    depth: impl Fn(u32) -> u16 + Sync,
) -> (Vec<Vec<u32>>, usize) {
    use maybe_rayon::prelude::*;
    assert!(cx.attach.is_empty(), "rows of an attaching term");
    assert!(
        !tables.is_by_drop(),
        "the lists are sorted by levels dropped"
    );
    let shift_degree = xi_degree(shift);
    let last = src.dim() as u32;
    let built: Vec<(Vec<(u32, Vec<u32>)>, usize)> = (0..tgt.blocks.len())
        .into_maybe_par_iter()
        .map(|b| {
            let block = tgt.blocks[b];
            let (e2, cell2) = (block.e as i32, block.cell as usize);
            let monos = q.monomials(e2);
            // the position of each monomial and the depth of its row
            let rows: Vec<(u32, u16)> = monos
                .iter()
                .enumerate()
                .map(|(idx, m)| {
                    let pos = tgt.pos_in(q, b, idx as u32, mono_len(m) as u16);
                    (pos, depth(pos))
                })
                .collect();
            // the monomials whose rows are built
            let sought: Vec<u16> = (0..monos.len() as u16)
                .filter(|&g| rows[g as usize].1 > 0)
                .collect();
            if sought.is_empty() {
                return (Vec::new(), 0);
            }
            let mut local: Vec<Vec<u32>> = vec![Vec::new(); monos.len()];
            // the cell stays, or an action moves another cell here
            let mut moves = vec![(shift, shift_degree, cell2)];
            for &(r, c, c2) in &cx.actions {
                if c2 == cell2 {
                    moves.push((shift + r, shift_degree + xi_degree(r), c));
                }
            }
            // Reads the action of one operation, from the monomials of degree `e` on the
            // block `sb` of `src`, into the rows built.
            let mut emit = |e: i32, sb: usize, list: &[[u16; 2]]| {
                debug_assert_eq!(src.blocks[sb].e as i32, e);
                // Reads the run of `g` in `list` from `from`, as far as the depth of its row;
                // the sources of a run are in order of level.
                let mut read = |from: usize, g: u16| {
                    let bound = rows[g as usize].1;
                    for x in list[from..].iter().take_while(|x| x[1] == g) {
                        let len = q.len_at(e, x[0] as u32);
                        if len >= bound {
                            break;
                        }
                        local[g as usize].push(last - 1 - src.pos_in(q, sb, x[0] as u32, len));
                    }
                };
                if sought.len() * SEEK_RATIO < list.len() {
                    // few rows are built: find each in the list
                    for &g in &sought {
                        read(list.partition_point(|x| x[1] < g), g);
                    }
                } else {
                    let mut from = 0;
                    while from < list.len() {
                        let g = list[from][1];
                        read(from, g);
                        from += list[from..].partition_point(|x| x[1] <= g);
                    }
                }
            };
            for &(s, _, cell) in &moves {
                let terms = plans[&s]
                    .get(&(block.t, block.i))
                    .map_or(&[][..], |v| &v[..]);
                for &(id, degree, t, i) in terms {
                    let e = e2 + degree as i32;
                    let list = tables.at(e, id);
                    if list.is_empty() {
                        continue;
                    }
                    if let Some(&sb) = src.block_id.get(&(cell as u8, t, i)) {
                        emit(e, sb as usize, list);
                    }
                }
            }
            let count = local.iter().map(Vec::len).sum();
            let rows = rows
                .into_iter()
                .zip(local)
                .filter(|(row, _)| row.1 > 0)
                .map(|((pos, _), mut row)| {
                    cancel_pairs(&mut row);
                    // the rows are kept for as long as their weight is reduced
                    row.shrink_to_fit();
                    (pos, row)
                })
                .collect();
            (rows, count)
        })
        .collect();
    let mut rows = vec![Vec::new(); tgt.dim()];
    let mut count = 0;
    for (block, n) in built {
        count += n;
        for (pos, row) in block {
            rows[pos as usize] = row;
        }
    }
    (rows, count)
}

/// A term of the differential of a generator, resolved for [`pullback_bands`]: the list of
/// [`OpTables::reorder_by_drop`] it reads, by degree and range, its segments, and the block of the
/// source it lands on.
#[derive(Clone, Copy)]
struct BandTerm {
    e: u16,
    lo: u32,
    hi: u32,
    /// The segment starts, at `starts[from..from + drops + 1]` of the degree.
    from: u32,
    drops: u16,
    sb: u32,
    dk: i16,
    /// The number of the operation.
    id: u32,
}

/// The terms of [`pullback_bands`] for each block of a target space, resolved the first time
/// the block is read: a reduction level by level reads a block once for each level.
pub struct BandCache(Vec<std::sync::OnceLock<Box<[BandTerm]>>>);

impl BandCache {
    /// Nothing resolved, for the blocks of `tgt`.
    pub fn new(tgt: &Space) -> Self {
        Self(
            (0..tgt.blocks.len())
                .map(|_| std::sync::OnceLock::new())
                .collect(),
        )
    }
}

/// The terms of the map of [`pullback_bands`] into block `b` of `tgt` that act, resolved.
#[allow(clippy::too_many_arguments)]
fn band_terms(
    plans: &FxHashMap<PackedXi, Resolved>,
    tables: &OpTables,
    cx: &Complex,
    src: &Space,
    tgt: &Space,
    shift: PackedXi,
    b: usize,
) -> Box<[BandTerm]> {
    let by_drop = tables
        .by_drop
        .as_ref()
        .expect("tables sorted by levels dropped");
    let block = tgt.blocks[b];
    let (e2, cell2) = (block.e as i32, block.cell as usize);
    let mut moves = vec![(shift, cell2)];
    for &(r, c, c2) in &cx.actions {
        if c2 == cell2 {
            moves.push((shift + r, c));
        }
    }
    let mut out = Vec::new();
    for &(s, cell) in &moves {
        let terms = plans[&s]
            .get(&(block.t, block.i))
            .map_or(&[][..], |v| &v[..]);
        for &(id, degree, t, i) in terms {
            let e = e2 + degree as i32;
            let (first, list) = &tables.ranges[id as usize];
            let Some(k) = usize::try_from(e - *first as i32)
                .ok()
                .filter(|&k| k < list.len())
            else {
                continue;
            };
            let (lo, hi) = list[k];
            if lo == hi && tables.shallow.is_none() {
                continue;
            }
            let Some(&sb) = src.block_id.get(&(cell as u8, t, i)) else {
                continue;
            };
            let (from, n) = by_drop.seg[id as usize][k];
            out.push(BandTerm {
                e: e as u16,
                lo,
                hi,
                from,
                drops: n.saturating_sub(1),
                sb,
                dk: src.dk[cell] as i16,
                id,
            });
        }
    }
    out.into_boxed_slice()
}

/// The rows of the map of [`pullback_rows`] (the coboundary for `shift` zero, the cup product
/// with $h_j$ for $(2^j)$) into the positions of `tgt` that `requests` names, each restricted
/// to the sources of level from its `lo` to before its `hi`: for each request, the positions of
/// `src` (not counted from the end, unlike [`pullback_rows`]), sorted. Also returns the entries
/// built. `cache` holds the terms of this map and these spaces.
///
/// The lists are read by levels dropped ([`OpTables::reorder_by_drop`]), where the sources of a row
/// at one depth are a run of one segment and the rows of a block are sought in order, so a
/// band costs its own entries and a short search forward per term.
#[allow(clippy::too_many_arguments)]
pub fn pullback_bands(
    q: &QAlgebra,
    plans: &FxHashMap<PackedXi, Resolved>,
    tables: &OpTables,
    cx: &Complex,
    src: &Space,
    tgt: &Space,
    shift: PackedXi,
    cache: &BandCache,
    requests: &[(u32, u16, u16)],
) -> (Vec<Vec<u32>>, usize) {
    use maybe_rayon::prelude::*;
    assert!(cx.attach.is_empty(), "rows of an attaching term");
    // (block, monomial index, lo, hi, request)
    let mut sought: Vec<(u32, u16, u16, u16, u32)> = requests
        .iter()
        .enumerate()
        .map(|(k, &(pos, lo, hi))| {
            let (b, idx) = tgt.locate(q, pos);
            (b as u32, idx as u16, lo, hi, k as u32)
        })
        .collect();
    sought.sort_unstable();
    let groups: Vec<&[(u32, u16, u16, u16, u32)]> = sought.chunk_by(|x, y| x.0 == y.0).collect();
    let by_drop = tables
        .by_drop
        .as_ref()
        .expect("tables sorted by levels dropped");
    let built: Vec<(Vec<(u32, Vec<u32>)>, usize)> = groups
        .into_maybe_par_iter()
        .map(|group| {
            let b = group[0].0 as usize;
            let e2 = tgt.blocks[b].e as i32;
            let terms =
                cache.0[b].get_or_init(|| band_terms(plans, tables, cx, src, tgt, shift, b));
            // the length of each row's monomial
            let lens: Vec<i32> = group
                .iter()
                .map(|x| q.len_at(e2, x.1 as u32) as i32)
                .collect();
            let mut local: Vec<Vec<u32>> = vec![Vec::new(); group.len()];
            let mut deep: Vec<(QMono, u32)> = Vec::new();
            let mut cursor: Vec<u32> = Vec::new();
            let mut stamp: Vec<u32> = Vec::new();
            let mut stamp_now = 0u32;
            for term in terms.iter() {
                let e = term.e as usize;
                if let Some((max_drop, ops)) = &tables.shallow {
                    // the sources deeper than the list holds, as a Milnor product
                    let r = ops[term.id as usize];
                    let monos = q.monomials(e2);
                    for (k, &(_, g, lo, hi, _)) in group.iter().enumerate() {
                        let base = lens[k] + term.dk as i32;
                        let d_lo = ((lo as i32 - base).max(0) as u32).max(max_drop + 1);
                        let d_hi = (hi as i32 - base).max(0) as u32;
                        if d_lo >= d_hi {
                            continue;
                        }
                        deep.clear();
                        milnor_sources(r, &monos[g as usize], d_lo..d_hi, &mut deep);
                        for (m, _) in &deep {
                            let x = q.try_index(m).expect("a source monomial");
                            let len = mono_len(m) as u16;
                            local[k].push(src.pos_in(q, term.sb as usize, x, len));
                        }
                    }
                }
                if term.lo == term.hi {
                    continue;
                }
                let list = &tables.pairs[e][term.lo as usize..term.hi as usize];
                let starts = &by_drop.starts[e]
                    [term.from as usize..term.from as usize + term.drops as usize + 1];
                // the next unread entry of each segment, valid where `stamp` is this term's:
                // the rows are sought in order
                stamp_now += 1;
                if cursor.len() < term.drops as usize {
                    cursor.resize(term.drops as usize, 0);
                    stamp.resize(term.drops as usize, 0);
                }
                for (k, &(_, g, lo, hi, _)) in group.iter().enumerate() {
                    let base = lens[k] + term.dk as i32;
                    let d_lo = (lo as i32 - base).max(0) as usize;
                    let d_hi = ((hi as i32 - base).max(0) as usize).min(term.drops as usize);
                    for d in d_lo..d_hi {
                        let end = starts[d + 1] as usize;
                        if stamp[d] != stamp_now {
                            stamp[d] = stamp_now;
                            cursor[d] = starts[d];
                        }
                        let mut to = gallop(list, cursor[d] as usize, end, g);
                        while to < end && list[to][1] == g {
                            let x = list[to][0] as u32;
                            let len = q.len_at(e as i32, x);
                            local[k].push(src.pos_in(q, term.sb as usize, x, len));
                            to += 1;
                        }
                        cursor[d] = to as u32;
                    }
                }
            }
            let count = local.iter().map(Vec::len).sum();
            let rows = group
                .iter()
                .zip(local)
                .map(|(s, mut row)| {
                    cancel_pairs(&mut row);
                    (s.4, row)
                })
                .collect();
            (rows, count)
        })
        .collect();
    let mut rows = vec![Vec::new(); requests.len()];
    let mut count = 0;
    for (group, n) in built {
        count += n;
        for (k, row) in group {
            rows[k as usize] = row;
        }
    }
    (rows, count)
}

/// The first index from `from` to `end` of `list`, sorted by target there, whose target is at
/// least `g`: searched forward from `from` in doubling steps, as the next row sought is
/// usually near.
fn gallop(list: &[[u16; 2]], from: usize, end: usize, g: u16) -> usize {
    let mut lo = from;
    let mut step = 1;
    while lo + step < end && list[lo + step - 1][1] < g {
        lo += step;
        step *= 2;
    }
    let hi = (lo + step).min(end);
    lo + list[lo..hi].partition_point(|x| x[1] < g)
}

/// Marks a column that generates no tower.
const NO_TOWER: u32 = u32::MAX;

/// The level at which an essential class dies: never.
pub const NEVER: u16 = u16::MAX;

/// The cocycles of a complex at one filtration and weight, as an echelon form whose columns are
/// each born (as a cocycle) at one level and die (become a coboundary) at a later one.
///
/// A column that dies strictly after it is born generates a tower: the classes $q_0^i g$ for
/// $i$ below the difference. In the lowest filtration nothing is a coboundary, the columns are
/// the cocycles themselves and every tower is infinite.
pub struct Reduced {
    pub echelon: SparseEchelon,
    birth: Vec<u16>,
    death: Vec<u16>,
    /// The tower each column generates, or [`NO_TOWER`].
    tower_of: Vec<u32>,
    /// The column generating each tower.
    pub towers: Vec<u32>,
    /// With [`set_keep_combos`], the sources (positions of the filtration below) whose
    /// coboundary each column is; empty otherwise.
    combos: Vec<Vec<u32>>,
}

/// Whether [`reduce_weight`] keeps the source combination of every column, which
/// [`Reduced::combo`] reads: memory for a contracting homotopy.
static KEEP_COMBOS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Makes [`reduce_weight`] keep, or stop keeping, the source combination of every column.
pub fn set_keep_combos(keep: bool) {
    KEEP_COMBOS.store(keep, Ordering::Relaxed);
}

impl Reduced {
    /// Nothing, on `rows` cochains.
    fn new(rows: usize) -> Self {
        Self {
            echelon: SparseEchelon::new(rows),
            birth: Vec::new(),
            death: Vec::new(),
            tower_of: Vec::new(),
            towers: Vec::new(),
            combos: Vec::new(),
        }
    }

    /// The level at which column `c` is born and the level at which it dies.
    pub fn levels(&self, c: usize) -> (u16, u16) {
        (self.birth[c], self.death[c])
    }

    /// The tower column `c` generates, if any.
    pub fn tower_of(&self, c: usize) -> Option<u32> {
        Some(self.tower_of[c]).filter(|&t| t != NO_TOWER)
    }

    /// The sources whose coboundary column `c` is, as positions of the filtration below.
    ///
    /// # Panics
    ///
    /// If the reduction did not keep them.
    pub fn combo(&self, c: usize) -> &[u32] {
        &self.combos[c]
    }

    /// Whether the source combinations were kept.
    pub fn has_combos(&self) -> bool {
        self.combos.len() == self.birth.len()
    }

    /// Adds a reduced cocycle born at `birth` that dies at `death`.
    pub(crate) fn push(&mut self, column: Vec<u32>, birth: u16, death: u16) {
        let id = self.echelon.insert(column);
        debug_assert_eq!(id, self.birth.len());
        self.birth.push(birth);
        self.death.push(death);
        if death > birth {
            self.tower_of.push(self.towers.len() as u32);
            self.towers.push(id as u32);
        } else {
            self.tower_of.push(NO_TOWER);
        }
    }

    /// The cocycles on `rows` cochains with the given reduced columns, each with the levels at
    /// which it is born and dies, in the order they were found.
    pub fn from_columns(
        rows: usize,
        columns: impl IntoIterator<Item = (Vec<u32>, u16, u16)>,
    ) -> Self {
        let mut this = Self::new(rows);
        for (column, birth, death) in columns {
            this.push(column, birth, death);
        }
        this
    }

    /// Each reduced column with the levels at which it is born and dies.
    pub fn columns(&self) -> impl Iterator<Item = (&[u32], u16, u16)> {
        (0..self.birth.len()).map(|c| (self.echelon.column(c), self.birth[c], self.death[c]))
    }

    /// The level at which tower `i` is born, and its length ([`NEVER`] if infinite).
    pub fn tower(&self, i: usize) -> (u16, u16) {
        let c = self.towers[i] as usize;
        let length = if self.death[c] == NEVER {
            NEVER
        } else {
            self.death[c] - self.birth[c]
        };
        (self.birth[c], length)
    }

    /// The cocycle generating tower `i`.
    pub fn generator(&self, i: usize) -> &[u32] {
        self.echelon.column(self.towers[i] as usize)
    }

    /// The class at `level` of the cocycle with the given entries, as the towers whose class at
    /// that level it is the sum of.
    ///
    /// # Panics
    ///
    /// If the entries are not a cocycle.
    pub fn class(
        &self,
        ws: &mut SparseWorkspace,
        entries: impl IntoIterator<Item = u32>,
        level: u16,
    ) -> Vec<u32> {
        let mut used = Vec::new();
        let rest = self.echelon.reduce(ws, entries, Some(&mut used));
        assert!(
            rest.is_empty(),
            "not a cocycle: {} entries left",
            rest.len()
        );
        let mut out: Vec<u32> = used
            .into_iter()
            .filter(|&c| self.death[c as usize] > level)
            .map(|c| self.tower_of[c as usize])
            .collect();
        debug_assert!(out.iter().all(|&t| t != NO_TOWER));
        out.sort_unstable();
        out
    }
}

/// What a run of [`reduce_weight`] did.
#[derive(Debug, Default, Clone, Copy)]
pub struct ReduceStats {
    /// The cochains over the filtrations reduced.
    pub cochains: usize,
    /// The entries of the coboundary columns built.
    pub input_entries: usize,
    /// The entries of the reduced columns kept.
    pub reduced_entries: usize,
    /// The longest reduced column.
    pub longest: usize,
    /// The largest cochain space.
    pub largest: usize,
    /// The entries of the columns added during reduction.
    pub additions: usize,
    /// Those of them added in order, on one thread.
    pub ordered_additions: usize,
}

impl ReduceStats {
    /// The totals of two runs.
    pub fn merge(self, o: Self) -> Self {
        Self {
            cochains: self.cochains + o.cochains,
            input_entries: self.input_entries + o.input_entries,
            reduced_entries: self.reduced_entries + o.reduced_entries,
            longest: self.longest.max(o.longest),
            largest: self.largest.max(o.largest),
            additions: self.additions + o.additions,
            ordered_additions: self.ordered_additions + o.ordered_additions,
        }
    }
}

/// The sources [`Elimination::solve`] takes in order on one thread. Smaller leaves leave less to
/// the sequential step and split more often.
const REDUCE_LEAF: usize = 16;

/// The pieces a range of sources is cut into for one parallel update.
const REDUCE_PIECES: usize = 128;

/// A coboundary column on its way through [`Elimination::solve`].
struct Pending {
    /// What is left of the column, sorted.
    rest: Vec<u32>,
    /// The echelon columns added so far, if they are tracked.
    used: Vec<u32>,
    /// The entries of the echelon columns added so far.
    added: usize,
}

impl Pending {
    /// Reduces the column as far as `echelon` goes. Costs nothing when the leading entry is no
    /// pivot, which is what makes repeated updates cheap.
    fn advance(&mut self, echelon: &SparseEchelon, ws: &mut Option<SparseWorkspace>, track: bool) {
        let Some(&top) = self.rest.last() else {
            return;
        };
        if echelon.pivot_column(top as usize).is_none() {
            return;
        }
        let ws = ws.get_or_insert_with(|| SparseWorkspace::new(echelon.rows()));
        let rest = std::mem::take(&mut self.rest);
        self.rest = echelon.reduce(ws, rest, track.then_some(&mut self.used));
        self.added += ws.take_additions();
    }
}

/// The state of one [`reduce_step`].
struct Elimination<'a> {
    src: &'a Space,
    tgt: &'a Space,
    red: Reduced,
    /// With `track`, the combination of sources each column of `red` is the coboundary of.
    combos: Vec<Vec<u32>>,
    /// Whether to find `combos`, which `essential` needs.
    track: bool,
    essential: Option<Reduced>,
    ws: Option<SparseWorkspace>,
    stats: &'a mut ReduceStats,
}

impl Elimination<'_> {
    /// Reduces the sources at `positions`, which every earlier source has been reduced before
    /// and whose columns are reduced against all of those, and files the results in order.
    ///
    /// The first half is solved, the second half is reduced against it in parallel, and the
    /// second half is solved. A column is always reduced at its leading entry by the one
    /// earlier column with that pivot, so the result is that of taking the sources one by one;
    /// only the additions by a column of the same leaf are made in order.
    fn solve(&mut self, positions: &[u32], pending: &mut [Pending]) {
        use maybe_rayon::prelude::*;
        let track = self.track;
        if pending.len() <= REDUCE_LEAF {
            timed(Phase::Ordered, || {
                for (&pos, p) in positions.iter().zip(pending) {
                    let before = p.added;
                    p.advance(&self.red.echelon, &mut self.ws, track);
                    self.stats.ordered_additions += p.added - before;
                    self.finish(pos, p);
                }
            });
            return;
        }
        let mid = pending.len() / 2;
        let (head, tail) = pending.split_at_mut(mid);
        self.solve(&positions[..mid], head);
        let echelon = &self.red.echelon;
        tail.maybe_par_chunks_mut(tail.len().div_ceil(REDUCE_PIECES))
            .for_each(|piece| {
                let mut ws = None;
                for p in piece {
                    p.advance(echelon, &mut ws, track);
                }
            });
        self.solve(&positions[mid..], tail);
    }

    /// Files a fully reduced column: a cocycle of the target, or with nothing left a cocycle of
    /// the source that is no coboundary.
    fn finish(&mut self, pos: u32, p: &mut Pending) {
        let level = self.src.level(pos);
        self.stats.additions += p.added;
        let rest = std::mem::take(&mut p.rest);
        let combo = self.track.then(|| {
            let mut set = std::collections::BTreeSet::from([pos]);
            for &c in &p.used {
                for &r in &self.combos[c as usize] {
                    if !set.remove(&r) {
                        set.insert(r);
                    }
                }
            }
            set.into_iter().collect::<Vec<u32>>()
        });
        p.used = Vec::new();
        if rest.is_empty() {
            if let (Some(ess), Some(combo)) = (self.essential.as_mut(), combo) {
                ess.push(combo, level, NEVER);
            }
            return;
        }
        self.stats.reduced_entries += rest.len();
        self.stats.longest = self.stats.longest.max(rest.len());
        let birth = self.tgt.level(*rest.last().unwrap());
        self.red.push(rest, birth, level);
        if let Some(combo) = combo {
            self.combos.push(combo);
        }
    }
}

/// Reduces the coboundary from `src` to `tgt`, skipping the sources `cleared` accepts, and
/// returns the cocycles of `tgt`, and with `track` the cocycles of `src` that are no
/// coboundary of anything: the sources whose coboundary reduces to zero, each as the
/// combination of sources that has zero coboundary.
///
/// Sources are taken in order of level and rows are numbered by level, so a reduced column is a
/// cocycle born at the level of its pivot that becomes a coboundary at the level of its source.
/// The columns are built a block at a time and reduced by [`Elimination::solve`], both in
/// parallel.
#[allow(clippy::too_many_arguments)]
pub fn reduce_step(
    q: &QAlgebra,
    bb: &dyn Backbone,
    tables: &OpTables,
    cx: &Complex,
    src: &Space,
    tgt: &Space,
    cleared: impl Fn(u32) -> bool + Sync,
    track: bool,
    stats: &mut ReduceStats,
) -> (Reduced, Option<Reduced>) {
    let keep = KEEP_COMBOS.load(Ordering::Relaxed);
    use maybe_rayon::prelude::*;
    stats.cochains += src.dim();
    stats.largest = stats.largest.max(src.dim());
    let columns = timed(Phase::Build, || {
        pullback_columns(q, bb, tables, cx, src, tgt, 0, cleared)
    });
    stats.input_entries += columns.iter().map(|c| c.1.len()).sum::<usize>();
    let positions: Vec<u32> = columns.iter().map(|c| c.0).collect();
    // sorted, with repeated rows cancelled
    let empty = SparseEchelon::new(tgt.dim());
    let mut pending: Vec<Pending> = timed(Phase::Sort, || {
        columns
            .into_maybe_par_iter()
            .map(|(_, column)| {
                let mut ws = SparseWorkspace::new(empty.rows());
                Pending {
                    rest: empty.reduce(&mut ws, column, None),
                    used: Vec::new(),
                    added: 0,
                }
            })
            .collect()
    });
    let mut state = Elimination {
        src,
        tgt,
        red: Reduced::new(tgt.dim()),
        combos: Vec::new(),
        track: track || keep,
        essential: track.then(|| Reduced::new(src.dim())),
        ws: None,
        stats,
    };
    timed(Phase::Solve, || state.solve(&positions, &mut pending));
    if keep {
        state.red.combos = state.combos;
    }
    (state.red, state.essential)
}

/// Reduces the coboundaries of `cx` at weight `u` out of filtrations `a_lo..a_hi`, and returns
/// the cocycles of filtrations `a_lo + 1..=a_hi`, and of `a_lo` if that is the lowest filtration
/// of `cx`.
///
/// Sources are taken in order of level and rows are numbered by level, so a reduced column is a
/// cocycle born at the level of its pivot that becomes a coboundary at the level of its source.
/// A cochain that is the pivot of a coboundary into its own filtration is skipped: its
/// coboundary reduces to zero.
pub fn reduce_weight(
    q: &QAlgebra,
    bb: &dyn Backbone,
    tables: &OpTables,
    cx: &Complex,
    u: i32,
    a_lo: i32,
    a_hi: i32,
) -> (Vec<((i32, i32), Reduced)>, ReduceStats) {
    let mut out: Vec<((i32, i32), Reduced)> = Vec::new();
    let mut stats = ReduceStats::default();
    let mut src = Space::new(bb, q, cx, a_lo, u);
    for a in a_lo..a_hi {
        let tgt = Space::new(bb, q, cx, a + 1, u);
        let cleared = out
            .last()
            .filter(|(key, _)| key.0 == a)
            .map(|(_, r)| &r.echelon);
        let (red, essential) = reduce_step(
            q,
            bb,
            tables,
            cx,
            &src,
            &tgt,
            |pos| cleared.is_some_and(|e| e.pivot_column(pos as usize).is_some()),
            a == cx.min_a(),
            &mut stats,
        );
        if let Some(ess) = essential {
            out.push(((a, u), ess));
        }
        out.push(((a + 1, u), red));
        src = tgt;
    }
    (out, stats)
}

/// $\mathrm{Ext}_{A/\tau}$ of a complex through a stem, as the towers of each filtration and
/// weight under multiplication by $h_0 = q_0$.
pub struct ScaledExt {
    pub cx: Complex,
    pub max_n: i32,
    reduced: FxHashMap<(i32, i32), Reduced>,
    /// The id of the first tower of each filtration and weight, in the order of
    /// [`Self::keys`].
    first: FxHashMap<(i32, i32), u32>,
    /// The cochain spaces asked for so far.
    spaces: dashmap::DashMap<(i32, i32), Arc<Space>>,
    keys: Vec<(i32, i32)>,
    pub stats: ReduceStats,
}

impl ScaledExt {
    /// The largest filtration and the largest degree at each filtration that a backbone must be
    /// read through for stems up to `max_n` of any [`Complex`] here.
    pub fn backbone_range(max_n: i32) -> (i32, impl Fn(i32) -> i32 + Sync) {
        (max_n + 2, move |a| ((max_n + a) / 2 + 2).min(max_n + 2))
    }

    /// The towers of the sphere in stems `0..=max_n` on a saved minimal resolution, with the
    /// monomials and the backbone they are written in.
    pub fn read_sphere(
        store: &ZarrSaveStore,
        max_n: i32,
    ) -> anyhow::Result<(QAlgebra, StreamedBackbone, Self)> {
        let algebra = Arc::new(MilnorAlgebra::new(TWO, false));
        let ops = OpTable::new(Arc::clone(&algebra));
        let (max_a, max_t) = Self::backbone_range(max_n);
        let bb = StreamedBackbone::read(store, &algebra, &ops, max_a, &max_t)?;
        let q_degree = max_n / 2 + 2;
        let mut q = QAlgebra::new(q_degree, q_degree as u32);
        q.set_memo_limit(1 << 31);
        let needed = needed_operations(bb.operations(Self::reach(max_n)), &[]);
        let tables = OpTables::new(&q, Some(&needed), q_degree);
        q.clear_memo();
        let ext = Self::new(&q, &bb, &tables, Complex::sphere(), max_n);
        Ok((q, bb, ext))
    }

    /// Computes the towers of `cx` in stems `0..=max_n`.
    pub fn new(
        q: &QAlgebra,
        bb: &dyn Backbone,
        tables: &OpTables,
        cx: Complex,
        max_n: i32,
    ) -> Self {
        use maybe_rayon::prelude::*;
        // heaviest weights first, so that they do not all end together
        let mut weights: Vec<i32> = (0..=max_n).collect();
        weights.sort_by_key(|&u| (2 * u - max_n).abs());
        let results: Vec<_> = weights
            .into_maybe_par_iter()
            .map(|u| {
                // stem 2u - a <= max_n, and the coboundary into the lowest such filtration
                let a_lo = (2 * u - max_n - 1).max(cx.min_a());
                reduce_weight(q, bb, tables, &cx, u, a_lo, u.max(a_lo + 1))
            })
            .collect();
        let mut reduced = FxHashMap::default();
        let mut stats = ReduceStats::default();
        for (list, s) in results {
            stats = stats.merge(s);
            for (key, red) in list {
                if 2 * key.1 - key.0 <= max_n && 2 * key.1 - key.0 >= 0 {
                    reduced.insert(key, red);
                }
            }
        }
        let mut keys: Vec<(i32, i32)> = reduced.keys().copied().collect();
        keys.sort_by_key(|&(a, u)| (2 * u - a, a));
        let mut first = FxHashMap::default();
        let mut total = 0u32;
        for &key in &keys {
            first.insert(key, total);
            total += reduced[&key].towers.len() as u32;
        }
        Self {
            cx,
            max_n,
            reduced,
            first,
            spaces: Default::default(),
            keys,
            stats,
        }
    }

    /// The cochains at filtration `a` and weight `u`, built on first use and kept.
    pub fn space(&self, q: &QAlgebra, bb: &dyn Backbone, a: i32, u: i32) -> Arc<Space> {
        if let Some(hit) = self.spaces.get(&(a, u)) {
            return Arc::clone(&hit);
        }
        let space = self.build_space(q, bb, a, u);
        self.spaces.insert((a, u), Arc::clone(&space));
        space
    }

    /// The cochains at filtration `a` and weight `u`, built afresh and not kept: for a pass that
    /// reads each space a bounded number of times, where keeping them all would hold every space
    /// of the range at once.
    pub fn build_space(&self, q: &QAlgebra, bb: &dyn Backbone, a: i32, u: i32) -> Arc<Space> {
        Arc::new(Space::new(bb, q, &self.cx, a, u))
    }

    /// Drops the spaces [`Self::space`] keeps.
    pub fn clear_spaces(&self) {
        self.spaces.clear();
    }

    /// The tower generator of id `id`: its filtration, weight and index there.
    pub fn locate(&self, id: u32) -> (i32, i32, usize) {
        let k = self.keys.partition_point(|key| self.first[key] <= id) - 1;
        let (a, u) = self.keys[k];
        (a, u, (id - self.first[&(a, u)]) as usize)
    }

    /// The largest degree of the monomials that a generator of $P_g$ of degree `t` carries in
    /// any cochain space read for stems up to `max_n`, for [`OpTables::new`].
    pub fn reach(max_n: i32) -> impl Fn(i32, i32) -> i32 {
        // a space at filtration a and weight u is read when 2u - a <= max_n + 1, and the
        // generator sits in filtration a or, on a cell shifted down, a + 1
        move |g, t| (max_n + 1 + g) / 2 - t
    }

    /// The filtrations and weights held, by stem and then filtration.
    pub fn keys(&self) -> &[(i32, i32)] {
        &self.keys
    }

    /// The cocycles at filtration `a` and weight `u`, if in range.
    pub fn reduced(&self, a: i32, u: i32) -> Option<&Reduced> {
        self.reduced.get(&(a, u))
    }

    /// The id of tower `i` at filtration `a` and weight `u`.
    pub fn tower_id(&self, a: i32, u: i32, i: u32) -> u32 {
        self.first[&(a, u)] + i
    }

    /// The number of towers.
    pub fn num_towers(&self) -> usize {
        self.reduced.values().map(|r| r.towers.len()).sum()
    }
}

/// The image of each tower generator of `src` at filtration `a` and weight `u` under a cochain
/// map into `tgt` at `(a2, u2)` that shifts the level by `dk`, as tower ids of `tgt`. `map`
/// appends the entries of the image of a cochain.
///
/// The map commutes with $q_0$, so this determines it on every class. `None` if the target is
/// out of range.
#[allow(clippy::too_many_arguments)]
pub fn induced(
    src: &ScaledExt,
    tgt: &ScaledExt,
    (a, u): (i32, i32),
    (a2, u2): (i32, i32),
    dk: i32,
    ws: &mut SparseWorkspace,
    mut map: impl FnMut(&[u32], &mut Vec<u32>),
) -> Option<Vec<Vec<u32>>> {
    let from = src.reduced(a, u)?;
    let to = tgt.reduced(a2, u2)?;
    let mut entries = Vec::new();
    Some(
        (0..from.towers.len())
            .map(|i| {
                entries.clear();
                map(from.generator(i), &mut entries);
                let level = from.tower(i).0 as i32 + dk;
                if level < 0 {
                    assert!(
                        to.echelon
                            .reduce(ws, entries.iter().copied(), None)
                            .is_empty()
                    );
                    return Vec::new();
                }
                to.class(ws, entries.iter().copied(), level as u16)
                    .into_iter()
                    .map(|t| tgt.tower_id(a2, u2, t))
                    .collect()
            })
            .collect(),
    )
}

/// The cocycle representing $\beta \cdot [c]$ for the cocycle `c` of $C\tau$ in `src`, in `tgt`,
/// which must be `src` shifted by the degree of `gamma`; see [`BarCocycle`] for the formula. A
/// row may repeat, and then cancels.
pub fn bar_cup(
    q: &QAlgebra,
    bb: &dyn Backbone,
    gamma: &BarCocycle,
    src: &Space,
    tgt: &Space,
    c: &[u32],
) -> Vec<u32> {
    type Lift = FxHashMap<Vec<PackedXi>, FxHashSet<QMono>>;
    let mut lifts: FxHashMap<(u16, u32), Lift> = FxHashMap::default();
    for &pos in c {
        let (_, t, i, m, _) = src.decode(q, pos);
        lifts
            .entry((t, i))
            .or_default()
            .entry(Vec::new())
            .or_default()
            .insert(m);
    }
    for j in 1..=gamma.degree.a {
        let mut next: FxHashMap<(u16, u32), Lift> = FxHashMap::default();
        for (&(t, i), lift) in &lifts {
            let Some(terms) = bb.inv(src.a + j, t as i32, i) else {
                continue;
            };
            for (w, f) in lift {
                let Some(letters) = gamma.extensions.get(w) else {
                    continue;
                };
                let f: Vec<QMono> = f.iter().copied().collect();
                for (op, _, targets) in terms.ops(tgt.u - t as i32) {
                    for &r in letters {
                        if !fits(r, op) {
                            continue;
                        }
                        let image = q.act_poly(op - r, &f);
                        if image.is_empty() {
                            continue;
                        }
                        let mut w2 = Vec::with_capacity(w.len() + 1);
                        w2.push(r);
                        w2.extend_from_slice(w);
                        for &target in targets {
                            let slot = next
                                .entry(target)
                                .or_default()
                                .entry(w2.clone())
                                .or_default();
                            for m in &image {
                                if !slot.remove(m) {
                                    slot.insert(*m);
                                }
                            }
                        }
                    }
                }
            }
        }
        lifts = next;
    }
    let mut out = Vec::new();
    for ((t, i), lift) in lifts {
        for (w, f) in lift {
            let Some(value) = gamma.values.get(&w) else {
                continue;
            };
            for x in value {
                for y in &f {
                    out.push(tgt.pos(q, 0, t, i, &crate::ctau::mono_mul(x, y)));
                }
            }
        }
    }
    out
}
