//! Motivic Lin chain maps in twisted form: values by classical generator and monomial in $q$.
//!
//! A chain map $\Phi$ of $\tilde K$ lowering the level by $s$ is written $\Phi(z \otimes
//! \gamma_K) = \sum_{N \le K} \Psi_N(z) \cdot \gamma_{K - N}$ over the generators $z$ with
//! $K = 0$, the right action of $\gamma$ being
//! $(Q^E P(R)\, c) \cdot \gamma = \sum_{S \le R} Q^E P(S)\, (c \cdot \chi(P(R - S)) \gamma)$.
//! Write $\Psi(z) = \sum_N \Psi_N(z)\, q^N$. Because $D(x \otimes \gamma_K)$ is $D(x \otimes 1)
//! \cdot \gamma_K$ plus its Koszul part, $\Phi$ is a chain map exactly when on every $z$
//!
//! $$D \Psi(z) = \sum b \diamond \tilde\Psi_L(y),$$
//!
//! the sum over the terms $b\, (y \otimes \gamma_L)$ of $D z$, where
//! $\tilde\Psi_L(y) = \sum_{N_1 \le N, L} \binom{N}{N_1} q^{N - N_1}\, \Psi_N(y) \cdot
//! \gamma_{L - N_1}$ and $A$ acts diagonally, $Q^E P(R) \diamond (w\, q^M) = \sum_{S \le R}
//! Q^E P(S)\, w \otimes \chi(P(R - S))^* q^M$. Modulo $\tau$ every term of $D z$ has $L = 0$
//! and every $\Psi_N(z)$ lies on the generators with $K = 0$: that is the Cτ
//! [`crate::ctau::TwistedChainMap`]. Over $\mathbb{F}_2[\tau]$ a few values need cells with $K
//! \neq 0$, each with a positive power of $\tau$.
//!
//! The lift visits the generators with $K = 0$ only, reading $D$ on them, and solves each
//! coefficient of $q$ on the cells with $K = 0$ first.

use std::{cell::RefCell, collections::BTreeMap, rc::Rc, sync::Arc};

use algebra::{milnor_algebra::PPart, motivic::milnor::Monomial};
use dashmap::DashMap;
use maybe_rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::{
    algebraic_novikov::QMono,
    ctau::{PackedXi, pack},
    koszul_lift::{D1Source, LeanLift, Term},
    motivic_products::{AcMul, Cell, Ktilde},
    motivic_sphere::{GenTerms, Levels, TauExt, xor_sorted},
    tau_lift::Backbone,
};

/// Toggles `c` in the set `out`.
fn toggle<T: std::hash::Hash + Eq>(out: &mut FxHashMap<T, bool>, c: T) {
    *out.entry(c).or_default() ^= true;
}

/// The members of a toggled set, sorted.
fn members<T: Ord>(out: FxHashMap<T, bool>) -> Vec<T> {
    let mut v: Vec<T> = out.into_iter().filter(|e| e.1).map(|e| e.0).collect();
    v.sort_unstable();
    v
}

/// The $S \le R$ termwise, with $R - S$.
fn splits(r: &[u32]) -> Vec<(Vec<u32>, Vec<u32>)> {
    let mut out = vec![(Vec::new(), Vec::new())];
    for &e in r {
        out = out
            .into_iter()
            .flat_map(|(s, t)| {
                (0..=e).map(move |x| {
                    let (mut s, mut t) = (s.clone(), t.clone());
                    s.push(x);
                    t.push(e - x);
                    (s, t)
                })
            })
            .collect();
    }
    out
}

/// The degree of $P(T)$.
fn p_degree(t: &[u32]) -> i32 {
    (0..)
        .zip(t)
        .map(|(j, &e)| e as i32 * 2 * ((2 << j) - 1))
        .sum()
}

/// The degree of $\gamma_K$: each $\gamma_l$ has that of $Q_l$.
fn gamma_degree(k: &QMono) -> i32 {
    (0..)
        .zip(k)
        .map(|(l, &e)| i32::from(e) * ((2 << l) - 1))
        .sum()
}

/// Whether $N \le K$ termwise.
fn le(n: &QMono, k: &QMono) -> bool {
    n.iter().zip(k).all(|(a, b)| a <= b)
}

/// $K - N$.
fn minus(k: &QMono, n: &QMono) -> QMono {
    let mut out = *k;
    for (o, m) in out.iter_mut().zip(n) {
        *o -= m;
    }
    out
}

/// $\gamma_K \gamma_{K'}$, which is $\gamma_{K + K'}$ when no binary digit is shared and zero
/// otherwise.
fn gamma_mul(k: &QMono, k2: &QMono) -> Option<QMono> {
    let mut out = *k;
    for (o, e) in out.iter_mut().zip(k2) {
        if *o & e != 0 {
            return None;
        }
        *o += e;
    }
    Some(out)
}

/// A term $Q^E P(S) \otimes P(T)$ of the coproduct of a basis element $Q^E P(S + T)$, as far
/// as its action on a cell times divided powers needs: $Q^E P(S)$ by degree and index, and $T$
/// with its degree.
#[derive(Clone, Copy)]
struct Split {
    opd: i32,
    opi: u32,
    t: PackedXi,
    td: i32,
}

/// The largest number of entries a memo of one thread holds before it is cleared: larger keeps
/// more hits, against memory held by every thread for the rest of the run.
const LOCAL_LIMIT: usize = 1 << 16;

/// A memo private to a thread, keyed by the [`SplitTable::id`] of its owner, so that a hit takes
/// no lock and no atomic: the shared memos behind it are read by every thread at once.
type LocalMemo<K, V> = RefCell<FxHashMap<(u64, K), Rc<[V]>>>;

thread_local! {
    static SPLITS: LocalMemo<(i32, u32), Split> = RefCell::default();
    static ACT: LocalMemo<(PackedXi, QMono), QMono> = RefCell::default();
    static THETA: LocalMemo<(PackedXi, QMono), QMono> = RefCell::default();
}

/// The value of `key` in the memo `local` of this thread, from `fill` on a miss.
fn local<K: Eq + std::hash::Hash, V: Clone>(
    local: &'static std::thread::LocalKey<LocalMemo<K, V>>,
    key: (u64, K),
    fill: impl FnOnce() -> Vec<V>,
) -> Rc<[V]> {
    if let Some(v) = local.with_borrow(|m| m.get(&key).cloned()) {
        return v;
    }
    let v: Rc<[V]> = fill().into();
    local.with_borrow_mut(|m| {
        if m.len() >= LOCAL_LIMIT {
            m.clear();
        }
        m.insert(key, Rc::clone(&v));
    });
    v
}

/// [`D1Source::act`] through the memo of this thread for the owner `id`.
fn act<B: Backbone>(id: u64, d1: &D1Source<'_, B>, r: PackedXi, k: QMono) -> Rc<[QMono]> {
    local(&ACT, (id, (r, k)), || d1.act(r, k).to_vec())
}

/// The [`Split`]s of each basis element of $A_\mathbb{C}$, by degree and index, memoised.
struct SplitTable {
    /// Distinct for each table, keying the memos of each thread that it owns.
    id: u64,
    shared: DashMap<(i32, u32), Arc<[Split]>>,
}

impl Default for SplitTable {
    /// An empty table with a new [`Self::id`].
    fn default() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            id,
            shared: DashMap::default(),
        }
    }
}

impl SplitTable {
    /// The splits of basis element `idx` of degree `d`.
    fn get(&self, ac: &AcMul, d: i32, idx: u32) -> Rc<[Split]> {
        local(&SPLITS, (self.id, (d, idx)), || {
            self.shared_get(ac, d, idx).to_vec()
        })
    }

    /// [`Self::get`] from the memo shared by all threads.
    fn shared_get(&self, ac: &AcMul, d: i32, idx: u32) -> Arc<[Split]> {
        if let Some(v) = self.shared.get(&(d, idx)) {
            return Arc::clone(&v);
        }
        let m = ac.basis_element(d, idx);
        let r: Vec<u32> = m.p_part.iter().collect();
        let v: Arc<[Split]> = splits(&r)
            .into_iter()
            .filter_map(|(sp, tp)| {
                let td = p_degree(&tp);
                let op = Monomial::new(m.q_part, PPart::from_slice(&sp));
                let opi = ac.index_of(d - td, op)?;
                Some(Split {
                    opd: d - td,
                    opi,
                    t: pack(tp.iter().copied()),
                    td,
                })
            })
            .collect();
        self.shared.insert((d, idx), Arc::clone(&v));
        v
    }
}

/// $x \cdot \gamma_K$ for `x` of degree `d`, its terms $\tau^e b\, c$ given as `(c, b, e)`:
/// $(Q^E P(R)\, c) \cdot \gamma_K = \sum_{S \le R} Q^E P(S)\, (c \cdot \chi(P(R - S))
/// \gamma_K)$, the power of $\tau$ unchanged, of degree `d + dk`.
fn right_gamma<B: Backbone>(
    lift: &LeanLift,
    ac: &AcMul,
    table: &SplitTable,
    d1: &D1Source<'_, B>,
    x: impl Iterator<Item = (u32, u32, u8)>,
    d: i32,
    kk: &QMono,
    dk: i32,
    max_coefficient: i32,
) -> Vec<(u32, u32, u8)> {
    let mut out: Vec<(u32, u32, u8)> = Vec::new();
    for (c, idx, e) in x {
        let gc = lift.gens[c as usize];
        for sp in table.get(ac, d - lift.deg[c as usize], idx).iter() {
            if sp.opd > max_coefficient {
                continue;
            }
            for k2 in act(table.id, d1, sp.t, *kk).iter() {
                let Some(sum) = gamma_mul(&gc.2, k2) else {
                    continue;
                };
                let Some(&c2) = lift.id.get(&(gc.0, gc.1, sum)) else {
                    continue;
                };
                if d + dk - lift.deg[c2 as usize] == sp.opd {
                    out.push((c2, sp.opi, e));
                }
            }
        }
    }
    cancel_pairs(out)
}

/// `v` sorted, with equal entries cancelled in pairs.
fn cancel_pairs<T: Ord + Copy>(mut v: Vec<T>) -> Vec<T> {
    v.sort_unstable();
    let mut out = 0;
    let mut i = 0;
    while i < v.len() {
        let mut j = i;
        while j < v.len() && v[j] == v[i] {
            j += 1;
        }
        if (j - i) % 2 == 1 {
            v[out] = v[i];
            out += 1;
        }
        i = j;
    }
    v.truncate(out);
    v
}

/// The terms of $D$ on every generator from those on the generators with $K = 0$:
/// $D(x \otimes \gamma_K) = D_0(x \otimes \gamma_K) + D(x \otimes 1) \cdot \gamma_K$.
pub struct GammaLinear<'s, 'r, B> {
    /// The generators, with $D_0$ on each and the other terms of $D$ on those with $K = 0$.
    pub lift: &'s LeanLift,
    ac: AcMul,
    table: SplitTable,
    d1: &'s D1Source<'r, B>,
    /// The largest degree of a coefficient [`Self::terms_of`] gives on cells with $K \ne 0$;
    /// those of higher degree are left out.
    max_coefficient: i32,
}

impl<'s, 'r, B: Backbone + Sync> GammaLinear<'s, 'r, B> {
    /// The source over `lift` through degree `max_t`.
    pub fn new(lift: &'s LeanLift, d1: &'s D1Source<'r, B>, max_t: i32) -> Self {
        Self {
            lift,
            ac: AcMul::new(max_t),
            table: SplitTable::default(),
            d1,
            max_coefficient: i32::MAX,
        }
    }

    /// The same source, giving on cells with $K \ne 0$ only the terms whose coefficient has
    /// degree at most `max`: each comes from the splits $P(R) = P(R_1) P(R_2)$ with
    /// $|Q(E) P(R_1)| \le$ `max`, so the others are not enumerated.
    pub fn with_max_coefficient(mut self, max: i32) -> Self {
        self.max_coefficient = max;
        self
    }

    /// The terms of $D_m$, $m \ge 1$, on `g`, as one list.
    pub fn terms_of(&self, g: u32) -> Vec<Term> {
        let lift = self.lift;
        let gen_ = lift.gens[g as usize];
        if gen_.2.iter().all(|&e| e == 0) {
            let mut v: Vec<Term> = lift.d[g as usize].iter().flatten().copied().collect();
            v.sort_unstable();
            return v;
        }
        let x = lift.id[&(gen_.0, gen_.1, QMono::default())];
        let dx = lift.deg[x as usize];
        let base = (lift.d[x as usize].iter().flatten()).map(|&(c, i, e)| (c, u32::from(i), e));
        let dk = lift.deg[g as usize] - dx;
        let mut v: Vec<Term> = right_gamma(
            lift,
            &self.ac,
            &self.table,
            self.d1,
            base,
            dx,
            &gen_.2,
            dk,
            self.max_coefficient,
        )
        .into_iter()
        .map(|(c, i, e)| (c, i as u16, e))
        .collect();
        v.sort_unstable();
        v
    }
}

impl<B: Backbone + Sync> GammaLinear<'_, '_, B> {
    /// The constant terms $\tau^e g'$ of $D g$ on every generator `g` of `gens`, as `(g, g', e)`
    /// sorted: those of $D(x \otimes 1) \cdot \gamma_K$ are the $\tau^e\, y \otimes \gamma_L
    /// \gamma_{K'}$ for the terms $\tau^e P(R)\, (y \otimes \gamma_L)$ of $D(x \otimes 1)$
    /// with no $Q$ and the $\gamma_{K'}$ in $\chi(P(R)) \gamma_K$.
    pub fn delta(&self, gens: &[u32]) -> Vec<(u32, u32, u8)> {
        let lift = self.lift;
        let mut out: Vec<(u32, u32, u8)> = gens
            .into_maybe_par_iter()
            .flat_map_iter(|&g| {
                let gen_ = lift.gens[g as usize];
                let x = lift.id[&(gen_.0, gen_.1, QMono::default())];
                let dg = lift.deg[g as usize];
                let mut v: Vec<(u32, u32, u8)> = Vec::new();
                for &(c, i, e) in lift.d[x as usize].iter().flatten() {
                    let cd = lift.deg[x as usize] - lift.deg[c as usize];
                    let m = self.ac.basis_element(cd, u32::from(i));
                    if m.q_part != 0 {
                        continue;
                    }
                    let gc = lift.gens[c as usize];
                    for k2 in act(self.table.id, self.d1, pack(m.p_part.iter()), gen_.2).iter() {
                        let Some(sum) = gamma_mul(&gc.2, k2) else {
                            continue;
                        };
                        if let Some(&c2) = lift.id.get(&(gc.0, gc.1, sum))
                            && lift.deg[c2 as usize] == dg
                        {
                            v.push((g, c2, e));
                        }
                    }
                }
                cancel_pairs(v)
            })
            .collect();
        out.sort_unstable();
        out
    }
}

impl<B: Backbone + Sync> Levels for GammaLinear<'_, '_, B> {
    /// $D_0$ from the lift, and the rest as one $D_m$.
    fn terms(&self, gens: &[u32]) -> anyhow::Result<Vec<GenTerms>> {
        Ok((gens.iter())
            .map(|&g| (self.lift.d0[g as usize].clone(), vec![self.terms_of(g)]))
            .collect())
    }
}

/// The differential on a span of cells of one level and degree, reduced over $\mathbb{F}_2[\tau]$
/// as [`Ktilde`] reduces the whole, its columns of each weight ordered with those on generators
/// with $K = 0$ first so that they pivot first.
struct Block {
    rows: FxHashMap<Cell, u32>,
    cols: Vec<Cell>,
    /// By row, the reduced column pivoting there, its preimage, and its weight.
    pivots: FxHashMap<u32, (Vec<u32>, Vec<u32>, i32)>,
}

impl Block {
    /// The block on the cells of level `h` and degree `d` on generators that `keep` accepts.
    fn new(k: &Ktilde<'_>, plain: &[bool], h: i32, d: i32, keep: impl Fn(u32) -> bool) -> Self {
        let mut cols: Vec<Cell> = Vec::new();
        for g in k.cells_to(h, 0, d, i32::MAX).filter(|&g| keep(g)) {
            for b in 0..k.ac.dim(d - k.lift.deg[g as usize]) as u32 {
                cols.push((g, b));
            }
        }
        cols.sort_by_cached_key(|&c| (k.term_weight(c, d), !plain[c.0 as usize], c));
        let images: Vec<Vec<Cell>> = cols.iter().map(|&c| k.apply_d(&[c], d)).collect();
        let mut row_cells: Vec<Cell> = images.iter().flatten().copied().collect();
        row_cells.sort_unstable();
        row_cells.dedup();
        row_cells.sort_by_cached_key(|&c| (k.term_weight(c, d), c));
        let rows: FxHashMap<Cell, u32> = (row_cells.iter().enumerate())
            .map(|(i, &c)| (c, i as u32))
            .collect();
        let mut pivots: FxHashMap<u32, (Vec<u32>, Vec<u32>, i32)> = FxHashMap::default();
        for (j, image) in images.into_iter().enumerate() {
            let mut col: Vec<u32> = image.iter().map(|c| rows[c]).collect();
            col.sort_unstable();
            let mut pre = vec![j as u32];
            while let Some(&low) = col.last() {
                let Some((pc, pp, _)) = pivots.get(&low) else {
                    break;
                };
                col = xor_sorted(&col, pc);
                pre = xor_sorted(&pre, pp);
            }
            if let Some(&low) = col.last() {
                pivots.insert(low, (col, pre, k.term_weight(cols[j], d)));
            }
        }
        Self { rows, cols, pivots }
    }

    /// A $y$ of weight `w` in the span with $D y = x$, if there is one.
    fn solve(&self, w: i32, x: &[Cell]) -> Option<Vec<Cell>> {
        let mut col: Vec<u32> = Vec::with_capacity(x.len());
        for c in x {
            col.push(*self.rows.get(c)?);
        }
        col.sort_unstable();
        let mut pre: Vec<u32> = Vec::new();
        while let Some(&low) = col.last() {
            let (pc, pp, pw) = self.pivots.get(&low)?;
            if *pw > w {
                return None;
            }
            col = xor_sorted(&col, pc);
            pre = xor_sorted(&pre, pp);
        }
        let mut y: Vec<Cell> = pre.iter().map(|&j| self.cols[j as usize]).collect();
        y.sort_unstable();
        Some(y)
    }
}

/// A coefficient of $\tilde\Psi_L(y)$: its monomial in $q$, its degree and its terms.
type Tilde = (QMono, i32, Vec<Cell>);

/// The $\tilde\Psi_L(y)$ computed, by $(y, L)$.
type Tildes = DashMap<(u32, QMono), Arc<[Tilde]>>;

/// A chain map of $\tilde K$ in twisted form, lifting a cocycle.
pub struct TwistedMap {
    /// $(s, t, w)$ of the class lifted.
    pub degree: (i32, i32, i32),
    /// $\Psi(z)$ on each generator $z$ with $K = 0$ where it is nonzero: each $N$ with
    /// $\Psi_N(z)$, of degree $|z \otimes \gamma_N| - t$.
    pub psi: FxHashMap<u32, Vec<(QMono, Vec<Cell>)>>,
    /// The coefficients solved for, and those that needed cells with $K \neq 0$.
    pub solved: usize,
    pub off_plain: usize,
}

impl TwistedMap {
    /// The number of coefficients $\Psi_N(z)$ held and of their terms.
    pub fn size(&self) -> (usize, usize) {
        let all = self.psi.values().flatten();
        (all.clone().count(), all.map(|(_, v)| v.len()).sum())
    }
}

/// How [`Twisted::lift`] solves a coefficient: on the cells with $K = 0$ first, and then on all
/// cells by a block of the level (`Blocks`) or by the Koszul and classical contraction of
/// [`Ktilde::with_koszul`] (`Koszul`), or by that contraction alone (`KoszulOnly`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solve {
    Blocks,
    Koszul,
    KoszulOnly,
    /// Each coefficient by the contracting homotopy of [`Ktilde::homotopy`], from the terms of
    /// $D z$ of positive degree only, as [`Ktilde::chain_map`] lifts.
    Homotopy,
}

/// The complex with the action of $A$ on the divided powers, for lifting twisted maps.
pub struct Twisted<'k, 'a, 'r, B> {
    /// How coefficients are solved; the Koszul modes need `k` built with the contraction.
    pub solve: Solve,
    pub k: &'k Ktilde<'a>,
    d1: &'k D1Source<'r, B>,
    /// Whether each generator has $K = 0$, and the generator with $K = 0$ below each.
    plain: Vec<bool>,
    base: Vec<u32>,
    /// The degree of each $\gamma_K$ of some generator, and those $K$ by degree.
    gdeg: FxHashMap<QMono, i32>,
    by_gdeg: FxHashMap<i32, Vec<QMono>>,
    theta: DashMap<(PackedXi, QMono), Arc<[QMono]>>,
    table: SplitTable,
    /// The blocks on the cells with $K = 0$, and on every cell, by level and degree.
    blocks: DashMap<(i32, i32, bool), Arc<Block>>,
}

impl<'k, 'a, 'r, B: Backbone + Sync> Twisted<'k, 'a, 'r, B> {
    /// The context over `k`, with `d1` giving the action on the divided powers.
    pub fn new(k: &'k Ktilde<'a>, d1: &'k D1Source<'r, B>) -> Self {
        let lean = &*k.lift;
        let plain: Vec<bool> = (lean.gens.iter())
            .map(|g| g.2.iter().all(|&e| e == 0))
            .collect();
        let mut gdeg: FxHashMap<QMono, i32> = FxHashMap::default();
        let mut base = vec![u32::MAX; lean.gens.len()];
        for (g, gen_) in lean.gens.iter().enumerate() {
            if let Some(&z) = lean.id.get(&(gen_.0, gen_.1, QMono::default())) {
                gdeg.insert(gen_.2, lean.deg[g] - lean.deg[z as usize]);
                base[g] = z;
            }
        }
        let mut by_gdeg: FxHashMap<i32, Vec<QMono>> = FxHashMap::default();
        for (&kk, &d) in &gdeg {
            assert_eq!(gamma_degree(&kk), d, "the degree of gamma_{kk:?}");
            by_gdeg.entry(d).or_default().push(kk);
        }
        Self {
            solve: Solve::Blocks,
            k,
            d1,
            plain,
            base,
            gdeg,
            by_gdeg,
            theta: DashMap::default(),
            table: SplitTable::default(),
            blocks: DashMap::default(),
        }
    }

    /// The generator $z \otimes \gamma_K$ of the generator `z` with $K = 0$.
    fn cell(&self, z: u32, kk: &QMono) -> Option<u32> {
        let g = self.k.lift.gens[z as usize];
        self.k.lift.id.get(&(g.0, g.1, *kk)).copied()
    }

    /// $\chi(P(T))^* q^M$, for $T$ packed of degree `td`: the $K$ with $\gamma_M$ in
    /// $\chi(P(T)) \gamma_K$.
    fn theta(&self, r: PackedXi, td: i32, m: &QMono) -> Rc<[QMono]> {
        if r == 0 {
            return Rc::new([*m]);
        }
        let want = gamma_degree(m) - td;
        if want < 0 {
            return Rc::new([]);
        }
        local(&THETA, (self.table.id, (r, *m)), || {
            if let Some(v) = self.theta.get(&(r, *m)) {
                return v.to_vec();
            }
            let mut out = Vec::new();
            for kk in self.by_gdeg.get(&want).into_iter().flatten() {
                if act(self.table.id, self.d1, r, *kk)
                    .iter()
                    .filter(|x| *x == m)
                    .count()
                    % 2
                    == 1
                {
                    out.push(*kk);
                }
            }
            self.theta.insert((r, *m), out.as_slice().into());
            out
        })
    }

    /// $x \cdot \gamma_K$ for `x` of degree `d`, of degree `d` plus that of $\gamma_K$.
    fn times_gamma(&self, x: &[Cell], d: i32, kk: &QMono) -> Vec<Cell> {
        let terms = x.iter().map(|&(c, i)| (c, i, 0u8));
        let (lift, ac, table) = (&self.k.lift, &self.k.ac, &self.table);
        let out = right_gamma(
            lift,
            ac,
            table,
            self.d1,
            terms,
            d,
            kk,
            self.gdeg[kk],
            i32::MAX,
        );
        out.into_iter().map(|(c, i, _)| (c, i)).collect()
    }

    /// $\tilde\Psi_L(y)$ by monomial in $q$, each coefficient with its degree.
    fn tilde(&self, map: &TwistedMap, y: u32, l: &QMono) -> Vec<Tilde> {
        let t = map.degree.1;
        let Some(values) = map.psi.get(&y) else {
            return Vec::new();
        };
        let mut out: FxHashMap<QMono, (i32, FxHashMap<Cell, bool>)> = FxHashMap::default();
        for (n, v) in values {
            let dv = self.k.lift.deg[self.cell(y, n).unwrap() as usize] - t;
            // the N_1 <= N, L with binomial(N, N_1) odd
            let mut n1s = vec![QMono::default()];
            for j in 0..n.len() {
                let top = n[j].min(l[j]);
                n1s = n1s
                    .into_iter()
                    .flat_map(|a| {
                        (0..=top).filter(move |&e| e & !n[j] == 0).map(move |e| {
                            let mut a = a;
                            a[j] = e;
                            a
                        })
                    })
                    .collect();
            }
            for n1 in n1s {
                let rest = minus(l, &n1);
                let qm = minus(n, &n1);
                let (w, dw) = if rest == QMono::default() {
                    (v.clone(), dv)
                } else {
                    (self.times_gamma(v, dv, &rest), dv + self.gdeg[&rest])
                };
                let e = out.entry(qm).or_insert_with(|| (dw, FxHashMap::default()));
                debug_assert_eq!(e.0, dw);
                for c in w {
                    toggle(&mut e.1, c);
                }
            }
        }
        out.into_iter()
            .map(|(qm, (dw, v))| (qm, dw, members(v)))
            .filter(|e| !e.2.is_empty())
            .collect()
    }

    /// $\sum b \diamond \tilde\Psi_L(y)$ over the terms $b\, (y \otimes \gamma_L)$ of $D z$, by
    /// monomial in $q$, each $\tilde\Psi_L(y)$ read from `tildes` once computed.
    ///
    /// Only the monomials $q^K$ with `keep(K)` are computed, all of degree at most `room`.
    fn rhs(
        &self,
        map: &TwistedMap,
        z: u32,
        tildes: &Tildes,
        room: i32,
        keep: impl Fn(&QMono) -> bool + Sync,
    ) -> FxHashMap<QMono, Vec<Cell>> {
        let (lean, ac) = (&*self.k.lift, &self.k.ac);
        let dz = self.k.apply_d(&[(z, 0)], lean.deg[z as usize]);
        let runs: Vec<&[Cell]> = dz.chunk_by(|a, b| a.0 == b.0).collect();
        // A run's terms by monomial, the runs summed in parallel.
        let of_run = |run: &[Cell]| -> FxHashMap<QMono, Vec<Cell>> {
            let mut out: FxHashMap<QMono, Vec<Cell>> = FxHashMap::default();
            let g2 = run[0].0;
            let y = self.base[g2 as usize];
            if !map.psi.contains_key(&y) {
                return out;
            }
            let bd = lean.deg[z as usize] - lean.deg[g2 as usize];
            if bd == 0 && matches!(self.solve, Solve::Homotopy) {
                return out;
            }
            let l = lean.gens[g2 as usize].2;
            let parts = match tildes.get(&(y, l)) {
                Some(v) => Arc::clone(&v),
                None => {
                    let v: Arc<[Tilde]> = self.tilde(map, y, &l).into();
                    tildes.insert((y, l), Arc::clone(&v));
                    v
                }
            };
            for &(_, b) in run {
                for sp in self.table.get(ac, bd, b).iter() {
                    for (qm, dw, w) in parts.iter() {
                        if gamma_degree(qm) - sp.td > room {
                            continue;
                        }
                        for kk in self.theta(sp.t, sp.td, qm).iter() {
                            if !keep(kk) {
                                continue;
                            }
                            let e = out.entry(*kk).or_default();
                            for &(h, b2) in w {
                                let products =
                                    ac.mul(sp.opd, sp.opi, dw - lean.deg[h as usize], b2);
                                e.extend(products.iter().map(|&i| (h, i)));
                            }
                        }
                    }
                }
            }
            out
        };
        let out = runs.into_maybe_par_iter().map(|run| of_run(run)).reduce(
            FxHashMap::default,
            |mut a, b| {
                for (kk, v) in b {
                    a.entry(kk).or_default().extend(v);
                }
                a
            },
        );
        out.into_iter()
            .map(|(kk, v)| (kk, cancel_pairs(v)))
            .filter(|e| !e.1.is_empty())
            .collect()
    }

    /// The block of level `h` and degree `d`, on the cells with $K = 0$ or on all.
    fn block(&self, h: i32, d: i32, all: bool) -> Arc<Block> {
        if let Some(b) = self.blocks.get(&(h, d, all)) {
            return Arc::clone(&b);
        }
        let plain = &self.plain;
        let b = Arc::new(Block::new(self.k, plain, h, d, |g| {
            all || plain[g as usize]
        }));
        self.blocks.insert((h, d, all), Arc::clone(&b));
        b
    }

    /// The twisted lift of the cocycle with cells `rep` of level `s`, degree `t` and weight `w`,
    /// on the generators of degree at most `top_deg`.
    pub fn lift(&self, rep: &[u32], degree: (i32, i32, i32), top_deg: i32) -> TwistedMap {
        let max_level = self.k.level.iter().copied().max().unwrap_or(0);
        self.lift_below(rep, degree, &vec![top_deg; max_level as usize + 1])
    }

    /// [`Self::lift`] on the generators of each level `l` of degree at most `top[l]`, `top` not
    /// increasing: $\Phi$ on a generator reads it only on lower levels and degrees.
    ///
    /// # Panics
    ///
    /// If a coefficient has no solution, which exactness rules out inside the box.
    pub fn lift_below(&self, rep: &[u32], (s, t, w): (i32, i32, i32), top: &[i32]) -> TwistedMap {
        let k = self.k;
        let lean = &*k.lift;
        let mut map = TwistedMap {
            degree: (s, t, w),
            psi: FxHashMap::default(),
            solved: 0,
            off_plain: 0,
        };
        for &c in rep {
            if lean.deg[c as usize] == t {
                let z = self.base[c as usize];
                let kk = lean.gens[c as usize].2;
                map.psi.entry(z).or_default().push((kk, vec![(k.unit, 0)]));
            }
        }
        let inside = |c: u32| {
            let (d, l) = (lean.deg[c as usize], k.level[c as usize]);
            top.get(l as usize).is_some_and(|&top| d <= top) && d - l <= k.max_stem
        };
        // D z for z of level a reads Psi only on level a - 1, complete by then.
        let tildes = Tildes::default();
        for (a, &top_deg) in (0..).zip(top) {
            tildes.clear();
            let zs: Vec<u32> = (k.cells_to(a, 0, top_deg, i32::MAX))
                .filter(|&z| self.plain[z as usize])
                .collect();
            let found: Vec<(u32, Vec<(QMono, Vec<Cell>)>, usize, usize)> = zs
                .as_slice()
                .into_maybe_par_iter()
                .filter_map(|&z| {
                    let wanted = |m: &QMono| {
                        self.cell(z, m)
                            .is_some_and(|c| inside(c) && k.level[c as usize] > s)
                    };
                    let room = top_deg - lean.deg[z as usize];
                    let targets = self.rhs(&map, z, &tildes, room, wanted);
                    // Each coefficient solved in parallel: (value, whether off K = 0).
                    let targets: Vec<(QMono, Vec<Cell>)> = targets.into_iter().collect();
                    let solutions: Vec<(QMono, Vec<Cell>, bool)> = targets
                        .into_maybe_par_iter()
                        .filter_map(|(m, target)| {
                            let c = self.cell(z, &m).filter(|&c| inside(c))?;
                            let h = k.level[c as usize] - s;
                            if h <= 0 {
                                return None;
                            }
                            let d = lean.deg[c as usize] - t;
                            let wc = k.weight[c as usize] - w;
                            let plain_first = || match self.solve {
                                Solve::KoszulOnly => None,
                                Solve::Homotopy => Some(k.homotopy(h, d, wc, &target)),
                                _ => self.block(h, d, false).solve(wc, &target),
                            };
                            let v = plain_first()
                                .or_else(|| match self.solve {
                                    Solve::Blocks => self.block(h, d, true).solve(wc, &target),
                                    _ => Some(k.solve(h, d, wc, &target)),
                                })
                                .unwrap_or_else(|| panic!("no twisted lift on cell {c}"));
                            let off = v.iter().any(|x| !self.plain[x.0 as usize]);
                            Some((m, v, off))
                        })
                        .collect();
                    let solved = solutions.len();
                    let off = solutions.iter().filter(|e| e.2).count();
                    let values: Vec<(QMono, Vec<Cell>)> = (solutions.into_iter())
                        .filter(|e| !e.1.is_empty())
                        .map(|(m, v, _)| (m, v))
                        .collect();
                    (!values.is_empty() || solved > 0).then_some((z, values, solved, off))
                })
                .collect();
            for (z, values, solved, off) in found {
                map.solved += solved;
                map.off_plain += off;
                if !values.is_empty() {
                    map.psi.entry(z).or_default().extend(values);
                }
            }
        }
        map
    }

    /// $\Phi$ on the cell `c`: $\sum_{N \le K} \Psi_N(z) \cdot \gamma_{K - N}$.
    pub fn phi(&self, map: &TwistedMap, c: u32) -> Vec<Cell> {
        let lean = &*self.k.lift;
        let kc = lean.gens[c as usize].2;
        let z = self.base[c as usize];
        let mut out = FxHashMap::default();
        for (n, v) in map.psi.get(&z).into_iter().flatten() {
            if !le(n, &kc) {
                continue;
            }
            let rest = minus(&kc, n);
            let d = lean.deg[self.cell(z, n).unwrap() as usize] - map.degree.1;
            let w = if rest == QMono::default() {
                v.clone()
            } else {
                self.times_gamma(v, d, &rest)
            };
            for x in w {
                toggle(&mut out, x);
            }
        }
        members(out)
    }

    /// The cocycle of the product of the class of `map` with the class of the cocycle with cells
    /// `rep` of level `s2` and degree `t2`: the cells of level $s + s_2$ and degree $t + t_2$ on
    /// which $\mathrm{rep} \circ \Phi$ is nonzero.
    ///
    /// The cocycle reads only the terms of $\Psi_N(z)$ with no $Q$: a term $\tau^e P(R)\, (y
    /// \otimes \gamma_L)$ is $\tau^e$ on $z \otimes \gamma_{N + J}$ for each cell $y \otimes
    /// \gamma_L \gamma_{K'}$ of `rep` and each $q^J$ in $\chi(P(R))^* q^{K'}$.
    pub fn product(&self, map: &TwistedMap, rep: &[u32], s2: i32, t2: i32) -> Vec<u32> {
        let (lean, ac) = (&*self.k.lift, &self.k.ac);
        let (s, t, _) = map.degree;
        let mut by_base: FxHashMap<u32, Vec<QMono>> = FxHashMap::default();
        for &c in rep.iter().filter(|&&c| lean.deg[c as usize] == t2) {
            let g = lean.gens[c as usize];
            by_base.entry(self.base[c as usize]).or_default().push(g.2);
        }
        let mut out: Vec<u32> = Vec::new();
        for (&z, values) in &map.psi {
            for (n, v) in values {
                let d = lean.deg[self.cell(z, n).unwrap() as usize] - t;
                for &(g, b) in v {
                    let Some(ks) = by_base.get(&self.base[g as usize]) else {
                        continue;
                    };
                    let m = ac.basis_element(d - lean.deg[g as usize], b);
                    if m.q_part != 0 {
                        continue;
                    }
                    let l = lean.gens[g as usize].2;
                    let r: Vec<u32> = m.p_part.iter().collect();
                    let (packed, td) = (pack(r.iter().copied()), p_degree(&r));
                    for kr in ks {
                        if !le(&l, kr) {
                            continue;
                        }
                        let k2 = minus(kr, &l);
                        if gamma_mul(&l, &k2).is_none() {
                            continue;
                        }
                        for j in self.theta(packed, td, &k2).iter() {
                            let mut kk = *n;
                            for (a, e) in kk.iter_mut().zip(j) {
                                *a += e;
                            }
                            if let Some(c) = self.cell(z, &kk)
                                && lean.deg[c as usize] == t + t2
                                && self.k.level[c as usize] == s + s2
                                && t + t2 - s - s2 <= self.k.max_stem
                            {
                                out.push(c);
                            }
                        }
                    }
                }
            }
        }
        cancel_pairs(out)
    }

    /// The cells of level above `s` and degree at most `top_deg` on which $D \Phi \neq \Phi D$,
    /// of those checked.
    pub fn check(&self, map: &TwistedMap, top_deg: i32) -> (usize, usize) {
        let k = self.k;
        let lean = &*k.lift;
        let (s, t, _) = map.degree;
        let max_level = k.level.iter().copied().max().unwrap_or(0);
        let cs: Vec<u32> = (s + 1..=max_level)
            .flat_map(|h| k.cells_to(h, t, top_deg, i32::MAX).collect::<Vec<_>>())
            .collect();
        let bad = cs
            .as_slice()
            .into_maybe_par_iter()
            .filter(|&&c| {
                let dc = k.apply_d(&[(c, 0)], lean.deg[c as usize]);
                let mut rhs: FxHashMap<Cell, bool> = FxHashMap::default();
                for &(g, b) in &dc {
                    let cd = lean.deg[c as usize] - lean.deg[g as usize];
                    for (h, b2) in self.phi(map, g) {
                        let bd = lean.deg[g as usize] - t - lean.deg[h as usize];
                        for &i in k.ac.mul(cd, b, bd, b2) {
                            toggle(&mut rhs, (h, i));
                        }
                    }
                }
                let lhs = k.apply_d(&self.phi(map, c), lean.deg[c as usize] - t);
                let bad = lhs != members(rhs);
                if bad && std::env::var("CHECK_LOG").is_ok() {
                    let (d, l) = (lean.deg[c as usize], k.level[c as usize]);
                    eprintln!("fails on {c}: level {l}, stem {}", d - l);
                }
                bad
            })
            .count();
        (cs.len(), bad)
    }
}

/// A product $x y$ in a [`product_table`]: the class numbers of $y$ and $x$ in the
/// [`TauExt`], and the class of the product as `(class, power of tau)`, or `None` if the cochain
/// read off is not a cocycle.
pub type Product = (u32, u32, Option<Vec<(u32, u32)>>);

/// Every product $x y$ of classes of positive filtration with $y$ of stem at most `max_ny`, $x y$
/// of stem at most `max_n` and filtration at most `max_h`, read off the twisted lift of each
/// $y$, in order of $(y, x)$.
pub fn product_table<B: Backbone + Sync>(
    tw: &Twisted<'_, '_, '_, B>,
    ext: &TauExt,
    max_n: i32,
    max_ny: i32,
    max_h: i32,
) -> Vec<Product> {
    let ys: Vec<u32> = (0..ext.classes.len() as u32)
        .filter(|&c| ext.classes[c as usize].h >= 1 && ext.classes[c as usize].n() <= max_ny)
        .collect();
    let mut rows = rows_of(tw, ext, &ys, max_n, max_h, &ByH::default());
    rows.sort_unstable_by_key(|r| (r.0, r.1));
    rows
}

/// The products by the $h_j$, and the classes $x = h_j c$ that they give exactly.
#[derive(Default)]
struct ByH {
    /// By $j$, $h_j c$ for each class $c$ of positive filtration where it is in the range.
    rows: Vec<FxHashMap<u32, Vec<(u32, u32)>>>,
    /// For a class $x$ equal to $h_j c$, with $c$ of positive filtration: $(j, c)$.
    via: FxHashMap<u32, (usize, u32)>,
}

impl ByH {
    /// The products by each $h_j$ through stem `max_n` and filtration `max_h`, read off the
    /// twisted lifts of the $h_j$, and the $h_j$ themselves.
    fn new<B: Backbone + Sync>(
        tw: &Twisted<'_, '_, '_, B>,
        ext: &TauExt,
        max_n: i32,
        max_h: i32,
    ) -> (Self, Vec<u32>, Vec<Product>) {
        let classes = &ext.classes;
        // h_j by j, where it is in the range.
        let hs: Vec<Option<u32>> = (0..)
            .map(|j| (1 << j) - 1)
            .take_while(|&n| n <= max_n)
            .map(|n| {
                (0..classes.len() as u32).find(|&c| {
                    let c = &classes[c as usize];
                    c.h == 1 && c.n() == n
                })
            })
            .collect();
        let lifted: Vec<u32> = hs.iter().flatten().copied().collect();
        let products = rows_of(tw, ext, &lifted, max_n, max_h, &Self::default());
        let mut rows: Vec<FxHashMap<u32, Vec<(u32, u32)>>> = vec![FxHashMap::default(); hs.len()];
        for (y, x, p) in &products {
            let j = hs
                .iter()
                .position(|h| *h == Some(*y))
                .expect("a product by an h_j");
            let p = p
                .as_ref()
                .unwrap_or_else(|| panic!("{y} times {x} is not a cocycle"));
            rows[j].insert(*x, p.clone());
        }
        let mut via = FxHashMap::default();
        for (j, row) in rows.iter().enumerate() {
            for (&c, p) in row {
                if let [(x, 0)] = p[..] {
                    via.entry(x).or_insert((j, c));
                }
            }
        }
        (Self { rows, via }, lifted, products)
    }

    /// $h_j$ times the sum of the terms `p`, each $\tau^e c$ given as `(c, e)`.
    fn times(&self, ext: &TauExt, j: usize, p: &[(u32, u32)]) -> Vec<(u32, u32)> {
        let mut out: FxHashMap<(u32, u32), bool> = FxHashMap::default();
        for &(c, e) in p {
            let hc = self.rows[j]
                .get(&c)
                .unwrap_or_else(|| panic!("h_{j} times {c} is not known"));
            for &(c2, e2) in hc {
                if ext.classes[c2 as usize].order.is_none_or(|o| e + e2 < o) {
                    toggle(&mut out, (c2, e + e2));
                }
            }
        }
        members(out)
    }
}

/// The products $x y$ of each $y$ in `ys` by every class $x$ of positive filtration, with $x y$
/// of stem at most `max_n` and filtration at most `max_h`, read off the twisted lift of $y$, or
/// for $x = h_j c$ in `by_h` as $h_j (c y)$.
///
/// A twisted lift by [`Solve::Homotopy`] reads only generators of no larger stem, so every
/// product in the box is read. Otherwise it is solved on the generators of degree at most $s$
/// plus the stem of the box, since the constant terms of $D$ keep the degree and raise the stem,
/// and a product is read only where its degree is in that range.
fn rows_of<B: Backbone + Sync>(
    tw: &Twisted<'_, '_, '_, B>,
    ext: &TauExt,
    ys: &[u32],
    max_n: i32,
    max_h: i32,
    by_h: &ByH,
) -> Vec<Product> {
    let k = tw.k;
    let positive: Vec<u32> = (0..ext.classes.len() as u32)
        .filter(|&c| ext.classes[c as usize].h >= 1)
        .collect();
    ys.into_maybe_par_iter()
        .with_max_len(1)
        .flat_map_iter(|&yi| {
            let y = &ext.classes[yi as usize];
            let (s, t, w) = (y.h, y.t, y.w);
            let top_deg = match tw.solve {
                Solve::Homotopy => i32::MAX,
                _ => s + k.max_stem,
            };
            let mut xs: Vec<u32> = (positive.iter().copied())
                .filter(|&xi| {
                    let x = &ext.classes[xi as usize];
                    x.n() + y.n() <= max_n && s + x.h <= max_h && t + x.t <= top_deg
                })
                .collect();
            // Those h_j c with c y in the range come from c y, after it.
            xs.sort_unstable_by_key(|&xi| ext.classes[xi as usize].h);
            let derived = |xi: u32| {
                by_h.via.get(&xi).filter(|&&(_, c)| {
                    let c = &ext.classes[c as usize];
                    c.n() + y.n() <= max_n && t + c.t <= top_deg
                })
            };
            // At each level, the largest degree a product read there or above reaches.
            let mut top: Vec<i32> = Vec::new();
            for &xi in xs.iter().filter(|&&xi| derived(xi).is_none()) {
                let x = &ext.classes[xi as usize];
                let l = (s + x.h) as usize;
                if top.len() <= l {
                    top.resize(l + 1, i32::MIN);
                }
                top[l] = top[l].max(t + x.t);
            }
            for l in (1..top.len()).rev() {
                top[l - 1] = top[l - 1].max(top[l]);
            }
            let t0 = std::time::Instant::now();
            let map = tw.lift_below(&y.rep, (s, t, w), &top);
            if std::env::var("TWISTED_LOG").is_ok() {
                let (coefficients, terms) = map.size();
                eprintln!(
                    "map {yi} (h {s}, stem {}): {coefficients} coefficients, {terms} terms, {:.2?}",
                    t - s,
                    t0.elapsed()
                );
            }
            let mut done: FxHashMap<u32, Vec<(u32, u32)>> = FxHashMap::default();
            let mut rows: Vec<Product> = Vec::with_capacity(xs.len());
            for xi in xs {
                let x = &ext.classes[xi as usize];
                let p = match derived(xi) {
                    Some(&(j, c)) => {
                        let cy = done
                            .get(&c)
                            .unwrap_or_else(|| panic!("{c} {yi} before {xi}"));
                        Some(by_h.times(ext, j, cy))
                    }
                    None => {
                        let cocycle = tw.product(&map, &x.rep, x.h, x.t);
                        ext.classify(&cocycle, w + x.w).map(|mut p| {
                            p.sort_unstable();
                            p
                        })
                    }
                };
                if let Some(p) = &p {
                    done.insert(xi, p.clone());
                }
                rows.push((yi, xi, p));
            }
            rows
        })
        .collect()
}

/// The algebra generators of positive filtration through stem `max_n` and filtration `max_h`,
/// and their products by every class of positive filtration in that range, in order of
/// (generator, class).
///
/// The generators are a basis of $I / I^2$ for $I$ the ideal of $\tau$ and the classes of
/// positive filtration: a class is a generator unless its term with no $\tau$ is in the span of
/// those of the products in its tridegree. Every product into stem $n$ is a sum of products by
/// generators of smaller stem or by $h_0$, so the generators are found a stem at a time, and in
/// stem 0 a filtration at a time, each lifted once found. Every other product follows from these
/// by associativity. Where both factors are generators the product is computed both ways.
///
/// The $h_j$ are lifted first ([`ByH`]), and for any other generator a product by a class
/// $h_j c$ is $h_j$ times that by $c$, so its lift reaches only the filtrations of the classes
/// it reads.
///
/// # Panics
///
/// If a product read off is not a cocycle.
pub fn generator_rows<B: Backbone + Sync>(
    tw: &Twisted<'_, '_, '_, B>,
    ext: &TauExt,
    max_n: i32,
    max_h: i32,
) -> (Vec<u32>, Vec<Product>) {
    let classes = &ext.classes;
    let mut waves: BTreeMap<(i32, i32), Vec<u32>> = BTreeMap::new();
    for (i, c) in (0..).zip(classes) {
        if c.h >= 1 && c.n() <= max_n && c.h <= max_h {
            let h = if c.n() == 0 { c.h } else { 0 };
            waves.entry((c.n(), h)).or_default().push(i);
        }
    }
    // By tridegree, the terms with no tau of the products landing there, reduced: pivot to row.
    let mut span: FxHashMap<(i32, i32, i32), BTreeMap<u32, Vec<u32>>> = FxHashMap::default();
    let reduce = |rows: &BTreeMap<u32, Vec<u32>>, mut v: Vec<u32>| {
        while let Some(&p) = v.first() {
            match rows.get(&p) {
                Some(r) => v = xor_sorted(&v, r),
                None => break,
            }
        }
        v
    };
    let (by_h, hs, h_rows) = ByH::new(tw, ext, max_n, max_h);
    let (mut generators, mut all) = (Vec::new(), Vec::new());
    for wave in waves.into_values() {
        let mut found = Vec::new();
        for y in wave {
            let c = &classes[y as usize];
            let rows = span.entry((c.n(), c.h, c.w)).or_default();
            let v = reduce(rows, vec![y]);
            if let Some(&p) = v.first() {
                rows.insert(p, v);
                found.push(y);
            }
        }
        // The h_j lifted first, the others now.
        let lifted: Vec<u32> = found.iter().copied().filter(|y| !hs.contains(y)).collect();
        let mut rows = rows_of(tw, ext, &lifted, max_n, max_h, &by_h);
        rows.extend(h_rows.iter().filter(|r| found.contains(&r.0)).cloned());
        for (y, x, p) in &rows {
            let p = p
                .as_ref()
                .unwrap_or_else(|| panic!("{y} times {x} is not a cocycle"));
            let (cy, cx) = (&classes[*y as usize], &classes[*x as usize]);
            let at = (cy.n() + cx.n(), cy.h + cx.h, cy.w + cx.w);
            let mut v: Vec<u32> = p.iter().filter(|e| e.1 == 0).map(|e| e.0).collect();
            v.sort_unstable();
            let rows = span.entry(at).or_default();
            let v = reduce(rows, v);
            if let Some(&p) = v.first() {
                rows.insert(p, v);
            }
        }
        generators.extend(found);
        all.extend(rows);
    }
    all.sort_unstable_by_key(|r| (r.0, r.1));
    (generators, all)
}

/// Writes `rows` as lines `y x class:power,...`, the product being `!` where not a cocycle and
/// `0` where zero.
pub fn write_table(rows: &[Product], out: &mut impl std::io::Write) -> std::io::Result<()> {
    for (y, x, p) in rows {
        let p = match p {
            None => "!".to_string(),
            Some(v) if v.is_empty() => "0".to_string(),
            Some(v) => (v.iter())
                .map(|(c, e)| format!("{c}:{e}"))
                .collect::<Vec<_>>()
                .join(","),
        };
        writeln!(out, "{y} {x} {p}")?;
    }
    Ok(())
}

/// Writes the classes of `ext` as lines `class h stem weight order`, the order of a τ-free class
/// being `-`.
pub fn write_classes(ext: &TauExt, out: &mut impl std::io::Write) -> std::io::Result<()> {
    for (i, c) in ext.classes.iter().enumerate() {
        let order = c.order.map_or("-".to_string(), |o| o.to_string());
        writeln!(out, "{i} {} {} {} {order}", c.h, c.n(), c.w)?;
    }
    Ok(())
}
