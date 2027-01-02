//! Scratch: builds the lifted differential from a proposed closed formula and checks it.
//!
//! Usage: `formula_lift <save copy> <max stem>`.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use algebra::{
    Algebra, MilnorAlgebra, MotivicMilnorAlgebra,
    milnor_algebra::{MilnorBasisElement, PPart},
    motivic::milnor::{Bigraded, Dual, Monomial},
};
use dashmap::DashMap;
use ext::{
    ctau::{PackedXi, XI_BITS, pack, unpack},
    koszul_lift::{Build, D1Source, KoszulLift, LeanLift, gen_weight},
    motivic_products,
    motivic_products::Ktilde,
    motivic_sphere::{SavedBackbone, TauClass, TauExt},
    tau_lift::{Backbone, Gen},
};
use fp::{prime::TWO, vector::FpVector};
use maybe_rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};

/// P(R) of B, packed as by `ctau::pack`.
type R = PackedXi;

static PATHS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The cells $(a, x, K)$ by number: each $K$ is numbered by its length and its rank among the
/// $K$ of that length, and the cells of one $(a, x)$ and length are a block of a dense table.
struct CellIndex {
    /// The number `length << RANK_BITS | rank` of each $K$ of some cell.
    ids: FxHashMap<L, u32>,
    /// The number of each $(a, x)$.
    ys: FxHashMap<X, u32>,
    /// The start in `dense` of the block of the $(a, x)$ numbered `y` and length `n`, at
    /// `y * width + n`, or [`ABSENT`].
    starts: Vec<u32>,
    /// The end in `dense` of each block, at the same place as its start.
    ends: Vec<u32>,
    /// One more than the largest length.
    width: usize,
    /// The generator at each block position, or [`ABSENT`].
    dense: Vec<u32>,
}

/// The bits of a rank in a number of [`CellIndex::ids`].
const RANK_BITS: u32 = 20;
/// No block, or no cell.
const ABSENT: u32 = u32::MAX;

impl CellIndex {
    /// The index of `gens`.
    fn new(gens: &[(i32, (i32, u32), L)]) -> Self {
        let len = |k: &L| k.iter().map(|&e| e as usize).sum::<usize>();
        let mut by_len: BTreeMap<usize, Vec<L>> = BTreeMap::new();
        for g in gens {
            by_len.entry(len(&g.2)).or_default().push(g.2);
        }
        let max_len = *by_len.keys().max().unwrap_or(&0);
        let mut size = vec![0usize; max_len + 1];
        let mut ids = FxHashMap::default();
        // By degree, so that the cells of a block, bounded in degree by the box, are a prefix.
        let qdeg = |k: &L| -> i32 {
            k.iter()
                .enumerate()
                .map(|(i, &e)| e as i32 * ext::algebraic_novikov::v_degree(i))
                .sum()
        };
        for (&n, ks) in &mut by_len {
            ks.sort_unstable_by_key(|k| (qdeg(k), *k));
            ks.dedup();
            assert!(ks.len() < 1 << RANK_BITS);
            size[n] = ks.len();
            for (r, k) in ks.iter().enumerate() {
                ids.insert(*k, ((n as u32) << RANK_BITS) | r as u32);
            }
        }
        let width = max_len + 1;
        let mut ys: FxHashMap<X, u32> = FxHashMap::default();
        let mut lens: Vec<u32> = Vec::new();
        for g in gens {
            let id = ids[&g.2];
            let y = *ys.entry((g.0, g.1)).or_insert_with(|| {
                lens.resize(lens.len() + width, 0);
                (lens.len() / width - 1) as u32
            }) as usize;
            let at = y * width + (id >> RANK_BITS) as usize;
            lens[at] = lens[at].max((id & ((1 << RANK_BITS) - 1)) + 1);
        }
        let mut starts: Vec<u32> = vec![ABSENT; lens.len()];
        let mut ends: Vec<u32> = vec![0; lens.len()];
        let mut total = 0u32;
        for (at, &n) in lens.iter().enumerate() {
            if n > 0 {
                starts[at] = total;
                total += n;
                ends[at] = total;
            }
        }
        let mut dense = vec![ABSENT; total as usize];
        for (i, g) in gens.iter().enumerate() {
            let id = ids[&g.2];
            let at = ys[&(g.0, g.1)] as usize * width + (id >> RANK_BITS) as usize;
            dense[starts[at] as usize + (id & ((1 << RANK_BITS) - 1)) as usize] = i as u32;
        }
        CellIndex {
            ids,
            ys,
            starts,
            ends,
            width,
            dense,
        }
    }

    /// The cell of the $(a, x)$ numbered `y` whose $K$ is numbered `id`.
    #[inline]
    fn find(&self, y: u32, id: u32) -> Option<u32> {
        let n = (id >> RANK_BITS) as usize;
        if n >= self.width {
            return None;
        }
        let at = y as usize * self.width + n;
        let i = self.starts[at].wrapping_add(id & ((1 << RANK_BITS) - 1));
        if i >= self.ends[at] || self.starts[at] == ABSENT {
            return None;
        }
        let j = self.dense[i as usize];
        (j != ABSENT).then_some(j)
    }
}

/// The terms of one classical generator by what a cell does with them.
#[derive(Default)]
struct Ops {
    /// $(b_2, l)$ and the end of its targets.
    groups: Vec<(R, L, u32)>,
    /// The number of a target $(a, y)$ and the end of its operations.
    targets: Vec<(u32, u32)>,
    /// The operations, by index in their degree.
    ois: Vec<u16>,
    /// The number of the $(b_2, l)$ of each group.
    numbers: Vec<u32>,
}

/// A per-thread cache of `T` by `K`, holding plain reference counts.
type Local<K, T> = std::cell::RefCell<FxHashMap<K, std::rc::Rc<[T]>>>;

/// The value at `key` in the per-thread cache `cache`, filled from `shared` on a miss, so that
/// hot entries are not reference counted across threads.
fn local<K: std::hash::Hash + Eq + Copy + 'static, T: Copy + 'static>(
    cache: &'static std::thread::LocalKey<Local<K, T>>,
    key: K,
    shared: impl FnOnce() -> Arc<[T]>,
) -> std::rc::Rc<[T]> {
    if let Some(v) = cache.with_borrow(|m| m.get(&key).cloned()) {
        return v;
    }
    let v: std::rc::Rc<[T]> = std::rc::Rc::from(&*shared());
    cache.with_borrow_mut(|m| m.insert(key, std::rc::Rc::clone(&v)));
    v
}

thread_local! {
    /// [`Ctx::splits`] per thread.
    static SPLITS: Local<R, (R, R)> = Default::default();
    /// [`Ctx::star`] per thread.
    static STAR: Local<(R, Km), Km> = Default::default();
    /// [`Ctx::wmul`] per thread.
    static WMUL: Local<(R, R), (u32, R)> = Default::default();
}

thread_local! {
    /// The action of chi(P(R)) on gamma_K, per thread so that hits touch nothing shared.
    /// Per thread, by the number of (b2, l): the task stamp and the range in the pool.
    static ACT_TABLE: std::cell::Cell<(Vec<(u32, u32, u32)>, Vec<u32>)> = Default::default();
}
static GROUPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static TARGETS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SUMS_LOG: std::sync::Mutex<Vec<(std::time::Duration, std::time::Duration, X, usize)>> =
    std::sync::Mutex::new(Vec::new());
/// PRUNE_Q=c: the terms of the sums with at most c of the Q_i only.
static PRUNE_Q: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
    std::env::var("PRUNE_Q").map_or(u32::MAX, |v| v.parse().expect("a count"))
});
static HREV: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("HREV").is_ok());
static UNSOLVED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static VISITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static ACTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LOOKUPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static RAW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static APPLIED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
type L = <Gen as Tup>::K;
/// The monomial Q^F gamma_L of K.
type Km = (u32, L);
/// An operator xi -> sum (xi . k) <| P(R), in normal form: sorted, each once.
type Op = Arc<[(Km, R)]>;
type Map<K, V> = DashMap<K, V, FxBuildHasher>;

trait Tup {
    type K;
}
impl<A, B, C> Tup for (A, B, C) {
    type K = C;
}

const MASK: u128 = (1 << XI_BITS) - 1;

fn toggle<T: std::hash::Hash + Eq>(s: &mut FxHashSet<T>, x: T) {
    if !s.remove(&x) {
        s.insert(x);
    }
}

/// The terms that occur an odd number of times, sorted.
fn normalize<T: Ord + Copy>(mut v: Vec<T>) -> Vec<T> {
    v.sort_unstable();
    let mut out = Vec::with_capacity(v.len());
    for run in v.chunk_by(|a, b| a == b) {
        if run.len() % 2 == 1 {
            out.push(run[0]);
        }
    }
    out
}

fn qdeg(f: u32) -> i32 {
    (0..32)
        .filter(|i| f >> i & 1 == 1)
        .map(|i| (1 << (i + 1)) - 1)
        .sum()
}

fn pdeg(r: R) -> i32 {
    2 * unpack(r)
        .iter()
        .enumerate()
        .map(|(i, &x)| x as i32 * ((1 << (i + 1)) - 1))
        .sum::<i32>()
}

struct Ctx<'a, B> {
    cl: MilnorAlgebra,
    eng: MotivicMilnorAlgebra,
    source: &'a D1Source<'a, B>,
    splits: Map<R, Arc<[(R, R)]>>,
    bmul: Map<(R, R), Arc<[R]>>,
    star: Map<(R, Km), Arc<[Km]>>,
    wmul: Map<(R, R), Arc<[(u32, R)]>>,
    mu: Map<Vec<R>, Op>,
}

impl<'a, B: Backbone + Sync> Ctx<'a, B> {
    /// All (R', R'') with R' + R'' = R.
    fn splits(&self, r: R) -> Arc<[(R, R)]> {
        if let Some(v) = self.splits.get(&r) {
            return Arc::clone(&v);
        }
        let mut out: Vec<(R, R)> = vec![(0, 0)];
        let mut rest = r;
        let mut shift = 0;
        while rest != 0 {
            let x = rest & MASK;
            let mut next = Vec::with_capacity(out.len() * (x as usize + 1));
            for &(a, b) in &out {
                for y in 0..=x {
                    next.push((a | y << shift, b | (x - y) << shift));
                }
            }
            out = next;
            rest >>= XI_BITS;
            shift += XI_BITS;
        }
        let v: Arc<[(R, R)]> = out.into();
        self.splits.insert(r, Arc::clone(&v));
        v
    }

    fn classical(&self, a: R, b: R) -> Vec<R> {
        let el = |r: R| {
            let mut e = MilnorBasisElement {
                q_part: 0,
                p_part: PPart::from_slice(&unpack(r).iter().map(|&x| x as _).collect::<Vec<_>>()),
                degree: 0,
            };
            self.cl.compute_degree(&mut e);
            (e.degree, self.cl.basis_element_to_index(&e))
        };
        let ((da, ia), (db, ib)) = (el(a), el(b));
        let mut v = FpVector::new(TWO, self.cl.dimension(da + db));
        self.cl
            .multiply_basis_elements(v.as_slice_mut(), 1, da, ia, db, ib);
        v.iter_nonzero()
            .map(|(i, _)| {
                pack(
                    self.cl
                        .basis_element_from_index(da + db, i)
                        .p_part
                        .iter()
                        .map(|x| x as u32),
                )
            })
            .collect()
    }

    /// The product in B, the doubled classical algebra.
    fn bmul(&self, a: R, b: R) -> Arc<[R]> {
        if a == 0 {
            return Arc::from([b]);
        }
        if b == 0 {
            return Arc::from([a]);
        }
        if let Some(v) = self.bmul.get(&(a, b)) {
            return Arc::clone(&v);
        }
        let v: Arc<[R]> = self.classical(a, b).into();
        self.bmul.insert((a, b), Arc::clone(&v));
        v
    }

    /// P(R) acting on Q^F alone, by the Cartan formula.
    fn star_e(r: R, f: u32) -> Vec<u32> {
        let bits: Vec<u32> = (0..32).filter(|i| f >> i & 1 == 1).collect();
        let mut out = Vec::new();
        fn rec(bits: &[u32], rest: &mut Vec<u32>, mask: u32, out: &mut Vec<u32>) {
            let Some((&k, tail)) = bits.split_first() else {
                if rest.iter().all(|&x| x == 0) {
                    out.push(mask);
                }
                return;
            };
            if mask >> k & 1 == 0 {
                rec(tail, rest, mask | 1 << k, out);
            }
            for j in 1..=rest.len() {
                let m = k + j as u32;
                if rest[j - 1] >= 1 << k && mask >> m & 1 == 0 && m < 31 {
                    rest[j - 1] -= 1 << k;
                    rec(tail, rest, mask | 1 << m, out);
                    rest[j - 1] += 1 << k;
                }
            }
        }
        rec(&bits, &mut unpack(r), 0, &mut out);
        normalize(out)
    }

    /// P(R) acting on Q^F gamma_L.
    fn star(&self, r: R, km: Km) -> Arc<[Km]> {
        if r == 0 {
            return Arc::from([km]);
        }
        if let Some(v) = self.star.get(&(r, km)) {
            return Arc::clone(&v);
        }
        let (f, l) = km;
        let mut out = Vec::new();
        for &(r1, r2) in self.splits(r).iter() {
            let es = Self::star_e(r1, f);
            if es.is_empty() {
                continue;
            }
            let ls = if r2 == 0 {
                vec![l]
            } else {
                self.source.up(r2, l)
            };
            for &e in &es {
                for &l2 in &ls {
                    out.push((e, l2));
                }
            }
        }
        let v: Arc<[Km]> = normalize(out).into();
        self.star.insert((r, km), Arc::clone(&v));
        v
    }

    /// P(R) P(S) in A_C, as the terms Q^F P(T) with tau implicit.
    fn wmul(&self, a: R, b: R) -> Arc<[(u32, R)]> {
        if let Some(v) = self.wmul.get(&(a, b)) {
            return Arc::clone(&v);
        }
        let idx = |r: R| {
            let d = pdeg(r);
            let p = PPart::from_slice(&unpack(r).iter().map(|&x| x as _).collect::<Vec<_>>());
            (
                d,
                self.eng
                    .index_of(d, &Dual(Monomial::new(0, p)))
                    .expect("in the basis"),
            )
        };
        let ((da, ia), (db, ib)) = (idx(a), idx(b));
        // The engine multiplies its arguments in the other order.
        let v: Arc<[(u32, R)]> = self
            .eng
            .product_indexed(db, ib, da, ia)
            .into_iter()
            .map(|i| {
                let Dual(m) = *self.eng.basis_element(da + db, i);
                (m.q_part, pack(m.p_part.iter().map(|x| x as u32)))
            })
            .collect();
        self.wmul.insert((a, b), Arc::clone(&v));
        v
    }

    /// mu_N on a tuple of Milnor basis elements of B.
    fn mu(&self, bs: &[R]) -> Op {
        if let Some(v) = self.mu.get(bs) {
            return Arc::clone(&v);
        }
        let n = bs.len();
        let out: Op = if n == 1 {
            Arc::from([((0, L::default()), bs[0])])
        } else {
            let mut omega: Vec<(Km, R)> = Vec::new();
            for k in 1..n {
                let first = self.mu(&bs[..k]);
                let second = self.mu(&bs[k..]);
                compose(self, &second, &first, &mut omega);
            }
            for i in (0..n - 1).filter(|_| std::env::var("NOD2").is_err()) {
                for &p in self.bmul(bs[i], bs[i + 1]).iter() {
                    let mut t: Vec<R> = bs[..i].to_vec();
                    t.push(p);
                    t.extend_from_slice(&bs[i + 2..]);
                    omega.extend_from_slice(&self.mu(&t));
                }
            }
            let hs: Vec<(Km, R)> = normalize(omega)
                .into_iter()
                .filter_map(|(k, b)| Some((h(k)?, b)))
                .collect();
            normalize(hs).into()
        };
        self.mu.insert(bs.to_vec(), Arc::clone(&out));
        out
    }
}

/// The product in K: exterior on the Q, divided powers on gamma.
fn kmul((f1, l1): &Km, (f2, l2): &Km) -> Option<Km> {
    if f1 & f2 != 0 {
        return None;
    }
    let mut l = *l1;
    for i in 0..l.len() {
        if l1[i] & l2[i] != 0 {
            return None;
        }
        l[i] += l2[i];
    }
    Some((f1 | f2, l))
}

/// The lexicographic contracting homotopy of K.
fn h((s, l): Km) -> Option<Km> {
    if *HREV {
        // By the largest index instead (HREV=1).
        let js = if s == 0 {
            None
        } else {
            Some(31 - s.leading_zeros() as usize)
        };
        let jl = (0..l.len()).rev().find(|&i| l[i] > 0);
        let j = js.max(jl)?;
        if js != Some(j) || j >= l.len() {
            return None;
        }
        let mut l2 = l;
        l2[j] += 1;
        return Some((s & !(1 << j), l2));
    }
    let js = if s == 0 {
        32
    } else {
        s.trailing_zeros() as usize
    };
    let jl = (0..l.len()).find(|&i| l[i] > 0).unwrap_or(32);
    let j = js.min(jl);
    if j == 32 || js != j || j >= l.len() {
        return None;
    }
    let mut l2 = l;
    l2[j] += 1;
    Some((s & !(1 << j), l2))
}

/// Adds op2 after op1 to `out`, unnormalized.
///
/// The part not involving the $k_1$ of a term of op1 depends on its $b_1$ alone, so it is formed
/// and reduced once per $b_1$ and then multiplied by each $k_1$; K is commutative.
fn compose<B: Backbone + Sync>(
    c: &Ctx<'_, B>,
    op2: &[(Km, R)],
    op1: &[(Km, R)],
    out: &mut Vec<(Km, R)>,
) {
    let mut by_b1: Vec<(R, Km)> = op1.iter().map(|&(k1, b1)| (b1, k1)).collect();
    by_b1.sort_unstable();
    let mut inner: Vec<(Km, R)> = Vec::new();
    for run in by_b1.chunk_by(|p, q| p.0 == q.0) {
        let b1 = run[0].0;
        inner.clear();
        for &(a, rest) in local(&SPLITS, b1, || c.splits(b1)).iter() {
            for &(k2, b2) in op2 {
                let ak2 = local(&STAR, (a, k2), || c.star(a, k2));
                if ak2.is_empty() {
                    continue;
                }
                // sum over the splits of c(bb, d) (c3 e) is the product in A_C.
                let w = local(&WMUL, (rest, b2), || c.wmul(rest, b2));
                for k in ak2.iter() {
                    for &(f, p) in w.iter() {
                        if let Some(kk) = kmul(k, &(f, L::default())) {
                            inner.push((kk, p));
                        }
                    }
                }
            }
        }
        let inner = normalize(std::mem::take(&mut inner));
        for &(_, k1) in run {
            for &(kk, p) in &inner {
                if let Some(k) = kmul(&k1, &kk) {
                    out.push((k, p));
                }
            }
        }
    }
}

/// A classical generator (a, (t, index)).
type X = (i32, (i32, u32));
/// M_N(x) for N = 1, 2, ...: by end of path y, the sum over paths of mu_N.
type Sums = Arc<Vec<Vec<((i32, u32), Op)>>>;

/// The sums over paths from `x`, one for each length, built from those of the generators below:
/// the terms with a product of two b's cancel over paths, since d^2 = 0 classically.
fn sums<B: Backbone + Sync>(c: &Ctx<'_, B>, bb: &B, memo: &Map<X, Sums>, x: X) -> Sums {
    if let Some(v) = memo.get(&x) {
        return Arc::clone(&v);
    }
    let _span = tracing::trace_span!("sums", a = x.0).entered();
    let (a, z) = x;
    let started = Instant::now();
    let mut serial = std::time::Duration::ZERO;
    let mut out: Vec<Vec<((i32, u32), Op)>> = Vec::new();
    if a > 0 {
        let mut first: Vec<((i32, u32), (Km, R))> = bb
            .terms(a, z.0, z.1)
            .into_iter()
            .map(|(r, y)| (y, ((0, L::default()), r)))
            .collect();
        first = normalize(first);
        let group = |v: Vec<((i32, u32), (Km, R))>| -> Vec<((i32, u32), Op)> {
            v.chunk_by(|p, q| p.0 == q.0)
                .map(|run| (run[0].0, run.iter().map(|t| t.1).collect::<Vec<_>>().into()))
                .collect()
        };
        out.push(group(first));
        let below: FxHashMap<(i32, u32), Sums> = out[0]
            .iter()
            .map(|(y, _)| (*y, sums(c, bb, memo, (a - 1, *y))))
            .collect();
        for n in 2..=a as usize {
            let pairs: Vec<(usize, &((i32, u32), Op))> = (1..n)
                .flat_map(|k| out[k - 1].iter().map(move |p| (k, p)))
                .collect();
            let omega: Vec<((i32, u32), (Km, R))> = pairs
                .into_maybe_par_iter()
                .with_max_len(1)
                .flat_map_iter(|(k, (y, op1))| {
                    let sy = match below.get(y).filter(|_| k == 1) {
                        Some(s) => Arc::clone(s),
                        None => sums(c, bb, memo, (a - k as i32, *y)),
                    };
                    let mut part = Vec::new();
                    let mut scratch = Vec::new();
                    if let Some(level) = sy.get(n - k - 1) {
                        for (y2, op2) in level {
                            scratch.clear();
                            compose(c, op2, op1, &mut scratch);
                            part.extend(scratch.iter().map(|&t| (*y2, t)));
                        }
                    }
                    part
                })
                .collect();
            let ts = Instant::now();
            let n_omega = omega.len();
            let hs: Vec<((i32, u32), (Km, R))> = normalize(omega)
                .into_iter()
                .filter_map(|(y, (k, b))| Some((y, (h(k)?, b))))
                .filter(|(_, ((f, _), _))| f.count_ones() <= *PRUNE_Q)
                .collect();
            out.push(group(normalize(hs)));
            serial += ts.elapsed();
            let _ = n_omega;
        }
    }
    let terms: usize = out.iter().flatten().map(|(_, o)| o.len()).sum();
    SUMS_LOG
        .lock()
        .unwrap()
        .push((started.elapsed(), serial, x, terms));
    let v: Sums = Arc::new(out);
    memo.insert(x, Arc::clone(&v));
    v
}

/// The terms of $D$ computed by the formula when asked for, for `TAU_ONE`.
struct Computed<'a, F> {
    /// The terms of $D_1$ on some generators, each with its number.
    cells: F,
    /// $D_0$ of every generator.
    d0: &'a [Vec<(u32, u16, u8)>],
}

impl<F> ext::motivic_sphere::Levels for Computed<'_, F>
where
    F: Fn(&[usize]) -> Vec<(usize, Vec<(u32, u16, u8)>)> + Sync,
{
    /// Every generator asked for is given its $D_0$, and $D_1$ as computed.
    fn terms(&self, gens: &[u32]) -> anyhow::Result<Vec<ext::motivic_sphere::GenTerms>> {
        let idx: Vec<usize> = gens.iter().map(|&g| g as usize).collect();
        let at: FxHashMap<usize, usize> = idx.iter().enumerate().map(|(i, &g)| (g, i)).collect();
        let mut out: Vec<ext::motivic_sphere::GenTerms> = (idx.iter())
            .map(|&g| (self.d0[g].clone(), vec![Vec::new()]))
            .collect();
        for (g, v) in (self.cells)(&idx) {
            out[at[&g]].1 = vec![v];
        }
        Ok(out)
    }
}

/// The ranges of generators `SAVE_LIFT` builds and writes one at a time: more hold less at once,
/// against less sharing of the action tables between generators of one $K$.
const SAVE_CHUNKS: usize = 64;

/// Prints how many of the generators with $K = 0$ of stem at most `max_n`, and how many of their
/// terms of $D$, lie below the cells of the stems and filtrations `targets` lists: the generators
/// on which $\Psi$ of a chain map is read to give it on those cells.
fn cone_probe(lift: &LeanLift, plain: &[usize], targets: &str, max_n: i32) {
    let level = |g: usize| lift.gens[g].0 + lift.gens[g].2.iter().map(|&e| e as i32).sum::<i32>();
    let stem = |g: usize| lift.deg[g] - level(g);
    let base: FxHashMap<(i32, (i32, u32)), usize> = (plain.iter())
        .map(|&g| ((lift.gens[g].0, lift.gens[g].1), g))
        .collect();
    let base_of = |g: usize| base.get(&(lift.gens[g].0, lift.gens[g].1)).copied();
    let want: FxHashSet<(i32, i32)> = (targets.lines())
        .filter_map(|l| {
            let mut it = l.split_whitespace().map(|x| x.parse::<i32>().unwrap());
            Some((it.next()?, it.next()?))
        })
        .collect();
    let mut seen: FxHashSet<usize> = FxHashSet::default();
    let mut stack: Vec<usize> = (0..lift.gens.len())
        .filter(|&g| want.contains(&(stem(g), level(g))))
        .filter_map(base_of)
        .collect();
    while let Some(z) = stack.pop() {
        if stem(z) > max_n || !seen.insert(z) {
            continue;
        }
        for dm in &lift.d[z] {
            for &(g2, _, _) in dm {
                if let Some(b) = base_of(g2 as usize) {
                    stack.push(b);
                }
            }
        }
    }
    let terms = |g: usize| lift.d[g].iter().map(Vec::len).sum::<usize>();
    let all: Vec<usize> = plain
        .iter()
        .copied()
        .filter(|&g| stem(g) <= max_n)
        .collect();
    let (ta, tc): (usize, usize) = (
        all.iter().map(|&g| terms(g)).sum(),
        seen.iter().map(|&g| terms(g)).sum(),
    );
    eprintln!(
        "cone of {} stems and filtrations: {} of {} generators with K = 0 ({:.1}%), {tc} of {ta} \
         terms of D ({:.1}%)",
        want.len(),
        seen.len(),
        all.len(),
        100.0 * seen.len() as f64 / all.len() as f64,
        100.0 * tc as f64 / ta as f64
    );
    let mut by: BTreeMap<i32, (usize, usize)> = BTreeMap::new();
    for &g in &all {
        let e = by.entry(stem(g) / 10 * 10).or_default();
        e.1 += 1;
        e.0 += seen.contains(&g) as usize;
    }
    eprintln!("  by stem (in cone, all): {by:?}");
}

fn main() -> anyhow::Result<()> {
    ext::utils::init_logging()?;
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let box_n = max_n + 3;
    let max_h = max_n + 2;
    let max_t = box_n + max_h + 1;
    let start = Instant::now();
    let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min((box_n + a) / 2 + 2))?;
    // NOREF=1: the cells only, without the recursive lift to compare against.
    let noref = std::env::var("NOREF").is_ok();
    let build = if noref { Build::Cells } else { Build::Lean };
    let mut lift = KoszulLift::new_box(&bb, max_h, max_t, box_n, build);
    let lean = if noref {
        lift.lean_cells()
    } else {
        lift.lean()
    };
    drop(lift);
    eprintln!(
        "reference: {} generators, {} terms, {:.1?}",
        lean.gens.len(),
        lean.num_terms(),
        start.elapsed()
    );
    let source = D1Source::new(&bb, max_h, max_t);
    let c = Ctx {
        cl: MilnorAlgebra::new(TWO, false),
        eng: MotivicMilnorAlgebra::new(),
        source: &source,
        splits: Default::default(),
        bmul: Default::default(),
        star: Default::default(),
        wmul: Default::default(),
        mu: Default::default(),
    };
    c.cl.compute_basis(max_t + 2);
    c.eng.compute_basis(max_t);
    // The action on gamma against the stated generators.
    for k in 0..3usize {
        for j in 1..4usize {
            let mut r = vec![0u32; j];
            r[j - 1] = 1 << k;
            let mut ek = L::default();
            ek[k] = 1;
            let mut ekj = L::default();
            if k + j < ekj.len() {
                ekj[k + j] = 1;
            }
            let got = source.up(pack(r.iter().copied()), ek);
            assert_eq!(got, vec![ekj], "P(2^{k} e_{j}) on gamma_e{k}");
        }
    }
    // dh + hd = 1 - pi on small K monomials.
    let dk = |(f, l): Km| -> Vec<Km> {
        (0..l.len())
            .filter(|&i| l[i] > 0 && f >> i & 1 == 0)
            .map(|i| {
                let mut l2 = l;
                l2[i] -= 1;
                (f | 1 << i, l2)
            })
            .collect()
    };
    let mut bad = 0;
    for f in 0..16u32 {
        for l0 in 0..3u16 {
            for l1 in 0..3u16 {
                for l2 in 0..2u16 {
                    let mut l = L::default();
                    (l[0], l[1], l[2]) = (l0, l1, l2);
                    let x = (f, l);
                    let mut s = FxHashSet::default();
                    for y in h(x).into_iter().flat_map(dk) {
                        toggle(&mut s, y);
                    }
                    for y in dk(x).into_iter().filter_map(h) {
                        toggle(&mut s, y);
                    }
                    let want: FxHashSet<Km> = if f == 0 && l == L::default() {
                        FxHashSet::default()
                    } else {
                        [x].into_iter().collect()
                    };
                    bad += usize::from(s != want);
                }
            }
        }
    }
    eprintln!("dh + hd = 1 - pi: {bad} failures");
    // DIAG=1: the classical diagonal Delta_C on generators of classical degree up to that of
    // the box at filtration 0, checked, and its size against all the classical Lin maps.
    if std::env::var("DIAG").is_ok() {
        let top = max_t.min(box_n / 2 + 2);
        let dg = Diagonal {
            c: &c,
            bb: &bb,
            ech: Default::default(),
            s: Default::default(),
            diag: Default::default(),
        };
        let t0 = Instant::now();
        let mut by_stem: BTreeMap<i32, (usize, usize, usize)> = BTreeMap::new();
        let mut bad = 0;
        let mut all: Vec<X> = Vec::new();
        let mut untwisted = 0;
        for a in 0..=max_h {
            let xs: Vec<X> = (0..=top)
                .flat_map(|t| (0..bb.num_gens(a, t) as u32).map(move |i| (a, (t, i))))
                .collect();
            let sizes: Vec<(X, usize, usize, bool)> = xs
                .into_maybe_par_iter()
                .map(|x| {
                    let v = dg.diag(x);
                    let unit_first = v.iter().filter(|((b, _), _)| *b == 0).count();
                    (x, v.len(), unit_first, x.0 == 0 || dg.check(x))
                })
                .collect();
            for &(x, ..) in &sizes {
                untwisted += dg.untwisted_size(x);
            }
            for (x, n, p, ok) in sizes {
                let e = by_stem.entry(2 * x.1.0 - x.0).or_default();
                e.0 += 1;
                e.1 += n;
                e.2 += p;
                bad += usize::from(!ok);
                all.push(x);
            }
        }
        let t_diag = t0.elapsed();
        // The Lin maps f_y of every generator y of positive filtration, on the same generators.
        let t0 = Instant::now();
        let maps: Vec<usize> = all
            .iter()
            .filter(|y| y.0 >= 1)
            .collect::<Vec<_>>()
            .into_maybe_par_iter()
            .map(|&(sf, (tf, xi))| {
                classical_chain_map(&c, &bb, (sf, tf, xi), max_h + 1, |_| top)
                    .values()
                    .map(Vec::len)
                    .sum()
            })
            .collect();
        let t_maps = t0.elapsed();
        let total: usize = by_stem.values().map(|e| e.1).sum();
        let unit_first: usize = by_stem.values().map(|e| e.2).sum();
        eprintln!(
            "diagonal sizes: {total} terms; {unit_first} with coefficient 1 on the first factor; {untwisted} in the free basis y ⊗ w"
        );
        eprintln!(
            "diagonal through classical degree {top}: {} generators, {bad} fail d Delta = Delta d, {total} terms in {t_diag:.1?}; contraction {} basis elements, {} echelon forms; Lin maps of {} generators: {} terms in {t_maps:.1?}",
            all.len(),
            dg.s.len(),
            dg.ech.len(),
            maps.len(),
            maps.iter().sum::<usize>()
        );
        eprintln!("by motivic stem 2t - s (generators, terms, generator pairs): {by_stem:?}");
        return Ok(());
    }

    // D from the formula.
    let index_of = |f: u32, r: R| -> Option<(i32, u16)> {
        let d = qdeg(f) + pdeg(r);
        if d > max_t {
            return None;
        }
        let p = PPart::from_slice(&unpack(r).iter().map(|&x| x as _).collect::<Vec<_>>());
        let i = c.eng.index_of(d, &Dual(Monomial::new(f, p)))?;
        Some((d, i as u16))
    };
    let op_weight = |d: i32, i: u16| c.eng.basis_element(d, i as usize).bidegree().1.abs();
    let negative = std::sync::atomic::AtomicUsize::new(0);
    // For each classical generator x, the terms of all paths from it: (operation, b2, l, y, a_y),
    // standing for Q^F P(b1) (y (x) chi(P(b2)) (gamma_K gamma_l)), cancelled across paths.
    type Ex = (u16, R, L, (i32, u32), i32);
    let expand = |(a, x): (i32, (i32, u32))| -> Vec<Ex> {
        let mut out: Vec<Ex> = Vec::new();
        let mut stack: Vec<((i32, u32), i32, Vec<R>)> = vec![(x, a, vec![])];
        while let Some((y, ay, bs)) = stack.pop() {
            if !bs.is_empty() {
                PATHS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let m = c.mu(&bs);
                APPLIED.fetch_add(m.len(), std::sync::atomic::Ordering::Relaxed);
                for &((f, l), beta) in m.iter() {
                    for &(b1, b2) in c.splits(beta).iter() {
                        if let Some((_, oi)) = index_of(f, b1) {
                            out.push((oi, b2, l, y, ay));
                        }
                    }
                }
            }
            if ay == 0 {
                continue;
            }
            for (r, y2) in bb.terms(ay, y.0, y.1) {
                let mut bs2 = bs.clone();
                bs2.push(r);
                stack.push((y2, ay - 1, bs2));
            }
        }
        normalize(out)
    };
    {
        // Classical d^2 = 0, as products in B summed over the middle generator.
        let (mut checked, mut bad, mut bad_rev) = (0, 0, 0);
        let mut xs: Vec<X> = lean.gens.iter().map(|g| (g.0, g.1)).collect();
        xs.sort_unstable();
        xs.dedup();
        for &(a, z) in xs.iter().filter(|x| x.0 >= 2) {
            let (mut sum, mut rev): (Vec<((i32, u32), R)>, Vec<((i32, u32), R)>) = (vec![], vec![]);
            for (b1, y) in bb.terms(a, z.0, z.1) {
                for (b2, y2) in bb.terms(a - 1, y.0, y.1) {
                    sum.extend(c.bmul(b1, b2).iter().map(|&p| (y2, p)));
                    rev.extend(c.bmul(b2, b1).iter().map(|&p| (y2, p)));
                }
            }
            checked += 1;
            bad += usize::from(!normalize(sum).is_empty());
            bad_rev += usize::from(!normalize(rev).is_empty());
        }
        eprintln!(
            "classical d^2 by B products: {checked} generators, {bad} nonzero; other order {bad_rev}"
        );
    }
    let memo: Map<X, Sums> = Map::default();
    let expand_sums = |(a, x): X| -> Vec<Ex> {
        let mut out: Vec<Ex> = Vec::new();
        for (n, level) in sums(&c, &bb, &memo, (a, x)).iter().enumerate() {
            let ay = a - 1 - n as i32;
            for (y, op) in level {
                for &((f, l), beta) in op.iter() {
                    for &(b1, b2) in c.splits(beta).iter() {
                        if let Some((_, oi)) = index_of(f, b1) {
                            out.push((oi, b2, l, *y, ay));
                        }
                    }
                }
            }
        }
        normalize(out)
    };
    let weights: Vec<i32> = lean.gens.iter().map(gen_weight).collect();
    let index = CellIndex::new(&lean.gens);
    eprintln!(
        "cell index: {} cells, dense table {}",
        lean.gens.len(),
        index.dense.len()
    );
    let op_weights: Vec<Vec<i32>> = (0..=max_t)
        .map(|d| {
            (0..c.eng.dimension(d))
                .map(|i| op_weight(d, i as u16))
                .collect()
        })
        .collect();
    // Tags the entries of the per-thread action tables with the task that filled them, across
    // every build.
    let stamp = std::sync::atomic::AtomicU32::new(1);
    // The operations of each classical generator, grouped by what a cell does with them, and
    // the number of distinct (b2, l).
    let prepare = || -> (FxHashMap<X, Ops>, usize) {
        let mut xs: Vec<(i32, (i32, u32))> = lean.gens.iter().map(|g| (g.0, g.1)).collect();
        xs.sort_unstable();
        xs.dedup();
        let expanded: FxHashMap<(i32, (i32, u32)), Vec<Ex>> = if std::env::var("BYTUPLE").is_ok() {
            xs.into_maybe_par_iter().map(|x| (x, expand(x))).collect()
        } else {
            // Lowest filtration first, so that the sums below are there.
            let mut by_a: BTreeMap<i32, Vec<X>> = BTreeMap::new();
            for &x in &xs {
                by_a.entry(x.0).or_default().push(x);
            }
            let t = Instant::now();
            // One filtration at a time: the sums of a generator read only those below it, which
            // are then all there, so no two threads build the same one.
            for v in by_a.values() {
                v.as_slice()
                    .into_maybe_par_iter()
                    .with_max_len(1)
                    .for_each(|&x| {
                        sums(&c, &bb, &memo, x);
                    });
            }
            eprintln!("  sums {:.2?}", t.elapsed());
            {
                let mut log = SUMS_LOG.lock().unwrap();
                log.sort_unstable_by(|p, q| q.0.cmp(&p.0));
                let total: std::time::Duration = log.iter().map(|e| e.0).sum();
                let serial: std::time::Duration = log.iter().map(|e| e.1).sum();
                eprintln!(
                    "  sums: {} generators, summed time {total:.2?}, of it reducing {serial:.2?}",
                    log.len()
                );
                let mut seen = rustc_hash::FxHashSet::default();
                let terms: usize = log.iter().filter(|e| seen.insert(e.2)).map(|e| e.3).sum();
                eprintln!("  sums: {terms} terms over distinct generators");
                let mut by_n: Vec<usize> = Vec::new();
                for e in memo.iter() {
                    for (n, level) in e.value().iter().enumerate() {
                        if by_n.len() <= n {
                            by_n.resize(n + 1, 0);
                        }
                        by_n[n] += level.iter().map(|(_, o)| o.len()).sum::<usize>();
                    }
                }
                eprintln!("  sums by N (from 1): {by_n:?}");
                for e in log.iter().take(6) {
                    eprintln!(
                        "    {:.2?} (reducing {:.2?}) {:?} {} terms",
                        e.0, e.1, e.2, e.3
                    );
                }
                log.clear();
            }
            // STARTS_DUMP=<file>: the terms with no Q_i of the sums over paths that end in
            // filtration zero, and stop.
            if let Ok(path) = std::env::var("STARTS_DUMP") {
                let mut lines: Vec<String> = Vec::new();
                for e in memo.iter() {
                    let (a, z) = *e.key();
                    let Some(level) = e.value().get(a as usize - 1).filter(|_| a > 0) else {
                        continue;
                    };
                    for (y, op) in level {
                        for &((f, l), r) in op.iter().filter(|t| t.0.0 == 0) {
                            let _ = f;
                            lines.push(format!("{a} {z:?} {y:?} {l:?} {:?}", unpack(r)));
                        }
                    }
                }
                lines.sort_unstable();
                std::fs::write(&path, lines.join("\n") + "\n").expect("written");
                eprintln!("starts: {} terms", lines.len());
                std::process::exit(0);
            }
            let t = Instant::now();
            let out: FxHashMap<X, Vec<Ex>> = xs
                .into_maybe_par_iter()
                .map(|x| (x, expand_sums(x)))
                .collect();
            eprintln!("  expand {:.2?}", t.elapsed());
            if std::env::var("COMPARE").is_ok() {
                // By path length and end, the tuples summed over paths against the sums.
                let mut first_bad: Option<(X, usize, usize, usize)> = None;
                let mut keys: Vec<X> = out.keys().copied().collect();
                keys.sort_unstable();
                for &(a, z) in &keys {
                    let mut by_paths: Vec<(usize, (i32, u32), (Km, R))> = Vec::new();
                    let mut stack: Vec<((i32, u32), i32, Vec<R>)> = vec![(z, a, vec![])];
                    while let Some((y, ay, bs)) = stack.pop() {
                        if !bs.is_empty() {
                            by_paths.extend(c.mu(&bs).iter().map(|&t| (bs.len(), y, t)));
                        }
                        if ay > 0 {
                            for (r, y2) in bb.terms(ay, y.0, y.1) {
                                let mut b2 = bs.clone();
                                b2.push(r);
                                stack.push((y2, ay - 1, b2));
                            }
                        }
                    }
                    let by_paths = normalize(by_paths);
                    let s = sums(&c, &bb, &memo, (a, z));
                    let mut by_sums: Vec<(usize, (i32, u32), (Km, R))> = Vec::new();
                    for (n, level) in s.iter().enumerate() {
                        for (y, op) in level {
                            by_sums.extend(op.iter().map(|&t| (n + 1, *y, t)));
                        }
                    }
                    let by_sums = normalize(by_sums);
                    if by_paths != by_sums && (a, z) == (3, (12, 0)) {
                        let only_p: Vec<_> =
                            by_paths.iter().filter(|t| !by_sums.contains(t)).collect();
                        let only_s: Vec<_> =
                            by_sums.iter().filter(|t| !by_paths.contains(t)).collect();
                        let show = |v: &[&(usize, (i32, u32), (Km, R))]| -> Vec<String> {
                            v.iter()
                                .map(|(n, y, ((f, l), r))| {
                                    format!("N{n} y{y:?} Q{f:b} L{:?} R{:?}", &l[..4], unpack(*r))
                                })
                                .collect()
                        };
                        eprintln!(
                            "only by paths: {:?}\nonly by sums: {:?}",
                            show(&only_p),
                            show(&only_s)
                        );
                        eprintln!(
                            "dx = {:?}",
                            bb.terms(a, z.0, z.1)
                                .iter()
                                .map(|(r, y)| (unpack(*r), *y))
                                .collect::<Vec<_>>()
                        );
                        for (r, y) in bb.terms(a, z.0, z.1) {
                            eprintln!(
                                "  d{y:?} = {:?}",
                                bb.terms(a - 1, y.0, y.1)
                                    .iter()
                                    .map(|(r, y)| (unpack(*r), *y))
                                    .collect::<Vec<_>>()
                            );
                            let _ = r;
                        }
                    }
                    if by_paths != by_sums {
                        let n_bad = (1..=a as usize)
                            .find(|&n| {
                                by_paths.iter().filter(|t| t.0 == n).collect::<Vec<_>>()
                                    != by_sums.iter().filter(|t| t.0 == n).collect::<Vec<_>>()
                            })
                            .unwrap();
                        if first_bad.is_none_or(|f| (a, n_bad) < (f.0.0, f.1)) {
                            first_bad = Some(((a, z), n_bad, by_paths.len(), by_sums.len()));
                        }
                    }
                }
                eprintln!("first generator whose sums differ, and the path length: {first_bad:?}");
                let differ = out.iter().filter(|(x, v)| **v != expand(**x)).count();
                eprintln!(
                    "sums against tuples: {differ} of {} generators differ",
                    out.len()
                );
            }
            out
        };
        // By (b2, l, y, a_y), the operations: what a cell does with them is shared.
        let t = Instant::now();
        let mut grouped: FxHashMap<X, Ops> = expanded
            .into_maybe_par_iter()
            .map(|(x, mut v)| {
                v.sort_unstable_by_key(|&(oi, b2, l, y, ay)| (b2, l, y, ay, oi));
                let mut ops = Ops::default();
                for op in v.chunk_by(|p, q| (p.1, p.2) == (q.1, q.2)) {
                    for run in op.chunk_by(|p, q| (p.3, p.4) == (q.3, q.4)) {
                        let Some(&y) = index.ys.get(&(run[0].4, run[0].3)) else {
                            continue;
                        };
                        ops.ois.extend(run.iter().map(|t| t.0));
                        ops.targets.push((y, ops.ois.len() as u32));
                    }
                    if ops.groups.last().map_or(0, |g| g.2) < ops.targets.len() as u32 {
                        ops.groups
                            .push((op[0].1, op[0].2, ops.targets.len() as u32));
                    }
                }
                (x, ops)
            })
            .collect();
        // Each (b2, l) by number, for the tables of the action below.
        let mut op_number: FxHashMap<(R, L), u32> = FxHashMap::default();
        for ops in grouped.values_mut() {
            ops.numbers = ops
                .groups
                .iter()
                .map(|&(b2, l, _)| {
                    let n = op_number.len() as u32;
                    *op_number.entry((b2, l)).or_insert(n)
                })
                .collect();
        }
        let n_ops = op_number.len();
        eprintln!(
            "  group {:.2?}, {} groups",
            t.elapsed(),
            grouped.values().map(|o| o.groups.len()).sum::<usize>()
        );
        (grouped, n_ops)
    };
    // D on the generators `gens`, by the formula, from what `prepare` gives.
    let cells = |grouped: &FxHashMap<X, Ops>,
                 n_ops: usize,
                 gens: &[usize]|
     -> Vec<(usize, Vec<(u32, u16, u8)>)> {
        let t = Instant::now();
        // The cells of each gamma_K together, so that the action on gamma_K gamma_l is shared
        // by every generator and stays in a small table.
        let mut by_k: FxHashMap<L, Vec<usize>> = FxHashMap::default();
        for &gi in gens {
            by_k.entry(lean.gens[gi].2).or_default().push(gi);
        }
        // Tasks of at most a share of the cells each, so that a few large gamma_K (all of them
        // gamma_0 for the generators with K = 0) still spread over the threads.
        let share = gens
            .len()
            .div_ceil(4 * maybe_rayon::current_num_threads())
            .max(1);
        let mut tasks: Vec<(L, Vec<usize>)> = (by_k.into_iter())
            .flat_map(|(k, v)| v.chunks(share).map(|c| (k, c.to_vec())).collect::<Vec<_>>())
            .collect();
        // The largest first, for the balance.
        tasks.sort_unstable_by_key(|(_, v)| std::cmp::Reverse(v.len()));
        let done: Vec<Vec<(usize, Vec<(u32, u16, u8)>)>> = tasks
            .into_maybe_par_iter()
            .with_max_len(1)
            .map(|(k, cells)| {
                // By the number of (b2, l), the numbered K' in chi(P(b2)) gamma_K gamma_l, valid
                // for the entries with this task's stamp.
                let _span = tracing::trace_span!("cells", n = cells.len()).entered();
                let task = stamp.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let mut table = ACT_TABLE.take();
                if table.0.len() < n_ops {
                    table.0.resize(n_ops, (0, 0, 0));
                }
                let (slots, pool) = &mut table;
                pool.clear();
                let mut terms: Vec<u64> = Vec::new();
                let n_cells = cells.len();
                let (mut n_find, mut n_hit, mut n_raw) = (0usize, 0usize, 0usize);
                let (mut n_groups, mut n_targets) = (0usize, 0usize);
                let r: Vec<(usize, Vec<(u32, u16, u8)>)> = cells
                    .into_iter()
                    .map(|gi| {
                        let g = lean.gens[gi];
                        terms.clear();
                        let ops = &grouped[&(g.0, g.1)];
                        let mut t0 = 0;
                        for (&(b2, l, t1), &number) in ops.groups.iter().zip(&ops.numbers) {
                            let targets = &ops.targets[t0 as usize..t1 as usize];
                            let o0 = if t0 == 0 {
                                0
                            } else {
                                ops.targets[t0 as usize - 1].1
                            };
                            t0 = t1;
                            n_groups += 1;
                            n_targets += targets.len();
                            let slot = &mut slots[number as usize];
                            if slot.0 != task {
                                let start = pool.len() as u32;
                                if let Some((_, kl)) = kmul(&(0, k), &(0, l)) {
                                    if b2 == 0 {
                                        pool.extend(index.ids.get(&kl).copied());
                                    } else {
                                        let v = source.act(b2, kl);
                                        pool.extend(
                                            v.iter().filter_map(|k2| index.ids.get(k2).copied()),
                                        );
                                    }
                                }
                                *slot = (task, start, pool.len() as u32);
                            }
                            let (_, a0, a1) = *slot;
                            if a0 == a1 {
                                continue;
                            }
                            let ids = &pool[a0 as usize..a1 as usize];
                            let mut o = o0;
                            for &(y, o1) in targets {
                                let ois = &ops.ois[o as usize..o1 as usize];
                                o = o1;
                                for &id in ids.iter() {
                                    n_find += 1;
                                    if let Some(j) = index.find(y, id) {
                                        n_hit += 1;
                                        n_raw += ois.len();
                                        let j = (j as u64) << 16;
                                        terms.extend(ois.iter().map(|&oi| j | oi as u64));
                                    }
                                }
                            }
                        }
                        let (dg, wg) = (lean.deg[gi], weights[gi]);
                        terms.sort_unstable();
                        let mut out: Vec<(u32, u16, u8)> = Vec::new();
                        for run in terms.chunk_by(|a, b| a == b) {
                            if run.len() % 2 == 0 {
                                continue;
                            }
                            let (j, oi) = ((run[0] >> 16) as u32, run[0] as u16);
                            let od = dg - lean.deg[j as usize];
                            let e = wg - weights[j as usize] - op_weights[od as usize][oi as usize];
                            if e < 0 {
                                negative.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                continue;
                            }
                            out.push((j, oi, e as u8));
                        }
                        (gi, out)
                    })
                    .collect();
                ACT_TABLE.set(table);
                VISITS.fetch_add(n_cells, std::sync::atomic::Ordering::Relaxed);
                LOOKUPS.fetch_add(n_find, std::sync::atomic::Ordering::Relaxed);
                RAW.fetch_add(
                    n_raw * 1000 + 0 * n_hit,
                    std::sync::atomic::Ordering::Relaxed,
                );
                HITS.fetch_add(n_hit, std::sync::atomic::Ordering::Relaxed);
                GROUPS.fetch_add(n_groups, std::sync::atomic::Ordering::Relaxed);
                TARGETS.fetch_add(n_targets, std::sync::atomic::Ordering::Relaxed);
                r
            })
            .collect();
        let mut done: Vec<(usize, Vec<(u32, u16, u8)>)> = done.into_iter().flatten().collect();
        done.sort_unstable_by_key(|e| e.0);
        eprintln!(
            "  act cache (misses since clear, clears): {:?}",
            source.act_stats()
        );
        let ld =
            |a: &std::sync::atomic::AtomicUsize| a.swap(0, std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "  cells {:.2?}: group visits {}, act calls {}, id lookups {}, raw terms {}",
            t.elapsed(),
            ld(&VISITS),
            ld(&ACTS),
            ld(&LOOKUPS),
            ld(&RAW) / 1000
        );
        eprintln!(
            "  groups visited {}, targets visited {}",
            ld(&GROUPS),
            ld(&TARGETS)
        );
        eprintln!("  finds that hit a cell: {}", ld(&HITS));
        done
    };
    // D on every generator.
    let build = || -> Vec<Vec<Vec<(u32, u16, u8)>>> {
        let (grouped, n_ops) = prepare();
        let all: Vec<usize> = (0..lean.gens.len()).collect();
        let mut out: Vec<Vec<Vec<(u32, u16, u8)>>> = vec![Vec::new(); lean.gens.len()];
        for (gi, v) in cells(&grouped, n_ops, &all) {
            out[gi] = vec![v];
        }
        out
    };
    // TWISTED=<file>: D by the formula on the generators with K = 0 only; the constant terms
    // and the rest of D by linearity over the divided powers; the algebra generators and their
    // products by every class, by twisted chain maps, written as `twisted_products` with `TABLE`
    // writes them, the generators in <file>.generators; and stop. Run with NOREF=1.
    if let Ok(out) = std::env::var("TWISTED") {
        let (grouped, n_ops) = prepare();
        let n = lean.gens.len();
        let plain: Vec<usize> = (0..n)
            .filter(|&g| lean.gens[g].2.iter().all(|&e| e == 0))
            .collect();
        let mut d: Vec<Vec<Vec<(u32, u16, u8)>>> = vec![Vec::new(); n];
        let mut terms = 0usize;
        for (gi, v) in cells(&grouped, n_ops, &plain) {
            terms += v.len();
            d[gi] = vec![v];
        }
        drop(grouped);
        eprintln!(
            "D on the {} generators with K = 0 of {n}: {terms} terms, {:.1?}",
            plain.len(),
            start.elapsed()
        );
        let base = LeanLift {
            gens: lean.gens.clone(),
            id: lean.id.clone(),
            deg: lean.deg.clone(),
            d,
            d0: lean.d0.clone(),
        };
        // CONE_PROBE=<file of `n s` lines>: the generators with K = 0 that a chain map must be
        // known on to be read on the cells of those stems and filtrations, against all of them.
        if let Ok(path) = std::env::var("CONE_PROBE") {
            cone_probe(&base, &plain, &std::fs::read_to_string(path)?, max_n);
            return Ok(());
        }
        let gl = ext::motivic_twisted::GammaLinear::new(&base, &source, max_t);
        // E1_RING=<out>: the ring on the E_1 page of this D, with no delta or Ext of K~.
        if std::env::var("E1_RING").is_ok() {
            let skeleton = ext::motivic_sphere::skeleton(lean.gens.clone());
            let probe: Vec<u32> = plain.iter().map(|&g| g as u32).collect();
            let k = Ktilde::lazy(skeleton, gl, max_t, box_n - 2, &probe);
            // E1_KOSZUL=1: the homotopy through the Koszul contraction and the classical σ.
            let k = if std::env::var("E1_KOSZUL").is_ok() {
                k.with_koszul()
            } else {
                k
            };
            return e1_products(&k, None, max_n);
        }
        let all: Vec<u32> = (0..n as u32).collect();
        let delta = gl.delta(&all);
        eprintln!("delta: {} terms, {:.1?}", delta.len(), start.elapsed());
        if std::env::var("DELTA_STATS").is_ok() {
            // By power of tau: entries keeping K, keeping |K| only, and changing |K|.
            let mut by_e: BTreeMap<u8, [usize; 3]> = BTreeMap::new();
            for &(g, j, e) in &delta {
                let (kg, kj) = (&lean.gens[g as usize].2, &lean.gens[j as usize].2);
                let len = |k: &L| k.iter().map(|&x| x as u32).sum::<u32>();
                let slot = if kg == kj {
                    0
                } else if len(kg) == len(kj) {
                    1
                } else {
                    2
                };
                by_e.entry(e).or_default()[slot] += 1;
            }
            for (e, c) in by_e {
                eprintln!(
                    "DELTA tau^{e}: same K {}, same |K| other K {}, |K| changed {}",
                    c[0], c[1], c[2]
                );
            }
        }
        let skeleton = ext::motivic_sphere::skeleton(lean.gens.clone());
        let ext = TauExt::with_delta(&skeleton, delta.clone(), max_h);
        eprintln!(
            "Ext: {} generators, {:.1?}",
            ext.classes.len(),
            start.elapsed()
        );
        let probe: Vec<u32> = plain.iter().map(|&g| g as u32).collect();
        // MODEL=1 too: the minimal model on the lazy complex, D read only where it is needed.
        if std::env::var("MODEL").is_ok() {
            let gl = match std::env::var("MODEL_TRUNC") {
                Ok(t) if std::env::var("MODEL_TRUNC_CHECK").is_err() => {
                    gl.with_max_coefficient(t.parse()?)
                }
                _ => gl,
            };
            let k = Ktilde::lazy(skeleton, gl, max_t, box_n - 2, &probe);
            return model_report(&k, &delta, &ext, (max_n, max_h, max_t));
        }
        let k = Ktilde::lazy(skeleton, gl, max_t, box_n - 2, &probe).with_koszul();
        let mut tw = ext::motivic_twisted::Twisted::new(&k, &source);
        tw.solve = ext::motivic_twisted::Solve::Homotopy;
        // TWISTED_MAX_NY: every product with the smaller-stem factor of stem at most this instead.
        let rows = match std::env::var("TWISTED_MAX_NY") {
            Ok(v) => {
                let max_ny = v.parse().expect("TWISTED_MAX_NY");
                ext::motivic_twisted::product_table(&tw, &ext, max_n - 2, max_ny, max_h)
            }
            Err(_) => {
                let (generators, rows) =
                    ext::motivic_twisted::generator_rows(&tw, &ext, max_n - 2, max_h);
                let mut f =
                    std::io::BufWriter::new(std::fs::File::create(format!("{out}.generators"))?);
                for g in &generators {
                    std::io::Write::write_fmt(&mut f, format_args!("{g}\n"))?;
                }
                eprintln!("{} generators", generators.len());
                rows
            }
        };
        let mut f = std::io::BufWriter::new(std::fs::File::create(&out)?);
        ext::motivic_twisted::write_table(&rows, &mut f)?;
        let mut classes = std::io::BufWriter::new(std::fs::File::create(format!("{out}.classes"))?);
        ext::motivic_twisted::write_classes(&ext, &mut classes)?;
        let bad = rows.iter().filter(|r| r.2.is_none()).count();
        eprintln!(
            "{} products, {bad} not cocycles; D computed on {} of {n} generators; total {:.1?}",
            rows.len(),
            k.computed(),
            start.elapsed()
        );
        // TWISTED_CHECK=<stride>: also the products of every stride-th class by box chain maps
        // on the whole formula lift, against the table.
        if let Ok(stride) = std::env::var("TWISTED_CHECK") {
            let stride: usize = stride.parse()?;
            let mut d = build();
            for &g in &plain {
                // the formula's D on these is the one the table read
                d[g] = base.d[g].clone();
            }
            let formula = LeanLift {
                gens: lean.gens.clone(),
                id: lean.id.clone(),
                deg: lean.deg.clone(),
                d,
                d0: lean.d0.clone(),
            };
            let kb = Ktilde::new(&formula, max_t, box_n - 2);
            let mut ys: Vec<u32> = rows.iter().map(|r| r.0).collect();
            ys.dedup();
            let ys: Vec<u32> = ys.into_iter().step_by(stride.max(1)).collect();
            let (agree, differ): (usize, usize) = ys
                .into_maybe_par_iter()
                .map(|yi| {
                    let y = &ext.classes[yi as usize];
                    let mut map = kb.chain_map(&y.rep, (y.h, y.t, y.w));
                    kb.extend(&mut map, (max_n - y.n(), max_h - y.h));
                    let (mut a, mut b) = (0, 0);
                    for r in rows.iter().filter(|r| r.0 == yi && r.2.is_some()) {
                        let x = &ext.classes[r.1 as usize];
                        let direct = kb.product(&map, &x.rep, x.h, x.t);
                        let sorted = |p: Option<Vec<(u32, u32)>>| {
                            p.map(|mut p| {
                                p.sort_unstable();
                                p
                            })
                        };
                        if sorted(ext.classify(&direct, y.w + x.w)) == sorted(r.2.clone()) {
                            a += 1;
                        } else {
                            b += 1;
                        }
                    }
                    (a, b)
                })
                .reduce(|| (0, 0), |p, q| (p.0 + q.0, p.1 + q.1));
            eprintln!(
                "box chain maps on the formula lift: {agree} products agree, {differ} differ"
            );
        }
        return Ok(());
    }
    // TAU_ONE=<file>: write the images at tau = 1 of the generators of Ext, as
    // `motivic_to_classical` does, and stop. The lift is never stored: one pass over its cells
    // keeps the terms Ext needs, and the comparison then has each level computed as it reaches it.
    if let Ok(out) = std::env::var("TAU_ONE") {
        let (grouped, n_ops) = prepare();
        let n = lean.gens.len();
        let mut delta = Vec::new();
        for start in (0..n).step_by(n.div_ceil(SAVE_CHUNKS)) {
            let range: Vec<usize> = (start..(start + n.div_ceil(SAVE_CHUNKS)).min(n)).collect();
            for (gi, v) in cells(&grouped, n_ops, &range) {
                delta.extend(
                    (v.iter())
                        .filter(|&&(g2, _, _)| lean.deg[g2 as usize] == lean.deg[gi])
                        .map(|&(g2, _, e)| (gi as u32, g2, e)),
                );
            }
        }
        delta.sort_unstable();
        let skeleton = ext::motivic_sphere::skeleton(lean.gens.clone());
        eprintln!("delta: {} terms, {:.1?}", delta.len(), start.elapsed());
        let ext = TauExt::with_delta(&skeleton, delta, max_h);
        eprintln!(
            "Ext: {} generators, {:.1?}",
            ext.classes.len(),
            start.elapsed()
        );
        let source = Computed {
            cells: |gens: &[usize]| cells(&grouped, n_ops, gens),
            d0: &lean.d0,
        };
        let mut k = Ktilde::paged(skeleton, source, max_t, box_n - 2).with_koszul();
        k.write_classical_images(&ext, &dir, max_n, Path::new(&out))?;
        eprintln!("total {:.1?}", start.elapsed());
        return Ok(());
    }
    // SAVE_LIFT=<file>: write the lift for `LOAD_LIFT` in the exports and stop, a range of
    // generators at a time, so that it is never held whole.
    if let Ok(path) = std::env::var("SAVE_LIFT") {
        let (grouped, n_ops) = prepare();
        let n = lean.gens.len();
        let mut w = ext::motivic_sphere::LiftWriter::create(Path::new(&path), &lean.gens)?;
        let mut terms = 0usize;
        for start in (0..n).step_by(n.div_ceil(SAVE_CHUNKS)) {
            let range: Vec<usize> = (start..(start + n.div_ceil(SAVE_CHUNKS)).min(n)).collect();
            for (gi, v) in cells(&grouped, n_ops, &range) {
                terms += v.len();
                w.push(&lean.d0[gi], &[v])?;
            }
        }
        w.finish()?;
        eprintln!(
            "formula: {terms} terms, {} with a negative power of tau; saved to {path}, {:.1?}",
            negative.load(std::sync::atomic::Ordering::Relaxed),
            start.elapsed()
        );
        return Ok(());
    }
    let t0 = Instant::now();
    let d = build();
    let first = t0.elapsed();
    let t1 = Instant::now();
    // ONCE=1: one build only, for memory.
    let d = if std::env::var("ONCE").is_ok() {
        d
    } else {
        drop(d);
        build()
    };
    eprintln!(
        "build with mu computed: {first:.1?}; again, all mu cached: {:.1?}",
        t1.elapsed()
    );
    let formula = LeanLift {
        gens: lean.gens.clone(),
        id: lean.id.clone(),
        deg: lean.deg.clone(),
        d,
        d0: lean.d0.clone(),
    };
    eprintln!(
        "formula: {} terms, {} with a negative power of tau, {} tuples cached, {:.1?}",
        formula.num_terms(),
        negative.load(std::sync::atomic::Ordering::Relaxed),
        c.mu.len(),
        start.elapsed()
    );
    eprintln!(
        "paths {}, mu terms applied {}",
        PATHS.load(std::sync::atomic::Ordering::Relaxed),
        APPLIED.load(std::sync::atomic::Ordering::Relaxed)
    );
    {
        let mut by_n: BTreeMap<usize, (usize, usize, usize)> = BTreeMap::new();
        for entry in c.mu.iter() {
            let (bs, op) = (entry.key(), entry.value());
            let e = by_n.entry(bs.len()).or_default();
            e.0 += 1;
            e.1 += usize::from(!op.is_empty());
            e.2 += op.iter().filter(|((f, _), _)| *f == 0).count();
        }
        eprintln!("mu_N by N: (tuples, nonzero, terms with no Q): {by_n:?}");
    }
    // CHAIN=1: transfer classical chain maps by the path-summed recursion and check D F = F D.
    if std::env::var("CHAIN").is_ok() {
        let classes: Vec<(i32, i32, u32)> = std::env::var("CLASSES")
            .unwrap_or_else(|_| "1,1,0;1,2,0;1,4,0;2,4,0;3,11,0".into())
            .split(';')
            .map(|c| {
                let v: Vec<i32> = c.split(',').map(|x| x.trim().parse().unwrap()).collect();
                (v[0], v[1], v[2] as u32)
            })
            .collect();
        let cl_max_t = |a: i32| max_t.min((box_n + a) / 2 + 2);
        let k = Ktilde::new(&formula, max_t, box_n - 2);
        let ext = TauExt::new(&formula, max_h);
        for (sf, tf, xi) in classes {
            let t = Instant::now();
            let f = classical_chain_map(&c, &bb, (sf, tf, xi), max_h + 1, cl_max_t);
            let t_cl = t.elapsed();
            // d f = f d classically, on the generators where f is defined.
            let (mut cl_checked, mut cl_bad, mut cl_missing) = (0, 0, 0);
            for (&(a, x), fx) in &f {
                if a == sf {
                    continue;
                }
                let mut lhs: Vec<(R, (i32, u32))> = Vec::new();
                for &(r, y) in fx {
                    for (s2, z) in bb.terms(a - sf, y.0, y.1) {
                        lhs.extend(c.bmul(r, s2).iter().map(|&p| (p, z)));
                    }
                }
                let mut rhs: Vec<(R, (i32, u32))> = Vec::new();
                for (r, z) in bb.terms(a, x.0, x.1) {
                    match f.get(&(a - 1, z)) {
                        Some(fz) => {
                            for &(s2, y) in fz {
                                rhs.extend(c.bmul(r, s2).iter().map(|&p| (p, y)));
                            }
                        }
                        None => cl_missing += usize::from(z.0 >= tf && a - 1 >= sf),
                    }
                }
                cl_checked += 1;
                cl_bad += usize::from(normalize(lhs) != normalize(rhs));
            }
            eprintln!(
                "  classical d f = f d on {cl_checked}, {cl_bad} fail; targets without f {cl_missing}"
            );
            let t = Instant::now();
            let g = transfer(&c, &bb, &memo, &f, sf, max_h + 1, cl_max_t);
            let n_terms: usize = g.values().flatten().flatten().map(|(_, o)| o.len()).sum();
            let max_n_level = g.values().map(|v| v.len()).max().unwrap_or(0);
            let t_g = t.elapsed();
            // F on every cell above the class.
            let Some(&x0) = lean.id.get(&(sf, (tf, xi), L::default())) else {
                eprintln!("chain map ({sf}, {tf}, {xi}): the class is outside the box");
                continue;
            };
            let (deg_f, w_f) = (lean.deg[x0 as usize], gen_weight(&lean.gens[x0 as usize]));
            let mut levels: Vec<FxHashMap<u32, Vec<motivic_products::Cell>>> = Vec::new();
            let (mut neg, mut wrong_degree) = (0usize, 0usize);
            for (gi, cell) in lean.gens.iter().enumerate() {
                let (a, x, kk) = *cell;
                if a < sf {
                    continue;
                }
                let Some(gx) = g.get(&(a, x)) else { continue };
                let mut terms: Vec<(u32, u16)> = Vec::new();
                for (n, level) in gx.iter().enumerate() {
                    let ay = a - sf - n as i32;
                    for (y, op) in level {
                        for &((fq, l), beta) in op.iter() {
                            for &(b1, b2) in c.splits(beta).iter() {
                                let Some((od, oi)) = index_of(fq, b1) else {
                                    continue;
                                };
                                let Some((_, kl)) = kmul(&(0, kk), &(0, l)) else {
                                    continue;
                                };
                                let ks: Vec<L> = if b2 == 0 {
                                    vec![kl]
                                } else {
                                    source.act(b2, kl).to_vec()
                                };
                                for k2 in ks {
                                    if let Some(&j) = lean.id.get(&(ay, *y, k2)) {
                                        if lean.deg[gi] - deg_f - lean.deg[j as usize] != od {
                                            wrong_degree += 1;
                                        }
                                        let e = gen_weight(cell)
                                            - w_f
                                            - op_weight(od, oi)
                                            - gen_weight(&lean.gens[j as usize]);
                                        if e < 0 {
                                            neg += 1;
                                        }
                                        terms.push((j, oi));
                                    }
                                }
                            }
                        }
                    }
                }
                let terms = normalize(terms);
                if terms.is_empty() {
                    continue;
                }
                let i = (k.level[gi] - sf) as usize;
                if levels.len() <= i {
                    levels.resize_with(i + 1, Default::default);
                }
                levels[i].insert(
                    gi as u32,
                    terms.iter().map(|&(j, oi)| (j, oi as u32)).collect(),
                );
            }
            let cm = motivic_products::ChainMap::from_levels((sf, deg_f, w_f), levels);
            let by_cut: Vec<(i32, usize, usize)> = (0..=12)
                .step_by(2)
                .map(|cut| {
                    let (c, b) = k.check_chain_map(&cm, max_n - cut);
                    (max_n - cut, c, b)
                })
                .collect();
            eprintln!("  (stem bound, checked, fail): {by_cut:?}");
            let (checked, bad) = k.check_chain_map(&cm, max_n);
            eprintln!(
                "chain map of ({sf}, {tf}, {xi}): classical {} generators in {t_cl:.1?}; G {n_terms} terms, levels up to {max_n_level}, in {t_g:.1?}; negative tau {neg}, wrong degree {wrong_degree}; D F = F D on {checked} cells, {bad} fail",
                f.len()
            );
            // Products with every class in range, by F and by the solved chain map of the same
            // cocycle, read in Ext.
            let stem_f = deg_f - sf;
            let Some(bottom) = ext.classify(&[x0], w_f) else {
                eprintln!("  the cell is not a cocycle");
                continue;
            };
            let partners: Vec<usize> = (0..ext.classes.len())
                .filter(|&a| {
                    let ca = &ext.classes[a];
                    ca.n() + stem_f <= k.max_stem.min(max_n) && ca.h + sf <= max_h
                })
                .collect();
            let depth = partners
                .iter()
                .map(|&a| ext.classes[a].h)
                .max()
                .unwrap_or(0);
            let reach = partners
                .iter()
                .map(|&a| ext.classes[a].n())
                .max()
                .unwrap_or(0);
            let t = Instant::now();
            let mut solved = k.chain_map(&[x0], (sf, deg_f, w_f));
            k.extend(&mut solved, (reach, depth));
            let t_solved = t.elapsed();
            let (mut same, mut differ, mut nonzero, mut unread) = (0, 0, 0, 0);
            for &a in &partners {
                let ca = &ext.classes[a];
                let by_f = ext.classify(&k.product(&cm, &ca.rep, ca.h, ca.t), ca.w + w_f);
                let by_solved = ext.classify(&k.product(&solved, &ca.rep, ca.h, ca.t), ca.w + w_f);
                match (by_f, by_solved) {
                    (Some(p), Some(q)) if p == q => {
                        same += 1;
                        nonzero += usize::from(!p.is_empty());
                    }
                    (Some(_), Some(_)) => differ += 1,
                    _ => unread += 1,
                }
            }
            eprintln!(
                "  products with {} classes: {same} agree ({nonzero} nonzero), {differ} differ, {unread} unread; the class is {bottom:?}; solved map in {t_solved:.1?}",
                partners.len()
            );
        }
    }
    // MODEL=1: the minimal model by the perturbation lemma, on the full formula; see
    // `model_report`.
    if std::env::var("MODEL").is_ok() {
        let k = Ktilde::new(&formula, max_t, box_n - 2);
        let ext = TauExt::new(&formula, max_h);
        return model_report(&k, &formula.delta(), &ext, (max_n, max_h, max_t));
    }
    // MINIMAL=1: the size of the minimal resolution reached by cancelling the unit entries of
    // D (coefficient 1 in degree 0, no tau), against the cells and the classes.
    if std::env::var("MINIMAL").is_ok() {
        let k = Ktilde::new(&formula, max_t, box_n - 2);
        // By (level, degree, weight) of the source, the unit entries as (source, target).
        let mut blocks: FxHashMap<(i32, i32, i32), Vec<(u32, u32)>> = FxHashMap::default();
        let mut in_range = 0usize;
        let mut by_stem: BTreeMap<i32, (usize, usize)> = BTreeMap::new();
        for g in 0..formula.gens.len() {
            let (d, h) = (formula.deg[g], k.level[g]);
            if d - h > max_n {
                continue;
            }
            in_range += 1;
            by_stem.entry(d - h).or_default().0 += 1;
            for &(j, c, e) in formula.d[g].iter().flatten().chain(&formula.d0[g]) {
                if formula.deg[j as usize] == d && c == 0 && e == 0 {
                    blocks
                        .entry((h, d, k.weight[g]))
                        .or_default()
                        .push((g as u32, j));
                }
            }
        }
        let mut rank_by_stem: BTreeMap<i32, usize> = BTreeMap::new();
        for ((h, d, _), entries) in &blocks {
            // Rank over F_2 of the unit part of this block.
            let mut cols: FxHashMap<u32, Vec<u64>> = FxHashMap::default();
            let mut rows: FxHashMap<u32, usize> = FxHashMap::default();
            for &(g, j) in entries {
                let n = rows.len();
                let r = *rows.entry(j).or_insert(n);
                flip(cols.entry(g).or_default(), r);
            }
            let mut pivots: Vec<(usize, Vec<u64>)> = Vec::new();
            let mut rank = 0;
            for (_, mut v) in cols {
                for (p, pv) in &pivots {
                    if bit(&v, *p) {
                        xor(&mut v, pv);
                    }
                }
                if let Some(p) = (0..v.len() * 64).find(|&i| bit(&v, i)) {
                    pivots.push((p, v));
                    rank += 1;
                }
            }
            // The cancelled pair: a source in stem d - h and a target in stem d - h + 1.
            *rank_by_stem.entry(d - h).or_default() += rank;
            *rank_by_stem.entry(-(d - h + 1) - 1000).or_default() += rank;
        }
        let mut total_min = 0i64;
        let mut rows_out = Vec::new();
        for (&n, &(cells, _)) in &by_stem {
            let r_src = rank_by_stem.get(&n).copied().unwrap_or(0);
            let r_tgt = rank_by_stem.get(&(-n - 1000)).copied().unwrap_or(0);
            let min = cells as i64 - r_src as i64 - r_tgt as i64;
            total_min += min;
            if n % 10 == 0 || n == max_n {
                rows_out.push((n, cells, min));
            }
        }
        let ext = TauExt::new(&formula, max_h);
        let classes = ext.classes.iter().filter(|c| c.n() <= max_n).count();
        eprintln!(
            "minimal: {in_range} cells through stem {max_n}, minimal resolution {total_min} generators, Ext {classes} F_2[tau] generators; by stem (stem, cells, minimal): {rows_out:?}"
        );
    }
    // COCYCLE=1: chain maps of classes by the composite homotopy (section 2), checked and
    // compared with the solved chain maps on products.
    if std::env::var("COCYCLE").is_ok() {
        let cl_max_t = |a: i32| max_t.min((box_n + a) / 2 + 2);
        let k = Ktilde::new(&formula, max_t, box_n - 2);
        let ext = TauExt::new(&formula, max_h);
        let lifter = Lifter {
            k: &k,
            c: &c,
            bb: &bb,
            cl_max_t: &cl_max_t,
            conv: Default::default(),
            ech: Default::default(),
        };
        let max_class_n: i32 = std::env::var("CLASS_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        let tests: Vec<usize> = (0..ext.classes.len())
            .filter(|&b| ext.classes[b].n() <= max_class_n && ext.classes[b].h >= 1)
            .collect();
        let (mut t_ours, mut t_solved) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        let (mut all_same, mut all_differ, mut all_unread, mut all_bad) = (0, 0, 0, 0);
        for b in tests {
            let cb = &ext.classes[b];
            let partners: Vec<usize> = (0..ext.classes.len())
                .filter(|&a| {
                    let ca = &ext.classes[a];
                    ca.n() + cb.n() <= k.max_stem.min(max_n) && ca.h + cb.h <= max_h
                })
                .collect();
            if partners.is_empty() {
                continue;
            }
            let depth = partners.iter().map(|&a| ext.classes[a].h).max().unwrap();
            let reach = partners.iter().map(|&a| ext.classes[a].t).max().unwrap();
            let reach_n = partners.iter().map(|&a| ext.classes[a].n()).max().unwrap();
            let t = Instant::now();
            let ours = lifter.lift(&cb.rep, (cb.h, cb.t, cb.w), depth, reach);
            t_ours += t.elapsed();
            let (checked, bad) = k.check_chain_map(&ours, cb.n() + reach_n);
            let t = Instant::now();
            let mut solved = k.chain_map(&cb.rep, (cb.h, cb.t, cb.w));
            k.extend(&mut solved, (reach_n, depth));
            t_solved += t.elapsed();
            let (mut same, mut differ, mut unread) = (0, 0, 0);
            for &a in &partners {
                let ca = &ext.classes[a];
                let p = ext.classify(&k.product(&ours, &ca.rep, ca.h, ca.t), ca.w + cb.w);
                let q = ext.classify(&k.product(&solved, &ca.rep, ca.h, ca.t), ca.w + cb.w);
                match (p, q) {
                    (Some(p), Some(q)) if p == q => same += 1,
                    (Some(_), Some(_)) => differ += 1,
                    _ => unread += 1,
                }
            }
            eprintln!(
                "class {b} (n {}, h {}, w {}, order {:?}): D Phi = Phi D on {checked}, {bad} fail; products {same} agree, {differ} differ, {unread} unread; unsolved {}",
                cb.n(),
                cb.h,
                cb.w,
                cb.order,
                UNSOLVED.swap(0, std::sync::atomic::Ordering::Relaxed)
            );
            all_same += same;
            all_differ += differ;
            all_unread += unread;
            all_bad += bad;
        }
        eprintln!(
            "cocycle lifts: {all_bad} chain map failures; products {all_same} agree, {all_differ} differ, {all_unread} unread; time {t_ours:.1?} against {t_solved:.1?} solved"
        );
    }
    // Compare: D squared and weights, then the E_2 page.
    if noref || std::env::var("NOCHECK").is_ok() {
        return Ok(());
    }
    for (name, l) in [("reference", &lean), ("formula", &formula)] {
        let k = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Ktilde::new(l, max_t, box_n - 2)
        }));
        let Ok(k) = k else {
            eprintln!("{name}: weights fit neither sign");
            continue;
        };
        let (checked, bad) = k.check(max_t);
        let mut by_s: BTreeMap<i32, (usize, usize)> = BTreeMap::new();
        for g in 0..l.gens.len() {
            let (dd, hh) = (l.deg[g], k.level[g]);
            if dd - hh <= k.max_stem {
                by_s.entry(hh).or_default().0 += 1;
            }
        }
        for &g in &bad {
            by_s.entry(k.level[g as usize]).or_default().1 += 1;
        }
        let first_bad: Vec<_> = by_s
            .iter()
            .filter(|(_, v)| v.1 > 0)
            .take(4)
            .map(|(s, v)| (*s, v.1, v.0))
            .collect();
        eprintln!(
            "{name}: D^2 = 0 and weights on {checked} generators, {} fail; first failing levels (level, fail, of): {first_bad:?}",
            bad.len()
        );
    }
    let page = |l: &LeanLift| -> Vec<(i32, i32, i32, Option<u32>)> {
        let mut v: Vec<_> = TauExt::new(l, max_h)
            .classes
            .iter()
            .filter(|c| c.n() <= max_n)
            .map(|c| (c.n(), c.h, c.w, c.order))
            .collect();
        v.sort_unstable();
        v
    };
    let (p0, p1) = (page(&lean), page(&formula));
    eprintln!(
        "E2 through stem {max_n}: reference {} classes, formula {}, equal: {}",
        p0.len(),
        p1.len(),
        p0 == p1
    );
    let _ = FxHashMap::<u8, u8>::default();
    Ok(())
}

/// The classical Milnor basis of classical degree `d`, packed.
fn milnor_basis(d: i32) -> Vec<R> {
    fn rec(i: usize, rem: i32, cur: &mut Vec<u32>, out: &mut Vec<R>) {
        let w = (1 << (i + 1)) - 1;
        if w > rem {
            if rem == 0 {
                out.push(pack(cur.iter().copied()));
            }
            return;
        }
        for r in 0..=rem / w {
            cur[i] = r as u32;
            rec(i + 1, rem - r * w, cur, out);
        }
        cur[i] = 0;
    }
    let mut out = Vec::new();
    rec(0, d, &mut vec![0; 12], &mut out);
    out
}

/// A classical element: terms Sq(R) y.
type ClTerms = Vec<(R, (i32, u32))>;

/// The image of d on the classical free module in filtration `b` and degree `u`, in echelon
/// form: the columns Sq(R) y, the row of each term, and per pivot its row, reduced vector and
/// combination of columns.
struct Echelon {
    cols: Vec<(R, (i32, u32))>,
    rows: FxHashMap<(R, (i32, u32)), usize>,
    pivots: Vec<(usize, Vec<u64>, Vec<u64>)>,
}

/// Sets bit `i` of `v`, growing it.
fn flip(v: &mut Vec<u64>, i: usize) {
    if v.len() <= i / 64 {
        v.resize(i / 64 + 1, 0);
    }
    v[i / 64] ^= 1 << (i % 64);
}

/// Bit `i` of `v`.
fn bit(v: &[u64], i: usize) -> bool {
    v.get(i / 64).is_some_and(|w| w >> (i % 64) & 1 == 1)
}

/// `a ^= b`.
fn xor(a: &mut Vec<u64>, b: &[u64]) {
    if a.len() < b.len() {
        a.resize(b.len(), 0);
    }
    for (x, y) in a.iter_mut().zip(b) {
        *x ^= y;
    }
}

impl Echelon {
    /// The image of d from filtration `b` in degree `u`.
    fn new<B: Backbone + Sync>(c: &Ctx<'_, B>, bb: &B, b: i32, u: i32) -> Self {
        let mut e = Echelon {
            cols: Vec::new(),
            rows: FxHashMap::default(),
            pivots: Vec::new(),
        };
        for ty in 0..=u {
            for i in 0..bb.num_gens(b, ty) as u32 {
                let d = bb.terms(b, ty, i);
                for r in milnor_basis(u - ty) {
                    let mut image: Vec<(R, (i32, u32))> = Vec::new();
                    for &(s, z) in &d {
                        image.extend(c.bmul(r, s).iter().map(|&p| (p, z)));
                    }
                    let col = e.cols.len();
                    e.cols.push((r, (ty, i)));
                    let mut v = Vec::new();
                    for term in normalize(image) {
                        let n = e.rows.len();
                        flip(&mut v, *e.rows.entry(term).or_insert(n));
                    }
                    let mut combo = Vec::new();
                    flip(&mut combo, col);
                    e.add(v, combo);
                }
            }
        }
        e
    }

    /// Reduces `v` with its combination, keeping it as a pivot if nonzero.
    fn add(&mut self, mut v: Vec<u64>, mut combo: Vec<u64>) {
        for (p, pv, pc) in &self.pivots {
            if bit(&v, *p) {
                xor(&mut v, pv);
                xor(&mut combo, pc);
            }
        }
        if let Some(p) = (0..v.len() * 64).find(|&i| bit(&v, i)) {
            self.pivots.push((p, v, combo));
        }
    }

    /// Some element whose d is `rhs`, if any.
    fn solve(&self, rhs: &[(R, (i32, u32))]) -> Option<ClTerms> {
        let mut v = Vec::new();
        for term in rhs {
            flip(&mut v, *self.rows.get(term)?);
        }
        let mut combo = Vec::new();
        for (p, pv, pc) in &self.pivots {
            if bit(&v, *p) {
                xor(&mut v, pv);
                xor(&mut combo, pc);
            }
        }
        if v.iter().any(|&w| w != 0) {
            return None;
        }
        Some(
            (0..self.cols.len())
                .filter(|&i| bit(&combo, i))
                .map(|i| self.cols[i])
                .collect(),
        )
    }
}

/// The classical chain map lifting the dual of generator `xi` in filtration `sf` and degree `tf`,
/// on every generator of filtration below `max_a` where the backbone is complete (`cl_max_t`).
fn classical_chain_map<B: Backbone + Sync>(
    c: &Ctx<'_, B>,
    bb: &B,
    (sf, tf, xi): (i32, i32, u32),
    max_a: i32,
    cl_max_t: impl Fn(i32) -> i32,
) -> FxHashMap<X, ClTerms> {
    let mut f: FxHashMap<X, ClTerms> = FxHashMap::default();
    let mut ech: FxHashMap<(i32, i32), Echelon> = FxHashMap::default();
    for a in sf..max_a {
        let b = a - sf;
        for t in tf..=cl_max_t(a) {
            let u = t - tf;
            if u > cl_max_t(b) {
                continue;
            }
            for i in 0..bb.num_gens(a, t) as u32 {
                if a == sf {
                    if (t, i) == (tf, xi) {
                        f.insert((a, (t, i)), vec![(0, (0, 0))]);
                    }
                    continue;
                }
                let mut rhs: Vec<(R, (i32, u32))> = Vec::new();
                let mut known = true;
                for (r, z) in bb.terms(a, t, i) {
                    assert_eq!(t - z.0, pdeg(r) / 2, "classical degrees");
                    match f.get(&(a - 1, z)) {
                        Some(fz) => {
                            for &(s, y) in fz {
                                rhs.extend(c.bmul(r, s).iter().map(|&p| (p, y)));
                            }
                        }
                        None if z.0 - tf > cl_max_t(b - 1) => known = false,
                        None => {}
                    }
                }
                if !known {
                    continue;
                }
                let rhs = normalize(rhs);
                if rhs.is_empty() {
                    continue;
                }
                let e = ech
                    .entry((b, u))
                    .or_insert_with(|| Echelon::new(c, bb, b, u));
                let v = e
                    .solve(&rhs)
                    .unwrap_or_else(|| panic!("f not liftable at {:?}", (a, t, i)));
                f.insert((a, (t, i)), v);
            }
        }
    }
    f
}

/// G_n(x) by target, from the path-summed recursion of the transfer of `f` (of filtration `sf`).
type Transfer = FxHashMap<(i32, (i32, u32)), Vec<Vec<((i32, u32), Op)>>>;

/// The transfer of the classical chain map `f`: G_0 the edges of f, G_n = h(Psi_n) with
/// Psi_n = sum_k G_{n-k}(y) M_k(x)[y] + sum_l M_l(y') G_{n-l}(x)[y'].
fn transfer<B: Backbone + Sync>(
    c: &Ctx<'_, B>,
    bb: &B,
    memo: &Map<X, Sums>,
    f: &FxHashMap<X, ClTerms>,
    sf: i32,
    max_a: i32,
    cl_max_t: impl Fn(i32) -> i32,
) -> Transfer {
    let group = |v: Vec<((i32, u32), (Km, R))>| -> Vec<((i32, u32), Op)> {
        v.chunk_by(|p, q| p.0 == q.0)
            .map(|run| (run[0].0, run.iter().map(|t| t.1).collect::<Vec<_>>().into()))
            .collect()
    };
    let mut g: Transfer = FxHashMap::default();
    // Every generator in filtration at least sf: G_n(x) can be nonzero where f(x) is zero.
    let mut xs: Vec<X> = Vec::new();
    for a in sf..max_a {
        for t in 0..=cl_max_t(a) {
            xs.extend((0..bb.num_gens(a, t) as u32).map(|i| (a, (t, i))));
        }
    }
    for &(a, x) in &xs {
        let fx = f.get(&(a, x)).map_or(&[][..], Vec::as_slice);
        let g0: Vec<((i32, u32), (Km, R))> = normalize(
            fx.iter()
                .map(|&(r, y)| (y, ((0, L::default()), r)))
                .collect(),
        );
        let mut out: Vec<Vec<((i32, u32), Op)>> = vec![group(g0)];
        let mx = sums(c, bb, memo, (a, x));
        for n in 1..=(a - sf) as usize {
            let mut psi: Vec<((i32, u32), (Km, R))> = Vec::new();
            let mut scratch = Vec::new();
            for k in 1..=n {
                let Some(mk) = mx.get(k - 1) else { continue };
                for (y, op1) in mk {
                    let Some(level) = g.get(&(a - k as i32, *y)).and_then(|v| v.get(n - k)) else {
                        continue;
                    };
                    for (y2, op2) in level {
                        scratch.clear();
                        compose(c, op2, op1, &mut scratch);
                        psi.extend(scratch.iter().map(|&t| (*y2, t)));
                    }
                }
            }
            for l in (1..=n).filter(|_| std::env::var("BREAK").is_err()) {
                let b = a - sf - (n - l) as i32;
                for (y1, op1) in out[n - l].clone() {
                    let my = sums(c, bb, memo, (b, y1));
                    let Some(level) = my.get(l - 1) else { continue };
                    for (y2, op2) in level {
                        scratch.clear();
                        compose(c, op2, &op1, &mut scratch);
                        psi.extend(scratch.iter().map(|&t| (*y2, t)));
                    }
                }
            }
            let hs: Vec<((i32, u32), (Km, R))> = normalize(psi)
                .into_iter()
                .filter_map(|(y, (k, b))| Some((y, (h(k)?, b))))
                .collect();
            out.push(group(normalize(hs)));
        }
        while out.last().is_some_and(Vec::is_empty) && out.len() > 1 {
            out.pop();
        }
        g.insert((a, x), out);
    }
    g
}

/// An element of the tensored resolution: cells with coefficients, the powers of tau implicit.
type Elt = Vec<motivic_products::Cell>;

/// Reduces `v` mod 2, sorted.
fn reduce2(mut v: Elt) -> Elt {
    v.sort_unstable();
    let mut out = Vec::with_capacity(v.len());
    for run in v.chunk_by(|a, b| a == b) {
        if run.len() % 2 == 1 {
            out.push(run[0]);
        }
    }
    out
}

/// Chain maps lifting arbitrary cocycles, by the composite homotopy
/// S = sum_n (H delta)^n (H + i s_C p) of the perturbation lemma, H the homotopy of K applied
/// through the basis P(R) Q^E and s_C the classical one, solved on cycles.
struct Lifter<'a, 'k, B> {
    k: &'k Ktilde<'a>,
    c: &'k Ctx<'k, B>,
    bb: &'k B,
    cl_max_t: &'k (dyn Fn(i32) -> i32 + Sync),
    /// By degree, for each basis element Q^E P(R) of the engine, the P(R') Q^E' summing to it.
    conv: DashMap<i32, Arc<Vec<Vec<u32>>>, FxBuildHasher>,
    /// The classical d by (filtration, degree) in echelon form.
    ech: DashMap<(i32, i32), Arc<Echelon>, FxBuildHasher>,
}

impl<'a, 'k, B: Backbone + Sync> Lifter<'a, 'k, B> {
    /// The engine index of Q^E P(R) in its degree.
    fn index(&self, e: u32, r: &PPart) -> (i32, u32) {
        let m = Monomial::new(e, r.clone());
        let d = qdeg(e) + pdeg(pack(r.iter().map(|x| x as u32)));
        (
            d,
            self.c.eng.index_of(d, &Dual(m)).expect("in the basis") as u32,
        )
    }

    /// The table [`Self::conv`] of degree `d`.
    fn conv(&self, d: i32) -> Arc<Vec<Vec<u32>>> {
        if let Some(v) = self.conv.get(&d) {
            return Arc::clone(&v);
        }
        let n = self.k.ac.dim(d);
        // Column j: P(R_j) Q^{E_j} in the engine basis, with its label.
        let mut pivots: Vec<(usize, Vec<u64>, Vec<u64>)> = Vec::new();
        for j in 0..n {
            let Dual(m) = self.c.eng.basis_element(d, j).clone();
            let mut v = Vec::new();
            if m.q_part == 0 || m.p_part.iter().all(|x| x == 0) {
                flip(&mut v, j);
            } else {
                let (dp, ip) = self.index(0, &m.p_part);
                let (dq, iq) = self.index(m.q_part, &PPart::default());
                for &i in self.k.ac.mul(dp, ip, dq, iq) {
                    flip(&mut v, i as usize);
                }
            }
            let mut combo = Vec::new();
            flip(&mut combo, j);
            for (p, pv, pc) in &pivots {
                if bit(&v, *p) {
                    xor(&mut v, pv);
                    xor(&mut combo, pc);
                }
            }
            let p = (0..v.len() * 64)
                .find(|&i| bit(&v, i))
                .expect("P(R) Q^E is a basis");
            pivots.push((p, v, combo));
        }
        // Back substitution: each unit vector as a combination of the columns.
        let mut out = vec![Vec::new(); n];
        for i in 0..n {
            let mut v = Vec::new();
            flip(&mut v, i);
            let mut combo = Vec::new();
            loop {
                let Some(low) = (0..v.len() * 64).find(|&x| bit(&v, x)) else {
                    break;
                };
                let (_, pv, pc) = pivots
                    .iter()
                    .find(|(p, _, _)| *p == low)
                    .expect("full rank");
                xor(&mut v, pv);
                xor(&mut combo, pc);
            }
            out[i] = (0..n)
                .filter(|&j| bit(&combo, j))
                .map(|j| j as u32)
                .collect();
        }
        let v = Arc::new(out);
        self.conv.insert(d, Arc::clone(&v));
        v
    }

    /// The degree of the coefficient of cell `g` in an element of degree `d`.
    fn bd(&self, d: i32, g: u32) -> i32 {
        d - self.k.lift.deg[g as usize]
    }

    /// H on an element of degree `d`.
    fn h(&self, x: &[motivic_products::Cell], d: i32) -> Elt {
        let lift: &LeanLift = &self.k.lift;
        let mut out = Vec::new();
        for &(g, b) in x {
            let (a, y, l) = lift.gens[g as usize];
            let bd = self.bd(d, g);
            for &j in &self.conv(bd)[b as usize] {
                let Dual(m) = self.c.eng.basis_element(bd, j as usize).clone();
                let Some((e2, l2)) = h((m.q_part, l)) else {
                    continue;
                };
                let Some(&g2) = lift.id.get(&(a, y, l2)) else {
                    continue;
                };
                let (dp, ip) = self.index(0, &m.p_part);
                if e2 == 0 {
                    out.push((g2, ip));
                    continue;
                }
                let (dq, iq) = self.index(e2, &PPart::default());
                debug_assert_eq!(dp + dq, self.bd(d, g2));
                out.extend(self.k.ac.mul(dp, ip, dq, iq).iter().map(|&i| (g2, i)));
            }
        }
        reduce2(out)
    }

    /// delta = D minus its Koszul part, on an element of degree `d`.
    fn delta(&self, x: &[motivic_products::Cell], d: i32) -> Elt {
        let lift: &LeanLift = &self.k.lift;
        let mut out = Vec::new();
        for &(g, b) in x {
            let bd = self.bd(d, g);
            for &(g2, c, _) in lift.d[g as usize].iter().flatten() {
                let cd = lift.deg[g as usize] - lift.deg[g2 as usize];
                out.extend(self.k.ac.mul(bd, b, cd, c as u32).iter().map(|&i| (g2, i)));
            }
        }
        reduce2(out)
    }

    /// i s_C p on a cycle of degree `d`: the classical part solved one filtration up.
    fn isp(&self, x: &[motivic_products::Cell], d: i32) -> Elt {
        let lift: &LeanLift = &self.k.lift;
        let mut rhs: Vec<(R, (i32, u32))> = Vec::new();
        let mut a0 = None;
        for &(g, b) in x {
            let (a, y, l) = lift.gens[g as usize];
            if l != L::default() {
                continue;
            }
            let Dual(m) = self.c.eng.basis_element(self.bd(d, g), b as usize).clone();
            if m.q_part != 0 {
                continue;
            }
            a0 = Some(a);
            rhs.push((pack(m.p_part.iter().map(|x| x as u32)), y));
        }
        let Some(a) = a0 else { return Vec::new() };
        if d == 0 {
            return Vec::new();
        }
        assert!(d % 2 == 0, "classical part in odd degree");
        let u = d / 2;
        if u > (self.cl_max_t)(a + 1) {
            return Vec::new();
        }
        let e = match self.ech.get(&(a + 1, u)) {
            Some(e) => Arc::clone(&e),
            None => {
                let e = Arc::new(Echelon::new(self.c, self.bb, a + 1, u));
                self.ech.insert((a + 1, u), Arc::clone(&e));
                e
            }
        };
        let Some(v) = e.solve(&normalize(rhs)) else {
            // Only where the cycle reaches past the box.
            UNSOLVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Vec::new();
        };
        let mut out = Vec::new();
        for (r, y) in v {
            let Some(&g) = lift.id.get(&(a + 1, y, L::default())) else {
                continue;
            };
            let p = PPart::from_slice(&unpack(r).iter().map(|&x| x as _).collect::<Vec<_>>());
            out.push((g, self.index(0, &p).1));
        }
        reduce2(out)
    }

    /// S on a cycle of degree `d`.
    fn s(&self, x: &[motivic_products::Cell], d: i32) -> Elt {
        let mut first = self.h(x, d);
        first.extend(self.isp(x, d));
        let mut cur = reduce2(first);
        let mut out = cur.clone();
        while !cur.is_empty() {
            cur = self.h(&self.delta(&cur, d), d);
            out.extend(cur.iter().copied());
        }
        reduce2(out)
    }

    /// The chain map of the cocycle with cells `rep` of level `s`, degree `t` and weight `w`, by
    /// Phi_i(z) = S(Phi_{i-1}(D z)) on the cells of level s + i and degree up to `t + reach + i`.
    fn lift(
        &self,
        rep: &[u32],
        (s, t, w): (i32, i32, i32),
        depth: i32,
        reach: i32,
    ) -> motivic_products::ChainMap {
        let lift: &LeanLift = &self.k.lift;
        let unit = self.k.unit;
        let mut levels: Vec<FxHashMap<u32, Vec<motivic_products::Cell>>> = vec![
            rep.iter()
                .filter(|&&z| lift.deg[z as usize] == t)
                .map(|&z| (z, vec![(unit, 0)]))
                .collect(),
        ];
        for i in 1..=depth {
            let prev = &levels[i as usize - 1];
            // D keeps the degree, so every level is needed through the same degree.
            let cells: Vec<u32> = self.k.cells(s + i, t, t + reach).collect();
            let next: Vec<(u32, Elt)> = cells
                .into_maybe_par_iter()
                .filter_map(|z| {
                    let mut x = Vec::new();
                    let d_of = lift.d[z as usize]
                        .iter()
                        .flatten()
                        .chain(&lift.d0[z as usize]);
                    for &(z2, c, _) in d_of {
                        let Some(gz) = prev.get(&z2) else { continue };
                        let cd = lift.deg[z as usize] - lift.deg[z2 as usize];
                        let od = lift.deg[z2 as usize] - t;
                        for &(g, b) in gz {
                            let bd = od - lift.deg[g as usize];
                            x.extend(self.k.ac.mul(cd, c as u32, bd, b).iter().map(|&i| (g, i)));
                        }
                    }
                    let x = reduce2(x);
                    if x.is_empty() {
                        return None;
                    }
                    let y = self.s(&x, lift.deg[z as usize] - t);
                    (!y.is_empty()).then_some((z, y))
                })
                .collect();
            levels.push(next.into_iter().collect());
        }
        motivic_products::ChainMap::from_levels((s, t, w), levels)
    }
}

/// A basis element Sq(R) y of the classical resolution.
type ClB = (R, X);

/// The unit of the classical resolution.
const IOTA: ClB = (0, (0, (0, 0)));

/// The classical degree of a basis element.
fn cl_deg((r, (_, (t, _))): ClB) -> i32 {
    t + pdeg(r) / 2
}

/// A classical diagonal approximation, Delta(x) = S(Delta(d x)) with the contracting homotopy
/// S = s ⊗ 1 + ηε ⊗ s of C ⊗ C, where s(u) = (d|_W)^{-1}(u - s(d u)) for the complement W
/// fixed by the echelon forms of d.
struct Diagonal<'c, 'k, B> {
    c: &'c Ctx<'k, B>,
    bb: &'c B,
    ech: Map<(i32, i32), Arc<Echelon>>,
    s: Map<ClB, Arc<[ClB]>>,
    diag: Map<X, Arc<[(ClB, ClB)]>>,
}

impl<B: Backbone + Sync> Diagonal<'_, '_, B> {
    /// d on a basis element.
    fn d(&self, (r, (a, (t, i))): ClB) -> Vec<ClB> {
        if a == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (r2, z) in self.bb.terms(a, t, i) {
            out.extend(self.c.bmul(r, r2).iter().map(|&p| (p, (a - 1, z))));
        }
        out
    }

    /// The contracting homotopy s on a basis element.
    fn s(&self, b: ClB) -> Arc<[ClB]> {
        if let Some(v) = self.s.get(&b) {
            return Arc::clone(&v);
        }
        let a = b.1.0;
        let mut rhs = if b == IOTA { Vec::new() } else { vec![b] };
        for z in normalize(self.d(b)) {
            rhs.extend(self.s(z).iter().copied());
        }
        let rhs = normalize(rhs);
        let out: Arc<[ClB]> = if rhs.is_empty() {
            Arc::from([])
        } else {
            let u = cl_deg(b);
            let e = Arc::clone(
                &self
                    .ech
                    .entry((a + 1, u))
                    .or_insert_with(|| Arc::new(Echelon::new(self.c, self.bb, a + 1, u))),
            );
            let terms: Vec<(R, (i32, u32))> = rhs.iter().map(|&(r, (_, y))| (r, y)).collect();
            let v = e
                .solve(&terms)
                .unwrap_or_else(|| panic!("not a cycle at filtration {a}, degree {u}"));
            v.into_iter().map(|(r, y)| (r, (a + 1, y))).collect()
        };
        self.s.insert(b, Arc::clone(&out));
        out
    }

    /// Delta(d x), the cycle whose S is Delta(x).
    fn diag_of_d(&self, (a, (t, i)): X) -> Vec<(ClB, ClB)> {
        let mut z = Vec::new();
        for (r, zz) in self.bb.terms(a, t, i) {
            let dz = self.diag((a - 1, zz));
            for &(r1, r2) in self.c.splits(r).iter() {
                for &((p1, y1), (p2, y2)) in dz.iter() {
                    for &q1 in self.c.bmul(r1, p1).iter() {
                        for &q2 in self.c.bmul(r2, p2).iter() {
                            z.push(((q1, y1), (q2, y2)));
                        }
                    }
                }
            }
        }
        normalize(z)
    }

    /// Delta on a generator.
    fn diag(&self, x: X) -> Arc<[(ClB, ClB)]> {
        if let Some(v) = self.diag.get(&x) {
            return Arc::clone(&v);
        }
        let v: Arc<[(ClB, ClB)]> = if x.0 == 0 {
            Arc::from([(IOTA, IOTA)])
        } else {
            let mut out = Vec::new();
            for (u, v) in self.diag_of_d(x) {
                out.extend(self.s(u).iter().map(|&w| (w, v)));
                if u == IOTA {
                    out.extend(self.s(v).iter().map(|&w| (IOTA, w)));
                }
            }
            normalize(out).into()
        };
        self.diag.insert(x, Arc::clone(&v));
        v
    }

    /// The number of terms c (y ⊗ w) of Delta(x) in the free basis y ⊗ w of C ⊗ C, found by
    /// peeling off the term with the largest coefficient on the first factor.
    fn untwisted_size(&self, x: X) -> usize {
        let mut rest: FxHashSet<(ClB, ClB)> = self.diag(x).iter().copied().collect();
        let mut n = 0;
        while let Some(&((b, y), w)) = rest.iter().max_by_key(|((b, _), _)| pdeg(*b)) {
            n += 1;
            let (r, z) = w;
            for &(b1, b2) in self.c.splits(b).iter() {
                for &p in self.c.bmul(b2, r).iter() {
                    toggle(&mut rest, ((b1, y), (p, z)));
                }
            }
        }
        n
    }

    /// Whether d_⊗ Delta(x) = Delta(d x).
    fn check(&self, x: X) -> bool {
        let mut lhs = Vec::new();
        for &(u, v) in self.diag(x).iter() {
            lhs.extend(self.d(u).into_iter().map(|w| (w, v)));
            lhs.extend(self.d(v).into_iter().map(|w| (u, w)));
        }
        normalize(lhs) == self.diag_of_d(x)
    }
}

/// The minimal model of `k` from the constant terms `delta` of its $D$: its size and build time,
/// $D_M^2 = 0$, and its generators by stem against the classes of `ext` (a τ-torsion class gives
/// two); with `REF=<table>`, every row of a product table (from `TWISTED`) through chain maps on
/// $M$, the classes carried over by the retraction.
fn model_report(
    k: &Ktilde,
    delta: &[(u32, u32, u8)],
    ext: &TauExt,
    (max_n, max_h, max_t): (i32, i32, i32),
) -> anyhow::Result<()> {
    // E1_PRODUCTS=<table>: the same rows on the E_1 page, evaluated on its chains only.
    if let Ok(path) = std::env::var("E1_PRODUCTS") {
        return e1_products(k, Some((ext, &path)), max_n);
    }
    // PATHS=<table>: the rows of a product table by a class of small degree, by path sums.
    if let Ok(path) = std::env::var("PATHS") {
        return path_products(k, ext, &path);
    }
    let (t0, c0) = (Instant::now(), cpu_seconds());
    // MODEL_TRUNC=T: the model with the coefficients of D_M of degree at most T only, timed, and
    // with MODEL_TRUNC_CHECK=1 compared with the terms of degree at most T of the full one.
    if let Ok(tr) = std::env::var("MODEL_TRUNC") {
        let tr: i32 = tr.parse()?;
        let (t1, c1) = (Instant::now(), cpu_seconds());
        let mt = ext::motivic_minimal::Minimal::truncated(k, delta, max_n, max_h, tr);
        let terms: usize = mt.d.iter().map(Vec::len).sum();
        let digest = |d: &[Vec<(u32, u32)>]| {
            use std::hash::{Hash, Hasher};
            let mut h = rustc_hash::FxHasher::default();
            d.hash(&mut h);
            h.finish()
        };
        eprintln!("truncated D_M digest {:016x}", digest(&mt.d));
        eprintln!(
            "truncated model, coefficients of degree <= {tr}: {} generators ({} reached), D_M {terms} terms, {:.1?}, {:.0} s of CPU",
            mt.len(),
            mt.reached,
            t1.elapsed(),
            cpu_seconds() - c1
        );
        if std::env::var("MODEL_TRUNC_CHECK").is_err() {
            return Ok(());
        }
        let full = ext::motivic_minimal::Minimal::new(k, delta, max_n, max_h);
        let mut differ = 0usize;
        let mut kept = 0usize;
        let mut lows: Vec<Vec<(u32, u32)>> = Vec::new();
        for m in 0..full.len() {
            let low: Vec<_> = (full.d[m].iter())
                .filter(|&&(m2, _)| full.deg[m] - full.deg[m2 as usize] <= tr)
                .copied()
                .collect();
            kept += low.len();
            if low != mt.d[m] {
                differ += 1;
            }
            lows.push(low);
        }
        let all: usize = full.d.iter().map(Vec::len).sum();
        eprintln!("full D_M below the bound, digest {:016x}", digest(&lows));
        eprintln!(
            "truncation check: {differ} generators differ; the full D_M has {kept} of its {all} terms in degree <= {tr}"
        );
        return Ok(());
    }
    let m = tracing::info_span!("model")
        .in_scope(|| ext::motivic_minimal::Minimal::new(k, delta, max_n, max_h));
    ext::utils::finish_tracing();
    let terms: usize = m.d.iter().map(Vec::len).sum();
    let cells = (0..k.lift.gens.len())
        .filter(|&g| k.lift.deg[g] - k.level[g] <= max_n && k.level[g] <= max_h)
        .count();
    eprintln!(
        "model: {} generators of {cells} cells through stem {max_n} ({} reached), D_M {terms} terms, {:.1?}, {:.0} s of CPU",
        m.len(),
        m.reached,
        t0.elapsed(),
        cpu_seconds() - c0
    );
    let t1 = Instant::now();
    let bad = m.check(k, max_n);
    eprintln!("D_M^2: {} generators fail, {:.1?}", bad.len(), t1.elapsed());
    for &g in bad.iter().take(10) {
        let g = g as usize;
        eprintln!(
            "  fails: stem {} level {} deg {} weight {}, D_M {:?}",
            m.deg[g] - m.level[g],
            m.level[g],
            m.deg[g],
            m.weight[g],
            m.d[g]
        );
    }
    let mut by_stem: BTreeMap<i32, (usize, usize)> = BTreeMap::new();
    for c in &ext.classes {
        let n = c.n();
        if c.order.is_some() || c.known != u32::MAX {
            by_stem.entry(n).or_default().1 += 1;
            by_stem.entry(n + 1).or_default().1 += 1;
        } else {
            by_stem.entry(n).or_default().1 += 1;
        }
    }
    for g in 0..m.len() {
        by_stem.entry(m.deg[g] - m.level[g]).or_default().0 += 1;
    }
    for n in 0..=-1.min(max_n) {
        let mut v: Vec<_> = (ext.classes.iter())
            .filter(|c| c.n() == n)
            .map(|c| (c.h, c.w, c.order, c.known))
            .collect();
        v.sort();
        let mut g: Vec<_> = (0..m.len())
            .filter(|&g| m.deg[g] - m.level[g] == n)
            .map(|g| (m.level[g], m.weight[g]))
            .collect();
        g.sort();
        eprintln!("  stem {n}: classes {v:?}; generators {g:?}");
    }
    let differ: Vec<_> = (by_stem.iter())
        .filter(|(n, (a, b))| **n <= max_n && a != b)
        .collect();
    eprintln!("generators vs classes by stem, differing: {differ:?}");
    // REF=<table>: every row of a product table (from TWISTED) through chain maps on M, the
    // classes carried over by the retraction; against the table.
    if let Ok(path) = std::env::var("REF") {
        let mlean = m.lean(k);
        let mext = TauExt::new(&mlean, max_h);
        let key = |e: &TauExt| {
            let mut v: Vec<_> = (e.classes.iter())
                .filter(|c| c.n() <= max_n)
                .map(|c| (c.n(), c.h, c.w, c.order))
                .collect();
            v.sort_unstable();
            v
        };
        eprintln!(
            "Ext of M: {} classes, the same tridegrees and orders as K: {}",
            mext.classes.len(),
            key(&mext) == key(&ext)
        );
        let km = Ktilde::new(&mlean, max_t, max_n);
        let text = std::fs::read_to_string(&path)?;
        let mut rows: BTreeMap<u32, Vec<(u32, String)>> = BTreeMap::new();
        for line in text.lines() {
            let mut it = line.split(' ');
            let y: u32 = it.next().unwrap().parse()?;
            let x: u32 = it.next().unwrap().parse()?;
            rows.entry(y)
                .or_default()
                .push((x, it.next().unwrap().to_string()));
        }
        let t2 = Instant::now();
        let (mut same, mut differ, mut total) = (0usize, 0usize, 0usize);
        let results: Vec<(usize, usize, usize)> = (rows.iter().collect::<Vec<_>>())
            .into_maybe_par_iter()
            .map(|(&y, xs)| {
                let cy = &ext.classes[y as usize];
                let rep = m.restrict(&cy.rep, cy.h, cy.t);
                let mut map = km.chain_map(&rep, (cy.h, cy.t, cy.w));
                let mut degrees: Vec<(i32, i32)> = (xs.iter())
                    .map(|(x, _)| (ext.classes[*x as usize].n(), ext.classes[*x as usize].h))
                    .collect();
                degrees.sort_unstable_by_key(|&(n, s)| (-n, -s));
                degrees.dedup();
                for d in degrees {
                    km.extend(&mut map, d);
                }
                let (mut same, mut differ) = (0, 0);
                for (x, want) in xs {
                    let cx = &ext.classes[*x as usize];
                    let rx = m.restrict(&cx.rep, cx.h, cx.t);
                    let cells = km.product(&map, &rx, cx.h, cx.t);
                    let kc = m.extend(k, &cells, cy.h + cx.h, cy.t + cx.t);
                    let got = match ext.classify(&kc, cy.w + cx.w) {
                        None => "!".to_string(),
                        Some(mut v) if !v.is_empty() => {
                            v.sort_unstable();
                            (v.iter())
                                .map(|(c, e)| format!("{c}:{e}"))
                                .collect::<Vec<_>>()
                                .join(",")
                        }
                        Some(_) => "0".to_string(),
                    };
                    let mut w: Vec<&str> = want.split(',').collect();
                    w.sort_unstable();
                    let mut g: Vec<&str> = got.split(',').collect();
                    g.sort_unstable();
                    if w == g {
                        same += 1;
                    } else {
                        if differ < 3 {
                            eprintln!("  {y} {x}: table {want}, M {got}");
                        }
                        differ += 1;
                    }
                }
                (same, differ, xs.len())
            })
            .collect();
        for (a, b, c) in results {
            same += a;
            differ += b;
            total += c;
        }
        eprintln!(
            "products through M: {total} rows, {same} agree, {differ} differ, {:.1?}",
            t2.elapsed()
        );
    }
    // RING=1: Lin's ring on M, in the classes of M.
    if std::env::var("RING").is_ok() {
        let mlean = m.lean(k);
        let mext = TauExt::new(&mlean, max_h);
        let km = Ktilde::new(&mlean, max_t, max_n);
        let t3 = Instant::now();
        let range = ext::ext_algebra::lin::LinRange {
            min_n: 0,
            max_n,
            max_s: max_n + 1,
        };
        let mut ring = ext::ext_algebra::lin::Lin::ring(motivic_products::LiftedProducts::new(
            &km, &mext, range,
        ));
        ring.extend(range, None)?;
        let indecomposables = ring.gens.iter().filter(|g| g.s() > 0).count();
        let mut by_stem: BTreeMap<i32, usize> = BTreeMap::new();
        for g in ring.gens.iter().filter(|g| g.s() > 0) {
            *by_stem.entry(g.n()).or_default() += 1;
        }
        eprintln!("indecomposables by stem: {by_stem:?}");
        eprintln!(
            "ring on M: {indecomposables} indecomposables, {} chain maps, {:.1?}",
            ring.maps(),
            t3.elapsed()
        );
    }
    let mut sizes: Vec<usize> = m.d.iter().map(Vec::len).collect();
    sizes.sort_unstable();
    eprintln!(
        "D_M terms per generator: median {}, max {}",
        sizes.get(sizes.len() / 2).copied().unwrap_or(0),
        sizes.last().copied().unwrap_or(0)
    );
    Ok(())
}

/// The products $\beta x$ of the rows of a product table (`y x product`, classes of `ext`) whose
/// $\beta$ (class `y`) has filtration at most `PATHS_MAX_S` and degree at most `PATHS_MAX_T`, by
/// $H_b(x)(g) = \sum b([a_1 | \dots | a_s])\, x(g_s)$ over the paths $g \to g_1 \to \dots \to g_s$
/// of $D$ through terms of positive degree, $s$ the filtration of $\beta$, with the cobar cocycle
/// $b = \beta \varphi$, $\varphi([a_1 | \dots | a_k]) = s(a_1 \varphi([a_2 | \dots | a_k]))$
/// along [`Ktilde::homotopy`]; against the table.
fn path_products(k: &Ktilde, ext: &TauExt, path: &str) -> anyhow::Result<()> {
    let max_s: i32 = std::env::var("PATHS_MAX_S").map_or(Ok(3), |v| v.parse())?;
    let max_t: i32 = std::env::var("PATHS_MAX_T").map_or(Ok(16), |v| v.parse())?;
    let text = std::fs::read_to_string(path)?;
    let mut rows: BTreeMap<u32, Vec<(u32, String)>> = BTreeMap::new();
    for line in text.lines() {
        let mut it = line.split(' ');
        let y: u32 = it.next().unwrap().parse()?;
        let x: u32 = it.next().unwrap().parse()?;
        rows.entry(y)
            .or_default()
            .push((x, it.next().unwrap().to_string()));
    }
    rows.retain(|&y, _| {
        let c = &ext.classes[y as usize];
        c.h >= 1 && c.h <= max_s && c.t <= max_t
    });
    // PATHS_REACH=1: from cells of the top stems, how many cells the paths of at most `s` steps
    // through terms of positive degree, of total degree at most `t`, reach, by (s, t).
    if std::env::var("PATHS_REACH").is_ok() {
        let deg = &k.lift.deg;
        let top = (0..k.lift.gens.len() as u32)
            .map(|g| deg[g as usize] - k.level[g as usize])
            .max()
            .unwrap_or(0);
        let mut starts: Vec<u32> = (0..k.lift.gens.len() as u32)
            .filter(|&g| deg[g as usize] - k.level[g as usize] >= top - 2)
            .collect();
        let step = (starts.len() / 64).max(1);
        starts = starts.into_iter().step_by(step).collect();
        let total = k.lift.gens.len();
        for (sb, tb) in [(3, 11), (5, 24), (8, 40), (12, 60), (16, 80)] {
            let t0 = Instant::now();
            let sizes: Vec<usize> = (&starts)
                .into_maybe_par_iter()
                .map(|&g| {
                    // the least degree used to reach each cell at each depth
                    let mut best: FxHashMap<(u32, i32), i32> = FxHashMap::default();
                    let mut frontier = vec![(g, 0i32)];
                    let mut seen: FxHashSet<u32> = FxHashSet::default();
                    for depth in 0..sb {
                        let mut next = Vec::new();
                        for (z, used) in frontier {
                            for (z2, _) in k.apply_d_once(&[(z, 0)], deg[z as usize]) {
                                let cd = deg[z as usize] - deg[z2 as usize];
                                let u = used + cd;
                                if cd < 1 || u + (sb - depth - 1) > tb {
                                    continue;
                                }
                                let e = best.entry((z2, depth)).or_insert(i32::MAX);
                                if u < *e {
                                    *e = u;
                                    next.push((z2, u));
                                    seen.insert(z2);
                                }
                            }
                        }
                        frontier = next;
                    }
                    seen.len()
                })
                .collect();
            let mut v = sizes.clone();
            v.sort_unstable();
            eprintln!(
                "reach s {sb} t {tb}: {} starts, median {}, max {}, of {total} cells; {:.1?}",
                v.len(),
                v[v.len() / 2],
                v[v.len() - 1],
                t0.elapsed()
            );
        }
        return Ok(());
    }
    // PATHS_SWAP=1: the same sums as the chain map of x lifted only as deep as the filtration of
    // beta: phi of what lies below a cell obeys the recursion of Ktilde::chain_map.
    if std::env::var("PATHS_SWAP").is_ok() {
        let mut by_x: BTreeMap<u32, Vec<(u32, String)>> = BTreeMap::new();
        for (&y, xs) in &rows {
            for (x, want) in xs {
                by_x.entry(*x).or_default().push((y, want.clone()));
            }
        }
        let start = Instant::now();
        let results: Vec<(usize, usize, f64, i32)> = (by_x.iter().collect::<Vec<_>>())
            .into_maybe_par_iter()
            .map(|(&x, ys)| {
                let t0 = Instant::now();
                let cx = &ext.classes[x as usize];
                let mut map = k.chain_map(&cx.rep, (cx.h, cx.t, cx.w));
                let mut degrees: Vec<(i32, i32)> = (ys.iter())
                    .map(|(y, _)| (ext.classes[*y as usize].n(), ext.classes[*y as usize].h))
                    .collect();
                degrees.sort_unstable_by_key(|&(n, s)| (-n, -s));
                degrees.dedup();
                let depth = degrees.iter().map(|d| d.1).max().unwrap_or(0);
                for d in degrees {
                    k.extend(&mut map, d);
                }
                let (mut same, mut differ) = (0, 0);
                for (y, want) in ys {
                    let cy = &ext.classes[*y as usize];
                    let mut ry = cy.rep.clone();
                    ry.sort_unstable();
                    let cells = k.product(&map, &ry, cy.h, cy.t);
                    let got = match ext.classify(&cells, cy.w + cx.w) {
                        None => "!".to_string(),
                        Some(mut v) if !v.is_empty() => {
                            v.sort_unstable();
                            (v.iter())
                                .map(|(c, e)| format!("{c}:{e}"))
                                .collect::<Vec<_>>()
                                .join(",")
                        }
                        Some(_) => "0".to_string(),
                    };
                    let mut w: Vec<&str> = want.split(',').collect();
                    w.sort_unstable();
                    let mut g: Vec<&str> = got.split(',').collect();
                    g.sort_unstable();
                    if w == g {
                        same += 1;
                    } else {
                        if differ < 2 {
                            eprintln!("  {y} {x}: table {want}, shallow map {got}");
                        }
                        differ += 1;
                    }
                }
                (same, differ, t0.elapsed().as_secs_f64(), depth)
            })
            .collect();
        let (same, differ): (usize, usize) =
            (results.iter()).fold((0, 0), |a, r| (a.0 + r.0, a.1 + r.1));
        let mut by_depth: BTreeMap<i32, (usize, f64)> = BTreeMap::new();
        for r in &results {
            let e = by_depth.entry(r.3).or_default();
            e.0 += 1;
            e.1 += r.2;
        }
        eprintln!(
            "shallow maps: {} classes x, {same} agree, {differ} differ, {:.1?}; (maps, seconds) by depth {by_depth:?}",
            by_x.len(),
            start.elapsed()
        );
        return Ok(());
    }
    let deg = &k.lift.deg;
    let results: Vec<(u32, usize, usize, usize, f64)> = (rows.iter().collect::<Vec<_>>())
        .into_maybe_par_iter()
        .map(|(&y, xs)| {
            let start = Instant::now();
            let cy = &ext.classes[y as usize];
            let (sb, tb) = (cy.h, cy.t);
            let rep_b: FxHashSet<u32> = cy.rep.iter().copied().collect();
            // phi of a sequence of (degree, index) of Milnor basis elements, first factor first.
            let mut phi: FxHashMap<Vec<(i32, u32)>, Vec<motivic_products::Cell>> =
                FxHashMap::default();
            fn phi_of(
                k: &Ktilde,
                memo: &mut FxHashMap<Vec<(i32, u32)>, Vec<motivic_products::Cell>>,
                seq: &[(i32, u32)],
            ) -> Vec<motivic_products::Cell> {
                if seq.is_empty() {
                    return vec![(k.unit, 0)];
                }
                if let Some(v) = memo.get(seq) {
                    return v.clone();
                }
                let rest = phi_of(k, memo, &seq[1..]);
                let d_rest: i32 = seq[1..].iter().map(|x| x.0).sum();
                let (d1, c1) = seq[0];
                let mut prod: Vec<motivic_products::Cell> = Vec::new();
                for &(g, b) in &rest {
                    let db = d_rest - k.lift.deg[g as usize];
                    prod.extend(k.ac.mul(d1, c1, db, b).iter().map(|&i| (g, i)));
                }
                prod.sort_unstable();
                let mut out = Vec::new();
                for run in prod.chunk_by(|a, b| a == b) {
                    if run.len() % 2 == 1 {
                        out.push(run[0]);
                    }
                }
                let v = k.homotopy(seq.len() as i32, d1 + d_rest, i32::MAX, &out);
                memo.insert(seq.to_vec(), v.clone());
                v
            }
            let mut b_memo: FxHashMap<Vec<(i32, u32)>, bool> = FxHashMap::default();
            let mut d_memo: FxHashMap<u32, Vec<motivic_products::Cell>> = FxHashMap::default();
            let (mut same, mut differ) = (0, 0);
            for (x, want) in xs {
                let cx = &ext.classes[*x as usize];
                let rep_x: FxHashSet<u32> = cx.rep.iter().copied().collect();
                let (h, t) = (cx.h + sb, cx.t + tb);
                let mut cells = Vec::new();
                for g in k.cells(h, t, t) {
                    // Depth-first over the paths, with the sequence so far.
                    let mut odd_count = false;
                    let mut stack: Vec<(u32, Vec<(i32, u32)>)> = vec![(g, Vec::new())];
                    while let Some((z, seq)) = stack.pop() {
                        let used: i32 = seq.iter().map(|x| x.0).sum();
                        if seq.len() as i32 == sb {
                            if used == tb && rep_x.contains(&z) {
                                let b = *b_memo.entry(seq.clone()).or_insert_with(|| {
                                    let v = phi_of(k, &mut phi, &seq);
                                    (v.iter())
                                        .filter(|&&(c, i)| {
                                            deg[c as usize] == tb && i == 0 && rep_b.contains(&c)
                                        })
                                        .count()
                                        % 2
                                        == 1
                                });
                                odd_count ^= b;
                            }
                            continue;
                        }
                        let dz = d_memo
                            .entry(z)
                            .or_insert_with(|| k.apply_d(&[(z, 0)], deg[z as usize]))
                            .clone();
                        let left = sb - seq.len() as i32;
                        for (z2, c) in dz {
                            let cd = deg[z as usize] - deg[z2 as usize];
                            // Each later step needs degree at least one.
                            if cd < 1 || used + cd + (left - 1) > tb {
                                continue;
                            }
                            let mut s2 = seq.clone();
                            s2.push((cd, c));
                            stack.push((z2, s2));
                        }
                    }
                    if odd_count {
                        cells.push(g);
                    }
                }
                let got = match ext.classify(&cells, cy.w + cx.w) {
                    None => "!".to_string(),
                    Some(mut v) if !v.is_empty() => {
                        v.sort_unstable();
                        (v.iter())
                            .map(|(c, e)| format!("{c}:{e}"))
                            .collect::<Vec<_>>()
                            .join(",")
                    }
                    Some(_) => "0".to_string(),
                };
                let mut w: Vec<&str> = want.split(',').collect();
                w.sort_unstable();
                let mut g: Vec<&str> = got.split(',').collect();
                g.sort_unstable();
                if w == g {
                    same += 1;
                } else {
                    if differ < 3 {
                        eprintln!("  {y} (s {sb}, t {tb}) {x}: table {want}, paths {got}");
                    }
                    differ += 1;
                }
            }
            (y, same, differ, phi.len(), start.elapsed().as_secs_f64())
        })
        .collect();
    let (mut same, mut differ) = (0, 0);
    for (y, a, b, p, secs) in &results {
        let c = &ext.classes[*y as usize];
        eprintln!(
            "  beta {y} (n {}, s {}, w {}): {a} agree, {b} differ, {p} bar elements, {secs:.1} s",
            c.n(),
            c.h,
            c.w
        );
        same += a;
        differ += b;
    }
    eprintln!("paths: {same} agree, {differ} differ");
    Ok(())
}

/// The rows of a product table (as for [`path_products`]) on the $E_1$ page of the same $D$, or with
/// no table the ring of that page by [`e1_ring`]: each
/// class of $\tilde K$ goes to $E_1$ by pairing its cocycle with the chains $p_\infty^T \psi$ of
/// the functionals, and $\beta x$ is evaluated on the cells of those chains only, as $\beta$ of the
/// chain map of $x$ lifted as deep as the filtration of $\beta$ ([`Ktilde::homotopy`] on the cells
/// below each, read lazily). Its class in the homology of the transferred complex is checked
/// against that of the table's product.
fn e1_products(k: &Ktilde, table: Option<(&TauExt, &str)>, max_n: i32) -> anyhow::Result<()> {
    use ext::{
        ctau::{OpTable, QAlgebra},
        ctau_dual::{DualOptions, Maps},
        ctau_scale::{
            BackboneSource, Complex, OpTables, ScaledExt, StreamedBackbone, needed_operations,
            set_keep_combos,
        },
        koszul_lift::Prepared,
        motivic::{
            partial::PartialComplex,
            tensored::theta::Thetas,
            transfer::{Elements, Transfer},
        },
        save::ZarrSaveStore,
    };
    let dir = PathBuf::from(std::env::args().nth(1).unwrap());
    let max_s_beta: i32 = std::env::var("PATHS_MAX_S").map_or(Ok(5), |v| v.parse())?;
    let max_t_beta: i32 = std::env::var("PATHS_MAX_T").map_or(Ok(24), |v| v.parse())?;
    let first: u32 = std::env::var("E1_FIRST").map_or(Ok(16), |v| v.parse())?;
    let start = Instant::now();
    let n_e1 = max_n + 1;
    let cx = Complex::sphere();
    let mut shifts: Vec<u128> = vec![0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12];
    shifts.extend((0..4).map(|j| 1u128 << j));
    shifts.sort_unstable();
    shifts.dedup();
    set_keep_combos(true);
    let store = ZarrSaveStore::create(&dir)?;
    let algebra = Arc::new(MilnorAlgebra::new(TWO, false));
    let ops = OpTable::new(Arc::clone(&algebra));
    let (max_a, max_ta) = ScaledExt::backbone_range(n_e1);
    let sbb = StreamedBackbone::read(&store, &algebra, &ops, max_a, &max_ta)?;
    let q_degree = n_e1 / 2 + 2;
    let mut q = QAlgebra::new(q_degree, q_degree as u32);
    q.set_memo_limit(1 << 31);
    let tables = OpTables::new(
        &q,
        Some(&needed_operations(
            sbb.operations(ScaledExt::reach(n_e1)),
            &shifts,
        )),
        q_degree,
    );
    q.clear_memo();
    let e1 = ScaledExt::new(&q, &sbb, &tables, cx.clone(), n_e1);
    let max_stem = n_e1 + 3;
    let max_h = n_e1 + 2;
    let max_t = max_stem + max_h + 1;
    let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min((max_stem + a) / 2 + 2))?;
    let source = D1Source::new(&bb, max_h, max_t);
    let thetas = Thetas::new(&source, &bb, max_t / 2, max_stem);
    let max_s = max_n + 2;
    let elements = Elements::new(&e1, max_s, |_| true);
    let mut complex = PartialComplex::new(
        elements.weights(),
        elements.filtrations(),
        elements.degrees(),
        first,
    );
    let dual = {
        let bsource = BackboneSource::open(&store, &algebra, &ops, max_a, &max_ta, None)?;
        let scratch = std::env::temp_dir().join(format!("e1_products_{}", std::process::id()));
        std::fs::create_dir_all(&scratch)?;
        let (dual, _) = ext::ctau_dual::export(
            &q,
            &bsource,
            &tables,
            &cx,
            n_e1,
            &Maps::Products,
            &|_| true,
            &scratch,
            &DualOptions {
                in_flight: 8,
                products: Vec::new(),
                max_h: 4,
            },
        )?;
        std::fs::remove_dir_all(&scratch)?;
        dual
    };
    // The terms tau^p P(R) g, p >= 1, of D(x (x) 1) of the lift k is built on.
    let lean = &*k.lift;
    let lifts = |x: ext::koszul_lift::Classical| -> Prepared {
        let g0: Gen = (x.0, x.1, Default::default());
        let Some(&g) = lean.id.get(&g0) else {
            return Prepared::new(Vec::new());
        };
        let d = lean.deg[g as usize];
        let mut terms = Vec::new();
        for (g2, b) in k.apply_d(&[(g, 0)], d) {
            let cd = d - lean.deg[g2 as usize];
            let e = k.weight[g as usize] - k.term_weight((g2, b), d);
            let m = k.ac.basis_element(cd, b);
            if e < 1 || m.q_part != 0 {
                continue;
            }
            let r: Vec<u32> = m.p_part.iter().map(|x| x as u32).collect();
            terms.push((pack(r.iter().copied()), lean.gens[g2 as usize], e as u32));
        }
        Prepared::new(terms)
    };
    let mut transfer =
        Transfer::new((&q, &sbb, &cx, &e1), &source, &thetas, &dual).with_lifts(lifts);
    let all: Vec<usize> = (0..elements.len()).collect();
    for (x, column) in transfer.columns(&elements, &all, 1, &complex.known) {
        complex.columns[x].extend(column);
    }
    let homology = complex.homology(max_n + 2);
    eprintln!(
        "E_1: {} elements, {} classes, {:.1?}",
        elements.len(),
        homology.classes.len(),
        start.elapsed()
    );
    // The chains of the functionals at each key, as cells of K~.
    let chains: DashMap<(i32, i32, i32), Arc<Vec<Vec<u32>>>> = DashMap::new();
    let chains_at = |key: (i32, i32, i32)| -> Arc<Vec<Vec<u32>>> {
        if let Some(c) = chains.get(&key) {
            return Arc::clone(&c);
        }
        let cells = transfer.projection_cells(key, first);
        let v: Arc<Vec<Vec<u32>>> = Arc::new(
            cells
                .into_iter()
                .map(|c| {
                    let mut v: Vec<u32> =
                        c.iter().filter_map(|g| lean.id.get(g).copied()).collect();
                    v.sort_unstable();
                    v
                })
                .collect(),
        );
        chains.insert(key, Arc::clone(&v));
        v
    };
    // The keys of a filtration and degree.
    let keys = |s: i32, t: i32| -> Vec<(i32, i32, i32)> {
        (0..=s)
            .filter(|&kk| (t - kk) % 2 == 0)
            .map(|kk| (s - kk, (t - kk) / 2, kk))
            .collect()
    };
    // The E_1 cocycle of the values `value` on the cells of the chains at a filtration and degree.
    let e1_cocycle = |s: i32, t: i32, value: &dyn Fn(u32) -> bool| -> Vec<u32> {
        let mut out = Vec::new();
        for key in keys(s, t) {
            let ch = chains_at(key);
            if ch.is_empty() {
                continue;
            }
            let vals: Vec<bool> = ch
                .iter()
                .map(|c| c.iter().filter(|&&g| value(g)).count() % 2 == 1)
                .collect();
            out.extend(transfer.elements_of(&elements, key, &vals));
        }
        out.sort_unstable();
        out
    };
    let deg = &lean.deg;
    // A cocycle of E_1 by its coordinates at each key; read on a cell z of K~ as the cocycle
    // iota_infty u there, through iota_infty^T of z.
    type Cocycle = FxHashMap<(i32, i32, i32), FxHashSet<u32>>;
    let iota: DashMap<u32, Arc<Vec<((i32, i32, i32), Vec<u32>)>>> = DashMap::new();
    let on_e1 = |els: &[u32]| -> Cocycle {
        let mut out: Cocycle = FxHashMap::default();
        for &e in els {
            let (key, v) = transfer.element_cochain(&elements, e);
            let slot = out.entry(key).or_default();
            for p in v {
                if !slot.insert(p) {
                    slot.remove(&p);
                }
            }
        }
        out
    };
    let value_of = |u: &Cocycle, z: u32| -> bool {
        let chains = match iota.get(&z) {
            Some(c) => Arc::clone(&c),
            None => {
                let c = match transfer.locate(&lean.gens[z as usize], deg[z as usize]) {
                    Some((key, p)) => transfer.iota_transpose(key, &[p]),
                    None => Vec::new(),
                };
                let c = Arc::new(c);
                iota.insert(z, Arc::clone(&c));
                c
            }
        };
        (chains.iter())
            .map(|(key, c)| {
                u.get(key)
                    .map_or(0, |set| c.iter().filter(|p| set.contains(p)).count())
            })
            .sum::<usize>()
            % 2
            == 1
    };
    // A factor: its cocycle and (h, t, w).
    type Factor = (Arc<Cocycle>, (i32, i32, i32));
    let reached = std::sync::atomic::AtomicUsize::new(0);
    // The contracting homotopy on one term (u, b) of degree d, kept: s is linear, and the terms
    // are shared by the chain maps of every class.
    let s_memo: DashMap<(motivic_products::Cell, i32), Arc<Vec<motivic_products::Cell>>> =
        DashMap::new();
    let s_of = |e: motivic_products::Cell, d: i32| -> Arc<Vec<motivic_products::Cell>> {
        if let Some(v) = s_memo.get(&(e, d)) {
            return Arc::clone(&v);
        }
        let v = Arc::new(k.homotopy(k.level[e.0 as usize] + 1, d, i32::MAX, &[e]));
        s_memo.insert((e, d), Arc::clone(&v));
        v
    };
    // D on a cell, kept: the chain maps of every (h, t) read it.
    let d_memo: DashMap<u32, Arc<Vec<motivic_products::Cell>>> = DashMap::new();
    let d_of = |z: u32| -> Arc<Vec<motivic_products::Cell>> {
        if let Some(v) = d_memo.get(&z) {
            return Arc::clone(&v);
        }
        let v = Arc::new(k.apply_d(&[(z, 0)], deg[z as usize]));
        d_memo.insert(z, Arc::clone(&v));
        v
    };
    // The classes of b x for each row (b, x) of indices into `factors`: b of the chain map of x
    // lifted to the filtration of b, read on the cells of the chains of E_1 only. The chain maps
    // of the classes x of one (h, t) are lifted together, each term carrying its coefficients for
    // all of them as bits.
    let products = |factors: &[Factor], rows: &[(u32, u32)]| -> Vec<Option<Vec<(u32, u32)>>> {
        let mut groups: BTreeMap<(i32, i32), (Vec<u32>, Vec<(usize, u32, usize)>)> =
            BTreeMap::new();
        let mut slot_of: FxHashMap<u32, usize> = FxHashMap::default();
        for (id, &(b, x)) in rows.iter().enumerate() {
            let (sx, tx, _) = factors[x as usize].1;
            let g = groups.entry((sx, tx)).or_default();
            let j = *slot_of.entry(x).or_insert_with(|| {
                g.0.push(x);
                g.0.len() - 1
            });
            g.1.push((id, b, j));
        }
        let groups: Vec<_> = groups.into_iter().collect();
        let got: Vec<Vec<(usize, Option<Vec<(u32, u32)>>)>> = groups
            .into_maybe_par_iter()
            .map(|((sx, tx), (xs, mut rows))| {
                let started = Instant::now();
                let words = xs.len().div_ceil(64);
                // The x whose cocycles take the value one on a cell of the bottom level.
                let bottom = |z: u32| -> Bits {
                    let mut bits = vec![0u64; words];
                    for (j, &x) in xs.iter().enumerate() {
                        if value_of(&factors[x as usize].0, z) {
                            bits[j / 64] |= 1 << (j % 64);
                        }
                    }
                    bits
                };
                let mut lift = BatchLift {
                    k,
                    at: (sx, tx),
                    words,
                    bottom: &bottom,
                    s_of: &s_of,
                    d_of: &d_of,
                    memo: FxHashMap::default(),
                };
                rows.sort_unstable_by_key(|r| r.1);
                let mut out = Vec::new();
                for same in rows.chunk_by(|a, b| a.1 == b.1) {
                    let b = same[0].1;
                    let (ub, (sb, tb, wb)) = &factors[b as usize];
                    let (s, t) = (sb + sx, tb + tx);
                    // b x on each cell of the chains at (s, t), for every x.
                    let mut on: FxHashMap<u32, Bits> = FxHashMap::default();
                    // The value of b on each cell read.
                    let mut b_on: FxHashMap<u32, bool> = FxHashMap::default();
                    for key in keys(s, t) {
                        for chain in chains_at(key).iter() {
                            for &g in chain {
                                if on.contains_key(&g) {
                                    continue;
                                }
                                let mut bits = vec![0u64; words];
                                if k.level[g as usize] == s && deg[g as usize] == t {
                                    for ((c, i), v) in lift.of(g).iter() {
                                        if *i != 0 || deg[*c as usize] != *tb {
                                            continue;
                                        }
                                        if *b_on.entry(*c).or_insert_with(|| value_of(ub, *c)) {
                                            xor_bits(&mut bits, v);
                                        }
                                    }
                                }
                                on.insert(g, bits);
                            }
                        }
                    }
                    for &(id, _, j) in same {
                        let w = wb + factors[xs[j] as usize].1.2;
                        let got = e1_cocycle(s, t, &|g| {
                            on.get(&g).is_some_and(|v| v[j / 64] >> (j % 64) & 1 == 1)
                        });
                        out.push((id, homology.classify(&got, w)));
                    }
                }
                reached.fetch_add(lift.memo.len(), std::sync::atomic::Ordering::Relaxed);
                if std::env::var("E1_GROUP_TIMES").is_ok() && started.elapsed().as_secs_f64() > 0.5 {
                    let deepest = rows.iter().map(|r| factors[r.1 as usize].1.0).max();
                    eprintln!(
                        "group ({sx}, {tx}): {} classes, {} rows, deepest {deepest:?}, {} cells, {:.1?}",
                        xs.len(),
                        rows.len(),
                        lift.memo.len(),
                        started.elapsed()
                    );
                }
                out
            })
            .collect();
        let mut out: Vec<Option<Vec<(u32, u32)>>> = vec![None; rows.len()];
        for (id, v) in got.into_iter().flatten() {
            out[id] = v;
        }
        out
    };
    let t1 = Instant::now();
    let Some((kext, path)) = table else {
        return e1_ring(&homology, max_n, &|classes, pairs| {
            let factors: Vec<Factor> = (classes.iter())
                .map(|c| (Arc::new(on_e1(&c.rep)), (c.h, c.t, c.w)))
                .collect();
            products(&factors, pairs)
        });
    };
    let text = std::fs::read_to_string(path)?;
    let mut rows: Vec<(u32, u32, String)> = Vec::new();
    for line in text.lines() {
        let mut it = line.split(' ');
        let y: u32 = it.next().unwrap().parse()?;
        let x: u32 = it.next().unwrap().parse()?;
        // The factor of smaller degree acts.
        let (cy, cx) = (&kext.classes[y as usize], &kext.classes[x as usize]);
        let (y, x) = if (cx.t, cx.h) < (cy.t, cy.h) && cx.h >= 1 {
            (x, y)
        } else {
            (y, x)
        };
        let c = &kext.classes[y as usize];
        if c.h >= 1 && c.h <= max_s_beta && c.t <= max_t_beta {
            rows.push((y, x, it.next().unwrap().to_string()));
        }
    }
    let mut by_beta: BTreeMap<(i32, i32), usize> = BTreeMap::new();
    for (y, _, _) in &rows {
        let c = &kext.classes[*y as usize];
        *by_beta.entry((c.h, c.t)).or_default() += 1;
    }
    eprintln!("rows by (s, t) of the factor that acts: {by_beta:?}");
    // The factors of the table's classes, as the cocycles of E_1 of their cocycles of K~.
    let factor = |c: u32| -> Factor {
        let c = &kext.classes[c as usize];
        let rep: FxHashSet<u32> = c.rep.iter().copied().collect();
        let e = e1_cocycle(c.h, c.t, &|g| rep.contains(&g));
        (Arc::new(on_e1(&e)), (c.h, c.t, c.w))
    };
    let mut index: FxHashMap<u32, u32> = FxHashMap::default();
    let mut factors: Vec<Factor> = Vec::new();
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    for (y, x, _) in &rows {
        let mut at = |c: u32| {
            *index.entry(c).or_insert_with(|| {
                factors.push(factor(c));
                factors.len() as u32 - 1
            })
        };
        let (y, x) = (at(*y), at(*x));
        pairs.push((y, x));
    }
    let got: Vec<(usize, Option<Vec<(u32, u32)>>)> =
        products(&factors, &pairs).into_iter().enumerate().collect();
    // The table's product as a cocycle of K~, then on E_1.
    let results: Vec<(bool, bool)> = (got.into_maybe_par_iter())
        .map(|(id, a)| {
            let (y, x, want) = &rows[id];
            let w = kext.classes[*y as usize].w + kext.classes[*x as usize].w;
            let (s, t) = (
                kext.classes[*y as usize].h + kext.classes[*x as usize].h,
                kext.classes[*y as usize].t + kext.classes[*x as usize].t,
            );
            let mut zc: Vec<u32> = Vec::new();
            if want != "0" {
                for term in want.split(',') {
                    let c: u32 = term.split(':').next().unwrap().parse().unwrap();
                    zc.extend(&kext.classes[c as usize].rep);
                }
            }
            zc.sort_unstable();
            let zc: FxHashSet<u32> = (zc.chunk_by(|a, b| a == b))
                .filter(|r| r.len() % 2 == 1)
                .map(|r| r[0])
                .collect();
            let wantc = e1_cocycle(s, t, &|g| zc.contains(&g));
            let b = homology.classify(&wantc, w);
            (a.is_some() && a == b, a.is_none())
        })
        .collect();
    let same = results.iter().filter(|r| r.0).count();
    let unread = results.iter().filter(|r| r.1).count();
    eprintln!(
        "E1 products: {} rows, {same} agree, {} differ ({unread} not classified), {} cells read, {:.1?}",
        rows.len(),
        rows.len() - same,
        reached.into_inner(),
        t1.elapsed()
    );
    Ok(())
}

/// Coefficients over a set of classes, one bit each.
type Bits = Vec<u64>;

/// Adds `b` to `a`.
fn xor_bits(a: &mut Bits, b: &Bits) {
    a.iter_mut().zip(b).for_each(|(a, b)| *a ^= b);
}

/// A sum of terms with coefficients in [`Bits`], the coefficients held in one array.
struct Accumulator {
    words: usize,
    slot: FxHashMap<motivic_products::Cell, u32>,
    cells: Vec<motivic_products::Cell>,
    bits: Vec<u64>,
}

impl Accumulator {
    /// The empty sum, with coefficients of `words` words.
    fn new(words: usize) -> Self {
        Self {
            words,
            slot: FxHashMap::default(),
            cells: Vec::new(),
            bits: Vec::new(),
        }
    }

    /// Adds `bits` times the term `c`.
    fn add(&mut self, c: motivic_products::Cell, bits: &[u64]) {
        let w = self.words;
        let i = *self.slot.entry(c).or_insert_with(|| {
            self.cells.push(c);
            self.bits.resize(self.bits.len() + w, 0);
            self.cells.len() as u32 - 1
        }) as usize;
        (self.bits[i * w..(i + 1) * w].iter_mut())
            .zip(bits)
            .for_each(|(a, b)| *a ^= b);
    }

    /// The terms with a coefficient not zero.
    fn terms(&self) -> impl Iterator<Item = (motivic_products::Cell, &[u64])> {
        (self
            .cells
            .iter()
            .zip(self.bits.chunks_exact(self.words.max(1))))
        .filter(|(_, b)| b.iter().any(|&w| w != 0))
        .map(|(&c, b)| (c, b))
    }
}

/// The chain maps $G$ of the classes of one $(h, t)$ of [`Ktilde`], lifted together along
/// [`Ktilde::homotopy`]: $G(z) = s\bigl(\sum \theta\, G(z')\bigr)$ over the terms $\theta z'$ of
/// $D z$ with $\theta$ of positive degree, each term of $G(z)$ carrying its coefficient for every
/// class as a bit.
struct BatchLift<'c> {
    k: &'c Ktilde<'c>,
    /// The filtration and degree of the classes.
    at: (i32, i32),
    /// The words of [`Bits`] for the classes.
    words: usize,
    /// The classes whose cocycles take the value one on a cell of their level.
    bottom: &'c dyn Fn(u32) -> Bits,
    /// The contracting homotopy on one term of a degree.
    s_of: &'c dyn Fn(motivic_products::Cell, i32) -> Arc<Vec<motivic_products::Cell>>,
    /// $D$ on a cell.
    d_of: &'c dyn Fn(u32) -> Arc<Vec<motivic_products::Cell>>,
    /// $G$ on the cells lifted.
    memo: FxHashMap<u32, Arc<Vec<(motivic_products::Cell, Bits)>>>,
}

impl BatchLift<'_> {
    /// $G(z)$ for every class, by term.
    fn of(&mut self, z: u32) -> Arc<Vec<(motivic_products::Cell, Bits)>> {
        let (k, (sx, tx)) = (self.k, self.at);
        let deg = &k.lift.deg;
        let (lz, dz) = (k.level[z as usize], deg[z as usize]);
        if lz == sx {
            if dz != tx {
                return Arc::new(Vec::new());
            }
            let bits = (self.bottom)(z);
            return Arc::new(if bits.iter().any(|&w| w != 0) {
                vec![((k.unit, 0), bits)]
            } else {
                Vec::new()
            });
        }
        if let Some(v) = self.memo.get(&z) {
            return Arc::clone(v);
        }
        let mut sum = Accumulator::new(self.words);
        for &(z2, c) in (self.d_of)(z).iter() {
            let cd = dz - deg[z2 as usize];
            let left = k.level[z2 as usize] - sx;
            // Each step lowers the degree by at least one.
            if cd < 1 || deg[z2 as usize] - tx < left {
                continue;
            }
            let below = self.of(z2);
            let db = deg[z2 as usize] - tx;
            for ((u, b), bits) in below.iter() {
                let bu = db - deg[*u as usize];
                for &i in k.ac.mul(cd, c, bu, *b).iter() {
                    sum.add((*u, i), bits);
                }
            }
        }
        let mut lifted = Accumulator::new(self.words);
        for (e, bits) in sum.terms() {
            for &c in (self.s_of)(e, dz - tx).iter() {
                lifted.add(c, bits);
            }
        }
        let mut v: Vec<_> = (lifted.terms()).map(|(c, b)| (c, b.to_vec())).collect();
        v.sort_unstable_by_key(|e| e.0);
        let v = Arc::new(v);
        self.memo.insert(z, Arc::clone(&v));
        v
    }
}

/// The products of the classes of `homology` (of the page of stems through `max_n`) by its algebra
/// generators over $\mathbb{F}_2[\tau]$, which it chooses: `products` gives the classes of $b x$
/// for pairs $(b, x)$ of classes, $b$ the one that acts. A product of degree $T$ is decomposable
/// exactly if it lies, modulo $\tau$, in the span of the products $g z$, $g$ a generator of degree
/// at most $T / 2$; so the generators are chosen in the bands of degree $[1, 1], [2, 3], [4, 7],
/// \dots$, each after the products of those before it; of a pair, the factor of smaller stem acts. With `E1_RING=<out>`, writes the products
/// to <out> as "generator class product" (each term class:power, 0 for none, ? if not read),
/// the generators to <out>.generators and the classes "id h t w" to <out>.classes.
fn e1_ring(
    homology: &TauExt,
    max_n: i32,
    products: &dyn Fn(&[TauClass], &[(u32, u32)]) -> Vec<Option<Vec<(u32, u32)>>>,
) -> anyhow::Result<()> {
    let start = Instant::now();
    let classes = &homology.classes;
    let max_s = max_n + 2;
    let order = |c: u32| {
        let k = &classes[c as usize];
        (k.t, k.h, c)
    };
    let stem = |c: u32| classes[c as usize].t - classes[c as usize].h;
    let positive: Vec<u32> = (0..classes.len() as u32)
        .filter(|&c| classes[c as usize].h >= 1 && stem(c) <= max_n)
        .collect();
    let max_t = positive
        .iter()
        .map(|&c| classes[c as usize].t)
        .max()
        .unwrap_or(0);
    let mut is_generator = vec![false; classes.len()];
    let mut generators: Vec<u32> = Vec::new();
    let mut rows: Vec<(u32, u32, Option<Vec<(u32, u32)>>)> = Vec::new();
    // The power-0 parts of the products of each (h, t, w), and whether one was not read.
    let mut landing: FxHashMap<(i32, i32, i32), (Vec<Vec<u32>>, bool)> = FxHashMap::default();
    let (mut lo, mut hi) = (1, 1);
    let mut uncertain = 0usize;
    while lo <= max_t {
        // The generators of the band: the classes of each (h, t, w) off the span of the products.
        let mut at: BTreeMap<(i32, i32, i32), Vec<u32>> = BTreeMap::new();
        for &c in &positive {
            let k = &classes[c as usize];
            if (lo..=hi).contains(&k.t) && k.h <= max_s {
                at.entry((k.h, k.t, k.w)).or_default().push(c);
            }
        }
        let mut new = Vec::new();
        for (key, cs) in at {
            let (vectors, unread) = landing.remove(&key).unwrap_or_default();
            if unread {
                uncertain += 1;
            }
            // Reduced with pivots their largest classes; the classes not pivots are generators.
            let mut pivots: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
            for mut v in vectors {
                v.sort_unstable();
                while let Some(&top) = v.last() {
                    match pivots.get(&top) {
                        Some(p) => v = ext::motivic_sphere::xor_sorted(&v, p),
                        None => break,
                    }
                }
                if let Some(&top) = v.last() {
                    pivots.insert(top, v);
                }
            }
            new.extend(cs.into_iter().filter(|c| !pivots.contains_key(c)));
        }
        for &g in &new {
            is_generator[g as usize] = true;
        }
        generators.extend(&new);
        // The products of the new generators by every class, the smaller acting.
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        let mut rows_of: Vec<(u32, u32)> = Vec::new();
        for &g in &new {
            for &x in &positive {
                // The product with an earlier generator was taken with that one.
                if is_generator[x as usize] && order(x) < order(g) {
                    continue;
                }
                let (cg, cx) = (&classes[g as usize], &classes[x as usize]);
                if stem(g) + stem(x) > max_n || cg.h + cx.h > max_s {
                    continue;
                }
                rows_of.push((g, x));
                // The factor of smaller stem acts: the chain map of the other is lifted over
                // the cells of stem at most that above it.
                let depth = |c: u32| (stem(c), classes[c as usize].h, c);
                pairs.push(if depth(x) < depth(g) { (x, g) } else { (g, x) });
            }
        }
        let t = Instant::now();
        let got = products(classes, &pairs);
        for ((g, x), v) in rows_of.into_iter().zip(got) {
            let (cg, cx) = (&classes[g as usize], &classes[x as usize]);
            let key = (cg.h + cx.h, cg.t + cx.t, cg.w + cx.w);
            let slot = landing.entry(key).or_default();
            match &v {
                Some(terms) => slot
                    .0
                    .push(terms.iter().filter(|t| t.1 == 0).map(|t| t.0).collect()),
                None => slot.1 = true,
            }
            rows.push((g, x, v));
        }
        eprintln!(
            "band [{lo}, {hi}]: {} generators, {} products, {:.1?}",
            new.len(),
            pairs.len(),
            t.elapsed()
        );
        (lo, hi) = (hi + 1, 2 * hi + 1);
    }
    let unread = rows.iter().filter(|r| r.2.is_none()).count();
    eprintln!(
        "E1 ring: {} classes, {} generators, {} products ({unread} not read), {uncertain} \
         bidegrees with a product not read, {:.1?}",
        positive.len(),
        generators.len(),
        rows.len(),
        start.elapsed()
    );
    let mut by_stem: BTreeMap<i32, usize> = BTreeMap::new();
    for &g in &generators {
        *by_stem.entry(stem(g)).or_default() += 1;
    }
    eprintln!("generators by stem: {by_stem:?}");
    if let Ok(out) = std::env::var("E1_RING") {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(&out)?);
        for (g, x, v) in &rows {
            let p = match v {
                None => "?".to_string(),
                Some(t) if t.is_empty() => "0".to_string(),
                Some(t) => (t.iter().map(|(c, p)| format!("{c}:{p}")))
                    .collect::<Vec<_>>()
                    .join(","),
            };
            writeln!(f, "{g} {x} {p}")?;
        }
        let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{out}.generators"))?);
        for g in &generators {
            writeln!(f, "{g}")?;
        }
        let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{out}.classes"))?);
        for (i, c) in classes.iter().enumerate() {
            writeln!(f, "{i} {} {} {}", c.h, c.t, c.w)?;
        }
    }
    // E1_RING_CHECK=<table>: the generators of each (h, t, w) against those of <table>.generators
    // (with <table>.classes, "id h stem w"), on the stems through `max_n` less two, which both
    // take.
    if let Ok(table) = std::env::var("E1_RING_CHECK") {
        let text = std::fs::read_to_string(format!("{table}.classes"))?;
        let degree: FxHashMap<u32, (i32, i32, i32)> = (text.lines())
            .map(|l| {
                let v: Vec<i32> = l.split(' ').take(4).map(|x| x.parse().unwrap()).collect();
                (v[0] as u32, (v[1], v[1] + v[2], v[3]))
            })
            .collect();
        let mut count: BTreeMap<(i32, i32, i32), (usize, usize)> = BTreeMap::new();
        for l in std::fs::read_to_string(format!("{table}.generators"))?.lines() {
            let d = degree[&l.parse::<u32>()?];
            if d.1 - d.0 <= max_n - 2 {
                count.entry(d).or_default().0 += 1;
            }
        }
        for &g in &generators {
            let c = &classes[g as usize];
            if stem(g) <= max_n - 2 {
                count.entry((c.h, c.t, c.w)).or_default().1 += 1;
            }
        }
        let differ: Vec<_> = count.iter().filter(|(_, c)| c.0 != c.1).collect();
        eprintln!(
            "generators against the table: {} bidegrees, {} differ: {:?}",
            count.len(),
            differ.len(),
            &differ[..differ.len().min(20)]
        );
    }
    Ok(())
}

/// The CPU time of the process so far, user and system, in seconds.
fn cpu_seconds() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    // The numeric fields after the command name (in parentheses) and the state: utime and stime
    // are the 11th and 12th of them, in ticks of a hundredth of a second.
    let rest = stat.rsplit(')').next().unwrap_or("");
    let f: Vec<f64> = rest
        .split_whitespace()
        .filter_map(|x| x.parse().ok())
        .collect();
    (f.get(10).copied().unwrap_or(0.0) + f.get(11).copied().unwrap_or(0.0)) / 100.0
}
