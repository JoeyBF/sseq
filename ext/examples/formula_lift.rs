//! Scratch: builds the lifted differential from a proposed closed formula and checks it.
//!
//! Usage: `formula_lift <save copy> <max stem>`.

use std::{collections::BTreeMap, path::PathBuf, sync::Arc, time::Instant};

use algebra::{
    Algebra, MilnorAlgebra, MotivicMilnorAlgebra,
    milnor_algebra::{MilnorBasisElement, PPart},
    motivic::milnor::{Bigraded, Dual, Monomial},
};
use dashmap::DashMap;
use ext::{
    ctau::{PackedXi, XI_BITS, pack, unpack},
    koszul_lift::{Build, D1Source, KoszulLift, LeanLift, gen_weight},
    motivic_products::Ktilde,
    motivic_sphere::{SavedBackbone, TauExt},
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

fn main() -> anyhow::Result<()> {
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
    let mut lift = KoszulLift::new_box(&bb, max_h, max_t, box_n, Build::Lean);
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
    let build = || -> Vec<Vec<Vec<(u32, u16, u8)>>> {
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
            if std::env::var("LEVELS").is_ok() {
                for v in by_a.values() {
                    v.as_slice().into_maybe_par_iter().for_each(|&x| {
                        sums(&c, &bb, &memo, x);
                    });
                }
            } else {
                xs.as_slice()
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
                for e in log.iter().take(6) {
                    eprintln!(
                        "    {:.2?} (reducing {:.2?}) {:?} {} terms",
                        e.0, e.1, e.2, e.3
                    );
                }
                log.clear();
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
        let stamp = std::sync::atomic::AtomicU32::new(1);
        eprintln!(
            "  group {:.2?}, {} groups",
            t.elapsed(),
            grouped.values().map(|o| o.groups.len()).sum::<usize>()
        );
        let t = Instant::now();
        // The cells of each gamma_K together, so that the action on gamma_K gamma_l is shared
        // by every generator and stays in a small table.
        let mut by_k: FxHashMap<L, Vec<usize>> = FxHashMap::default();
        for (gi, g) in lean.gens.iter().enumerate() {
            by_k.entry(g.2).or_default().push(gi);
        }
        let mut tasks: Vec<(L, Vec<usize>)> = by_k.into_iter().collect();
        // The largest first, for the balance.
        tasks.sort_unstable_by_key(|(_, v)| std::cmp::Reverse(v.len()));
        let done: Vec<Vec<(usize, Vec<(u32, u16, u8)>)>> = tasks
            .into_maybe_par_iter()
            .with_max_len(1)
            .map(|(k, cells)| {
                // By the number of (b2, l), the numbered K' in chi(P(b2)) gamma_K gamma_l, valid
                // for the entries with this task's stamp.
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
        let mut out: Vec<Vec<Vec<(u32, u16, u8)>>> = vec![Vec::new(); lean.gens.len()];
        for (gi, v) in done.into_iter().flatten() {
            out[gi] = vec![v];
        }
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
        out
    };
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
