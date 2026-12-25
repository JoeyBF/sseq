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
    koszul_lift::{Build, D1Source, KoszulLift, LeanLift, gen_degree, gen_weight},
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
    ctil: Map<(R, R), Arc<[u32]>>,
    star: Map<(R, Km), Arc<[Km]>>,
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

    /// c - eps on P(R), P(S), both nonzero: the masks F of the Q^F, tau implicit.
    fn ctilde(&self, a: R, b: R) -> Arc<[u32]> {
        if let Some(v) = self.ctil.get(&(a, b)) {
            return Arc::clone(&v);
        }
        let dbl = |r: R| pack(unpack(r).into_iter().map(|x| 2 * x));
        let fs: Vec<u32> = self
            .classical(dbl(a), dbl(b))
            .into_iter()
            .filter_map(|t| {
                let t = unpack(t);
                (t.iter().all(|&x| x <= 1) && !t.is_empty()).then(|| {
                    t.iter()
                        .enumerate()
                        .filter(|(_, x)| **x == 1)
                        .map(|(i, _)| 1u32 << i)
                        .sum()
                })
            })
            .collect();
        let v: Arc<[u32]> = normalize(fs).into();
        self.ctil.insert((a, b), Arc::clone(&v));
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
            for i in 0..n - 1 {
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
fn compose<B: Backbone + Sync>(
    c: &Ctx<'_, B>,
    op2: &[(Km, R)],
    op1: &[(Km, R)],
    out: &mut Vec<(Km, R)>,
) {
    for &(k1, b1) in op1 {
        for &(a, rest) in c.splits(b1).iter() {
            for &(k2, b2) in op2 {
                let ak2 = c.star(a, k2);
                if ak2.is_empty() {
                    continue;
                }
                for &(bb, c3) in c.splits(rest).iter() {
                    for &(d, e) in c.splits(b2).iter() {
                        // c(bb, d) - eps(bb) eps(d) vanishes when exactly one is 1.
                        let cs: Arc<[u32]> = match (bb == 0, d == 0) {
                            (true, true) => Arc::from([0u32]),
                            (false, false) => c.ctilde(bb, d),
                            _ => continue,
                        };
                        if cs.is_empty() {
                            continue;
                        }
                        let prods = c.bmul(c3, e);
                        for k in ak2.iter() {
                            let Some(k12) = kmul(&k1, k) else { continue };
                            for &f in cs.iter() {
                                let Some(kk) = kmul(&k12, &(f, L::default())) else {
                                    continue;
                                };
                                out.extend(prods.iter().map(|&p| (kk, p)));
                            }
                        }
                    }
                }
            }
        }
    }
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
    let lean = KoszulLift::new_box(&bb, max_h, max_t, box_n, Build::Lean).lean();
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
        ctil: Default::default(),
        star: Default::default(),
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
    let build = || -> Vec<Vec<Vec<(u32, u16, u8)>>> {
        (0..lean.gens.len())
            .into_maybe_par_iter()
            .map(|gi| {
                let g = lean.gens[gi];
                let (a, x, k) = g;
                let mut terms: FxHashSet<(u32, u16)> = FxHashSet::default();
                // Depth-first over paths x = y_0 -> y_1 -> ... with the b's.
                let mut stack: Vec<((i32, u32), i32, Vec<R>)> = vec![(x, a, vec![])];
                while let Some((y, ay, bs)) = stack.pop() {
                    if !bs.is_empty() {
                        PATHS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let m = c.mu(&bs);
                        APPLIED.fetch_add(m.len(), std::sync::atomic::Ordering::Relaxed);
                        for ((f, l), beta) in m.iter() {
                            let (f, l) = (*f, *l);
                            let Some((_, kl)) = kmul(&(0, k), &(0, l)) else {
                                continue;
                            };
                            for &(b1, b2) in c.splits(*beta).iter() {
                                let Some((od, oi)) = index_of(f, b1) else {
                                    continue;
                                };
                                let targets = if b2 == 0 {
                                    vec![kl]
                                } else {
                                    source.act(b2, kl).to_vec()
                                };
                                for k2 in targets {
                                    let g2 = (ay, y, k2);
                                    let Some(&j) = lean.id.get(&g2) else { continue };
                                    assert_eq!(
                                        gen_degree(&g) - gen_degree(&g2),
                                        od,
                                        "{g:?} -> {g2:?}"
                                    );
                                    toggle(&mut terms, (j, oi));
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
                let mut out: Vec<(u32, u16, u8)> = terms
                    .into_iter()
                    .filter_map(|(j, oi)| {
                        let od = gen_degree(&g) - gen_degree(&lean.gens[j as usize]);
                        let e =
                            gen_weight(&g) - gen_weight(&lean.gens[j as usize]) - op_weight(od, oi);
                        if e < 0 {
                            negative.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            return None;
                        }
                        Some((j, oi, e as u8))
                    })
                    .collect();
                out.sort_unstable();
                vec![out]
            })
            .collect()
    };
    let t0 = Instant::now();
    let _ = build();
    let first = t0.elapsed();
    let t1 = Instant::now();
    let d = build();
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
    if std::env::var("NOCHECK").is_ok() {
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
