//! The lifted differential with every $Q_i$ set to zero, solved over the classical Steenrod algebra.

use std::collections::{BTreeMap, hash_map::Entry};
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicUsize, Ordering::Relaxed},
};

use algebra::{Algebra, MilnorAlgebra};
use fp::{
    matrix::{AugmentedMatrix, Matrix, QuasiInverse, Subspace},
    prime::TWO,
    vector::FpVector,
};
use maybe_rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap};
use sseq::coordinates::Bidegree;

use crate::{
    algebraic_novikov::{PackedXi, QMono, pack, qmono_len, unpack, v_degree},
    koszul_lift::{Acting, Classical, D1Source, Orders, Prepared},
    nassau::MilnorSubalgebra,
    tau_lift::{Backbone, Gen, qdeg},
};

/// An element of the classical Milnor algebra in one degree, with $Sq(R)$ for $P(R)$, a bit for
/// each basis element.
type Bits = Box<[u64]>;
/// $\sum c_g \cdot g$ over cells $g = x' \otimes \gamma_L$, sorted by degree of $g$.
type Elt = Vec<(Gen, Bits)>;
/// An [`Elt`] being added to.
type Sum = FxHashMap<Gen, Bits>;
type DashMap<K, V> = dashmap::DashMap<K, V, FxBuildHasher>;

/// The degree of a cell with $|K|$ even, halved.
fn half_degree(g: &Gen) -> i32 {
    g.1.0 + qdeg(&g.2) + (qmono_len(&g.2) / 2) as i32
}

/// $\gamma_K \gamma_L$, if not zero.
fn times(k: &QMono, l: &QMono) -> Option<QMono> {
    let mut out = *k;
    for (a, &b) in out.iter_mut().zip(l) {
        if *a & b != 0 {
            return None;
        }
        *a += b;
    }
    Some(out)
}

/// The monomials $\gamma_K$ with $|K|$ = `len` and halved degree `degree`.
fn monomials(len: u32, degree: i32) -> Vec<QMono> {
    /// Chooses the exponent of `i`, then those below it, with `k[0]` what is left of the length.
    fn rec(i: usize, len: u32, degree: i32, k: &mut QMono, out: &mut Vec<QMono>) {
        if i == 0 {
            if degree == 0 {
                k[0] = len as _;
                out.push(*k);
            }
            return;
        }
        for e in 0..=len.min((degree / v_degree(i)) as u32) {
            k[i] = e as _;
            rec(i - 1, len - e, degree - e as i32 * v_degree(i), k, out);
        }
        k[i] = 0;
    }
    let mut out = Vec::new();
    if degree >= 0 {
        let mut k = QMono::default();
        rec(k.len() - 1, len, degree, &mut k, &mut out);
    }
    out
}

/// The positions of the nonzero bits.
fn ones(v: &[u64]) -> impl Iterator<Item = usize> + '_ {
    v.iter().enumerate().flat_map(|(j, &limb)| {
        let first = (limb != 0).then_some(limb);
        std::iter::successors(first, |l| Some(l & (l - 1)).filter(|&l| l != 0))
            .map(move |l| 64 * j + l.trailing_zeros() as usize)
    })
}

/// Adds `b` to `a`.
#[inline(always)]
fn xor(a: &mut [u64], b: &[u64]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a ^= b;
    }
}

/// Whether every bit is zero.
fn vanishes(v: &[u64]) -> bool {
    v.iter().all(|&l| l == 0)
}

/// The nonzero coefficients of `sum`.
fn collect(sum: Sum) -> Elt {
    let mut out: Elt = sum.into_iter().filter(|(_, v)| !vanishes(v)).collect();
    out.sort_unstable_by_key(|(g, _)| (half_degree(g), *g));
    out
}

/// The products of one $P(R)$ with every $P(S)$ of one degree, as the indices of their terms: they
/// have few, whatever the dimension they land in.
struct Rows {
    /// Where the terms of the `j`-th product start in `terms`, and after them where the last end.
    start: Box<[u32]>,
    terms: Box<[u16]>,
}

/// Bytes of products kept by [`Products`] before it computes the rest as they are needed.
const MAX_TABLE: usize = 32 << 30;

/// A slot for each degree $d$, $R$ of degree $d$ by index, and second degree, allocated for each
/// pair of degrees when first asked for.
struct Slots<T>(Vec<Vec<OnceLock<Box<[OnceLock<T>]>>>>);

impl<T> Slots<T> {
    /// The slots for degrees below `degrees`.
    fn new(degrees: usize) -> Self {
        let row = || (0..degrees).map(|_| OnceLock::new()).collect();
        Self((0..degrees).map(|_| row()).collect())
    }

    /// The slot of the `i`-th of the `dim` $R$ of degree `d`, with second degree `with`.
    fn get(&self, d: i32, dim: usize, i: usize, with: i32) -> &OnceLock<T> {
        let slots = &self.0[d as usize][with as usize];
        &slots.get_or_init(|| (0..dim).map(|_| OnceLock::new()).collect())[i]
    }
}

/// The classical Milnor basis and its products, each computed once.
struct Products {
    algebra: MilnorAlgebra,
    /// The $R$ of each basis element, by degree.
    exponents: Vec<Vec<PackedXi>>,
    /// The degree and index of each $P(R)$.
    labels: FxHashMap<PackedXi, (i32, usize)>,
    /// $P(R) P(S)$ for all $S$ of one degree, by the degree of $R$, its index and the degree of
    /// $S$.
    tables: Slots<Rows>,
    bytes: AtomicUsize,
    /// [`Self::contraction`] by its arguments, laid out as `tables`.
    contractions: Slots<Box<[u32]>>,
}

impl Products {
    /// The products landing in degree at most `max_t`.
    fn new(max_t: i32) -> Self {
        let algebra = MilnorAlgebra::new(TWO, false);
        algebra.compute_basis(max_t);
        let exponents: Vec<Vec<PackedXi>> = (0..=max_t)
            .map(|d| {
                (0..algebra.dimension(d))
                    .map(|i| {
                        let e = algebra.basis_element_from_index(d, i);
                        pack(&e.p_part.iter().collect::<Vec<u32>>())
                    })
                    .collect()
            })
            .collect();
        let labels = (exponents.iter().enumerate())
            .flat_map(|(d, v)| v.iter().enumerate().map(move |(i, &r)| (r, (d as i32, i))))
            .collect();
        Self {
            tables: Slots::new(exponents.len()),
            contractions: Slots::new(exponents.len()),
            bytes: AtomicUsize::new(0),
            algebra,
            exponents,
            labels,
        }
    }

    /// The number of basis elements in degree `d`.
    fn dim(&self, d: i32) -> usize {
        self.exponents[d as usize].len()
    }

    /// The number of words of an element of degree `d`.
    fn words(&self, d: i32) -> usize {
        self.dim(d).div_ceil(64)
    }

    /// Zero in degree `d`.
    fn zero(&self, d: i32) -> Bits {
        vec![0; self.words(d)].into()
    }

    /// The terms of $P(R) P(S)$, for the `i`-th $R$ of degree `dr` and the `j`-th $S$ of degree
    /// `ds`, by way of `scratch`, zero in their degree.
    fn product(
        &self,
        scratch: &mut FpVector,
        (dr, i): (i32, usize),
        (ds, j): (i32, usize),
        mut out: impl FnMut(usize),
    ) {
        self.algebra
            .multiply_basis_elements(scratch.as_slice_mut(), 1, dr, i, ds, j);
        scratch.iter_nonzero().for_each(|(l, _)| out(l));
        scratch.set_to_zero();
    }

    /// The products of the `i`-th $P(R)$ of degree `dr` with degree `ds`, unless [`MAX_TABLE`] is
    /// reached.
    fn rows(&self, dr: i32, i: usize, ds: i32) -> Option<&Rows> {
        let slot = self.tables.get(dr, self.dim(dr), i, ds);
        if slot.get().is_none() && self.bytes.load(Relaxed) > MAX_TABLE {
            return None;
        }
        Some(slot.get_or_init(|| {
            assert!(self.dim(dr + ds) <= 1 << 16, "indices past u16");
            let mut scratch = FpVector::new(TWO, self.dim(dr + ds));
            let (mut start, mut terms) = (vec![0], Vec::new());
            for j in 0..self.dim(ds) {
                self.product(&mut scratch, (dr, i), (ds, j), |l| terms.push(l as u16));
                start.push(terms.len() as u32);
            }
            self.bytes
                .fetch_add(4 * start.len() + 2 * terms.len(), Relaxed);
            Rows {
                start: start.into(),
                terms: terms.into(),
            }
        }))
    }

    /// Adds `c`, of degree `dr`, times each of `right`, of degree `ds`, to what `out` gives for
    /// its cell. Returns the number of products of basis elements.
    fn multiply(
        &self,
        out: &mut Sum,
        (dr, c): (i32, &[u64]),
        (ds, right): (i32, &[(Gen, Bits)]),
    ) -> usize {
        let left: Vec<(usize, Option<&Rows>)> =
            ones(c).map(|i| (i, self.rows(dr, i, ds))).collect();
        let mut pairs = 0;
        for (g, w) in right {
            let v = out.entry(*g).or_insert_with(|| self.zero(dr + ds));
            for &(i, rows) in &left {
                let Some(rows) = rows else {
                    let mut scratch = FpVector::new(TWO, self.dim(dr + ds));
                    for j in ones(w) {
                        self.product(&mut scratch, (dr, i), (ds, j), |l| {
                            v[l / 64] ^= 1 << (l % 64);
                        });
                    }
                    continue;
                };
                for j in ones(w) {
                    let terms = rows.start[j] as usize..rows.start[j + 1] as usize;
                    for &l in &rows.terms[terms] {
                        v[l as usize / 64] ^= 1 << (l % 64);
                    }
                }
            }
            pairs += left.len() * ones(w).count();
        }
        pairs
    }

    /// For each $R$ of degree `d`, the index of $R - R_2$ or `u32::MAX` if that is not defined,
    /// for the `i`-th $R_2$ of degree `d2`.
    fn contraction(&self, d2: i32, i: usize, d: i32) -> &[u32] {
        let slot = self.contractions.get(d2, self.dim(d2), i, d - d2);
        slot.get_or_init(|| {
            let r2 = self.exponents[d2 as usize][i];
            let parts = unpack(r2);
            (self.exponents[d as usize].iter())
                .map(|&r| {
                    let whole = unpack(r);
                    let fits = (parts.iter().enumerate())
                        .all(|(j, &e)| e <= whole.get(j).copied().unwrap_or_default());
                    if fits {
                        self.labels[&(r - r2)].1 as u32
                    } else {
                        u32::MAX
                    }
                })
                .collect()
        })
    }
}

/// The signatures of [Nassau's algorithm](https://arxiv.org/abs/1910.04063) for one subalgebra:
/// the low bits of the exponents of $P(R)$ that its profile gives.
struct Signatures {
    profile: Vec<u8>,
    /// By degree, for each $P(R)$: the rank of its signature $S$ in the order the differential
    /// raises, and the index of $P(R - S)$ in its degree.
    split: Vec<OnceLock<Box<[(u32, u32)]>>>,
    /// By degree, the $R$ of signature zero.
    zero: Vec<OnceLock<Box<[u32]>>>,
}

impl Signatures {
    /// The signatures for `profile` on degrees below `degrees`.
    fn new(profile: Vec<u8>, degrees: usize) -> Self {
        Self {
            profile,
            split: (0..degrees).map(|_| OnceLock::new()).collect(),
            zero: (0..degrees).map(|_| OnceLock::new()).collect(),
        }
    }

    /// The signature of a rank, whose digits are its entries with the first the lowest.
    fn signature(&self, mut rank: u32) -> PackedXi {
        let entries: Vec<u32> = (self.profile.iter())
            .map(|&e| {
                let entry = rank & ((1 << e) - 1);
                rank >>= e;
                entry
            })
            .collect();
        pack(&entries)
    }

    /// See [`Self::split`].
    fn split(&self, products: &Products, d: i32) -> &[(u32, u32)] {
        self.split[d as usize].get_or_init(|| {
            (products.exponents[d as usize].iter())
                .map(|&r| {
                    let (mut rank, mut shift) = (0, 0);
                    for (&e, x) in self.profile.iter().zip(unpack(r)) {
                        rank |= (x & ((1 << e) - 1)) << shift;
                        shift += e as u32;
                    }
                    (rank, products.labels[&(r - self.signature(rank))].1 as u32)
                })
                .collect()
        })
    }

    /// See [`Self::zero`].
    fn zero(&self, products: &Products, d: i32) -> &[u32] {
        self.zero[d as usize].get_or_init(|| {
            (self.split(products, d).iter().enumerate())
                .filter(|(_, s)| s.0 == 0)
                .map(|(i, _)| i as u32)
                .collect()
        })
    }
}

/// The classical differential $P_a \to P_{a-1}$ in one degree on the elements of signature zero,
/// modulo the others, inverted.
///
/// On those of signature $S$, modulo the later ones, it is the same matrix $|S|$ degrees up.
struct Block {
    /// The $P(R) y$ of signature zero in $P_a$, as $y$ and the index of $R$.
    source: Vec<((i32, u32), u32)>,
    /// Where the $P(R) y$ of signature zero in $P_{a-1}$ start, by $y$; they are in the order of
    /// [`Signatures::zero`].
    target: FxHashMap<(i32, u32), usize>,
    target_dim: usize,
    inverse: QuasiInverse,
}

/// The starting values solved for.
struct Chosen {
    /// The stem they are solved through, and the classes added, as `(p, index)`.
    max_n: i32,
    flips: Vec<(u32, usize)>,
    values: Vec<OnceLock<FxHashMap<Classical, Arc<Elt>>>>,
}

/// The parts $\theta_p \colon P_a \to \Gamma_{2p} \otimes P_{a-2p-1}$ of the lifted differential.
///
/// In $A_\mathbb{C} / (Q_0, Q_1, \ldots)$, the classical algebra doubled with $\tau$ adjoined,
/// $D$ becomes $\sum \tau^p \theta_p$ with $\theta_0 = d$ and $\theta_p$ the $Q$-free part of
/// $D_{2p+1}$, and $D^2 = 0$ reads
/// $$d \theta_p + \theta_p d = \sum_{0 < i < p} \theta_i \theta_{p-i}.$$
/// Through filtration `seeded` the $\theta_p$ are those of [`Orders`]. Above it each is a
/// preimage of the rest of the equation under $d$. Another choice of preimages changes $D$ by an
/// automorphism of $\Gamma \otimes P$, which is the identity through `seeded`; preimages exist
/// whenever $a > 2p + 1$, so `seeded` must be at least $2p + 1$ for the largest $p$ asked for.
pub struct Thetas<'a, B> {
    orders: &'a Orders<'a>,
    source: &'a D1Source<'a, B>,
    bb: &'a B,
    products: Products,
    max_p: u32,
    theta: DashMap<(u32, Classical), Arc<Elt>>,
    /// $\theta_p$ on the cells with $K \neq 0$.
    cells: DashMap<(u32, Gen), Arc<Elt>>,
    /// By profile, and by $a$, degree and profile.
    signatures: DashMap<Vec<u8>, Arc<Signatures>>,
    blocks: DashMap<(i32, i32, Vec<u8>), Arc<Block>>,
    /// After [`Self::choosing`], $\theta_p$ on $P_{2p+1}$ by $p$, in place of [`Orders`], filled
    /// by [`Self::prepare`].
    chosen: Option<Chosen>,
    /// Nanoseconds and work in: seeds (terms), products (pairs), transport (cells), reducing
    /// (columns), solving (components).
    stats: [[std::sync::atomic::AtomicU64; 2]; 5],
}

impl<'a, B: Backbone + Sync> Thetas<'a, B> {
    /// The $\theta_p$ for $p$ at most `max_p` on generators of halved degree at most `max_t`.
    pub fn new(
        orders: &'a Orders<'a>,
        source: &'a D1Source<'a, B>,
        bb: &'a B,
        max_p: u32,
        max_t: i32,
    ) -> Self {
        Self {
            orders,
            source,
            bb,
            products: Products::new(max_t),
            max_p,
            theta: Default::default(),
            cells: Default::default(),
            signatures: Default::default(),
            blocks: Default::default(),
            chosen: None,
            stats: Default::default(),
        }
    }

    /// Adds the time since `start` and `work` to a counter.
    fn count(&self, kind: usize, start: std::time::Instant, work: usize) {
        self.stats[kind][0].fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        self.stats[kind][1].fetch_add(work as u64, Relaxed);
    }

    /// Adds the basis element $P(R) \cdot g$.
    fn add(&self, out: &mut Sum, g: Gen, r: PackedXi) {
        let (d, i) = self.products.labels[&r];
        out.entry(g).or_insert_with(|| self.products.zero(d))[i / 64] ^= 1 << (i % 64);
    }

    /// The terms $\tau^p P(R) g$, $1 \leq p \leq$ `pow`, of $D(x \otimes 1)$ modulo the $Q_i$.
    pub fn prepared(&self, x: Classical, pow: u32) -> Prepared {
        let t = x.1.0;
        let mut terms = Vec::new();
        for p in 1..=pow {
            for (g, v) in self.theta(p, x).iter() {
                let exponents = &self.products.exponents[(t - half_degree(g)) as usize];
                terms.extend(ones(v).map(|i| (exponents[i], *g, p)));
            }
        }
        Prepared::new(terms)
    }

    /// $\theta_p(x \otimes 1)$.
    pub fn theta(&self, p: u32, x: Classical) -> Arc<Elt> {
        assert!(p <= self.max_p, "theta_{p} is past the seeds");
        if x.0 < 2 * p as i32 + 1 {
            return Arc::default();
        }
        if let Some(v) = self.theta.get(&(p, x)) {
            return Arc::clone(&v);
        }
        let made = Arc::new(if p == 0 {
            let mut out = Sum::default();
            for (r, y) in self.bb.terms(x.0, x.1.0, x.1.1) {
                self.add(&mut out, (x.0 - 1, y, Default::default()), r);
            }
            collect(out)
        } else if let Some(chosen) = &self.chosen {
            if x.0 > 2 * p as i32 + 1 {
                self.solve(p, x)
            } else {
                let values = chosen.values[p as usize].get();
                return values
                    .expect("prepare comes first")
                    .get(&x)
                    .cloned()
                    .unwrap_or_default();
            }
        } else if x.0 <= 2 * self.max_p as i32 + 1 {
            let start = std::time::Instant::now();
            let terms = self.orders.q_free(p, x);
            self.count(0, start, terms.len());
            let mut out = Sum::default();
            for (r, g) in terms {
                self.add(&mut out, g, r);
            }
            collect(out)
        } else {
            self.solve(p, x)
        });
        self.theta.insert((p, x), Arc::clone(&made));
        made
    }

    /// $\theta_p$ on any cell: each term $P(R)(x' \otimes \gamma_L)$ of $\theta_p(x \otimes 1)$
    /// gives $P(R_1)(x' \otimes \gamma_L \cdot \chi(P(R_2)) \gamma_K)$ for $R = R_1 + R_2$.
    fn on_cell(&self, p: u32, g: Gen) -> Arc<Elt> {
        let x = (g.0, g.1);
        if qmono_len(&g.2) == 0 {
            return self.theta(p, x);
        }
        if g.0 < 2 * p as i32 + 1 {
            return Arc::default();
        }
        if let Some(v) = self.cells.get(&(p, g)) {
            return Arc::clone(&v);
        }
        let base = self.theta(p, x);
        let start = std::time::Instant::now();
        let mut out = Sum::default();
        // R_2 by its degree, for all the degrees that occur.
        let top = (base.iter().map(|(g2, _)| x.1.0 - half_degree(g2))).max();
        let acting: Vec<Acting> = (0..=top.unwrap_or(-1))
            .map(|d2| self.source.acting(g.2, d2))
            .collect();
        for (g2, w) in base.iter() {
            let d = x.1.0 - half_degree(g2);
            for (d2, acting) in (0..=d).zip(&acting) {
                for (i, _, ks) in acting.iter() {
                    let contraction = self.products.contraction(d2, *i, d);
                    let mut part = self.products.zero(d - d2);
                    for j in ones(w).map(|j| contraction[j]).filter(|&j| j != u32::MAX) {
                        part[j as usize / 64] ^= 1 << (j % 64);
                    }
                    if vanishes(&part) {
                        continue;
                    }
                    for k in ks.iter().filter_map(|k2| times(&g2.2, k2)) {
                        match out.entry((g2.0, g2.1, k)) {
                            Entry::Occupied(mut e) => xor(e.get_mut(), &part),
                            Entry::Vacant(e) => {
                                e.insert(part.clone());
                            }
                        }
                    }
                }
            }
        }
        self.count(2, start, 1);
        let out = Arc::new(collect(out));
        self.cells.insert((p, g), Arc::clone(&out));
        out
    }

    /// Adds $c \cdot \theta_p(g)$ to `out`, for $c$ of halved degree `dc`.
    fn multiply(&self, out: &mut Sum, dc: i32, c: &[u64], p: u32, g: Gen) {
        let right = self.on_cell(p, g);
        let start = std::time::Instant::now();
        let t = half_degree(&g);
        let mut pairs = 0;
        for right in right.chunk_by(|a, b| half_degree(&a.0) == half_degree(&b.0)) {
            let dw = t - half_degree(&right[0].0);
            pairs += self.products.multiply(out, (dc, c), (dw, right));
        }
        self.count(1, start, pairs);
    }

    /// $\sum_{i < p} \theta_i \theta_{p-i}(x)$.
    fn composites(&self, p: u32, x: Classical) -> Sum {
        let t = x.1.0;
        let left: Vec<Arc<Elt>> = (0..p).map(|i| self.theta(i, x)).collect();
        let jobs: Vec<(u32, Gen, &Bits)> = left
            .iter()
            .enumerate()
            .flat_map(|(i, e)| e.iter().map(move |(g, c)| (p - i as u32, *g, c)))
            .collect();
        jobs.into_maybe_par_iter()
            .fold(Sum::default, |mut acc, (j, g, c)| {
                self.multiply(&mut acc, t - half_degree(&g), c, j, g);
                acc
            })
            .reduce(Sum::default, |mut a, b| {
                for (g, v) in b {
                    match a.entry(g) {
                        Entry::Occupied(mut e) => xor(e.get_mut(), &v),
                        Entry::Vacant(e) => {
                            e.insert(v);
                        }
                    }
                }
                a
            })
    }

    /// $\theta_p(x \otimes 1)$ as a preimage of $\sum_{i < p} \theta_i \theta_{p-i}(x)$.
    fn solve(&self, p: u32, x: Classical) -> Elt {
        let t = x.1.0;
        let mut rest = self.composites(p, x);
        let a = x.0 - 2 * p as i32 - 1;
        let mut out = Sum::default();
        // d(c (x' (x) gamma_L)) is dc (x) gamma_L and terms on monomials of higher degree, so the
        // lowest monomials are solved first, each over the classical complex.
        loop {
            rest.retain(|_, v| !vanishes(v));
            let Some(k) = rest.keys().map(|g| (qdeg(&g.2), g.2)).min().map(|k| k.1) else {
                break;
            };
            let d = t - qdeg(&k) - p as i32;
            self.divide(&mut rest, &mut out, (a, d, k), t);
            assert!(
                !rest.iter().any(|(g, v)| g.2 == k && !vanishes(v)),
                "theta_{p} on {x:?}: not a boundary at {k:?}"
            );
        }
        collect(out)
    }

    /// Adds to `out` an element $c \otimes \gamma_K$, $c$ in $P_a$ of degree `d`, whose
    /// differential is that of `rest` on $\gamma_K$, and subtracts its differential from `rest`,
    /// of halved degree `t`.
    ///
    /// The signatures are met in increasing order, each cleared by a preimage of its own signature
    /// that changes only later ones.
    fn divide(&self, rest: &mut Sum, out: &mut Sum, (a, d, k): (i32, i32, QMono), t: i32) {
        let profile = MilnorSubalgebra::optimal_for(Bidegree::s_t(a, d)).profile;
        let sigs =
            Arc::clone(&self.signatures.entry(profile.clone()).or_insert_with(|| {
                Arc::new(Signatures::new(profile, self.products.exponents.len()))
            }));
        let targets: Vec<(i32, u32)> = (0..=d)
            .flat_map(|t| (0..self.bb.num_gens(a - 1, t) as u32).map(move |z| (t, z)))
            .collect();
        let mut after = None;
        loop {
            // The terms of the lowest signature left, as `(y, index of R - S)`.
            let mut lowest = u32::MAX;
            let mut terms: Vec<((i32, u32), u32)> = Vec::new();
            for &y in &targets {
                let Some(v) = rest.get(&(a - 1, y, k)) else {
                    continue;
                };
                if vanishes(v) {
                    continue;
                }
                let split = sigs.split(&self.products, d - y.0);
                for i in ones(v) {
                    let (rank, base) = split[i];
                    if rank < lowest {
                        lowest = rank;
                        terms.clear();
                    }
                    if rank == lowest {
                        terms.push((y, base));
                    }
                }
            }
            if terms.is_empty() {
                return;
            }
            assert!(
                after.is_none_or(|r| r < lowest),
                "not a boundary: P_{a} in degree {d}, signature {lowest} of {:?}",
                sigs.profile
            );
            after = Some(lowest);
            let signature = sigs.signature(lowest);
            let down = if signature == 0 {
                0
            } else {
                self.products.labels[&signature].0
            };
            let block = self.block(a, d - down, &sigs);
            let start = std::time::Instant::now();
            let mut w = FpVector::new(TWO, block.target_dim);
            for (y, base) in terms {
                let zero = sigs.zero(&self.products, d - down - y.0);
                let at = zero.binary_search(&base).expect("a signature-zero index");
                w.add_basis_element(block.target[&y] + at, 1);
            }
            let mut z = FpVector::new(TWO, block.inverse.source_dimension());
            block.inverse.apply(z.as_slice_mut(), 1, w.as_slice());
            let mut c: FxHashMap<(i32, u32), Bits> = FxHashMap::default();
            for (i, _) in z.iter_nonzero() {
                let (y, j) = block.source[i];
                let r = self.products.exponents[(d - down - y.0) as usize][j as usize] + signature;
                let j = self.products.labels[&r].1;
                c.entry(y).or_insert_with(|| self.products.zero(d - y.0))[j / 64] ^= 1 << (j % 64);
            }
            self.count(4, start, 1);
            for (y, c) in c {
                let g = (a, y, k);
                self.multiply(rest, t - half_degree(&g), &c, 0, g);
                match out.entry(g) {
                    Entry::Occupied(mut e) => xor(e.get_mut(), &c),
                    Entry::Vacant(e) => {
                        e.insert(c);
                    }
                }
            }
        }
    }

    /// The [`Block`] of $P_a \to P_{a-1}$ in degree `d`.
    fn block(&self, a: i32, d: i32, sigs: &Signatures) -> Arc<Block> {
        let key = (a, d, sigs.profile.clone());
        if let Some(b) = self.blocks.get(&key) {
            return Arc::clone(&b);
        }
        // No lock is held while reducing, so two threads may both do it.
        let made = Arc::new(self.reduce(a, d, sigs));
        Arc::clone(&self.blocks.entry(key).or_insert(made))
    }

    /// Makes [`Self::block`].
    fn reduce(&self, a: i32, d: i32, sigs: &Signatures) -> Block {
        let start = std::time::Instant::now();
        let gens = |a: i32| {
            (0..=d).flat_map(move |t| (0..self.bb.num_gens(a, t) as u32).map(move |z| (t, z)))
        };
        let source: Vec<((i32, u32), u32)> = gens(a)
            .flat_map(|y| (sigs.zero(&self.products, d - y.0).iter()).map(move |&i| (y, i)))
            .collect();
        let mut target_dim = 0;
        let mut target = FxHashMap::default();
        for y in gens(a - 1) {
            target.insert(y, target_dim);
            target_dim += sigs.zero(&self.products, d - y.0).len();
        }
        let rows = source.len();
        let mut m = AugmentedMatrix::<2>::new(TWO, rows, [target_dim, rows]);
        let mut at = 0;
        for of_y in source.chunk_by(|a, b| a.0 == b.0) {
            let y = of_y[0].0;
            let dr = d - y.0;
            for (g, c) in self.theta(0, (a, y)).iter() {
                let dc = y.0 - g.1.0;
                let mut v = FpVector::new(TWO, self.products.dim(dc));
                ones(c).for_each(|i| v.add_basis_element(i, 1));
                let zero = sigs.zero(&self.products, dr + dc);
                let mut product = FpVector::new(TWO, self.products.dim(dr + dc));
                for (row, &(_, i)) in of_y.iter().enumerate() {
                    product.set_to_zero();
                    self.products.algebra.multiply_basis_element_by_element(
                        product.as_slice_mut(),
                        1,
                        dr,
                        i as usize,
                        dc,
                        v.as_slice(),
                    );
                    let mut row = m.row_segment_mut(at + row, 0, 0);
                    for (j, &l) in zero.iter().enumerate() {
                        if product.entry(l as usize) != 0 {
                            row.add_basis_element(target[&g.1] + j, 1);
                        }
                    }
                }
            }
            at += of_y.len();
        }
        m.segment(1, 1).add_identity();
        m.row_reduce();
        let inverse = m.compute_quasi_inverse();
        self.count(3, start, rows);
        Block {
            source,
            target,
            target_dim,
            inverse,
        }
    }

    /// The basis $(x, \gamma_L)$, $|L| = 2p$, of $\mathrm{Hom}_P(P_a, \Gamma_{2p})$ on generators
    /// of degree at most `max_t`.
    fn cochains(&self, p: u32, a: i32, max_t: i32) -> Vec<(Classical, QMono)> {
        let mut out = Vec::new();
        for t in p as i32..=max_t {
            let n = self.bb.num_gens(a, t) as u32;
            if n > 0 {
                let monomials = monomials(2 * p, t - p as i32);
                out.extend((0..n).flat_map(|z| monomials.iter().map(move |&k| ((a, (t, z)), k))));
            }
        }
        out
    }

    /// The coboundary on [`Self::cochains`] from $P_a$, a row for each basis cochain.
    fn coboundary(&self, p: u32, a: i32, max_t: i32) -> Matrix {
        let source: FxHashMap<_, _> = (self.cochains(p, a, max_t).into_iter().enumerate())
            .map(|(i, c)| (c, i))
            .collect();
        let target: FxHashMap<_, _> = (self.cochains(p, a + 1, max_t).into_iter().enumerate())
            .map(|(i, c)| (c, i))
            .collect();
        let mut m = Matrix::new(TWO, source.len(), target.len());
        for t in 0..=max_t {
            for z in 0..self.bb.num_gens(a + 1, t) as u32 {
                for (r, x) in self.bb.terms(a + 1, t, z) {
                    for k in monomials(2 * p, x.0 - p as i32) {
                        for k2 in self.source.up(r, k) {
                            let (i, j) = (source[&((a, x), k)], target[&((a + 1, (t, z)), k2)]);
                            m.row_mut(i).add_basis_element(j, 1);
                        }
                    }
                }
            }
        }
        m
    }

    /// Has the starting values solved for, on generators of stem at most `max_n`, in place of
    /// taking them from [`Orders`]. `flips` are classes, as `(p, index)`, to add to the solution
    /// found; $\theta_1$ is the nonzero class.
    pub fn choosing(mut self, max_n: i32, flips: Vec<(u32, usize)>) -> Self {
        self.chosen = Some(Chosen {
            max_n,
            flips,
            values: (0..=self.max_p).map(|_| OnceLock::new()).collect(),
        });
        self
    }

    /// Readies the $\theta_p$ for $p$ at most `max_p`. With [`Self::choosing`], solves the
    /// equation for them on $P_{2p+1}$, $\Gamma_{2p}$-valued since $\Gamma \otimes P_0$ is that
    /// modulo boundaries. Not to be called from several threads at once.
    ///
    /// # Panics
    ///
    /// If the choices made for lower $p$ leave no solution.
    pub fn prepare(&self, max_p: u32) {
        let Some(chosen) = &self.chosen else {
            return;
        };
        for p in 1..=max_p {
            if chosen.values[p as usize].get().is_some() {
                continue;
            }
            let start = std::time::Instant::now();
            let a = 2 * p as i32 + 1;
            let max_t = (chosen.max_n + a + 1) / 2;
            let (rows, cols) = (self.cochains(p, a, max_t), self.cochains(p, a + 1, max_t));
            let mut want = self.obstruction(p, &cols);
            let mut m = AugmentedMatrix::<2>::new(TWO, rows.len(), [cols.len(), rows.len()]);
            let d = self.coboundary(p, a, max_t);
            for i in 0..rows.len() {
                m.row_segment_mut(i, 0, 0).add(d.row(i), 1);
            }
            m.segment(1, 1).add_identity();
            m.row_reduce();
            let kernel = m.compute_kernel();
            let inverse = m.compute_quasi_inverse();
            let mut c = FpVector::new(TWO, rows.len());
            inverse.apply(c.as_slice_mut(), 1, want.as_slice());
            for (i, _) in c.iter_nonzero() {
                want.as_slice_mut().add(d.row(i), 1);
            }
            assert!(want.is_zero(), "theta_{p} has no solution");
            let mut image = self.coboundary(p, a - 1, max_t);
            let free = kernel.dimension() - image.row_reduce();
            // theta_1 is the class that is not zero.
            if p == 1 || chosen.flips.iter().any(|f| f.0 == p) {
                for (i, z) in Self::classes(&kernel, &image).iter().enumerate() {
                    if p == 1 || chosen.flips.contains(&(p, i)) {
                        c.add(z, 1);
                    }
                }
            }
            let mut on: FxHashMap<Classical, Sum> = FxHashMap::default();
            for (i, _) in c.iter_nonzero() {
                let (x, k) = rows[i];
                self.add(on.entry(x).or_default(), (0, (0, 0), k), 0);
            }
            eprintln!(
                "theta_{p}: {} unknowns, {} classes to choose from, {} generators nonzero, {:.1?}",
                rows.len(),
                free,
                on.len(),
                start.elapsed()
            );
            let values = on
                .into_iter()
                .map(|(x, e)| (x, Arc::new(collect(e))))
                .collect();
            let _ = chosen.values[p as usize].set(values);
        }
    }

    /// A basis of `cocycles` modulo the rows of `image`.
    fn classes(cocycles: &Subspace, image: &Matrix) -> Vec<FpVector> {
        let mut span = Subspace::new(TWO, image.columns());
        for row in image.iter() {
            span.add_vector(row);
        }
        let mut classes = Vec::new();
        for z in cocycles.iter() {
            let mut z = z.to_owned();
            span.reduce(z.as_slice_mut());
            if !z.is_zero() {
                span.add_vector(z.as_slice());
                classes.push(z);
            }
        }
        classes
    }

    /// $\sum_{0 < i < p} \theta_i \theta_{p-i}$ on $P_{2p+2}$ in $\Gamma_{2p} \otimes P_0$ modulo
    /// boundaries, in the basis `cols` of [`Self::cochains`].
    ///
    /// Modulo boundaries $\theta_j(P(R)(\gamma_L \otimes x')) = P(R)(\gamma_L \theta_j(x'))$, with
    /// $\theta_j(x')$ a starting value.
    fn obstruction(&self, p: u32, cols: &[(Classical, QMono)]) -> FpVector {
        let index: FxHashMap<_, _> = cols.iter().enumerate().map(|(j, &c)| (c, j)).collect();
        let mut ys: Vec<Classical> = cols.iter().map(|c| c.0).collect();
        ys.dedup();
        if p > 1 {
            self.fill(ys.iter().map(|&y| (y, p - 1)).collect());
        }
        let hit: Vec<Vec<usize>> = ys
            .into_maybe_par_iter()
            .map(|y| {
                let mut hit = Vec::new();
                for i in 1..p {
                    for (g, v) in self.theta(i, y).iter() {
                        let right = self.theta(p - i, (g.0, g.1));
                        let ks: Vec<QMono> = right
                            .iter()
                            .filter_map(|(m, _)| times(&g.2, &m.2))
                            .collect();
                        if ks.is_empty() {
                            continue;
                        }
                        for l in ones(v) {
                            let r = self.products.exponents[(y.1.0 - half_degree(g)) as usize][l];
                            for &k in &ks {
                                hit.extend(
                                    self.source.up(r, k).into_iter().map(|k| index[&(y, k)]),
                                );
                            }
                        }
                    }
                }
                hit
            })
            .collect();
        let mut out = FpVector::new(TWO, cols.len());
        for j in hit.into_iter().flatten() {
            out.add_basis_element(j, 1);
        }
        out
    }

    /// Computes $\theta_i(x)$ for each `(x, p)` of `want` and $1 \leq i \leq p$, and what it takes,
    /// so that no two threads need the same value: by $i$, then by filtration, each value in
    /// parallel with those of its filtration only.
    pub fn fill(&self, want: Vec<(Classical, u32)>) {
        let mut levels: BTreeMap<i32, FxHashMap<Classical, u32>> = BTreeMap::new();
        /// Asks for `x` through `p`, or as far as its filtration allows.
        fn ask(levels: &mut BTreeMap<i32, FxHashMap<Classical, u32>>, x: Classical, p: u32) {
            let p = p.min(((x.0 - 1) / 2).max(0) as u32);
            if p > 0 {
                let q = levels.entry(x.0).or_default().entry(x).or_default();
                *q = p.max(*q);
            }
        }
        for (x, p) in want {
            ask(&mut levels, x, p);
        }
        let mut below = i32::MAX;
        while let Some((&a, _)) = levels.range(..below).next_back() {
            below = a;
            let level = levels.get_mut(&a).unwrap();
            level.retain(|&x, p| (1..=*p).any(|i| !self.theta.contains_key(&(i, x))));
            let level: Vec<(Classical, u32)> = level.iter().map(|(&x, &p)| (x, p)).collect();
            for (x, p) in level {
                for (_, y) in self.bb.terms(x.0, x.1.0, x.1.1) {
                    ask(&mut levels, (x.0 - 1, y), p);
                }
            }
        }
        let top = levels.values().flat_map(|l| l.values()).max().copied();
        for p in 1..=top.unwrap_or(0) {
            let todo = |level: &FxHashMap<Classical, u32>| -> Vec<Classical> {
                (level.iter())
                    .filter(|&(&x, &q)| q >= p && !self.theta.contains_key(&(p, x)))
                    .map(|(&x, _)| x)
                    .collect()
            };
            // The products theta_i theta_{p - i} read the second factor on the cells of the first.
            let mut second: FxHashMap<Classical, u32> = FxHashMap::default();
            for x in levels.values().flat_map(&todo) {
                for i in 1..p {
                    for (g, _) in self.theta(i, x).iter() {
                        let q = second.entry((g.0, g.1)).or_default();
                        *q = (*q).max(p - i);
                    }
                }
            }
            if !second.is_empty() {
                self.fill(second.into_iter().collect());
            }
            for level in levels.values() {
                todo(level).into_maybe_par_iter().for_each(|x| {
                    self.theta(p, x);
                });
            }
        }
    }

    /// The dimension of the cohomology of degree $2p + 1$ of
    /// $\mathrm{Hom}_P(P_\bullet, \Gamma_{2p})$ on generators of degree at most `low` that is
    /// restricted from those of degree at most `max_t`: the choices of $\theta_p$ on
    /// $P_{2p+1}$ the equation leaves there once solved through `max_t`.
    pub fn choices(&self, p: u32, max_t: i32, low: i32) -> usize {
        let a = 2 * p as i32 + 1;
        let rows = self.cochains(p, a, max_t);
        // The generators are listed by degree, so those of degree at most `low` come first.
        let n = rows.partition_point(|c| c.0.1.0 <= low);
        let d = self.coboundary(p, a, max_t);
        let mut m = AugmentedMatrix::<2>::new(TWO, rows.len(), [d.columns(), rows.len()]);
        for i in 0..rows.len() {
            m.row_segment_mut(i, 0, 0).add(d.row(i), 1);
        }
        m.segment(1, 1).add_identity();
        m.row_reduce();
        let kernel = m.compute_kernel();
        let image = self.coboundary(p, a - 1, low);
        // The rank of the image, and of the image with the restricted kernel.
        let mut both = Matrix::new(TWO, image.rows() + kernel.dimension(), n);
        for (i, row) in image.iter().enumerate() {
            both.row_mut(i).add(row, 1);
        }
        let boundaries = both.row_reduce();
        for (i, z) in kernel.iter().enumerate() {
            both.row_mut(boundaries + i).add(z.restrict(0, n), 1);
        }
        both.row_reduce() - boundaries
    }

    /// Thread-seconds and work so far by step, and the terms of the $\theta_p$ in memory.
    pub fn report(&self) -> String {
        let mut out = String::from("theta:");
        let steps = ["seed terms", "pairs", "cells", "columns reduced", "solves"];
        for (name, [ns, work]) in steps.iter().zip(&self.stats) {
            let (ns, work) = (ns.load(Relaxed) as f64 / 1e9, work.load(Relaxed));
            out += &format!(" {ns:.1} s {work} {name};");
        }
        let mut sizes = vec![(0, 0, 0); self.max_p as usize + 1];
        for e in self.theta.iter() {
            let n: usize = e.value().iter().map(|(_, v)| ones(v).count()).sum();
            let s = &mut sizes[e.key().0 as usize];
            *s = (s.0 + 1, s.1 + n, s.2.max(n));
        }
        let held = |e: &Elt| -> usize { e.iter().map(|(_, v)| 48 + 8 * v.len() + 16).sum() };
        let gb = |n: usize| n as f64 / 1e9;
        eprintln!(
            "  held: theta {:.2} GB, cells {:.2} GB in {}, acting {:?}, blocks {:.2} GB",
            gb(self.theta.iter().map(|e| held(e.value())).sum()),
            gb(self.cells.iter().map(|e| held(e.value())).sum()),
            self.cells.iter().map(|e| e.value().len()).sum::<usize>(),
            self.source.acting_stats(),
            gb(self
                .blocks
                .iter()
                .map(|e| {
                    let q = &e.value().inverse;
                    q.source_dimension() * q.target_dimension() / 8
                })
                .sum()),
        );
        let table = self.products.bytes.load(Relaxed) as f64 / 1e9;
        out + &format!(" {table:.1} GB products; (generators, terms, longest) by p {sizes:?}")
    }
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashSet;

    use super::*;
    use crate::{
        chain_complex::{ChainComplex, FiniteChainComplex, FreeChainComplex},
        koszul_lift::{Build, KoszulLift, gen_degree, gen_weight, splits},
        resolution::Resolution,
        tau_lift::Resolved,
    };

    /// The classes checked are those of stem and filtration at most these.
    const MAX_N: i32 = 30;
    const MAX_S: i32 = 16;

    /// Runs `check` on the lift of the sphere through `max_n` and `max_s`, all of it.
    fn with_thetas(
        (max_n, max_s): (i32, i32),
        check: impl FnOnce(&Thetas<'_, Resolved<'_, SmallResolution>>),
    ) {
        let max_t = (max_n + max_s) / 2 + 3;
        let res = resolve(max_s + 3, max_t);
        let bb = Resolved(&res);
        let source = D1Source::new(&bb, max_s + 2, 2 * max_t);
        let lift = KoszulLift::new_box(&bb, max_s + 2, 2 * max_t, max_n + 3, Build::Unused);
        let d1 = |_| unreachable!("the starting values are solved for");
        let orders = Orders::new(&lift, &d1, 0);
        let max_p = (max_s / 2) as u32;
        let thetas = Thetas::new(&orders, &source, &bb, max_p, max_t).choosing(max_n + 3, vec![]);
        thetas.prepare(max_p);
        check(&thetas);
    }

    type SmallResolution = Resolution<FiniteChainComplex<algebra::module::FDModule<MilnorAlgebra>>>;

    /// The classical sphere through a few degrees.
    fn resolve(max_s: i32, max_t: i32) -> SmallResolution {
        let unit = Arc::new(crate::algebraic_novikov::unit_module());
        let res = Resolution::new(Arc::new(FiniteChainComplex::ccdz(unit)));
        res.compute_through_bidegree(Bidegree::s_t(max_s, max_t));
        res
    }

    /// The terms $P(R) g$ of $\theta_p(x \otimes 1)$.
    fn terms<B: Backbone + Sync>(
        thetas: &Thetas<'_, B>,
        p: u32,
        x: Classical,
    ) -> Vec<(PackedXi, Gen)> {
        let mut out = Vec::new();
        for (g, v) in thetas.theta(p, x).iter() {
            let exponents = &thetas.products.exponents[(x.1.0 - half_degree(g)) as usize];
            out.extend(ones(v).map(|i| (exponents[i], *g)));
        }
        out
    }

    /// $\sum_{i + j = p} \theta_i \theta_j = 0$, multiplied out one term at a time without the
    /// tables the solver reads.
    #[test]
    fn differential_squares_to_zero() {
        let (max_n, max_s) = (60, 14);
        with_thetas((max_n, max_s), |thetas| {
            let algebra = &thetas.products.algebra;
            let mut nonzero = vec![0; thetas.max_p as usize + 1];
            for a in 1..=max_s + 2 {
                for t in 0..=(max_n + a) / 2 {
                    for z in 0..thetas.bb.num_gens(a, t) as u32 {
                        let x = (a, (t, z));
                        for p in 0..=thetas.max_p {
                            nonzero[p as usize] += terms(thetas, p, x).len();
                            let mut sum: FxHashSet<(PackedXi, Gen)> = FxHashSet::default();
                            for i in 0..=p {
                                for (r, g) in terms(thetas, i, x) {
                                    let (dr, ir) = thetas.products.labels[&r];
                                    for (s, g2) in terms(thetas, p - i, (g.0, g.1)) {
                                        for s2 in splits(s) {
                                            let (ds, is) = thetas.products.labels[&(s - s2)];
                                            let mut product =
                                                FpVector::new(TWO, algebra.dimension(dr + ds));
                                            algebra.multiply_basis_elements(
                                                product.as_slice_mut(),
                                                1,
                                                dr,
                                                ir,
                                                ds,
                                                is,
                                            );
                                            for k in thetas.source.act(s2, g.2).iter() {
                                                let Some(k) = times(&g2.2, k) else {
                                                    continue;
                                                };
                                                for (l, _) in product.iter_nonzero() {
                                                    let r = thetas.products.exponents
                                                        [(dr + ds) as usize][l];
                                                    let term = (r, (g2.0, g2.1, k));
                                                    if !sum.remove(&term) {
                                                        sum.insert(term);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            assert!(sum.is_empty(), "p = {p} on {x:?}: {} terms", sum.len());
                        }
                    }
                }
            }
            assert!(nonzero[..5].iter().all(|&n| n > 0), "vacuous: {nonzero:?}");
        });
    }

    /// The homology of the constant terms of $D$ on cells, as `(n, s, w, order)` with 0 for no
    /// torsion, in stems at most `max_n` and filtrations at most `max_s`.
    fn homology<B: Backbone + Sync>(
        thetas: &Thetas<'_, B>,
        (max_n, max_s): (i32, i32),
    ) -> Vec<(i32, i32, i32, i32)> {
        // By motivic degree and filtration, from the highest weight down: tau lowers it.
        let mut cells: BTreeMap<(i32, i32), Vec<Gen>> = BTreeMap::new();
        for a in 0..=max_s + 1 {
            for t in 0..=(max_n + 1 + a) / 2 {
                for z in 0..thetas.bb.num_gens(a, t) as u32 {
                    for len in 0..=(max_s + 1 - a) as u32 {
                        for d in 0..=(max_n + 1 + a) / 2 - t {
                            for k in monomials(len, d) {
                                let g = (a, (t, z), k);
                                let s = a + len as i32;
                                cells.entry((gen_degree(&g), s)).or_default().push(g);
                            }
                        }
                    }
                }
            }
        }
        for v in cells.values_mut() {
            v.sort_unstable_by_key(|g| (-gen_weight(g), *g));
        }
        let mut killed: FxHashMap<Gen, i32> = FxHashMap::default();
        let mut cycles: Vec<Gen> = Vec::new();
        for (&(t, s), sources) in &cells {
            let targets = cells.get(&(t, s + 1)).map_or(&[][..], |v| v);
            let column: FxHashMap<Gen, usize> =
                sources.iter().enumerate().map(|(i, &g)| (g, i)).collect();
            let mut coboundary: Vec<Vec<usize>> = vec![Vec::new(); sources.len()];
            for (j, g) in targets.iter().enumerate() {
                for p in 0..=(g.0 - 1).max(0) as u32 / 2 {
                    for (g2, _) in thetas.on_cell(p, *g).iter() {
                        if half_degree(g2) == half_degree(g) {
                            assert_eq!(gen_weight(g) - gen_weight(g2), p as i32);
                            coboundary[column[g2]].push(j);
                        }
                    }
                }
            }
            // Column reduction with the last target as pivot, which is the persistence algorithm.
            let mut by_pivot: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
            for (g, mut c) in sources.iter().zip(coboundary) {
                while let Some(other) = c.last().and_then(|last| by_pivot.get(last)) {
                    let (old, other): (FxHashSet<_>, FxHashSet<_>) =
                        (c.into_iter().collect(), other.iter().copied().collect());
                    c = old.symmetric_difference(&other).copied().collect();
                    c.sort_unstable();
                }
                match c.last() {
                    Some(&last) => {
                        killed.insert(targets[last], gen_weight(&targets[last]) - gen_weight(g));
                        by_pivot.insert(last, c);
                    }
                    None => cycles.push(*g),
                }
            }
        }
        let mut out: Vec<_> = (cycles.iter())
            .map(|g| {
                let s = g.0 + qmono_len(&g.2) as i32;
                let order = killed.get(g).copied().unwrap_or(i32::MAX);
                (gen_degree(g) - s, s, gen_weight(g), order)
            })
            .filter(|&(n, s, _, order)| n <= max_n && s <= max_s && order > 0)
            .map(|(n, s, w, order)| (n, s, w, if order == i32::MAX { 0 } else { order }))
            .collect();
        out.sort_unstable();
        out
    }

    /// The motivic $E_2$ page in low stems, and classical Ext once $\tau$ is inverted.
    #[test]
    fn homology_is_motivic_ext() {
        with_thetas((MAX_N, MAX_S), |thetas| {
            let found = homology(thetas, (MAX_N, MAX_S));
            let mut expected: Vec<(i32, i32, i32, i32)> =
                include_str!("../tests/data/motivic_e2_stem_30.csv")
                    .lines()
                    .skip(1)
                    .map(|line| {
                        let v: Vec<i32> = (line.split(','))
                            .map(|x| if x == "free" { 0 } else { x.parse().unwrap() })
                            .collect();
                        (v[0], v[1], v[2], v[3])
                    })
                    .collect();
            expected.sort_unstable();
            assert_eq!(found, expected);

            let classical = resolve(MAX_S, MAX_N + MAX_S);
            for n in 0..=MAX_N {
                for s in 0..=MAX_S {
                    let free = (found.iter()).filter(|c| (c.0, c.1, c.3) == (n, s, 0));
                    let b = Bidegree::n_s(n, s);
                    assert_eq!(free.count(), classical.number_of_gens_in_bidegree(b), "{b}");
                }
            }
        });
    }
}
