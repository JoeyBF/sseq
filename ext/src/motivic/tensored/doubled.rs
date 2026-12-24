//! Lifts of maps between classical free resolutions to $A_\mathbb{C}$ with every $Q_i$ set to zero.

use std::collections::{BTreeMap, hash_map::Entry};
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
};

use algebra::{Algebra, MilnorAlgebra};
use fp::{
    matrix::{AugmentedMatrix, QuasiInverse},
    prime::TWO,
    vector::FpVector,
};
use maybe_rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap};
use sseq::coordinates::Bidegree;

use crate::{
    algebraic_novikov::{PackedXi, QMono, pack, qmono_len, unpack, v_degree},
    koszul_lift::{Acting, Classical, D1Source, gen_degree},
    motivic::{lift::Factor, tensored::start::Start},
    nassau::MilnorSubalgebra,
    tau_lift::{Backbone, Gen, qdeg},
};

/// An element of the classical Milnor algebra in one degree, with $Sq(R)$ for $P(R)$, a bit for
/// each basis element.
pub type Bits = Box<[u64]>;
/// $\sum c_g \cdot g$ over cells $g = x' \otimes \gamma_L$, sorted by degree of $g$.
pub type Elt = Vec<(Gen, Bits)>;
/// An [`Elt`] being added to.
pub(crate) type Sum = FxHashMap<Gen, Bits>;
pub(crate) type DashMap<K, V> = dashmap::DashMap<K, V, FxBuildHasher>;

/// The halved degree of the operation that takes a cell to one of degree `t`, which must have the
/// same parity.
pub(crate) fn operation_degree(t: i32, g: &Gen) -> i32 {
    debug_assert_eq!((t - gen_degree(g)) % 2, 0);
    (t - gen_degree(g)) / 2
}

/// $\gamma_K \gamma_L$, if not zero.
pub(crate) fn times(k: &QMono, l: &QMono) -> Option<QMono> {
    let mut out = *k;
    for (a, &b) in out.iter_mut().zip(l) {
        if *a & b != 0 {
            return None;
        }
        *a += b;
    }
    Some(out)
}

/// The $J \leq K$ with $|J|$ at most `len`.
fn below(k: &QMono, len: u32) -> Vec<QMono> {
    let mut out = vec![QMono::default()];
    for (i, &e) in k.iter().enumerate().filter(|x| *x.1 > 0) {
        for n in 0..out.len() {
            let j = out[n];
            for e in 1..=(e as u32).min(len - qmono_len(&j)) {
                let mut j = j;
                j[i] = e as _;
                out.push(j);
            }
        }
    }
    out
}

/// $K - J$.
fn minus(k: &QMono, j: &QMono) -> QMono {
    std::array::from_fn(|i| k[i] - j[i])
}

/// The monomials $\gamma_K$ with $|K|$ = `len` and halved degree `degree`.
pub(crate) fn monomials(len: u32, degree: i32) -> Vec<QMono> {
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
pub(crate) fn ones(v: &[u64]) -> impl Iterator<Item = usize> + '_ {
    v.iter().enumerate().flat_map(|(j, &limb)| {
        let first = (limb != 0).then_some(limb);
        std::iter::successors(first, |l| Some(l & (l - 1)).filter(|&l| l != 0))
            .map(move |l| 64 * j + l.trailing_zeros() as usize)
    })
}

/// Adds `b` to `a`.
#[inline(always)]
pub(crate) fn xor(a: &mut [u64], b: &[u64]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a ^= b;
    }
}

/// Whether every bit is zero.
pub(crate) fn vanishes(v: &[u64]) -> bool {
    v.iter().all(|&l| l == 0)
}

/// Adds `c` to the coefficient of `g`.
fn add_to(sum: &mut Sum, g: Gen, c: Bits) {
    match sum.entry(g) {
        Entry::Occupied(mut e) => xor(e.get_mut(), &c),
        Entry::Vacant(e) => {
            e.insert(c);
        }
    }
}

/// The nonzero coefficients of `sum`.
pub(crate) fn collect(sum: Sum) -> Elt {
    let mut out: Elt = sum.into_iter().filter(|(_, v)| !vanishes(v)).collect();
    out.sort_unstable_by_key(|(g, _)| (gen_degree(g), *g));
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
pub(crate) struct Products {
    pub(crate) algebra: MilnorAlgebra,
    /// The $R$ of each basis element, by degree.
    pub(crate) exponents: Vec<Vec<PackedXi>>,
    /// The degree and index of each $P(R)$.
    pub(crate) labels: FxHashMap<PackedXi, (i32, usize)>,
    /// $P(R) P(S)$ for all $S$ of one degree, by the degree of $R$, its index and the degree of
    /// $S$.
    tables: Slots<Rows>,
    pub(crate) bytes: AtomicUsize,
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
    pub(crate) fn dim(&self, d: i32) -> usize {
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
pub(crate) struct Signatures {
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
pub(crate) struct Block {
    /// The $P(R) y$ of signature zero in $P_a$, as $y$ and the index of $R$.
    source: Vec<((i32, u32), u32)>,
    /// Where the $P(R) y$ of signature zero in $P_{a-1}$ start, by $y$; they are in the order of
    /// [`Signatures::zero`].
    target: FxHashMap<(i32, u32), usize>,
    target_dim: usize,
    pub(crate) inverse: QuasiInverse,
}

/// What the lifts of maps into one resolution share: its generators, the classical products, the
/// action on $\Gamma$, and its differential inverted.
pub struct Context<'a, B> {
    pub(crate) source: &'a D1Source<'a, B>,
    pub(crate) bb: &'a B,
    pub(crate) products: Products,
    /// By profile, and by $a$, degree and profile.
    signatures: DashMap<Vec<u8>, Arc<Signatures>>,
    pub(crate) blocks: DashMap<(i32, i32, Vec<u8>), Arc<Block>>,
    /// Nanoseconds and work in: seeds (terms), products (pairs), transport (cells), reducing
    /// (columns), solving (components).
    pub(crate) stats: [[AtomicU64; 2]; 5],
}

impl<'a, B: Backbone + Sync> Context<'a, B> {
    /// For generators of halved degree at most `max_t`.
    pub fn new(source: &'a D1Source<'a, B>, bb: &'a B, max_t: i32) -> Self {
        Self {
            source,
            bb,
            products: Products::new(max_t),
            signatures: Default::default(),
            blocks: Default::default(),
            stats: Default::default(),
        }
    }

    /// Adds the time since `start` and `work` to a counter.
    pub(crate) fn count(&self, kind: usize, start: std::time::Instant, work: usize) {
        self.stats[kind][0].fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        self.stats[kind][1].fetch_add(work as u64, Relaxed);
    }

    /// Adds the basis element $P(R) \cdot g$.
    pub(crate) fn add(&self, out: &mut Sum, g: Gen, r: PackedXi) {
        let (d, i) = self.products.labels[&r];
        out.entry(g).or_insert_with(|| self.products.zero(d))[i / 64] ^= 1 << (i % 64);
    }

    /// Adds $e \gamma_K$ to `out`, for $e$ of degree `t`: each term $P(R)(x' \otimes \gamma_L)$ of $e$
    /// gives $P(R_1)(x' \otimes \gamma_L \cdot \chi(P(R_2)) \gamma_K)$ for $R = R_1 + R_2$.
    fn times_gamma(&self, out: &mut Sum, t: i32, e: &Elt, k: QMono) {
        let start = std::time::Instant::now();
        // R_2 by its degree, for all the degrees that occur.
        let top = (e.iter().map(|(g2, _)| operation_degree(t, g2))).max();
        let acting: Vec<Acting> = (0..=top.unwrap_or(-1))
            .map(|d2| self.source.acting(k, d2))
            .collect();
        for (g2, w) in e.iter() {
            let d = operation_degree(t, g2);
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
                    for l in ks.iter().filter_map(|k2| times(&g2.2, k2)) {
                        match out.entry((g2.0, g2.1, l)) {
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
    }

    /// The classical differential of $x$.
    pub(crate) fn differential(&self, x: Classical) -> Elt {
        let mut out = Sum::default();
        for (r, y) in self.bb.terms(x.0, x.1.0, x.1.1) {
            self.add(&mut out, (x.0 - 1, y, Default::default()), r);
        }
        collect(out)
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
            for (g, c) in self.differential((a, y)).iter() {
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
}

/// The values of a lift found so far.
#[derive(Default)]
pub struct Values {
    /// $X_p$ on the cells that determine it.
    pub(crate) base: DashMap<(u32, Gen), Arc<Elt>>,
    /// $X_p$ on others.
    pub(crate) cells: DashMap<(u32, Gen), Arc<Elt>>,
    /// $X_p$ where the target has filtration zero, by $p$.
    pub(crate) starts: DashMap<u32, Arc<Start>>,
}

/// A series $X = \sum \tau^p X_p$ of maps
/// $X_p \colon P_a \to \Gamma_{2p} \otimes P'_{a - 2p - s}$ on the classical resolutions, extended
/// to $\Gamma \otimes P$ by the Cartan formula, that solves an equation $\sum L R = 0$ over pairs of
/// such series, $L$ applied first.
///
/// The equation is what [`Self::composite`] gives:
///
/// * the differential $\Theta$ of a resolution, by $\Theta \Theta = 0$: `(This, This)`;
/// * a map $\Phi$, by $\Phi \Theta' + \Theta \Phi = 0$: `(This, Other(Theta'))`,
///   `(Other(Theta), This)`;
/// * a homotopy $H$ from $\Phi \Psi$ to zero: those with $H$ for $\Phi$, and
///   `(Other(Phi), Other(Psi))`.
///
/// Its part at $\tau^p$ gives the classical differential of $X_p(x)$ in terms of $X_i$ for $i < p$
/// and of $X_p$ in lower filtration. Where $P'$ has filtration zero there is no differential to
/// invert, and the values are those of [`Self::given`] or of a [`Start`], for which the equation can
/// be solved further up.
///
/// The methods that solve it are on `dyn DoubledLift<B>`.
pub trait DoubledLift<B: Backbone + Sync>: Sync {
    /// What this shares with the other lifts into its target.
    fn context(&self) -> &Context<'_, B>;

    /// The values found so far.
    fn values(&self) -> &Values;

    /// How much this lowers the filtration of $P$ at $p = 0$, and the degree.
    fn shift(&self) -> (i32, i32);

    /// The pairs $(L, R)$, in the order they are applied. One is `This` followed by the
    /// differential of the target, and any other with `This` second has the differential of the
    /// source first.
    fn composite(
        &self,
    ) -> Vec<(
        Factor<'_, dyn DoubledLift<B> + '_>,
        Factor<'_, dyn DoubledLift<B> + '_>,
    )>;

    /// The order of $X$ as a differential operator on $\Gamma$: it is determined by the values on the
    /// $x \otimes \gamma_L$ with $|L|$ at most this, and is linear over $\Gamma$ if this is zero.
    ///
    /// The differential is linear over $\Gamma$, so that the equation holds everywhere if it does on
    /// those cells.
    fn order(&self) -> u32 {
        0
    }

    /// $X_p$ on a cell with $|L|$ at most [`Self::order`], if it is known from the start.
    fn given(&self, p: u32, g: Gen) -> Option<Arc<Elt>>;
}

impl<'l, B: Backbone + Sync> dyn DoubledLift<B> + 'l {
    /// The lift `factor` stands for.
    pub(crate) fn factor<'s>(
        &'s self,
        factor: &Factor<'s, dyn DoubledLift<B> + 's>,
    ) -> &'s (dyn DoubledLift<B> + 's) {
        match factor {
            Factor::This => self,
            Factor::Other(lift) => *lift,
        }
    }

    /// The filtration of $P$ that $X_p$ takes that of a cell to.
    fn target_filtration(&self, p: u32, g: Gen) -> i32 {
        g.0 - 2 * p as i32 - self.shift().0
    }

    /// $X_p(x \otimes 1)$.
    pub fn value(&self, p: u32, x: Classical) -> Arc<Elt> {
        self.on_cell(p, (x.0, x.1, QMono::default()))
    }

    /// $X_p$ on a cell with $|L|$ at most [`Self::order`].
    fn on_generator(&self, p: u32, g: Gen) -> Arc<Elt> {
        if let Some(v) = self.values().base.get(&(p, g)) {
            return Arc::clone(&v);
        }
        let made = match self.given(p, g) {
            Some(given) => given,
            None if self.length(p, &g) < 0 => Arc::default(),
            None if self.target_filtration(p, g) == 0 => {
                let start = self.values().starts.get(&p);
                let start = start.unwrap_or_else(|| panic!("no start at tau^{p}"));
                assert!(
                    gen_degree(&g) <= start.max_t,
                    "no start on {g:?} at tau^{p}"
                );
                start.values.get(&g).cloned().unwrap_or_default()
            }
            None => Arc::new(self.solve(p, g)),
        };
        self.values().base.insert((p, g), Arc::clone(&made));
        made
    }

    /// $X_p$ on any cell.
    ///
    /// For $X$ linear over $\Gamma$ this is $X_p(x \otimes 1) \cdot \gamma_K$. For one of order $m$ it
    /// is $\sum_J X_p^J(x) \cdot \gamma_{K - J}$ over $|J| \leq m$, with
    /// $X_p^J(x) = \sum_{J'} X_p(x \otimes \gamma_{J'}) \cdot \gamma_{J - J'}$.
    pub fn on_cell(&self, p: u32, g: Gen) -> Arc<Elt> {
        if self.target_filtration(p, g) < 0 {
            return Arc::default();
        }
        if qmono_len(&g.2) <= self.order() {
            return self.on_generator(p, g);
        }
        if let Some(v) = self.values().cells.get(&(p, g)) {
            return Arc::clone(&v);
        }
        let mut out = Sum::default();
        for j in below(&g.2, self.order()) {
            for j2 in below(&j, self.order()) {
                // gamma_{J - J'} gamma_{K - J}
                if let Some(k) = times(&minus(&j, &j2), &minus(&g.2, &j)) {
                    let base = self.on_generator(p, (g.0, g.1, j2));
                    let t = gen_degree(&(g.0, g.1, j2)) - self.shift().1;
                    self.context().times_gamma(&mut out, t, &base, k);
                }
            }
        }
        let out = Arc::new(collect(out));
        self.values().cells.insert((p, g), Arc::clone(&out));
        out
    }

    /// Adds $c \cdot X_p(g)$ to `out`, for $c$ of halved degree `dc`.
    pub(crate) fn multiply(&self, out: &mut Sum, dc: i32, c: &[u64], p: u32, g: Gen) {
        let context = self.context();
        let right = self.on_cell(p, g);
        let start = std::time::Instant::now();
        let t = gen_degree(&g) - self.shift().1;
        let mut pairs = 0;
        for right in right.chunk_by(|a, b| gen_degree(&a.0) == gen_degree(&b.0)) {
            let dw = operation_degree(t, &right[0].0);
            pairs += context.products.multiply(out, (dc, c), (dw, right));
        }
        context.count(1, start, pairs);
    }

    /// The differential of the target.
    fn target_differential(&self) -> &(dyn DoubledLift<B> + '_) {
        (self.composite().iter())
            .find_map(|(l, r)| matches!(l, Factor::This).then(|| self.factor(r)))
            .expect("This followed by the differential of the target")
    }

    /// The part at $\tau^p$ of the equation on `x`, without the differential of $X_p(x)$.
    fn composites(&self, p: u32, x: Gen) -> Sum {
        let mut jobs: Vec<(&dyn DoubledLift<B>, u32, i32, Arc<Elt>)> = Vec::new();
        for (l, r) in &self.composite() {
            let known = if matches!(l, Factor::This) { p } else { p + 1 };
            let (l, r) = (self.factor(l), self.factor(r));
            let t = gen_degree(&x) - l.shift().1;
            jobs.extend((0..known).map(|i| (r, p - i, t, l.on_cell(i, x))));
        }
        let jobs: Vec<_> = (jobs.iter())
            .flat_map(|(r, j, t, e)| {
                e.iter()
                    .map(move |(g, c)| (*r, *j, operation_degree(*t, g), *g, c))
            })
            .collect();
        jobs.into_maybe_par_iter()
            .fold(Sum::default, |mut acc, (r, j, dc, g, c)| {
                r.multiply(&mut acc, dc, c, j, g);
                acc
            })
            .reduce(Sum::default, |mut a, b| {
                b.into_iter().for_each(|(g, v)| add_to(&mut a, g, v));
                a
            })
    }

    /// $X_p(x)$ as a preimage of [`Self::composites`].
    fn solve(&self, p: u32, x: Gen) -> Elt {
        let t = gen_degree(&x) - self.shift().1;
        let mut rest = self.composites(p, x);
        let a = self.target_filtration(p, x);
        let mut out = Sum::default();
        // d(c (x' (x) gamma_L)) is dc (x) gamma_L and terms on monomials of higher degree, so the
        // lowest monomials are solved first, each over the classical complex.
        loop {
            rest.retain(|_, v| !vanishes(v));
            let Some(k) = rest.keys().map(|g| (qdeg(&g.2), g.2)).min().map(|k| k.1) else {
                break;
            };
            let d = operation_degree(t, &(0, (0, 0), k));
            self.divide(&mut rest, &mut out, (a, d, k), t);
            assert!(
                !rest.iter().any(|(g, v)| g.2 == k && !vanishes(v)),
                "X_{p} on {x:?}: not a boundary at {k:?}"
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
        let context = self.context();
        let differential = self.target_differential();
        let profile = MilnorSubalgebra::optimal_for(Bidegree::s_t(a, d)).profile;
        let sigs = Arc::clone(
            &context
                .signatures
                .entry(profile.clone())
                .or_insert_with(|| {
                    Arc::new(Signatures::new(profile, context.products.exponents.len()))
                }),
        );
        let targets: Vec<(i32, u32)> = (0..=d)
            .flat_map(|t| (0..context.bb.num_gens(a - 1, t) as u32).map(move |z| (t, z)))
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
                let split = sigs.split(&context.products, d - y.0);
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
                context.products.labels[&signature].0
            };
            let block = context.block(a, d - down, &sigs);
            let start = std::time::Instant::now();
            let mut w = FpVector::new(TWO, block.target_dim);
            for (y, base) in terms {
                let zero = sigs.zero(&context.products, d - down - y.0);
                let at = zero.binary_search(&base).expect("a signature-zero index");
                w.add_basis_element(block.target[&y] + at, 1);
            }
            let mut z = FpVector::new(TWO, block.inverse.source_dimension());
            block.inverse.apply(z.as_slice_mut(), 1, w.as_slice());
            let mut c: FxHashMap<(i32, u32), Bits> = FxHashMap::default();
            for (i, _) in z.iter_nonzero() {
                let (y, j) = block.source[i];
                let r =
                    context.products.exponents[(d - down - y.0) as usize][j as usize] + signature;
                let j = context.products.labels[&r].1;
                c.entry(y).or_insert_with(|| context.products.zero(d - y.0))[j / 64] ^=
                    1 << (j % 64);
            }
            context.count(4, start, 1);
            for (y, c) in c {
                let g = (a, y, k);
                differential.multiply(rest, operation_degree(t, &g), &c, 0, g);
                add_to(out, g, c);
            }
        }
    }

    /// Computes $X_i(x)$ for each `(x, p)` of `want` and $i \leq p$, and what it takes, so that no
    /// two threads need the same value: by $i$, then by filtration, each value in parallel with
    /// those of its filtration only.
    pub fn fill(&self, want: Vec<(Classical, u32)>) {
        let s = self.shift().0;
        // Asks for `x` through `p`, or as far as its filtration allows.
        let ask = |levels: &mut BTreeMap<i32, FxHashMap<Classical, u32>>, x: Classical, p: u32| {
            if x.0 >= s {
                let q = levels.entry(x.0).or_default().entry(x).or_default();
                *q = p.min((x.0 - s) as u32 / 2).max(*q);
            }
        };
        let missing = |i: u32, x: Classical| {
            !(self.values().base).contains_key(&(i, (x.0, x.1, QMono::default())))
        };
        let mut levels: BTreeMap<i32, FxHashMap<Classical, u32>> = BTreeMap::new();
        for (x, p) in want {
            ask(&mut levels, x, p);
        }
        let mut below = i32::MAX;
        while let Some((&a, _)) = levels.range(..below).next_back() {
            below = a;
            let level = levels.get_mut(&a).unwrap();
            level.retain(|&x, p| (0..=*p).any(|i| missing(i, x)));
            let level: Vec<(Classical, u32)> = level.iter().map(|(&x, &p)| (x, p)).collect();
            for (x, p) in level.into_iter().filter(|_| a > s) {
                for (_, y) in self.context().bb.terms(x.0, x.1.0, x.1.1) {
                    ask(&mut levels, (x.0 - 1, y), p);
                }
            }
        }
        let top = levels.values().flat_map(|l| l.values()).max().copied();
        for p in 0..=top.unwrap_or(0) {
            let todo = |level: &FxHashMap<Classical, u32>| -> Vec<Classical> {
                (level.iter())
                    .filter(|&(&x, &q)| q >= p && missing(p, x))
                    .map(|(&x, _)| x)
                    .collect()
            };
            let xs: Vec<Classical> = levels.values().flat_map(&todo).collect();
            for (l, r) in &self.composite() {
                if let Factor::Other(l) = l {
                    l.fill(xs.iter().map(|&x| (x, p)).collect());
                }
                // The second factor is read on the cells of the first. X_p(x) itself is not known
                // yet, and X_p on the differential of x is in a lower level.
                let known = if matches!(l, Factor::This) { p } else { p + 1 };
                let first = if matches!(r, Factor::This) { 1 } else { 0 };
                let l = self.factor(l);
                let mut second: FxHashMap<Classical, u32> = FxHashMap::default();
                for &x in &xs {
                    for i in first..known {
                        for (g, _) in l.value(i, x).iter() {
                            let q = second.entry((g.0, g.1)).or_default();
                            *q = (*q).max(p - i);
                        }
                    }
                }
                if !second.is_empty() {
                    self.factor(r).fill(second.into_iter().collect());
                }
            }
            for level in levels.values() {
                todo(level).into_maybe_par_iter().for_each(|x| {
                    self.value(p, x);
                });
            }
        }
    }
}
