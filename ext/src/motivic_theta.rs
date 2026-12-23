//! The lifted differential with every $Q_i$ set to zero, solved over the classical Steenrod algebra.

use std::sync::{Arc, OnceLock};

use algebra::{Algebra, MilnorAlgebra, milnor_algebra::MilnorBasisElement};
use fp::{
    matrix::{AugmentedMatrix, Matrix, QuasiInverse, Subspace},
    prime::TWO,
    vector::FpVector,
};
use maybe_rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap};

use crate::{
    algebraic_novikov::{PackedXi, QMono, pack, qmono_len, unpack, v_degree},
    koszul_lift::{Classical, D1Source, Orders, Prepared, splits},
    tau_lift::{Backbone, Gen, qdeg},
};

/// $\sum c_g \cdot g$ over cells $g = x' \otimes \gamma_L$, each $c_g$ in the classical Milnor
/// basis with $Sq(R)$ for $P(R)$.
type Elt = FxHashMap<Gen, FpVector>;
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

/// The classical differential $P_a \to P_{a-1}$ in one degree, inverted.
struct Sigma {
    /// The generators of $P_a$ and of $P_{a-1}$, with where their blocks start.
    source: Vec<((i32, u32), usize)>,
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
    algebra: MilnorAlgebra,
    max_p: u32,
    theta: DashMap<(u32, Classical), Arc<Elt>>,
    /// [`Self::by_exponents`] by $(p, x)$.
    #[allow(clippy::type_complexity)]
    grouped: DashMap<(u32, Classical), Arc<[(PackedXi, Vec<Gen>)]>>,
    /// $\theta_p$ on the cells with $K \neq 0$.
    cells: DashMap<(u32, Gen), Arc<Elt>>,
    sigma: DashMap<(i32, i32), Arc<Sigma>>,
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
        let algebra = MilnorAlgebra::new(TWO, false);
        algebra.compute_basis(max_t);
        Self {
            orders,
            source,
            bb,
            algebra,
            max_p,
            theta: Default::default(),
            grouped: Default::default(),
            cells: Default::default(),
            sigma: Default::default(),
            chosen: None,
            stats: Default::default(),
        }
    }

    /// Adds the time since `start` and `work` to a counter.
    fn count(&self, kind: usize, start: std::time::Instant, work: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        self.stats[kind][0].fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        self.stats[kind][1].fetch_add(work as u64, Relaxed);
    }

    /// The label of $P(R)$, and its halved degree.
    fn label(&self, r: PackedXi) -> (i32, usize) {
        let p: Vec<_> = unpack(r).into_iter().map(|x| x as _).collect();
        let mut e = MilnorBasisElement {
            q_part: 0,
            p_part: algebra::milnor_algebra::PPart::from_slice(&p),
            degree: 0,
        };
        self.algebra.compute_degree(&mut e);
        (e.degree, self.algebra.basis_element_to_index(&e))
    }

    /// The packed $R$ of a label.
    fn exponents(&self, d: i32, i: usize) -> PackedXi {
        let e = self.algebra.basis_element_from_index(d, i);
        pack(&e.p_part.iter().collect::<Vec<u32>>())
    }

    /// Adds the basis element $P(R) \cdot g$.
    fn add(&self, out: &mut Elt, g: Gen, r: PackedXi) {
        let (d, i) = self.label(r);
        out.entry(g)
            .or_insert_with(|| FpVector::new(TWO, self.algebra.dimension(d)))
            .add_basis_element(i, 1);
    }

    /// The terms $\tau^p P(R) g$, $1 \leq p \leq$ `pow`, of $D(x \otimes 1)$ modulo the $Q_i$.
    pub fn prepared(&self, x: Classical, pow: u32) -> Prepared {
        let t = x.1.0;
        let mut terms = Vec::new();
        for p in 1..=pow {
            for (g, v) in self.theta(p, x).iter() {
                for (i, _) in v.iter_nonzero() {
                    terms.push((self.exponents(t - half_degree(g), i), *g, p));
                }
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
            let mut out = Elt::default();
            for (r, y) in self.bb.terms(x.0, x.1.0, x.1.1) {
                self.add(&mut out, (x.0 - 1, y, Default::default()), r);
            }
            out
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
            let mut out = Elt::default();
            for (r, g) in terms {
                self.add(&mut out, g, r);
            }
            out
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
        let base = self.by_exponents(p, x);
        let start = std::time::Instant::now();
        let mut out = Elt::default();
        // The splits of different R share their parts: each is looked up once.
        let mut acted: FxHashMap<PackedXi, Arc<[QMono]>> = FxHashMap::default();
        let mut labels: FxHashMap<PackedXi, (i32, usize)> = FxHashMap::default();
        for (r, cells) in base.iter() {
            for r2 in splits(*r) {
                let ks = acted.entry(r2).or_insert_with(|| self.source.act(r2, g.2));
                if ks.is_empty() {
                    continue;
                }
                let r1 = r - r2;
                let (d, i) = *labels.entry(r1).or_insert_with(|| self.label(r1));
                for g2 in cells {
                    for k in ks.iter().filter_map(|k2| times(&g2.2, k2)) {
                        out.entry((g2.0, g2.1, k))
                            .or_insert_with(|| FpVector::new(TWO, self.algebra.dimension(d)))
                            .add_basis_element(i, 1);
                    }
                }
            }
        }
        out.retain(|_, v| !v.is_zero());
        self.count(2, start, 1);
        let out = Arc::new(out);
        self.cells.insert((p, g), Arc::clone(&out));
        out
    }

    /// The terms $P(R) g$ of $\theta_p(x \otimes 1)$, by $R$.
    fn by_exponents(&self, p: u32, x: Classical) -> Arc<[(PackedXi, Vec<Gen>)]> {
        if let Some(v) = self.grouped.get(&(p, x)) {
            return Arc::clone(&v);
        }
        let mut by_r: FxHashMap<PackedXi, Vec<Gen>> = FxHashMap::default();
        for (g, v) in self.theta(p, x).iter() {
            for (i, _) in v.iter_nonzero() {
                let r = self.exponents(x.1.0 - half_degree(g), i);
                by_r.entry(r).or_default().push(*g);
            }
        }
        let v: Arc<[_]> = by_r.into_iter().collect();
        self.grouped.insert((p, x), Arc::clone(&v));
        v
    }

    /// Adds $c \cdot \theta_p(g)$ to `out`, for $c$ of halved degree `dc`.
    fn multiply(&self, out: &mut Elt, dc: i32, c: &FpVector, p: u32, g: Gen) {
        let right = self.on_cell(p, g);
        let start = std::time::Instant::now();
        let t = half_degree(&g);
        let mut pairs = 0;
        for (g3, w) in right.iter() {
            let dw = t - half_degree(g3);
            let dim = self.algebra.dimension(dc + dw);
            let acc = out.entry(*g3).or_insert_with(|| FpVector::new(TWO, dim));
            for (i, _) in c.iter_nonzero() {
                self.algebra.multiply_basis_element_by_element(
                    acc.as_slice_mut(),
                    1,
                    dc,
                    i,
                    dw,
                    w.as_slice(),
                );
            }
            pairs += c.iter_nonzero().count() * w.iter_nonzero().count();
        }
        self.count(1, start, pairs);
    }

    /// $\sum_{i < p} \theta_i \theta_{p-i}(x)$.
    fn composites(&self, p: u32, x: Classical) -> Elt {
        let t = x.1.0;
        let left: Vec<Arc<Elt>> = (0..p).map(|i| self.theta(i, x)).collect();
        let jobs: Vec<(u32, Gen, &FpVector)> = left
            .iter()
            .enumerate()
            .flat_map(|(i, e)| e.iter().map(move |(g, c)| (p - i as u32, *g, c)))
            .collect();
        jobs.into_maybe_par_iter()
            .fold(Elt::default, |mut acc, (j, g, c)| {
                self.multiply(&mut acc, t - half_degree(&g), c, j, g);
                acc
            })
            .reduce(Elt::default, |mut a, b| {
                for (g, v) in b {
                    match a.entry(g) {
                        std::collections::hash_map::Entry::Occupied(mut e) => {
                            e.get_mut().add(&v, 1)
                        }
                        std::collections::hash_map::Entry::Vacant(e) => {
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
        let mut out = Elt::default();
        // d(c (x' (x) gamma_L)) is dc (x) gamma_L and terms on monomials of higher degree, so the
        // lowest monomials are solved first, each over the classical complex.
        loop {
            rest.retain(|_, v| !v.is_zero());
            let Some(k) = rest.keys().map(|g| (qdeg(&g.2), g.2)).min().map(|k| k.1) else {
                break;
            };
            let part: Vec<((i32, u32), FpVector)> = rest
                .iter()
                .filter(|(g, _)| g.2 == k)
                .map(|(g, v)| (g.1, v.clone()))
                .collect();
            let d = t - qdeg(&k) - p as i32;
            for (y, c) in self.preimage(a, d, &part) {
                let g = (a, y, k);
                self.multiply(&mut rest, t - half_degree(&g), &c, 0, g);
                out.insert(g, c);
            }
            assert!(
                !rest.iter().any(|(g, v)| g.2 == k && !v.is_zero()),
                "theta_{p} on {x:?}: not a boundary at {k:?}"
            );
        }
        out
    }

    /// An element of $P_a$ of degree `d` whose classical differential is `v`, supported on the
    /// first columns independent of those before them.
    fn preimage(
        &self,
        a: i32,
        d: i32,
        v: &[((i32, u32), FpVector)],
    ) -> Vec<((i32, u32), FpVector)> {
        let found = self.sigma.get(&(a, d)).map(|s| Arc::clone(&s));
        // No lock is held while reducing, so two threads may both do it.
        let s = found.unwrap_or_else(|| {
            let s = Arc::new(self.reduce(a, d));
            Arc::clone(&self.sigma.entry((a, d)).or_insert(s))
        });
        let start = std::time::Instant::now();
        let mut w = FpVector::new(TWO, s.target_dim);
        for (g, c) in v {
            let at = s.target[g];
            w.slice_mut(at, at + c.len()).add(c.as_slice(), 1);
        }
        let mut z = FpVector::new(TWO, s.inverse.source_dimension());
        s.inverse.apply(z.as_slice_mut(), 1, w.as_slice());
        let out = s
            .source
            .iter()
            .filter_map(|&(g, at)| {
                let c = z.slice(at, at + self.algebra.dimension(d - g.0)).to_owned();
                (!c.is_zero()).then_some((g, c))
            })
            .collect();
        self.count(4, start, 1);
        out
    }

    /// Reduces the classical differential on $P_a$ in degree `d`.
    fn reduce(&self, a: i32, d: i32) -> Sigma {
        let start = std::time::Instant::now();
        let blocks = |a: i32| {
            let (mut v, mut n) = (Vec::new(), 0);
            for t in 0..=d {
                for z in 0..self.bb.num_gens(a, t) as u32 {
                    v.push(((t, z), n));
                    n += self.algebra.dimension(d - t);
                }
            }
            (v, n)
        };
        let ((source, rows), (target, target_dim)) = (blocks(a), blocks(a - 1));
        let target: FxHashMap<_, _> = target.into_iter().collect();
        let mut m = AugmentedMatrix::<2>::new(TWO, rows, [target_dim, rows]);
        for &(y, at) in &source {
            for (g, c) in self.theta(0, (a, y)).iter() {
                let (from, dc, dr) = (target[&g.1], y.0 - g.1.0, d - y.0);
                let len = self.algebra.dimension(d - g.1.0);
                for i in 0..self.algebra.dimension(dr) {
                    let mut row = m.row_segment_mut(at + i, 0, 0);
                    self.algebra.multiply_basis_element_by_element(
                        row.slice_mut(from, from + len),
                        1,
                        dr,
                        i,
                        dc,
                        c.as_slice(),
                    );
                }
            }
        }
        m.segment(1, 1).add_identity();
        m.row_reduce();
        let inverse = m.compute_quasi_inverse();
        self.count(3, start, rows);
        Sigma {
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
            let image = self.coboundary(p, a - 1, max_t);
            let mut span = Subspace::new(TWO, rows.len());
            for row in image.iter() {
                span.add_vector(row);
            }
            let mut classes = Vec::new();
            for z in kernel.iter() {
                let mut z = z.to_owned();
                span.reduce(z.as_slice_mut());
                if !z.is_zero() {
                    span.add_vector(z.as_slice());
                    classes.push(z);
                }
            }
            for (i, z) in classes.iter().enumerate() {
                if p == 1 || chosen.flips.contains(&(p, i)) {
                    c.add(z, 1);
                }
            }
            let mut on: FxHashMap<Classical, Elt> = FxHashMap::default();
            for (i, _) in c.iter_nonzero() {
                let (x, k) = rows[i];
                self.add(on.entry(x).or_default(), (0, (0, 0), k), 0);
            }
            eprintln!(
                "theta_{p}: {} unknowns, {} classes to choose from, {} generators nonzero, {:.1?}",
                rows.len(),
                classes.len(),
                on.len(),
                start.elapsed()
            );
            let values = on.into_iter().map(|(x, e)| (x, Arc::new(e))).collect();
            let _ = chosen.values[p as usize].set(values);
        }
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
            self.fill(p - 1, &ys);
        }
        let hit: Vec<Vec<usize>> = ys
            .into_maybe_par_iter()
            .map(|y| {
                let mut hit = Vec::new();
                for i in 1..p {
                    for (g, v) in self.theta(i, y).iter() {
                        let right = self.theta(p - i, (g.0, g.1));
                        let ks: Vec<QMono> =
                            right.keys().filter_map(|m| times(&g.2, &m.2)).collect();
                        if ks.is_empty() {
                            continue;
                        }
                        for (l, _) in v.iter_nonzero() {
                            let r = self.exponents(y.1.0 - half_degree(g), l);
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

    /// Computes $\theta_i$ for $1 \leq i \leq$ `max_i` on `ys`, of one filtration, and the
    /// generators their differentials reach, one filtration at a time, so that no two threads
    /// need the same value.
    fn fill(&self, max_i: u32, ys: &[Classical]) {
        let mut levels = vec![ys.to_vec()];
        while let Some(&(a, _)) = levels.last().unwrap().first() {
            let mut next: Vec<Classical> = (levels.last().unwrap().iter())
                .flat_map(|x| self.bb.terms(x.0, x.1.0, x.1.1))
                .map(|(_, y)| (a - 1, y))
                .collect();
            next.sort_unstable();
            next.dedup();
            if a <= 3 {
                break;
            }
            levels.push(next);
        }
        for i in 1..=max_i {
            for level in levels.iter().rev() {
                level.into_maybe_par_iter().for_each(|&x| {
                    self.theta(i, x);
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
        let mut span = Subspace::new(TWO, n);
        for row in self.coboundary(p, a - 1, low).iter() {
            span.add_vector(row);
        }
        let boundaries = span.dimension();
        for z in m.compute_kernel().iter() {
            span.add_vector(z.restrict(0, n));
        }
        span.dimension() - boundaries
    }

    /// Thread-seconds and work so far by step, and the terms of the $\theta_p$ in memory.
    pub fn report(&self) -> String {
        use std::sync::atomic::Ordering::Relaxed;
        let mut out = String::from("theta:");
        let steps = ["seed terms", "pairs", "cells", "columns reduced", "solves"];
        for (name, [ns, work]) in steps.iter().zip(&self.stats) {
            let (ns, work) = (ns.load(Relaxed) as f64 / 1e9, work.load(Relaxed));
            out += &format!(" {ns:.1} s {work} {name};");
        }
        let mut sizes = vec![(0, 0, 0); self.max_p as usize + 1];
        for e in self.theta.iter() {
            let n: usize = e.value().values().map(|v| v.iter_nonzero().count()).sum();
            let s = &mut sizes[e.key().0 as usize];
            *s = (s.0 + 1, s.1 + n, s.2.max(n));
        }
        out + &format!(" (generators, terms, longest) by p {sizes:?}")
    }
}
