//! Products in Ext by W. Lin's method ("Efficient computations of Yoneda product of Ext groups",
//! ICERM, June 2026): one chain map per basis *monomial*, each lifted only over a small corner,
//! instead of one chain map per class lifted over the whole computed range.
//!
//! Order the indecomposables `a_1 < a_2 < ...` of `Ext(k, k)` by `(t, s)` and take as additive basis
//! of `Ext(M, k)` monomials `m = u · a_{i_1} ⋯ a_{i_r}`, `i_1 <= ... <= i_r`, where `u` is the unit
//! (for the ring itself) or a generator of `Ext(M, k)` as an `Ext(k, k)`-module. Write `lo(m)` for
//! the smallest index (`∞` when there is none). Then every product `m · a_j` is
//!
//! * read off the chain map `f_m` of `m` at the generator `a_j` of the target resolution, if
//!   `a_j <= a_lo(m)` -- so `f_m` is needed only over the bidegrees `<= |a_j|` for those `j`;
//! * `±(m' · a_j) · a_k` for `m = m' · a_k`, `k = lo(m) < j`, otherwise: by induction on the
//!   degree, and then on the index, which drops from `j` to `k` at equal degree. The sign is that
//!   of graded commutativity, `(-1)^{s s' + t t'}`.
//!
//! Bidegrees are decided in order of `t`. At each one the candidates `m' · a_k` (`m'` a basis
//! monomial, `a_k <= a_lo(m')`, all read directly) span the decomposables; taken in increasing
//! order, the independent ones are new basis monomials. The rest of the bidegree is spanned by new
//! generators (of the ring, or of the module): the resolution's generators at the non-pivot
//! columns.
//!
//! Some products need no map ([`YonedaProducts::reads_off`]), such as those by the `h_i` over the
//! Milnor basis at `p = 2`, which are in the differentials. A product read off a map raises `t` by at
//! least the least `t` of the other indecomposables, so the bidegrees are decided in windows that
//! wide, with the maps they read lifted together before each window.
//!
//! [`Lin`] is the algebra; what it knows of the resolutions is a [`YonedaProducts`].

use std::{
    collections::{BTreeMap, HashMap},
    ops::Range,
};

use anyhow::ensure;
use fp::{
    matrix::Matrix,
    prime::{Prime, ValidPrime},
    vector::FpVector,
};
use sseq::coordinates::{MultiDegree, MultiDegreeGenerator};

/// $\Ext(M, k)$ as a graded vector space with a basis in each degree, and those products by
/// elements of $\Ext(k, k)$ that [`Lin`] reads: some at once, and the rest off chain maps, which are
/// lifted only as far as is asked for.
///
/// $M = k$ for the ring itself.
pub trait YonedaProducts<const N: usize> {
    /// The characteristic of $k$.
    fn prime(&self) -> ValidPrime;

    /// The dimension of $\Ext(M, k)$ in a degree.
    fn dimension(&self, d: MultiDegree<N>) -> usize;

    /// The degrees of $\Ext(M, k)$ with internal degree in `t` and filtration at most `max_s`
    /// in which it is not zero, by internal degree, then filtration, and in one bidegree with
    /// $d + e$ after $d$ for $e$ the degree of an indecomposable of bidegree zero.
    fn degrees(&self, t: Range<i32>, max_s: i32) -> Vec<MultiDegree<N>>;

    /// Whether [`Self::read_off`] gives the products by `g`.
    fn reads_off(&self, g: MultiDegreeGenerator<N>) -> bool;

    /// The products of the basis in degree `d`, by rows, with a basis element `g` of $\Ext(k, k)$.
    fn read_off(&self, g: MultiDegreeGenerator<N>, d: MultiDegree<N>) -> Matrix;

    /// Adds the chain map of `class`, in degree `d`, with nothing lifted. The maps are numbered from
    /// zero in the order added.
    fn add_map(&mut self, d: MultiDegree<N>, class: &FpVector);

    /// Lifts each map, given by its number, as far as its products with $\Ext(k, k)$ in the given
    /// degrees need.
    fn lift(&mut self, maps: &BTreeMap<usize, Vec<MultiDegree<N>>>) -> anyhow::Result<()>;

    /// The product of the class of the map numbered `map` with a basis element `g` of $\Ext(k, k)$,
    /// in a degree the map has been lifted for.
    fn product(&self, map: usize, g: MultiDegreeGenerator<N>, out: &mut FpVector);
}

/// The bidegrees `min_n <= n <= max_n`, `0 <= s <= max_s` a [`Lin`] has decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinRange {
    pub min_n: i32,
    pub max_n: i32,
    pub max_s: i32,
}

impl LinRange {
    /// Whether this has the bidegree of `b`.
    pub fn contains<const N: usize>(&self, b: MultiDegree<N>) -> bool {
        (0..=self.max_s).contains(&b.s()) && (self.min_n..=self.max_n).contains(&b.n())
    }

    /// The smallest range containing both.
    fn union(self, other: Self) -> Self {
        Self {
            min_n: self.min_n.min(other.min_n),
            max_n: self.max_n.max(other.max_n),
            max_s: self.max_s.max(other.max_s),
        }
    }
}

/// How a basis monomial was built.
#[derive(Clone, Copy, Debug)]
pub enum Repr {
    /// The unit of the ring.
    Unit,
    /// The indecomposable `a_j` of the ring.
    Gen(usize),
    /// The generator `j` of the module.
    ModuleGen(usize),
    /// `m · a_k` for the basis monomial `m`, with `a_k <= a_lo(m)`.
    Mul(usize, usize),
}

/// A basis monomial: the indices of its indecomposable factors (ascending), how it was built, and
/// its value in the basis of `Ext` in its degree.
pub struct Monomial<const N: usize> {
    pub degree: MultiDegree<N>,
    pub factors: Vec<u32>,
    pub repr: Repr,
    pub vec: FpVector,
    /// Index into the maps, once `f_m` has been needed.
    map: Option<usize>,
}

impl<const N: usize> Monomial<N> {
    /// `lo(m)`; `usize::MAX` when `m` has no indecomposable factor.
    fn lo(&self) -> usize {
        self.factors.first().map_or(usize::MAX, |&i| i as usize)
    }
}

/// A decided degree: its basis monomials, and the inverse of their matrix (row `y` holds the
/// coordinates of the basis element `e_y` in the basis monomials).
struct Cell {
    ids: Vec<usize>,
    inv: Vec<FpVector>,
}

/// The basis of the ring in a degree `c`, as read by [`Lin::right_products`]: each basis
/// monomial as the indecomposables multiplied in, in order, and the coordinates of the resolution
/// generators in these monomials.
pub struct RingCell {
    chains: Vec<Vec<usize>>,
    inv: Vec<FpVector>,
}

/// The products of `Ext(M, k)` by `Ext(k, k)` through a [`LinRange`], by Lin's method. With
/// `M = k` this is the ring itself, and it finds the indecomposables; otherwise it reads them from
/// the ring's [`Lin`].
pub struct Lin<const N: usize, P> {
    products: P,
    /// Whether this is the ring, whose indecomposables it finds.
    is_ring: bool,
    /// The indecomposables of the ring found so far, in the order found (not sorted).
    pub gens: Vec<MultiDegreeGenerator<N>>,
    /// The generators of the module, when this is not the ring.
    pub module_gens: Vec<MultiDegreeGenerator<N>>,
    pub basis: Vec<Monomial<N>>,
    /// The basis monomial of each indecomposable, when this is the ring.
    gen_monomial: Vec<usize>,
    cells: HashMap<MultiDegree<N>, Cell>,
    /// The number of chain maps lifted.
    maps: usize,
    /// [`YonedaProducts::read_off`] by the indecomposable and the degree.
    rows: HashMap<(usize, MultiDegree<N>), Matrix>,
    memo: HashMap<(usize, usize), FpVector>,
    range: Option<LinRange>,
    /// Candidates that were dependent: the leading terms of relations (not minimised).
    pub relations: usize,
    /// Whether the degrees are decided in windows of stems rather than of `t`.
    by_stem: bool,
}

impl<const N: usize, P: YonedaProducts<N>> Lin<N, P> {
    /// The ring with the products `products`, with nothing decided yet.
    pub fn ring(products: P) -> Self {
        Self::new(products, true)
    }

    /// A module with the products `products` over a [`Lin::ring`], with nothing decided yet.
    pub fn module(products: P) -> Self {
        Self::new(products, false)
    }

    /// The ring if `is_ring`, or a module, with nothing decided yet.
    fn new(products: P, is_ring: bool) -> Self {
        Self {
            products,
            is_ring,
            gens: vec![],
            module_gens: vec![],
            basis: vec![],
            gen_monomial: vec![],
            cells: HashMap::new(),
            maps: 0,
            rows: HashMap::new(),
            memo: HashMap::new(),
            range: None,
            relations: 0,
            by_stem: false,
        }
    }

    /// Decides the degrees in windows of stems, as wide as the least stem of an indecomposable
    /// whose products are not read off, and by filtration within a stem; otherwise in windows of
    /// `t`. Either way a product read off a map is of a monomial of an earlier window.
    pub fn by_stem(mut self) -> Self {
        self.by_stem = true;
        self
    }

    /// The coordinate the windows go by: the stem or `t`.
    fn position(&self, d: MultiDegree<N>) -> i32 {
        if self.by_stem { d.n() } else { d.t() }
    }

    /// What it reads.
    pub fn products(&self) -> &P {
        &self.products
    }

    /// The range decided so far.
    pub fn range(&self) -> Option<LinRange> {
        self.range
    }

    /// The number of chain maps lifted.
    pub fn maps(&self) -> usize {
        self.maps
    }

    /// The sort key of the indecomposable `a_j`.
    fn key(&self, j: usize) -> (i32, i32, usize) {
        (self.gens[j].t(), self.gens[j].s(), j)
    }

    /// `a_j <= a_lo`, with `lo` from [`Monomial::lo`] (whose `usize::MAX` is above all).
    fn le(&self, j: usize, lo: usize) -> bool {
        lo == usize::MAX || self.key(j) <= self.key(lo)
    }

    /// The sign of `a_j a_k = ± a_k a_j`: `(-1)^{s s' + t t'}`, as a coefficient.
    fn swap_sign(&self, j: usize, k: usize) -> u32 {
        let [a, b] = [j, k].map(|j| self.gens[j]);
        if (a.s() * b.s() + a.t() * b.t()) % 2 == 0 {
            1
        } else {
            self.products.prime().as_u32() - 1
        }
    }

    /// The dimension in a degree of the range, and zero elsewhere.
    fn dim(&self, d: MultiDegree<N>) -> usize {
        if self.range.is_some_and(|r| r.contains(d)) {
            self.products.dimension(d)
        } else {
            0
        }
    }

    /// The `B`-coordinates of `v ∈ Ext(b)`, as `(basis monomial, coefficient)`.
    fn coords(&self, b: MultiDegree<N>, v: &FpVector) -> Vec<(usize, u32)> {
        let Some(cell) = self.cells.get(&b) else {
            assert!(v.is_zero(), "a non-zero vector at {b}, which has no basis");
            return vec![];
        };
        let mut c = FpVector::new(self.products.prime(), cell.ids.len());
        for (y, v) in v.iter_nonzero() {
            c.add(&cell.inv[y], v);
        }
        c.iter_nonzero().map(|(i, v)| (cell.ids[i], v)).collect()
    }

    /// `m · a_j` read directly, off the map of `m` if it has to be (which requires
    /// `a_j <= a_lo(m)`).
    fn direct(&mut self, j: usize, m: usize) -> FpVector {
        let g = self.gens[j];
        let degree = self.basis[m].degree;
        let d = self.dim(g.degree() + degree);
        let mut v = FpVector::new(self.products.prime(), d);
        if let Repr::Unit = self.basis[m].repr {
            v.set_entry(g.idx(), 1);
            return v;
        }
        if d == 0 {
            return v;
        }
        if self.products.reads_off(g) {
            let products = &self.products;
            let rows =
                (self.rows.entry((j, degree))).or_insert_with(|| products.read_off(g, degree));
            for (y, c) in self.basis[m].vec.iter_nonzero() {
                v.as_slice_mut().add(rows.row(y), c);
            }
            return v;
        }
        assert!(
            self.le(j, self.basis[m].lo()),
            "a direct product needs a_j <= a_lo(m)"
        );
        let map = self.basis[m]
            .map
            .expect("the monomial's chain map was lifted");
        self.products.product(map, g, &mut v);
        v
    }

    /// `m · a_j` for an indecomposable `a_j` and a basis monomial `m`, the product in range.
    fn mul(&mut self, j: usize, m: usize) -> FpVector {
        if let Some(v) = self.memo.get(&(j, m)) {
            return v.clone();
        }
        let v = if self.products.reads_off(self.gens[j]) || self.le(j, self.basis[m].lo()) {
            self.direct(j, m)
        } else {
            match self.basis[m].repr {
                Repr::Unit | Repr::ModuleGen(_) => unreachable!("lo is infinite"),
                // a_l a_j = ± a_j a_l, read off f_{a_j} since a_l < a_j.
                Repr::Gen(l) => {
                    let mut v = self.direct(l, self.gen_monomial[j]);
                    v.scale(self.swap_sign(j, l));
                    v
                }
                // (m' a_k) a_j = ± (m' a_j) a_k.
                Repr::Mul(k, m1) => {
                    let w = self.mul(j, m1);
                    let wb = self.gens[j].degree() + self.basis[m1].degree;
                    let mut v = self.mul_vec(k, wb, &w);
                    v.scale(self.swap_sign(j, k));
                    v
                }
            }
        };
        self.memo.insert((j, m), v.clone());
        v
    }

    /// `w · a_k` for `w ∈ Ext(b)`, the product in range.
    pub fn mul_vec(&mut self, k: usize, b: MultiDegree<N>, w: &FpVector) -> FpVector {
        let mut out = FpVector::new(self.products.prime(), self.dim(b + self.gens[k].degree()));
        for (e, c) in self.coords(b, w) {
            let p = self.mul(k, e);
            out.add(&p, c);
        }
        out
    }

    /// The candidates at `b`: `(factors, k, m)` for `m' · a_k` with `m` a basis monomial at
    /// `b - |a_k|` and `a_k <= a_lo(m)`, the unit excluded, in increasing monomial order.
    fn candidates(&self, b: MultiDegree<N>) -> Vec<(Vec<u32>, usize, usize)> {
        let mut cands = vec![];
        for (k, g) in self.gens.iter().enumerate() {
            let Some(cell) = self.cells.get(&(b - g.degree())) else {
                continue;
            };
            for &m in &cell.ids {
                let mono = &self.basis[m];
                if matches!(mono.repr, Repr::Unit) || !self.le(k, mono.lo()) {
                    continue;
                }
                let mut factors = Vec::with_capacity(mono.factors.len() + 1);
                factors.push(k as u32);
                factors.extend_from_slice(&mono.factors);
                cands.push((factors, k, m));
            }
        }
        let module_gen = |m: usize| match self.basis[m].repr {
            Repr::ModuleGen(l) => l,
            _ => 0,
        };
        cands.sort_by_cached_key(|(f, _, m)| {
            let keys: Vec<_> = f.iter().map(|&j| self.key(j as usize)).collect();
            (keys, module_gen(*m))
        });
        cands
    }

    /// The chain map of the basis monomial `m`, created on first use with nothing lifted.
    fn map_of(&mut self, m: usize) -> usize {
        let mono = &mut self.basis[m];
        *mono.map.get_or_insert_with(|| {
            self.products.add_map(mono.degree, &mono.vec);
            self.maps += 1;
            self.maps - 1
        })
    }

    /// Decide every bidegree of `range` not yet decided. For a module, `ring` is the ring's
    /// [`Lin`], decided through every degree an indecomposable factor can have here.
    ///
    /// On an error the products are unusable and must be discarded.
    pub fn extend(&mut self, range: LinRange, ring: Option<&Self>) -> anyhow::Result<()> {
        let old = self.range;
        let new = old.map_or(range, |o| o.union(range));
        if old == Some(new) {
            return Ok(());
        }
        if let Some(ring) = ring {
            ensure!(!self.is_ring, "the ring finds its own indecomposables");
            self.gens.clone_from(&ring.gens);
        } else {
            ensure!(
                self.is_ring,
                "a module reads the indecomposables from its ring"
            );
        }
        self.range = Some(new);
        self.memo.clear();
        let prime = self.products.prime();
        if self.is_ring && old.is_none() {
            let mut one = FpVector::new(prime, 1);
            one.set_entry(0, 1);
            self.basis.push(Monomial {
                degree: MultiDegree::zero(),
                factors: vec![],
                repr: Repr::Unit,
                vec: one.clone(),
                map: None,
            });
            self.cells.insert(
                MultiDegree::zero(),
                Cell {
                    ids: vec![0],
                    inv: vec![one],
                },
            );
        }
        let is_ring = self.is_ring;
        let decided = |d: MultiDegree<N>| {
            old.is_some_and(|o| o.contains(d)) || (is_ring && d == MultiDegree::zero())
        };
        let (t_lo, t_hi) = if self.by_stem {
            (new.min_n, new.max_n)
        } else {
            (new.min_n, new.max_n + new.max_s)
        };
        let mut t0 = t_lo;
        while t0 <= t_hi {
            // A product m * a read off a map needs the map of m from an earlier window, so the window
            // may be no wider than the least position of such an a. The ring has yet to find those
            // at t0 or later.
            let width = (self.gens.iter())
                .filter(|&&g| !self.products.reads_off(g))
                .map(|g| self.position(g.degree()))
                .chain(self.is_ring.then_some(t0))
                .min()
                .unwrap_or(i32::MAX)
                .max(1);
            let t1 = t0.saturating_add(width - 1).min(t_hi);
            let mut window: Vec<MultiDegree<N>> = if self.by_stem {
                (self
                    .products
                    .degrees(t0..t1 + new.max_s + 1, new.max_s)
                    .into_iter())
                .filter(|d| (t0..=t1).contains(&d.n()))
                .collect()
            } else {
                self.products.degrees(t0..t1 + 1, new.max_s)
            };
            window.retain(|&d| new.contains(d) && !decided(d));
            if self.by_stem {
                window.sort_by_key(|d| (d.n(), d.s()));
            }
            self.lift_window(&window)?;
            for &b in &window {
                self.decide(b, width)?;
            }
            t0 = t1 + 1;
        }
        Ok(())
    }

    /// Lift the maps the candidates of `window` are read off, each as far as the indecomposables it is
    /// read at.
    fn lift_window(&mut self, window: &[MultiDegree<N>]) -> anyhow::Result<()> {
        let mut wanted = BTreeMap::<usize, Vec<MultiDegree<N>>>::new();
        for &b in window {
            for (_, k, m) in self.candidates(b) {
                if !self.products.reads_off(self.gens[k]) {
                    let degree = self.gens[k].degree();
                    wanted.entry(self.map_of(m)).or_default().push(degree);
                }
            }
        }
        self.products.lift(&wanted)
    }

    /// Decide the degree `b`: its basis monomials and new generators.
    fn decide(&mut self, b: MultiDegree<N>, width: i32) -> anyhow::Result<()> {
        let p = self.products.prime();
        let d = self.dim(b);
        let mut ids = vec![];
        let mut rows: Vec<FpVector> = vec![];
        // Echelon rows with leading coefficient one, by pivot.
        let mut ech: Vec<(usize, FpVector)> = vec![];
        for (factors, k, m) in self.candidates(b) {
            let v = self.direct(k, m);
            let mut r = v.clone();
            for (piv, row) in &ech {
                let c = r.entry(*piv);
                if c != 0 {
                    r.add(row, p.as_u32() - c);
                }
            }
            let Some((piv, c)) = r.first_nonzero() else {
                self.relations += 1;
                continue;
            };
            r.scale(fp::prime::inverse(p, c));
            ech.push((piv, r));
            ids.push(self.basis.len());
            rows.push(v.clone());
            self.basis.push(Monomial {
                degree: b,
                factors,
                repr: Repr::Mul(k, m),
                vec: v,
                map: None,
            });
        }
        let mut pivot = vec![false; d];
        for (piv, _) in &ech {
            pivot[*piv] = true;
        }
        for idx in (0..d).filter(|&i| !pivot[i]) {
            let g = MultiDegreeGenerator::new(b, idx);
            let mut v = FpVector::new(p, d);
            v.set_entry(idx, 1);
            let (factors, repr) = if self.is_ring {
                ensure!(
                    self.products.reads_off(g) || self.position(b) >= width,
                    "an indecomposable at {b}, below {width}, is not read off"
                );
                let j = self.gens.len();
                self.gens.push(g);
                self.gen_monomial.push(self.basis.len());
                (vec![j as u32], Repr::Gen(j))
            } else {
                self.module_gens.push(g);
                (vec![], Repr::ModuleGen(self.module_gens.len() - 1))
            };
            ids.push(self.basis.len());
            rows.push(v.clone());
            self.basis.push(Monomial {
                degree: b,
                factors,
                repr,
                vec: v,
                map: None,
            });
        }
        ensure!(
            ids.len() == d,
            "{b}: {} basis monomials, dim {d}",
            ids.len()
        );
        let inv = invert(p, &rows);
        self.cells.insert(b, Cell { ids, inv });
        Ok(())
    }

    /// The ring's basis at `c` for [`Lin::right_products`]. `None` if `c` is out of range.
    pub fn ring_cell(&self, c: MultiDegree<N>) -> Option<RingCell> {
        assert!(self.is_ring);
        if !self.range?.contains(c) {
            return None;
        }
        let Some(cell) = self.cells.get(&c) else {
            return Some(RingCell {
                chains: vec![],
                inv: vec![],
            });
        };
        let chain = |mut m: usize| {
            let mut chain = vec![];
            loop {
                match self.basis[m].repr {
                    Repr::Unit => break,
                    Repr::Gen(l) => {
                        chain.push(l);
                        break;
                    }
                    Repr::Mul(k, m1) => {
                        chain.push(k);
                        m = m1;
                    }
                    Repr::ModuleGen(_) => unreachable!(),
                }
            }
            chain.reverse();
            chain
        };
        Some(RingCell {
            chains: cell.ids.iter().map(|&m| chain(m)).collect(),
            inv: cell.inv.clone(),
        })
    }

    /// The products `x · e_y` of `x ∈ Ext(M)` at `b` with the generators `e_y` of the ring at `c`,
    /// whose basis is `cell` (from the ring's [`Lin::ring_cell`]): row `y` over the generators of
    /// `Ext(M)` at `b + c`. `None` if a bidegree is out of range.
    pub fn right_products(
        &mut self,
        b: MultiDegree<N>,
        x: &FpVector,
        c: MultiDegree<N>,
        cell: &RingCell,
    ) -> Option<Matrix> {
        let range = self.range?;
        if !range.contains(b) || !range.contains(b + c) {
            return None;
        }
        let dc = cell.inv.len();
        let mut matrix = Matrix::new(self.products.prime(), dc, self.dim(b + c));
        for (mu, chain) in cell.chains.iter().enumerate() {
            // x · μ, multiplying in the factors of μ one at a time.
            let (mut w, mut wb) = (x.clone(), b);
            for &k in chain {
                w = self.mul_vec(k, wb, &w);
                wb = wb + self.gens[k].degree();
            }
            for (y, row) in cell.inv.iter().enumerate() {
                let coef = row.entry(mu);
                if coef != 0 {
                    matrix.row_mut(y).add(w.as_slice(), coef);
                }
            }
        }
        Some(matrix)
    }
}

/// Invert a square matrix over `F_p` given by its rows: row `y` of the result holds the
/// coordinates of the unit vector `e_y` in the basis of the given rows.
fn invert(p: ValidPrime, rows: &[FpVector]) -> Vec<FpVector> {
    let d = rows.len();
    let mut a: Vec<FpVector> = rows.to_vec();
    let mut inv: Vec<FpVector> = (0..d)
        .map(|i| {
            let mut v = FpVector::new(p, d);
            v.set_entry(i, 1);
            v
        })
        .collect();
    for col in 0..d {
        let r = (col..d)
            .find(|&r| a[r].entry(col) != 0)
            .expect("basis monomials are independent");
        a.swap(col, r);
        inv.swap(col, r);
        let scale = fp::prime::inverse(p, a[col].entry(col));
        a[col].scale(scale);
        inv[col].scale(scale);
        let (pivot_a, pivot_inv) = (a[col].clone(), inv[col].clone());
        for r in 0..d {
            let c = a[r].entry(col);
            if r != col && c != 0 {
                a[r].add(&pivot_a, p.as_u32() - c);
                inv[r].add(&pivot_inv, p.as_u32() - c);
            }
        }
    }
    // `a` is now the identity, so `inv · rows = 1`: `e_y = Σ_i inv[y][i] rows[i]`.
    inv
}
