//! Products in $\mathrm{Ext}_{A_\mathbb{C}}$ by chain maps on the lifted resolution.

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use algebra::{
    MotivicMilnorAlgebra,
    milnor_algebra::PPart,
    motivic::milnor::{Bigraded, Dual, Monomial, product_via_classical},
};
use dashmap::DashMap;
use fp::{
    matrix::Matrix,
    prime::{TWO, ValidPrime},
    vector::{FpSliceMut, FpVector},
};
use maybe_rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use sseq::coordinates::{MultiDegree, MultiDegreeGenerator};

use crate::{
    algebraic_novikov::unpack,
    ext_algebra::lin::{LinRange, YonedaProducts},
    koszul_lift::{LeanLift, Slots, Term, gen_weight, ones},
    motivic_sphere::{GenTerms, Levels, TauExt, gen_h, xor_sorted},
    tau_lift::Backbone,
};

/// A term $b \cdot g$ of an element of $\tilde K$: the generator and the index of the Milnor
/// basis element $b$ in its degree.
///
/// Elements are homogeneous in weight, so the power of $\tau$ on each term is implicit: in an
/// element of weight $W$ the term carries $\tau^{W - w(g) - w(b)}$.
pub type Cell = (u32, u32);

/// Sorts `v` and cancels equal entries in pairs.
fn normalize<T: Ord + Copy>(v: &mut Vec<T>) {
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
}

/// Products in $A_\mathbb{C}$ with the power of $\tau$ dropped, memoised.
pub struct AcMul {
    engine: MotivicMilnorAlgebra,
    /// The products by the degrees, and then the indices, of the two factors.
    memo: Slots<u32>,
}

impl AcMul {
    /// The algebra through degree `max_t`.
    pub fn new(max_t: i32) -> Self {
        let engine = MotivicMilnorAlgebra::new();
        engine.compute_basis(max_t);
        Self {
            engine,
            memo: Slots::new((max_t + 1) as usize, (max_t + 1) as usize),
        }
    }

    /// The dimension in degree `d`, zero below degree zero.
    pub fn dim(&self, d: i32) -> usize {
        if d < 0 { 0 } else { self.engine.dimension(d) }
    }

    /// The weight of basis element `i` of degree `d`, as the engine grades it.
    pub fn weight(&self, d: i32, i: u32) -> i32 {
        self.engine.basis_element(d, i as usize).bidegree().1
    }

    /// The monomial at index `i` of degree `d`.
    pub fn basis_element(&self, d: i32, i: u32) -> Monomial {
        self.engine.basis_element(d, i as usize).0
    }

    /// The index of the monomial `m` in degree `d`, if it is in the basis there.
    pub fn index_of(&self, d: i32, m: Monomial) -> Option<u32> {
        (self.engine.index_of(d, &Dual(m))).map(|i| i as u32)
    }

    /// The index in degree $2^j$ of $Q_0$ for `j` zero and of $P^{2^{j-1}}$ otherwise, the dual of
    /// the primitive that $h_j$ is the class of.
    fn dual_of_h(&self, j: u32) -> u32 {
        let x = match j {
            0 => Monomial::new(1, PPart::default()),
            _ => Monomial::from_paper(0, &[0, 1 << (j - 1)]).expect("exponent out of range"),
        };
        self.engine.index_of(1 << j, &Dual(x)).expect("no dual") as u32
    }

    /// The basis element that is the classical $P(R)$ at $\tau = 1$, as an index in its degree.
    ///
    /// There $\tau_i^2 = \xi_{i+1}$ makes $\tau_i$ the generator $\zeta_{i+1}$ of the classical
    /// dual, so that $Q(E) P(R)$ is $P(E + 2R)$.
    fn at_one(&self, r: &[u32]) -> u32 {
        let q = (0..).zip(r).map(|(i, &e)| (e & 1) << i).sum();
        let p: PPart = r.iter().map(|&e| e >> 1).collect();
        let d = (1..).zip(r).map(|(i, &e)| e as i32 * ((1 << i) - 1)).sum();
        let x = Dual(Monomial::new(q, p));
        self.engine.index_of(d, &x).expect("not in the basis") as u32
    }

    /// The basis elements in $a \cdot b$, the Milnor algebra's order.
    pub fn mul(&self, d1: i32, i1: u32, d2: i32, i2: u32) -> &[u32] {
        let make = || {
            let (x, y) = (
                *self.engine.basis_element(d2, i2 as usize),
                *self.engine.basis_element(d1, i1 as usize),
            );
            (product_via_classical(y.0, x.0).into_iter())
                .map(|(z, _)| {
                    let i = self.engine.index_of(d1 + d2, &z);
                    i.expect("product landed outside the basis") as u32
                })
                .collect()
        };
        let at = i1 as usize * self.dim(d2) + i2 as usize;
        let len = || self.dim(d1) * self.dim(d2);
        self.memo.get((d1, d2 as usize), len, at, make)
    }
}

/// The differential of one $(h, d)$ of $\tilde K$ reduced over $\mathbb{F}_2[\tau]$, for
/// solving $D y = x$.
struct Block {
    /// The terms of level $h - 1$ hit, by position: weight ascending.
    rows: FxHashMap<Cell, u32>,
    /// The terms of level $h$.
    cols: Vec<Cell>,
    /// For each pivot position: the reduced column, the columns it is the image of, and its
    /// weight.
    pivots: FxHashMap<u32, (Vec<u32>, Vec<u32>, i32)>,
    /// Pivots whose entry is a positive power of $\tau$.
    non_unit: usize,
}

/// A preimage under $D$ built from the Koszul contraction and the classical resolution.
///
/// Mod $\tau$ write $D = D_0 + \delta$, with $D_0$ the Koszul part and $h$ its contraction. The
/// retract of $h$ is $P \otimes x$ over the generators $x$ of the classical resolution, whose
/// induced differential is the classical one with degrees doubled: $\delta$ never shortens $K$ and
/// $h$ lengthens it, so the projection $p$ needs no correction. With $\sigma$ a preimage under the
/// classical differential,
/// $$S z = \sum_k (h \delta)^k (h z + \sigma p z)$$
/// has $D S z = z$ on cycles mod $\tau$; over $A_\mathbb{C}$ one power of $\tau$ is solved after
/// another.
#[derive(Default)]
struct Koszul {
    /// The Milnor basis elements in $P(R) Q^E$ mod $\tau$, labelled by $Q(E) P(R)$.
    milnor_of_pq: DashMap<(i32, u32), Arc<[u32]>>,
    /// The labels of a Milnor basis element in the basis $P(R) Q^E$ mod $\tau$.
    pq_of_milnor: DashMap<(i32, u32), Arc<[u32]>>,
    /// The reduced classical differentials, by $a$ and doubled degree.
    sigma: DashMap<(i32, i32), Arc<Sigma>>,
}

/// The classical differential of one bidegree, reduced.
struct Sigma {
    cols: Vec<Cell>,
    /// By the last term of a reduced image: that image, and the columns it comes from.
    pivots: FxHashMap<Cell, (Vec<Cell>, Vec<u32>)>,
}

/// A sum in the free module on the generators, of one degree, by generator.
struct Sum<'k, 'a> {
    k: &'k Ktilde<'a>,
    degree: i32,
    parts: FxHashMap<u32, Box<[u64]>>,
}

impl<'k, 'a> Sum<'k, 'a> {
    /// Zero in degree `degree`.
    fn new(k: &'k Ktilde<'a>, degree: i32) -> Self {
        Self {
            k,
            degree,
            parts: FxHashMap::default(),
        }
    }

    /// Adds the sum of the basis elements `operations` times generator `g`.
    fn add(&mut self, g: u32, operations: &[u32]) {
        let dim = || self.k.ac.dim(self.degree - self.k.lift.deg[g as usize]);
        let part = self.parts.entry(g);
        let part = part.or_insert_with(|| vec![0; dim().div_ceil(64)].into());
        for &i in operations {
            part[i as usize / 64] ^= 1 << (i % 64);
        }
    }

    /// The terms, in order.
    fn cells(self) -> Vec<Cell> {
        let mut parts: Vec<_> = self.parts.into_iter().collect();
        parts.sort_unstable_by_key(|&(g, _)| g);
        (parts.iter())
            .flat_map(|(g, v)| ones(v).map(|i| (*g, i)))
            .collect()
    }
}

/// The terms of $D$ on one generator: borrowed from the lift held, or computed on demand and
/// shared with the cache of a lazy [`Ktilde`].
struct RawTerms<'s> {
    held: Option<(&'s [Vec<Term>], &'s [Term])>,
    shared: Option<Arc<GenTerms>>,
}

impl RawTerms<'_> {
    /// Each $D_m$, $m \ge 1$, and $D_0$.
    fn parts(&self) -> (&[Vec<Term>], &[Term]) {
        match (&self.held, &self.shared) {
            (Some(h), _) => *h,
            (None, Some(s)) => (&s.1, &s.0),
            (None, None) => (&[], &[]),
        }
    }
}

/// The lift a [`Ktilde`] reads: one it borrows whole, or one it holds a few levels of at a time.
pub enum Held<'a> {
    Borrowed(&'a LeanLift),
    Owned(LeanLift),
}

impl std::ops::Deref for Held<'_> {
    type Target = LeanLift;

    /// The lift, whichever way it is held.
    fn deref(&self) -> &LeanLift {
        match self {
            Held::Borrowed(lift) => lift,
            Held::Owned(lift) => lift,
        }
    }
}

/// The sign relating the engine's weights to those of the generators, from the terms of $D$ on
/// `gens` in degrees through `max_t`: `w(g) = w(g') + e + sign · w(c)` on every term
/// $\tau^e c g'$ of $D g$. `None` if the terms fit both, as when there are none.
///
/// # Panics
///
/// If the weights fit neither sign.
fn weight_sign(
    lift: &LeanLift,
    ac: &AcMul,
    weight: &[i32],
    max_t: i32,
    gens: &[u32],
) -> Option<i32> {
    let (fits, total) = gens
        .into_maybe_par_iter()
        .map(|&g| {
            let g = g as usize;
            let (mut fits, mut total) = ([0usize; 2], 0usize);
            for &(g2, c, e) in lift.d[g].iter().flatten().chain(&lift.d0[g]) {
                let cd = lift.deg[g] - lift.deg[g2 as usize];
                if cd > max_t {
                    continue;
                }
                let wc = ac.weight(cd, u32::from(c));
                let lhs = weight[g] - weight[g2 as usize] - e as i32;
                total += 1;
                fits[0] += usize::from(lhs == wc);
                fits[1] += usize::from(lhs == -wc);
            }
            (fits, total)
        })
        .reduce(
            || ([0, 0], 0),
            |(a, s), (b, t)| ([a[0] + b[0], a[1] + b[1]], s + t),
        );
    match (fits[0] == total, fits[1] == total) {
        (true, true) => None,
        (true, false) => Some(1),
        (false, true) => Some(-1),
        (false, false) => {
            panic!("weights fit neither sign: {fits:?} of {total}")
        }
    }
}

/// The lifted resolution $\tilde K$ as a complex of free $A_\mathbb{C}$-modules, with a
/// contracting homotopy computed per $(h, d)$ when asked for.
pub struct Ktilde<'a> {
    pub lift: Held<'a>,
    /// The levels whose terms of $D$ are held, and where to get others from, if paged.
    window: std::ops::RangeInclusive<i32>,
    paged: Option<Box<dyn Levels + 'a>>,
    /// Where the terms of $D$ on each generator come from when first read, if lazy, and those
    /// read so far.
    lazy: Option<Box<dyn Levels + 'a>>,
    cache: DashMap<u32, Arc<GenTerms>>,
    pub ac: AcMul,
    /// The weight and the level $a + |K|$ of each generator.
    pub weight: Vec<i32>,
    pub level: Vec<i32>,
    /// The generators of each level, by degree.
    by_level: Vec<Vec<u32>>,
    /// The sign relating the engine's weights to those of the generators, once a term of $D$
    /// has shown it.
    sign: i32,
    sign_known: bool,
    /// The degree the algebra is computed through.
    max_t: i32,
    /// The generator of level zero.
    pub unit: u32,
    /// The largest stem at which $D$ is complete: generators above it lose the terms of $D$ that
    /// leave the box, and chain maps are not lifted over them.
    pub max_stem: i32,
    blocks: DashMap<(i32, i32), Arc<Block>>,
    /// Solves in place of `blocks`, if set.
    koszul: Option<Koszul>,
}

impl<'a> Ktilde<'a> {
    /// The complex of `lift` through degree `max_t`.
    ///
    /// # Panics
    ///
    /// If the weights of the terms of $D$ fit neither sign of the engine's weights.
    pub fn new(lift: &'a LeanLift, max_t: i32, max_stem: i32) -> Self {
        Self::build(Held::Borrowed(lift), None, max_t, max_stem)
    }

    /// The complex of `lift`, held whole and owned.
    pub fn owning(lift: LeanLift, max_t: i32, max_stem: i32) -> Self {
        Self::build(Held::Owned(lift), None, max_t, max_stem)
    }

    /// The complex of the lift whose terms `paged` gives, `lift` holding its generators, through
    /// degree `max_t`: the terms of $D$ are held a few levels at a time, as [`Self::page`] asks.
    pub fn paged(lift: LeanLift, paged: impl Levels + 'a, max_t: i32, max_stem: i32) -> Self {
        Self::build(Held::Owned(lift), Some(Box::new(paged)), max_t, max_stem)
    }

    /// The complex on the generators of `lift`, whose terms are left empty, with the terms of $D$
    /// on each generator computed by `lazy` when first read and kept; the weight sign is read off
    /// the terms on `probe`.
    pub fn lazy(
        lift: LeanLift,
        lazy: impl Levels + 'a,
        max_t: i32,
        max_stem: i32,
        probe: &[u32],
    ) -> Self {
        let mut k = Self::build(Held::Owned(lift), None, max_t, max_stem);
        k.lazy = Some(Box::new(lazy));
        let lift = k.lift_skeleton_for(probe);
        k.decide_sign(&lift, probe);
        k
    }

    /// A copy of the generators with the terms on `probe` filled in, for deciding the weight sign.
    fn lift_skeleton_for(&self, probe: &[u32]) -> LeanLift {
        let mut d = vec![Vec::new(); self.lift.gens.len()];
        let mut d0 = vec![Vec::new(); self.lift.gens.len()];
        for &g in probe {
            let t = self.raw(g);
            let (dm, z) = t.parts();
            d[g as usize] = dm.to_vec();
            d0[g as usize] = z.to_vec();
        }
        LeanLift {
            gens: self.lift.gens.clone(),
            id: Default::default(),
            deg: self.lift.deg.clone(),
            d,
            d0,
        }
    }

    /// Decides the weight sign from the terms of `lift` on `probe`.
    fn decide_sign(&mut self, lift: &LeanLift, probe: &[u32]) {
        if let Some(sign) = weight_sign(lift, &self.ac, &self.weight, self.max_t, probe) {
            self.sign = sign;
            self.sign_known = true;
        }
    }

    /// The terms of $D$ on `g`.
    fn raw(&self, g: u32) -> RawTerms<'_> {
        self.raw_kept(g, true)
    }

    /// [`Self::raw`], the terms computed for a lazy complex kept for later reads only if `keep`.
    fn raw_kept(&self, g: u32, keep: bool) -> RawTerms<'_> {
        let Some(lazy) = &self.lazy else {
            self.held(g);
            let g = g as usize;
            return RawTerms {
                held: Some((&self.lift.d[g], &self.lift.d0[g])),
                shared: None,
            };
        };
        if let Some(hit) = self.cache.get(&g) {
            return RawTerms {
                held: None,
                shared: Some(Arc::clone(&hit)),
            };
        }
        let terms = lazy.terms(&[g]).expect("the terms of D on a generator");
        let terms = Arc::new(terms.into_iter().next().expect("one generator asked for"));
        if keep {
            self.cache.insert(g, Arc::clone(&terms));
        }
        RawTerms {
            held: None,
            shared: Some(terms),
        }
    }

    /// The generators whose terms of $D$ a lazy complex has computed.
    pub fn computed(&self) -> usize {
        self.cache.len()
    }

    /// The complex of `held`, its terms given by `paged` if set.
    fn build(
        held: Held<'a>,
        paged: Option<Box<dyn Levels + 'a>>,
        max_t: i32,
        max_stem: i32,
    ) -> Self {
        let lift: &LeanLift = &held;
        let ac = AcMul::new(max_t);
        let weight: Vec<i32> = lift.gens.iter().map(gen_weight).collect();
        let level: Vec<i32> = lift.gens.iter().map(gen_h).collect();
        let max_level = level.iter().copied().max().unwrap_or(0);
        let mut by_level = vec![Vec::new(); max_level as usize + 1];
        for g in 0..lift.gens.len() {
            by_level[level[g] as usize].push(g as u32);
        }
        for v in &mut by_level {
            v.sort_by_key(|&g| (lift.deg[g as usize], g));
        }
        let unit = by_level[0][0];
        // w(g) = w(g') + e + sign · w(c) on every term τ^e c g' of D g.
        let all: Vec<u32> = (0..lift.gens.len() as u32).collect();
        let found = weight_sign(lift, &ac, &weight, max_t, &all);
        let window = if paged.is_some() {
            1..=0
        } else {
            0..=max_level
        };
        Self {
            lift: held,
            window,
            paged,
            lazy: None,
            cache: DashMap::default(),
            ac,
            weight,
            level,
            by_level,
            sign: found.unwrap_or(1),
            sign_known: found.is_some(),
            max_t,
            unit,
            max_stem,
            blocks: DashMap::default(),
            koszul: None,
        }
    }

    /// Solves $D y = x$ through the Koszul contraction and the classical resolution, instead of
    /// reducing $D$.
    pub fn with_koszul(mut self) -> Self {
        self.koszul = Some(Koszul::default());
        self
    }

    /// Holds the terms of $D$ on the levels in `levels`, and on no others, if the lift is paged;
    /// the weight sign is decided, or checked, on those newly read.
    ///
    /// # Panics
    ///
    /// If the file cannot be read, or the weights of the new terms fit neither sign or not the
    /// one already decided.
    pub fn page(&mut self, levels: std::ops::RangeInclusive<i32>) {
        let (Some(paged), Held::Owned(lift)) = (&self.paged, &mut self.lift) else {
            return;
        };
        let on = |h: i32| {
            self.by_level
                .get(h.max(0) as usize)
                .into_iter()
                .flatten()
                .copied()
        };
        for g in (self.window.clone().filter(|h| !levels.contains(h))).flat_map(on) {
            lift.d[g as usize] = Vec::new();
            lift.d0[g as usize] = Vec::new();
        }
        let new: Vec<u32> = (levels.clone().filter(|h| !self.window.contains(h)))
            .flat_map(on)
            .collect();
        let terms = paged.terms(&new).expect("the terms of D on a level");
        for (&g, (d0, d)) in new.iter().zip(terms) {
            lift.d0[g as usize] = d0;
            lift.d[g as usize] = d;
        }
        if let Some(sign) = weight_sign(lift, &self.ac, &self.weight, self.max_t, &new) {
            assert!(
                !self.sign_known || sign == self.sign,
                "weights fit the other sign"
            );
            (self.sign, self.sign_known) = (sign, true);
        }
        self.window = levels;
    }

    /// Asserts that the terms of $D$ on `g` are held.
    fn held(&self, g: u32) {
        assert!(
            self.window.contains(&self.level[g as usize]),
            "D on level {} read outside the levels held, {:?}",
            self.level[g as usize],
            self.window
        );
    }

    /// $P(R) Q^E$ mod $\tau$ in the Milnor basis, for the label `l` in degree `d`.
    fn milnor_of_pq(&self, k: &Koszul, d: i32, l: u32) -> Arc<[u32]> {
        if let Some(v) = k.milnor_of_pq.get(&(d, l)) {
            return Arc::clone(&v);
        }
        let Dual(m) = *self.ac.engine.basis_element(d, l as usize);
        let (r, e) = (
            Dual(Monomial::new(0, m.p_part)),
            Dual(Monomial::new(m.q_part, PPart::default())),
        );
        let index = |x: Dual<Monomial>| {
            let t = x.bidegree().0;
            (t, self.ac.engine.index_of(t, &x).unwrap() as u32)
        };
        let ((dr, ir), (de, ie)) = (index(r), index(e));
        let w = self.ac.weight(d, l);
        let mut v: Vec<u32> = self
            .ac
            .mul(dr, ir, de, ie)
            .iter()
            .copied()
            .filter(|&z| self.ac.weight(d, z) == w)
            .collect();
        normalize(&mut v);
        let v: Arc<[u32]> = v.into();
        k.milnor_of_pq.insert((d, l), Arc::clone(&v));
        v
    }

    /// The Milnor basis element `m` of degree `d` in the basis $P(R) Q^E$ mod $\tau$. The other
    /// terms of $P(R) Q^E$ have smaller $R$, so the recursion ends.
    fn pq_of_milnor(&self, k: &Koszul, d: i32, m: u32) -> Arc<[u32]> {
        if let Some(v) = k.pq_of_milnor.get(&(d, m)) {
            return Arc::clone(&v);
        }
        let mut v = vec![m];
        for &o in self.milnor_of_pq(k, d, m).iter() {
            if o != m {
                v.extend_from_slice(&self.pq_of_milnor(k, d, o));
            }
        }
        normalize(&mut v);
        let v: Arc<[u32]> = v.into();
        k.pq_of_milnor.insert((d, m), Arc::clone(&v));
        v
    }

    /// The Koszul contraction $h$ mod $\tau$ on `x` of degree `d`.
    fn contract(&self, k: &Koszul, x: &[Cell], d: i32) -> Vec<Cell> {
        let mut out = Vec::new();
        for &(g, b) in x {
            let bd = d - self.lift.deg[g as usize];
            let gen_ = self.lift.gens[g as usize];
            for &l in self.pq_of_milnor(k, bd, b).iter() {
                let Dual(m) = *self.ac.engine.basis_element(bd, l as usize);
                let first = (0..gen_.2.len()).find(|&i| m.q_part >> i & 1 == 1 || gen_.2[i] > 0);
                let Some(i) = first.filter(|&i| m.q_part >> i & 1 == 1) else {
                    continue;
                };
                let mut g2 = gen_;
                g2.2[i] += 1;
                let g2 = self.lift.id[&g2];
                let rest = Dual(Monomial::new(m.q_part & !(1 << i), m.p_part));
                let rd = rest.bidegree().0;
                debug_assert_eq!(rd, d - self.lift.deg[g2 as usize]);
                let ri = self.ac.engine.index_of(rd, &rest).unwrap() as u32;
                out.extend(self.milnor_of_pq(k, rd, ri).iter().map(|&z| (g2, z)));
            }
        }
        normalize(&mut out);
        out
    }

    /// The projection $p$ onto $P \otimes x$ of `x` of degree `d`.
    fn project(&self, k: &Koszul, x: &[Cell], d: i32) -> Vec<Cell> {
        let mut out = Vec::new();
        for &(g, b) in x {
            if self.lift.gens[g as usize].2.iter().any(|&i| i > 0) {
                continue;
            }
            let bd = d - self.lift.deg[g as usize];
            for &l in self.pq_of_milnor(k, bd, b).iter() {
                if self.ac.engine.basis_element(bd, l as usize).0.q_part == 0 {
                    out.push((g, l));
                }
            }
        }
        normalize(&mut out);
        out
    }

    /// $\delta x$ mod $\tau$, for `x` of degree `d` and weight `w`.
    fn apply_delta(&self, x: &[Cell], d: i32, w: i32) -> Vec<Cell> {
        let deg = &self.lift.deg;
        let mut out = Vec::new();
        for &(g, b) in x {
            let bd = d - deg[g as usize];
            let raw = self.raw(g);
            for &(g2, c, e) in raw.parts().0.iter().flatten() {
                if e > 0 {
                    continue;
                }
                let cd = deg[g as usize] - deg[g2 as usize];
                for &idx in self.ac.mul(bd, b, cd, u32::from(c)).iter() {
                    if self.term_weight((g2, idx), d) == w {
                        out.push((g2, idx));
                    }
                }
            }
        }
        normalize(&mut out);
        out
    }

    /// The columns $P(R) x$ of the classical $P_a$ in doubled degree `d`, and their images.
    pub fn classical_matrix(&self, a: i32, d: i32) -> Vec<(Cell, Vec<Cell>)> {
        let k = self.koszul.as_ref().expect("needs with_koszul");
        let mut out = Vec::new();
        for &g in self.by_level.get(a as usize).into_iter().flatten() {
            let gd = self.lift.deg[g as usize];
            if gd > d || self.lift.gens[g as usize].0 != a {
                continue;
            }
            for l in 0..self.ac.dim(d - gd) as u32 {
                if self.ac.engine.basis_element(d - gd, l as usize).0.q_part != 0 {
                    continue;
                }
                let w = self.term_weight((g, l), d);
                let image = self.project(k, &self.apply_delta(&[(g, l)], d, w), d);
                out.push(((g, l), image));
            }
        }
        out
    }

    /// $\sigma v$: an element of $P_a$ with classical differential `v`.
    ///
    /// # Panics
    ///
    /// If `v` is not a boundary.
    fn sigma(&self, k: &Koszul, a: i32, d: i32, v: Vec<Cell>) -> Vec<Cell> {
        if v.is_empty() {
            return v;
        }
        let found = k.sigma.get(&(a, d)).map(|b| Arc::clone(&b));
        let block = found.unwrap_or_else(|| {
            let mut cols = Vec::new();
            let mut pivots: FxHashMap<Cell, (Vec<Cell>, Vec<u32>)> = FxHashMap::default();
            for (j, (c, mut image)) in self.classical_matrix(a, d).into_iter().enumerate() {
                cols.push(c);
                let mut pre = vec![j as u32];
                while let Some((pi, pp)) = image.last().and_then(|low| pivots.get(low)) {
                    image.extend_from_slice(pi);
                    normalize(&mut image);
                    pre = xor_sorted(&pre, pp);
                }
                if let Some(&low) = image.last() {
                    pivots.insert(low, (image, pre));
                }
            }
            let block = Arc::new(Sigma { cols, pivots });
            k.sigma.insert((a, d), Arc::clone(&block));
            block
        });
        let (mut v, mut pre) = (v, Vec::new());
        while let Some(low) = v.last() {
            let (pi, pp) = block
                .pivots
                .get(low)
                .unwrap_or_else(|| panic!("({a}, {d}): not a classical boundary"));
            v.extend_from_slice(pi);
            normalize(&mut v);
            pre = xor_sorted(&pre, pp);
        }
        let mut out: Vec<Cell> = pre.iter().map(|&j| block.cols[j as usize]).collect();
        out.sort_unstable();
        out
    }

    /// [`Self::solve`] by [`Koszul`].
    fn solve_koszul(&self, k: &Koszul, h: i32, d: i32, w: i32, x: &[Cell]) -> Vec<Cell> {
        let mut rest = x.to_vec();
        let mut y = Vec::new();
        let mut last = i32::MAX;
        while let Some(top) = rest.iter().map(|&c| self.term_weight(c, d)).max() {
            assert!(top <= w, "({h}, {d}): needs a negative power of τ");
            assert!(top < last, "({h}, {d}): a power of τ is left unsolved");
            last = top;
            let part: Vec<Cell> = rest
                .iter()
                .copied()
                .filter(|&c| self.term_weight(c, d) == top)
                .collect();
            let mut u = self.contract(k, &part, d);
            u.extend(self.sigma(k, h, d, self.project(k, &part, d)));
            normalize(&mut u);
            let mut step = Vec::new();
            while !u.is_empty() {
                step.extend_from_slice(&u);
                u = self.contract(k, &self.apply_delta(&u, d, top), d);
            }
            normalize(&mut step);
            rest.extend(self.apply_d(&step, d));
            normalize(&mut rest);
            y.extend(step);
        }
        normalize(&mut y);
        y
    }

    /// The classical blocks reduced by [`Self::with_koszul`], their columns, and the largest.
    pub fn sigma_sizes(&self) -> (usize, usize, usize) {
        let sizes = |b: &DashMap<(i32, i32), Arc<Sigma>>| {
            b.iter().map(|b| b.cols.len()).collect::<Vec<_>>()
        };
        let v = self
            .koszul
            .as_ref()
            .map(|k| sizes(&k.sigma))
            .unwrap_or_default();
        (
            v.len(),
            v.iter().sum(),
            v.iter().copied().max().unwrap_or(0),
        )
    }

    /// The columns of the largest block.
    pub fn largest_block(&self) -> usize {
        self.blocks.iter().map(|b| b.cols.len()).max().unwrap_or(0)
    }

    /// The weight of a term in degree `d`.
    pub fn term_weight(&self, (g, b): Cell, d: i32) -> i32 {
        debug_assert!(
            self.sign_known,
            "no term of D has shown the weight sign yet"
        );
        self.weight[g as usize] + self.sign * self.ac.weight(d - self.lift.deg[g as usize], b)
    }

    /// The terms of $D g$ as `(g', degree of c, index of c)`, $D_0$ included, read once: a lazy
    /// complex does not keep them.
    fn d_of(&self, g: u32) -> Vec<(u32, i32, u32)> {
        let raw = self.raw_kept(g, false);
        let (dm, d0) = raw.parts();
        let deg = &self.lift.deg;
        let t = deg[g as usize];
        (dm.iter().flatten().chain(d0))
            .map(|&(g2, c, _)| (g2, t - deg[g2 as usize], u32::from(c)))
            .collect()
    }

    /// $D x$ for `x` of degree `d`.
    pub fn apply_d(&self, x: &[Cell], d: i32) -> Vec<Cell> {
        let mut out = Sum::new(self, d);
        let deg = &self.lift.deg;
        for &(g, b) in x {
            let bd = d - deg[g as usize];
            let raw = self.raw(g);
            let (dm, d0) = raw.parts();
            for &(g2, c, _) in dm.iter().flatten().chain(d0) {
                let cd = deg[g as usize] - deg[g2 as usize];
                out.add(g2, self.ac.mul(bd, b, cd, u32::from(c)));
            }
        }
        out.cells()
    }

    /// Checks $D^2 = 0$ and the weights of $D$ on every generator of degree at most `max_d`;
    /// returns the generators checked and those that fail.
    pub fn check(&self, max_d: i32) -> (usize, Vec<u32>) {
        let gens: Vec<u32> = (0..self.lift.gens.len() as u32)
            .filter(|&g| {
                let (d, h) = (self.lift.deg[g as usize], self.level[g as usize]);
                d <= max_d && d - h <= self.max_stem
            })
            .collect();
        let bad: Vec<u32> = gens
            .as_slice()
            .into_maybe_par_iter()
            .filter(|&&g| {
                let d = self.lift.deg[g as usize];
                let x = self.apply_d(&[(g, 0)], d);
                let w = self.weight[g as usize];
                x.iter().any(|&c| self.term_weight(c, d) > w) || !self.apply_d(&x, d).is_empty()
            })
            .copied()
            .collect();
        (gens.len(), bad)
    }

    /// The reduced differential from level `h` in degree `d`.
    fn block(&self, h: i32, d: i32) -> Arc<Block> {
        if let Some(b) = self.blocks.get(&(h, d)) {
            return Arc::clone(&b);
        }
        let deg = &self.lift.deg;
        let mut cols: Vec<Cell> = Vec::new();
        for &g in self.by_level.get(h as usize).into_iter().flatten() {
            let gd = deg[g as usize];
            if gd > d {
                break;
            }
            for b in 0..self.ac.dim(d - gd) as u32 {
                cols.push((g, b));
            }
        }
        cols.sort_by_cached_key(|&c| (self.term_weight(c, d), c));
        let images: Vec<Vec<Cell>> = cols
            .as_slice()
            .into_maybe_par_iter()
            .map(|&c| self.apply_d(&[c], d))
            .collect();
        let mut row_cells: Vec<Cell> = images.iter().flatten().copied().collect();
        row_cells.sort_unstable();
        row_cells.dedup();
        row_cells.sort_by_cached_key(|&c| (self.term_weight(c, d), c));
        let rows: FxHashMap<Cell, u32> = row_cells
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i as u32))
            .collect();
        let mut pivots: FxHashMap<u32, (Vec<u32>, Vec<u32>, i32)> = FxHashMap::default();
        let mut non_unit = 0;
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
                let w = self.term_weight(cols[j], d);
                if self.term_weight(row_cells[low as usize], d) != w {
                    non_unit += 1;
                }
                pivots.insert(low, (col, pre, w));
            }
        }
        let block = Arc::new(Block {
            rows,
            cols,
            pivots,
            non_unit,
        });
        self.blocks.insert((h, d), Arc::clone(&block));
        block
    }

    /// The pivots of the blocks built that are not units, which exactness rules out.
    pub fn non_unit_pivots(&self) -> usize {
        self.blocks.iter().map(|b| b.non_unit).sum()
    }

    /// The number of blocks built and their columns.
    pub fn block_sizes(&self) -> (usize, usize) {
        (
            self.blocks.len(),
            self.blocks.iter().map(|b| b.cols.len()).sum(),
        )
    }

    /// A $y$ of level `h`, degree `d` and weight `w` with $D y = x$.
    ///
    /// # Panics
    ///
    /// If `x` is not a boundary.
    pub fn solve(&self, h: i32, d: i32, w: i32, x: &[Cell]) -> Vec<Cell> {
        if let Some(k) = &self.koszul {
            return self.solve_koszul(k, h, d, w, x);
        }
        let block = self.block(h, d);
        let flip = |v: &mut [u64], i: u32| v[i as usize / 64] ^= 1 << (i % 64);
        let mut col = vec![0u64; block.rows.len().div_ceil(64)];
        for c in x {
            let row = block.rows.get(c);
            let row = row.unwrap_or_else(|| panic!("({h}, {d}): {c:?} is not in the image"));
            flip(&mut col, *row);
        }
        let mut pre = vec![0u64; block.cols.len().div_ceil(64)];
        // A pivot is the last entry of its column, so that a word done with stays zero.
        for word in (0..col.len()).rev() {
            while col[word] != 0 {
                let low = 64 * word as u32 + col[word].ilog2();
                let (pc, pp, pw) = block
                    .pivots
                    .get(&low)
                    .unwrap_or_else(|| panic!("({h}, {d}): not a boundary"));
                assert!(*pw <= w, "({h}, {d}): needs a negative power of τ");
                pc.iter().for_each(|&i| flip(&mut col, i));
                pp.iter().for_each(|&i| flip(&mut pre, i));
            }
        }
        let mut y: Vec<Cell> = ones(&pre).map(|j| block.cols[j as usize]).collect();
        y.sort_unstable();
        y
    }

    /// The generators of level `h` with degree in `lo..=hi` and stem at most
    /// [`Self::max_stem`].
    pub fn cells(&self, h: i32, lo: i32, hi: i32) -> impl Iterator<Item = u32> + '_ {
        self.cells_to(h, lo, hi, self.max_stem)
    }

    /// [`Self::cells`] with stem at most `max_stem` as well.
    pub fn cells_to(
        &self,
        h: i32,
        lo: i32,
        hi: i32,
        max_stem: i32,
    ) -> impl Iterator<Item = u32> + '_ {
        let deg = &self.lift.deg;
        let hi = hi.min(self.max_stem.min(max_stem) + h);
        self.by_level
            .get(h as usize)
            .into_iter()
            .flatten()
            .copied()
            .filter(move |&g| (lo..=hi).contains(&deg[g as usize]))
    }

    /// The contracting homotopy $s$ applied to `x` of level `h - 1`, degree `d` and weight `w`:
    /// $s = \sigma (1 - \sigma D)$, the inverse of $D$ on the span of the pivot preimages and
    /// zero on them, so that $Ds + sD = 1$ and $s^2 = 0$.
    pub fn homotopy(&self, h: i32, d: i32, w: i32, x: &[Cell]) -> Vec<Cell> {
        if x.is_empty() || d == 0 {
            return Vec::new();
        }
        let mut z = x.to_vec();
        if h >= 2 {
            let dx = self.apply_d(x, d);
            if !dx.is_empty() {
                z.extend(self.solve(h - 1, d, w, &dx));
                normalize(&mut z);
            }
        }
        if z.is_empty() {
            return Vec::new();
        }
        self.solve(h, d, w, &z)
    }

    /// The chain map $G = g f$ of the cocycle with cells `rep` of level `s`, degree `t` and weight
    /// `w`, with nothing past $G_0$ lifted.
    ///
    /// $f\colon \tilde K \to B(A_\mathbb{C})$ lifts the cocycle along the contracting homotopy
    /// of the normalized bar resolution and $g\colon B(A_\mathbb{C}) \to \tilde K$ along
    /// [`Self::homotopy`], so $G_i(z) = s\bigl(\sum \theta\, G_{i-1}(z')\bigr)$ over the terms
    /// $\theta z'$ of $D z$ with $\theta$ of positive degree. Each such step lowers the degree
    /// by at least one and the level by one, so $G$ on a generator reads only generators of no
    /// larger stem: a product in stem at most [`Self::max_stem`] is computed inside the box.
    pub fn chain_map(&self, rep: &[u32], (s, t, w): (i32, i32, i32)) -> ChainMap {
        let on_rep = (rep.iter())
            .filter(|&&z| self.lift.deg[z as usize] == t)
            .map(|&z| (z, vec![(self.unit, 0)]));
        ChainMap {
            degree: (s, t, w),
            levels: vec![on_rep.collect()],
            reach: vec![i32::MAX],
        }
    }

    /// Lifts `map` as far as the product with a class of stem `n` and filtration `s` needs: $G_i$ for
    /// $i \leq s$ on generators of stem at most `n` above that of the cocycle.
    pub fn extend(&self, map: &mut ChainMap, (n, s): (i32, i32)) {
        let (s0, t0, w0) = map.degree;
        for i in 1..=s {
            let done = map.reach.get(i as usize).copied();
            if done.is_some_and(|done| done >= n) {
                continue;
            }
            let prev = &map.levels[i as usize - 1];
            // The stem of a generator above that of the cocycle, by its degree.
            let above = |z: u32| self.lift.deg[z as usize] - t0 - i;
            let cells: Vec<u32> = (self.cells_to(s0 + i, t0, t0 + n + i, t0 - s0 + n))
                .filter(|&z| done.is_none_or(|done| above(z) > done))
                .collect();
            let next: Vec<(u32, Vec<Cell>)> = cells
                .as_slice()
                .into_maybe_par_iter()
                .filter_map(|&z| {
                    let x = self.push_forward(prev, z, t0, true);
                    if x.is_empty() {
                        return None;
                    }
                    let (d, w) = (self.lift.deg[z as usize] - t0, self.weight[z as usize] - w0);
                    let y = self.homotopy(i, d, w, &x);
                    (!y.is_empty()).then_some((z, y))
                })
                .collect();
            if done.is_none() {
                map.levels.push(FxHashMap::default());
                map.reach.push(n);
            }
            map.levels[i as usize].extend(next);
            map.reach[i as usize] = n;
        }
    }

    /// $\sum \theta\, G(z')$ over the terms $\theta z'$ of $D z$, those of positive degree
    /// only if `positive`, with $G$ given on one level by `prev` for a class of degree `t`.
    fn push_forward(
        &self,
        prev: &FxHashMap<u32, Vec<Cell>>,
        z: u32,
        t: i32,
        positive: bool,
    ) -> Vec<Cell> {
        let deg = &self.lift.deg;
        let mut x = Sum::new(self, deg[z as usize] - t);
        let raw = self.raw(z);
        let (dm, d0) = raw.parts();
        for (z2, cd, c) in (dm.iter().flatten().chain(d0))
            .map(|&(g2, c, _)| (g2, deg[z as usize] - deg[g2 as usize], u32::from(c)))
        {
            if positive && cd == 0 {
                continue;
            }
            let Some(gz) = prev.get(&z2) else { continue };
            let od = deg[z2 as usize] - t;
            for &(g, b) in gz {
                let bd = od - deg[g as usize];
                x.add(g, self.ac.mul(cd, c, bd, b));
            }
        }
        x.cells()
    }

    /// The equivalence over the identity from a classical minimal resolution to the complex at
    /// $\tau = 1$, on the generators of filtration at most `max_s` and stem at most `max_n`, by
    /// filtration and then degree and index.
    ///
    /// At $\tau = 1$ an element of any weights is one of a single weight above them all, so that
    /// [`Self::homotopy`] solves for it as it does for homogeneous ones.
    pub fn from_classical(
        &mut self,
        classical: &(impl Backbone + Sync),
        max_n: i32,
        max_s: i32,
    ) -> Vec<BTreeMap<(i32, u32), Vec<Cell>>> {
        assert!(max_n <= self.max_stem);
        let mut maps = vec![BTreeMap::from([((0, 0), vec![(self.unit, 0)])])];
        for s in 1..=max_s {
            self.page(s - 1..=s);
            let this = &*self;
            let prev = &maps[s as usize - 1];
            let gens: Vec<(i32, u32)> = (s..=max_n + s)
                .flat_map(|t| (0..classical.num_gens(s, t) as u32).map(move |z| (t, z)))
                .collect();
            let value = |&(t, z): &(i32, u32)| {
                let mut x = Sum::new(this, t);
                for (r, y) in classical.terms(s, t, z) {
                    let (d, c) = (t - y.0, this.ac.at_one(&unpack(r)));
                    for &(g, b) in &prev[&y] {
                        let bd = y.0 - this.lift.deg[g as usize];
                        x.add(g, this.ac.mul(d, c, bd, b));
                    }
                }
                ((t, z), this.homotopy(s, t, i32::MAX, &x.cells()))
            };
            let level: Vec<_> = gens.as_slice().into_maybe_par_iter().map(value).collect();
            maps.push(level.into_iter().collect());
        }
        maps
    }

    /// The image at $\tau = 1$ of each class of `ext`, through the comparison `maps` from
    /// [`Self::from_classical`]: the generators of the classical resolution in its stem and
    /// filtration whose duals it is the sum of, by class number (empty for a $\tau$-torsion class
    /// and outside the range of `maps`).
    pub fn classical_images(
        &self,
        ext: &TauExt,
        maps: &[BTreeMap<(i32, u32), Vec<Cell>>],
    ) -> Vec<Vec<u32>> {
        let deg = &self.lift.deg;
        ext.classes
            .iter()
            .map(|c| {
                let Some(level) = maps.get(c.h as usize) else {
                    return Vec::new();
                };
                let rep: FxHashSet<u32> = c.rep.iter().copied().collect();
                level
                    .range((c.t, 0)..(c.t + 1, 0))
                    .filter(|(_, v)| {
                        let hits = |&&(g, _): &&Cell| deg[g as usize] == c.t && rep.contains(&g);
                        v.iter().filter(hits).count() % 2 == 1
                    })
                    .map(|(&(_, z), _)| z)
                    .collect()
            })
            .collect()
    }

    /// Writes `stem,filtration,weight,index,classical` for each class of `ext` through stem
    /// `max_n`, its image at $\tau = 1$ in the classical resolution saved in `dir`, named as by
    /// `motivic_ring`: `classical` lists the generators of that resolution in its stem and
    /// filtration whose duals the image is the sum of.
    pub fn write_classical_images(
        &mut self,
        ext: &TauExt,
        dir: &std::path::Path,
        max_n: i32,
        out: &std::path::Path,
    ) -> anyhow::Result<()> {
        use std::io::Write;
        let start = std::time::Instant::now();
        let max_s = max_n + 1;
        let classical =
            crate::motivic_sphere::SavedBackbone::read(dir, max_s + 1, |a| max_n + a + 1)?;
        let maps = self.from_classical(&classical, max_n, max_s);
        eprintln!(
            "equivalence: {} generators, {} terms, {:.1?}",
            maps.iter().map(BTreeMap::len).sum::<usize>(),
            maps.iter()
                .flat_map(BTreeMap::values)
                .map(Vec::len)
                .sum::<usize>(),
            start.elapsed()
        );
        let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
        writeln!(f, "stem,filtration,weight,index,classical")?;
        let images = self.classical_images(ext, &maps);
        let mut count: BTreeMap<(i32, i32, i32), usize> = BTreeMap::new();
        for (c, image) in ext.classes.iter().zip(&images) {
            if c.n() > max_n || c.h > max_s {
                continue;
            }
            let index = count.entry((c.n(), c.h, c.w)).or_default();
            let image: Vec<String> = image.iter().map(u32::to_string).collect();
            writeln!(f, "{},{},{},{index},{}", c.n(), c.h, c.w, image.join(" "))?;
            *index += 1;
        }
        f.flush()?;
        Ok(())
    }

    /// The cells of a cocycle of $h_0$ for `j` zero and of $h_j$ otherwise times that with cells
    /// `rep`: those with an odd number of terms $Q_0 z$, or $P^{2^{j-1}} z$, of $z$ in `rep` in their
    /// differential.
    pub fn times_h(&self, j: u32, rep: &[u32]) -> Vec<u32> {
        let Some(&z) = rep.first() else {
            return Vec::new();
        };
        let (h, t) = (self.level[z as usize], self.lift.deg[z as usize]);
        let rep: FxHashSet<u32> = rep.iter().copied().collect();
        let (d, dual) = (1 << j, self.ac.dual_of_h(j));
        let mut out: Vec<u32> = self
            .cells(h + 1, t + d, t + d)
            .filter(|&y| {
                let terms = self.d_of(y);
                terms
                    .into_iter()
                    .filter(|(z, cd, c)| *cd == d && *c == dual && rep.contains(z))
                    .count()
                    % 2
                    == 1
            })
            .collect();
        out.sort_unstable();
        out
    }

    /// [`Self::times_h`] on each of the cocycles `reps`, all of one level and degree, each
    /// differential read once.
    pub fn times_h_many(&self, j: u32, reps: &[Vec<u32>]) -> Vec<Vec<u32>> {
        let Some(&z) = reps.iter().flatten().next() else {
            return vec![Vec::new(); reps.len()];
        };
        let (h, t) = (self.level[z as usize], self.lift.deg[z as usize]);
        let mut owners: FxHashMap<u32, Vec<usize>> = FxHashMap::default();
        for (i, rep) in reps.iter().enumerate() {
            for &c in rep {
                owners.entry(c).or_default().push(i);
            }
        }
        let (d, dual) = (1 << j, self.ac.dual_of_h(j));
        let ys: Vec<u32> = self.cells(h + 1, t + d, t + d).collect();
        let hits: Vec<(usize, u32)> = ys
            .into_maybe_par_iter()
            .flat_map_iter(|y| {
                let mut odd: FxHashMap<usize, bool> = FxHashMap::default();
                for (z, cd, c) in self.d_of(y) {
                    if cd == d && c == dual {
                        for &i in owners.get(&z).into_iter().flatten() {
                            *odd.entry(i).or_default() ^= true;
                        }
                    }
                }
                odd.into_iter().filter(|e| e.1).map(move |(i, _)| (i, y))
            })
            .collect();
        let mut out = vec![Vec::new(); reps.len()];
        for (i, y) in hits {
            out[i].push(y);
        }
        for v in &mut out {
            v.sort_unstable();
        }
        out
    }

    /// Checks $D G_i = G_{i-1} D$ on the generators of `g` whose $D$ lands where $G$ is known
    /// (stem below `max_stem`, the bound `g` was lifted to, and [`Self::max_stem`]); returns the generators checked and those that fail.
    pub fn check_chain_map(&self, g: &ChainMap, max_stem: i32) -> (usize, usize) {
        let deg = &self.lift.deg;
        let (s, t, _) = g.degree;
        let (mut checked, mut bad) = (0, 0);
        for i in 1..g.levels.len() {
            let top = g.levels[i]
                .keys()
                .map(|&z| deg[z as usize])
                .max()
                .unwrap_or(t);
            for z in self.cells(s + i as i32, t, top) {
                if deg[z as usize] - self.level[z as usize] >= max_stem.min(self.max_stem) {
                    continue;
                }
                let gz = g.levels[i].get(&z).cloned().unwrap_or_default();
                let lhs = self.apply_d(&gz, deg[z as usize] - t);
                let rhs = self.push_forward(&g.levels[i - 1], z, t, false);
                checked += 1;
                bad += usize::from(lhs != rhs);
            }
        }
        (checked, bad)
    }

    /// The cells of the cocycle of $\alpha \beta$, from the chain map $G$ of $\beta$ and the
    /// cocycle of $\alpha$ (cells `rep`, of level `s` and degree `t`).
    pub fn product(&self, g: &ChainMap, rep: &[u32], s: i32, t: i32) -> Vec<u32> {
        let rep: FxHashSet<u32> = rep.iter().copied().collect();
        let Some(level) = g.levels.get(s as usize) else {
            return Vec::new();
        };
        let mut out: Vec<u32> = level
            .iter()
            .filter(|&(&z, _)| self.lift.deg[z as usize] == g.degree.1 + t)
            .filter(|(_, y)| {
                y.iter()
                    .filter(|&&(c, b)| b == 0 && self.lift.deg[c as usize] == t && rep.contains(&c))
                    .count()
                    % 2
                    == 1
            })
            .map(|(&z, _)| z)
            .collect();
        out.sort_unstable();
        out
    }
}

/// A chain map $\tilde K_{s + i} \to \tilde K_i$ on the generators it was lifted over.
pub struct ChainMap {
    /// $(s, t, w)$ of the class lifted.
    pub degree: (i32, i32, i32),
    /// $G_i$ on each generator where it is nonzero.
    pub levels: Vec<FxHashMap<u32, Vec<Cell>>>,
    /// The stem above that of the cocycle through which each $G_i$ is lifted; it does not increase.
    reach: Vec<i32>,
}

impl ChainMap {
    /// The chain map of degree `degree` with $G_i$ given by `levels`, known on every generator.
    pub fn from_levels(degree: (i32, i32, i32), levels: Vec<FxHashMap<u32, Vec<Cell>>>) -> Self {
        let reach = vec![i32::MAX; levels.len()];
        ChainMap {
            degree,
            levels,
            reach,
        }
    }
}

/// $\mathrm{Ext}_{A_\mathbb{C}}$ in stems and filtrations up to some bounds as an algebra over
/// $\mathbb{F}_2$, graded by stem, filtration and weight, with $\tau$ one of its elements.
///
/// The basis is that of the $\tau^p g$ for `g` the generators over $\mathbb{F}_2[\tau]$.
pub struct LiftedProducts<'k, 'a> {
    k: &'k Ktilde<'a>,
    ext: &'k TauExt,
    /// The generators of each stem and filtration.
    generators: FxHashMap<(i32, i32), Vec<u32>>,
    maps: Vec<ChainMap>,
}

impl<'k, 'a> LiftedProducts<'k, 'a> {
    /// The products of `ext`, the cohomology of `k`, in the range given.
    pub fn new(k: &'k Ktilde<'a>, ext: &'k TauExt, range: LinRange) -> Self {
        let mut generators: FxHashMap<(i32, i32), Vec<u32>> = FxHashMap::default();
        for (i, c) in ext.classes.iter().enumerate() {
            if range.contains(MultiDegree::new([c.n(), c.h, c.w])) {
                generators.entry((c.n(), c.h)).or_default().push(i as u32);
            }
        }
        Self {
            k,
            ext,
            generators,
            maps: Vec::new(),
        }
    }

    /// The basis in a degree, as the generators and the powers of $\tau$: the multiples of $\tau$ and
    /// then the generators from the last.
    pub fn basis(&self, d: MultiDegree<3>) -> Vec<(u32, u32)> {
        let [n, s, w] = d.coords();
        let mut out: Vec<(u32, u32)> = (self.generators.get(&(n, s)).into_iter().flatten())
            .filter_map(|&g| {
                let c = &self.ext.classes[g as usize];
                let p = u32::try_from(c.w - w).ok()?;
                c.order.is_none_or(|o| p < o).then_some((g, p))
            })
            .collect();
        out.sort_unstable_by_key(|&(g, p)| if p > 0 { (0, g) } else { (1, u32::MAX - g) });
        out
    }

    /// The cells of a cocycle of a class in degree `d`.
    fn cocycle(&self, d: MultiDegree<3>, class: &FpVector) -> Vec<u32> {
        let basis = self.basis(d);
        class.iter_nonzero().fold(Vec::new(), |cells, (i, _)| {
            let mut rep = self.ext.classes[basis[i].0 as usize].rep.clone();
            rep.sort_unstable();
            xor_sorted(&cells, &rep)
        })
    }

    /// Adds the class of a cocycle of degree `d` to `out`.
    fn classify(&self, d: MultiDegree<3>, cells: &[u32], mut out: FpSliceMut) {
        let class = self.ext.classify(cells, d.coords()[2]);
        let class = class.unwrap_or_else(|| panic!("not a cocycle in {d}"));
        let basis = self.basis(d);
        for x in class {
            let i = basis.iter().position(|&y| y == x);
            out.add_basis_element(i.expect("a class outside its degree"), 1);
        }
    }
}

impl YonedaProducts<3> for LiftedProducts<'_, '_> {
    fn prime(&self) -> ValidPrime {
        TWO
    }

    fn dimension(&self, d: MultiDegree<3>) -> usize {
        self.basis(d).len()
    }

    /// Those of weight at least zero, where the products of the generators are, and that of $\tau$.
    fn degrees(&self, t: Range<i32>, max_s: i32) -> Vec<MultiDegree<3>> {
        t.flat_map(|t| (0..=max_s).map(move |s| (t - s, s)))
            .flat_map(|(n, s)| {
                let generators = self.generators.get(&(n, s)).into_iter().flatten();
                let top = generators.map(|&g| self.ext.classes[g as usize].w).max();
                let least = if (n, s) == (0, 0) { -1 } else { 0 };
                let weights = top.map(|top| (least..=top).rev());
                (weights.into_iter().flatten()).map(move |w| MultiDegree::new([n, s, w]))
            })
            .filter(|&d| self.dimension(d) > 0)
            .collect()
    }

    /// Those by $\tau$ and the $h_j$.
    fn reads_off(&self, g: MultiDegreeGenerator<3>) -> bool {
        g.s() <= 1
    }

    fn read_off(&self, g: MultiDegreeGenerator<3>, d: MultiDegree<3>) -> Matrix {
        let (basis, to) = (self.basis(d), d + g.degree());
        let mut out = Matrix::new(TWO, basis.len(), self.dimension(to));
        for (i, &(c, _)) in basis.iter().enumerate() {
            let mut cells = self.ext.classes[c as usize].rep.clone();
            cells.sort_unstable();
            if g.s() == 1 {
                cells = self.k.times_h(g.t().trailing_zeros(), &cells);
            }
            self.classify(to, &cells, out.row_mut(i));
        }
        out
    }

    fn add_map(&mut self, d: MultiDegree<3>, class: &FpVector) {
        let cells = self.cocycle(d, class);
        let [_, s, w] = d.coords();
        self.maps.push(self.k.chain_map(&cells, (s, d.t(), w)));
    }

    fn lift(&mut self, maps: &BTreeMap<usize, Vec<MultiDegree<3>>>) -> anyhow::Result<()> {
        let k = self.k;
        let wanted: Vec<(&mut ChainMap, &[MultiDegree<3>])> = (self.maps.iter_mut().enumerate())
            .filter_map(|(i, map)| Some((map, maps.get(&i)?.as_slice())))
            .collect();
        wanted.into_maybe_par_iter().for_each(|(map, degrees)| {
            // Those of the largest stems first, so that no level gets past the one below.
            let mut degrees: Vec<(i32, i32)> = degrees.iter().map(|d| (d.n(), d.s())).collect();
            degrees.sort_unstable_by_key(|&(n, s)| (-n, -s));
            degrees.into_iter().for_each(|d| k.extend(map, d));
        });
        Ok(())
    }

    fn product(&self, map: usize, g: MultiDegreeGenerator<3>, out: &mut FpVector) {
        let map = &self.maps[map];
        let (s, t, w) = map.degree;
        let c = &self.ext.classes[self.basis(g.degree())[g.idx()].0 as usize];
        let cells = self.k.product(map, &c.rep, c.h, c.t);
        let to = g.degree() + MultiDegree::new([t - s, s, w]);
        self.classify(to, &cells, out.as_slice_mut());
    }
}

#[cfg(test)]
mod tests {
    use algebra::{MilnorAlgebra, module::FDModule};
    use bivec::BiVec;
    use sseq::coordinates::Bidegree;

    use super::*;
    use crate::{
        chain_complex::{ChainComplex, FiniteChainComplex},
        koszul_lift::{Build, KoszulLift},
        resolution::Resolution,
        tau_lift::Resolved,
    };

    type SmallResolution = Resolution<FiniteChainComplex<FDModule<MilnorAlgebra>>>;

    /// Runs `check` on the complex through stem `max_n`, with its cohomology, the classical
    /// resolution it is made from and the largest filtration.
    fn with_complex(
        max_n: i32,
        check: impl FnOnce(&mut Ktilde<'_>, &TauExt, &Resolved<'_, SmallResolution>, i32),
    ) {
        let (box_n, max_h) = (max_n + 3, max_n + 2);
        let max_t = box_n + max_h + 1;
        let mut unit = BiVec::new(0);
        unit.push(1);
        let algebra = Arc::new(MilnorAlgebra::new(TWO, false));
        let unit = Arc::new(FDModule::new(algebra, "F2".into(), unit));
        let sphere: FiniteChainComplex<FDModule<MilnorAlgebra>> = FiniteChainComplex::ccdz(unit);
        let res = Resolution::new(Arc::new(sphere));
        res.compute_through_bidegree(Bidegree::s_t(max_h + 1, max_t));
        let lean = KoszulLift::new_box(&Resolved(&res), max_h, max_t, box_n, Build::Lean).lean();
        let ext = TauExt::new(&lean, max_h);
        let mut k = Ktilde::new(&lean, max_t, box_n - 2);
        check(&mut k, &ext, &Resolved(&res), max_h);
    }

    /// The comparison from the classical resolution is the same with the lift read from a file
    /// a few levels at a time as with it held whole.
    #[test]
    fn paged_matches_held() {
        const MAX_N: i32 = 14;
        let (box_n, max_h) = (MAX_N + 3, MAX_N + 2);
        let max_t = box_n + max_h + 1;
        let mut unit = BiVec::new(0);
        unit.push(1);
        let algebra = Arc::new(MilnorAlgebra::new(TWO, false));
        let unit = Arc::new(FDModule::new(algebra, "F2".into(), unit));
        let sphere: FiniteChainComplex<FDModule<MilnorAlgebra>> = FiniteChainComplex::ccdz(unit);
        let res = Resolution::new(Arc::new(sphere));
        res.compute_through_bidegree(Bidegree::s_t(max_h + 1, max_t));
        let classical = Resolved(&res);
        let lean = KoszulLift::new_box(&classical, max_h, max_t, box_n, Build::Lean).lean();
        let path = std::env::temp_dir().join(format!("paged_lift_{}.bin", std::process::id()));
        crate::motivic_sphere::save_lift(&lean, &path).unwrap();
        let mut delta_held = lean.delta();
        delta_held.sort_unstable();
        let want = Ktilde::new(&lean, max_t, box_n - 2)
            .with_koszul()
            .from_classical(&classical, MAX_N, MAX_N);
        // From the index, then from a scan of the lift once the index is gone.
        let index = crate::motivic_sphere::index_path(&path);
        for read in ["index", "scan"] {
            if read == "scan" {
                std::fs::remove_file(&index).unwrap();
            }
            let (skeleton, paged, mut delta) =
                crate::motivic_sphere::PagedLift::open(&path).unwrap();
            delta.sort_unstable();
            assert_eq!(delta_held, delta, "{read}");
            let got = Ktilde::paged(skeleton, paged, max_t, box_n - 2)
                .with_koszul()
                .from_classical(&classical, MAX_N, MAX_N);
            assert_eq!(want, got, "{read}");
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// At $\tau = 1$ the classes that some power of $\tau$ kills are zero, and the others are a
    /// basis of classical $\mathrm{Ext}$.
    #[test]
    fn classical_images() {
        const MAX_N: i32 = 18;
        with_complex(MAX_N, |k, ext, classical, _| {
            let maps = k.from_classical(classical, MAX_N, MAX_N);
            let mut images: BTreeMap<(i32, i32), Vec<Vec<u32>>> = BTreeMap::new();
            for c in (ext.classes.iter()).filter(|c| c.n() <= MAX_N && c.h <= MAX_N) {
                let hits = |v: &[Cell]| {
                    let on_rep =
                        |&&(g, _): &&Cell| k.lift.deg[g as usize] == c.t && c.rep.contains(&g);
                    v.iter().filter(on_rep).count() % 2 == 1
                };
                let image: Vec<u32> = maps[c.h as usize]
                    .range((c.t, 0)..(c.t + 1, 0))
                    .filter(|(_, v)| hits(v))
                    .map(|((_, z), _)| *z)
                    .collect();
                if c.order.is_none() {
                    images.entry((c.h, c.t)).or_default().push(image);
                } else {
                    assert!(image.is_empty(), "({}, {})", c.n(), c.h);
                }
            }
            let mut total = 0;
            for (s, t) in (0..=MAX_N).flat_map(|s| (s..=s + MAX_N).map(move |t| (s, t))) {
                let images = images.remove(&(s, t)).unwrap_or_default();
                let dim = classical.num_gens(s, t);
                let mut m = Matrix::new(TWO, images.len(), dim);
                for (i, image) in images.iter().enumerate() {
                    for &z in image {
                        m.row_mut(i).add_basis_element(z as usize, 1);
                    }
                }
                assert_eq!(
                    (images.len(), m.row_reduce()),
                    (dim, dim),
                    "({}, {s})",
                    t - s
                );
                total += dim;
            }
            assert!(total > 40);
        });
    }

    /// The products with the $h_j$ read off the differential are those of chain maps.
    #[test]
    fn hopf_products() {
        const MAX_N: i32 = 18;
        with_complex(MAX_N, |k, ext, _, max_h| {
            let (hopf, rest): (Vec<_>, Vec<_>) = (ext.classes.iter())
                .filter(|c| c.h >= 1 && c.n() <= MAX_N)
                .partition(|c| c.h == 1);
            assert_eq!(hopf.len(), 5);
            let (mut checked, mut nonzero) = (0, 0);
            for c in rest {
                for h in &hopf {
                    if c.n() + h.n() > MAX_N || c.h >= max_h - 1 {
                        continue;
                    }
                    let j = (h.n() + 1).trailing_zeros();
                    let mut f = k.chain_map(&c.rep, (c.h, c.t, c.w));
                    k.extend(&mut f, (h.n(), 1));
                    let by_map = ext.classify(&k.product(&f, &h.rep, 1, h.t), c.w + h.w);
                    let mut rep = c.rep.clone();
                    rep.sort_unstable();
                    let read = ext.classify(&k.times_h(j, &rep), c.w + h.w);
                    assert!(
                        read.is_some() && read == by_map,
                        "h_{j} on ({}, {})",
                        c.n(),
                        c.h
                    );
                    checked += 1;
                    nonzero += usize::from(read.is_some_and(|v| !v.is_empty()));
                }
            }
            assert!(nonzero > 20, "{nonzero} of {checked} products");
        });
    }
}
