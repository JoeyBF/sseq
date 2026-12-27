//! The comparison at $\tau = 1$ of the tensored resolution with the classical one, over $B = A/\!/E$.

use std::sync::Arc;

use algebra::{Algebra, MilnorAlgebra};
use fp::{matrix::Matrix, prime::TWO, vector::FpVector};
use rustc_hash::{FxHashMap, FxHashSet};

use super::tensored::theta::Thetas;
use crate::{
    algebraic_novikov::{PackedXi, QDOWN_VARS, QMono, pack, qmono_len, unpack},
    koszul_lift::{D1Source, gen_degree},
    tau_lift::{Backbone, Gen},
};

/// The terms $P(R) g'$, $R$ packed, of the part with no $Q_i$ of $D g$ at $\tau = 1$: the
/// differential $\Theta$ of $B \otimes_A \tilde K$.
pub trait ThetaSource {
    /// $\Theta g$, each term once (the terms of $D$ at different powers of $\tau$ added).
    fn theta(&self, g: Gen) -> Vec<(PackedXi, Gen)>;
}

/// $\Theta$ as the transfer computes it: on $x \otimes 1$, the classical differential and the
/// $\theta_p$ of [`Thetas`]; on $x \otimes \gamma_K$, untwisted from there, each term
/// $P(R) (x' \otimes \gamma_L)$ giving $P(R_1) (x' \otimes \gamma_L \gamma_{K'})$ for each split
/// $R = R_1 + R_2$ and each $\gamma_{K'}$ in $\chi(P(R_2)) \gamma_K$.
pub struct Lazy<'a, B> {
    source: &'a D1Source<'a, B>,
    thetas: &'a Thetas<'a, B>,
    /// The largest $p$ that [`Thetas::prepare`] readied.
    max_p: u32,
}

impl<'a, B: Backbone + Sync> Lazy<'a, B> {
    /// From `thetas` readied through `max_p`.
    pub fn new(source: &'a D1Source<'a, B>, thetas: &'a Thetas<'a, B>, max_p: u32) -> Self {
        Self {
            source,
            thetas,
            max_p,
        }
    }
}

impl<B: Backbone + Sync> ThetaSource for Lazy<'_, B> {
    fn theta(&self, g: Gen) -> Vec<(PackedXi, Gen)> {
        let x = (g.0, g.1);
        if g.0 == 0 {
            return Vec::new();
        }
        let pow = (((g.0 - 1) / 2) as u32).min(self.max_p);
        let classical = self.source.classical(x);
        let lifted = self.thetas.prepared(x, pow);
        let mut terms: Vec<(PackedXi, Gen)> = Vec::new();
        for (r, y, _) in classical.terms().chain(lifted.terms()) {
            let whole = unpack(r);
            let mut r1 = vec![0u32; whole.len()];
            loop {
                let r2: Vec<u32> = whole.iter().zip(&r1).map(|(a, b)| a - b).collect();
                for k2 in self.source.act(pack(&r2), g.2).iter() {
                    let mut k = y.2;
                    let mut odd = true;
                    for j in 0..k.len() {
                        odd &= k[j] & k2[j] == 0;
                        k[j] += k2[j];
                    }
                    if odd {
                        terms.push((pack(&r1), (y.0, y.1, k)));
                    }
                }
                let mut i = 0;
                while i < r1.len() && r1[i] == whole[i] {
                    r1[i] = 0;
                    i += 1;
                }
                if i == r1.len() {
                    break;
                }
                r1[i] += 1;
            }
        }
        terms.sort_unstable();
        let mut out = Vec::new();
        for run in terms.chunk_by(|a, b| a == b) {
            if run.len() % 2 == 1 {
                out.push(run[0]);
            }
        }
        out
    }
}

/// The cohomological degree of a cell $x \otimes \gamma_K$ of $\tilde K$: $a + |K|$.
pub fn level(g: &Gen) -> i32 {
    g.0 + qmono_len(&g.2) as i32
}

/// The classical Milnor basis, by packed $R$, and its products, each computed once.
struct Milnor {
    algebra: MilnorAlgebra,
    labels: FxHashMap<PackedXi, (i32, usize)>,
    /// By left factor, then by the degree and index of the right factor.
    products: FxHashMap<(i32, usize), Products>,
}

/// The products $Sq(R) Sq(S)$ for one $R$, by the degree and index of $S$.
#[derive(Default)]
struct Products(Vec<Vec<Option<Arc<[usize]>>>>);

impl Products {
    /// The basis elements of $Sq(R) Sq(S)$, $R$ the `i`-th of degree `dr` for which these are
    /// the products, $S$ the `j`-th of degree `ds`.
    fn get(
        &mut self,
        algebra: &MilnorAlgebra,
        (dr, i): (i32, usize),
        (ds, j): (i32, usize),
    ) -> &Arc<[usize]> {
        let d = ds as usize;
        if self.0.len() <= d {
            self.0.resize_with(d + 1, Vec::new);
        }
        let row = &mut self.0[d];
        if row.is_empty() {
            row.resize(algebra.dimension(ds), None);
        }
        row[j].get_or_insert_with(|| {
            let mut v = FpVector::new(TWO, algebra.dimension(dr + ds));
            algebra.multiply_basis_elements(v.as_slice_mut(), 1, dr, i, ds, j);
            v.iter_nonzero().map(|(l, _)| l).collect()
        })
    }
}

impl Milnor {
    /// Through degree `max`.
    fn new(max: i32) -> Self {
        let algebra = MilnorAlgebra::new(TWO, false);
        algebra.compute_basis(max);
        let mut labels = FxHashMap::default();
        for d in 0..=max {
            for i in 0..algebra.dimension(d) {
                let e = algebra.basis_element_from_index(d, i);
                labels.insert(pack(&e.p_part.iter().collect::<Vec<u32>>()), (d, i));
            }
        }
        Self {
            algebra,
            labels,
            products: FxHashMap::default(),
        }
    }

    /// The number of basis elements in degree `d`.
    fn dim(&self, d: i32) -> usize {
        if d < 0 { 0 } else { self.algebra.dimension(d) }
    }

    /// The basis elements of $Sq(R) Sq(S)$, for the `i`-th $R$ of degree `dr` and the `j`-th $S$
    /// of degree `ds`.
    fn product(&mut self, r: (i32, usize), c: (i32, usize)) -> Arc<[usize]> {
        let table = self.products.entry(r).or_default();
        Arc::clone(table.get(&self.algebra, r, c))
    }
}

/// The free module $X \otimes_A F$ over the classical resolution $F$, for $X$ the algebra $A$ or
/// its quotient $B$: a basis element is $Sq(R) z$, in degree $|R| + |z|$ for $A$ and
/// $2|R| + |z|$ for $B$ (where $Sq(R)$ stands for $P(R)$), with the classical degrees of $F$.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Over {
    A,
    B,
}

/// A change of $\psi$ on some cells.
type Change = Vec<(Gen, FpVector)>;

/// A free change of $\psi$ carried up from lower levels: a sum of changes, each shared by the
/// changes summing it, on every level; its own change on the top level, the last of them; and how
/// many levels it has been carried.
#[derive(Clone)]
struct Carried {
    whole: Arc<[Arc<Change>]>,
    top: Arc<Change>,
    age: u32,
}

/// The basis of $(X \otimes F_s)_t$: where each generator's block starts and its degree in $X$.
struct Space {
    blocks: FxHashMap<(i32, u32), (usize, i32)>,
    /// The blocks by where they start: start, generator, degree in $X$.
    order: Vec<(usize, (i32, u32), i32)>,
    dim: usize,
}

/// A row reduction with the combination of the rows that gave each pivot row.
struct Reduction {
    rows: Vec<(FpVector, FpVector)>,
    pivot: FxHashMap<usize, usize>,
    tags: usize,
}

impl Reduction {
    /// For vectors of length `n`, combinations of `tags` rows.
    fn new(tags: usize) -> Self {
        Self {
            rows: Vec::new(),
            pivot: FxHashMap::default(),
            tags,
        }
    }

    /// Reduces `v` by the rows, adding to `c` the combination used.
    fn reduce(&self, v: &mut FpVector, c: &mut FpVector) {
        while let Some((p, _)) = v.first_nonzero() {
            let Some(&r) = self.pivot.get(&p) else {
                return;
            };
            v.add(&self.rows[r].0, 1);
            c.add(&self.rows[r].1, 1);
        }
    }

    /// Adds the row `v`, tagged `tag`; false if it is in the span of the others.
    fn insert(&mut self, mut v: FpVector, tag: usize) -> bool {
        let mut c = FpVector::new(TWO, self.tags);
        c.add_basis_element(tag, 1);
        self.reduce(&mut v, &mut c);
        let Some((p, _)) = v.first_nonzero() else {
            return false;
        };
        self.pivot.insert(p, self.rows.len());
        self.rows.push((v, c));
        true
    }

    /// The combination of rows that gives `v`, if any.
    fn solve(&self, v: &FpVector) -> Option<FpVector> {
        let (mut v, mut c) = (v.clone(), FpVector::new(TWO, self.tags));
        self.reduce(&mut v, &mut c);
        v.is_zero().then_some(c)
    }
}

/// The comparison $\psi \colon B \otimes_A \tilde K \to B \otimes_A F$ at $\tau = 1$, lifted
/// along $F$ on the cells asked for.
///
/// On the Koszul cells $\gamma_K$ ($a = 0$), which carry the homology $\Gamma$ of both sides, it is
/// $B \otimes \phi$ for $\phi$ the comparison of the Koszul resolution $A \otimes_E \Gamma$ with
/// $F$, $d \gamma_K = \sum_l Q_l \gamma_{K - e_l}$, lifted over $A$ (where $F$ is acyclic). On
/// the other cells it is lifted level by level along $F$: the class in $\Gamma$ of
/// $\psi(\Theta g)$ is cancelled by adding to $\psi$ on the level below the cycles
/// $B \otimes \phi(\gamma)$, as the action of $B$ on $\Gamma$ requires.
pub struct TauOne<'a, F, T: ?Sized> {
    f: &'a F,
    theta: &'a T,
    milnor: Milnor,
    spaces: FxHashMap<(Over, i32, i32), Arc<Space>>,
    /// The differential of $X \otimes F_s \to X \otimes F_{s-1}$ in degree $t$, reduced.
    sections: FxHashMap<(Over, i32, i32), Reduction>,
    phi: FxHashMap<QMono, FpVector>,
    /// $\psi$ on the cells found, on the basis of [`Space`] at (level, degree).
    pub psi: FxHashMap<Gen, FpVector>,
    /// The number of cycles added to cancel classes, and of classes left.
    pub corrections: usize,
    pub left: usize,
    /// The changes carried from lower levels that were made.
    pub carried_used: usize,
    /// The changes left free below the last level corrected, each on every level and on its top
    /// level.
    carried: Vec<Carried>,
    /// The most levels a free change is carried up: more cancels more classes and costs a lift
    /// per change and level.
    pub depth: u32,
    /// Seconds in building reductions, in $\psi(\Theta g)$, in forced changes, and in solving the
    /// equations of the levels.
    pub seconds: [f64; 4],
    /// The class in $\Gamma$ of $P(R) \iota(\gamma_K)$, by $(R, K)$.
    gamma: FxHashMap<(PackedXi, QMono), Arc<[QMono]>>,
    /// Whether the free changes are carried up.
    carrying: bool,
    /// Whether the last level corrected left a class.
    stuck: bool,
    /// The old values of $\psi$ changed at the level being lifted.
    undo: Vec<(Gen, Option<FpVector>)>,
    /// [`Self::koszul`] by level and degree.
    koszuls: FxHashMap<(i32, i32), Arc<[QMono]>>,
    /// The cells of the equations that could not hold at the last level corrected.
    stuck_cells: Vec<Gen>,
    /// While correcting again, the cells whose cycles are carried: those below the cells that
    /// were stuck, or all of them if that did not suffice.
    allowed: Option<FxHashSet<Gen>>,
    /// How many levels down a replay starts and a carried change lives: [`Self::depth`], doubled
    /// while that adds no cell to carry.
    reach: u32,
    /// The levels corrected again with the free changes carried.
    pub backtracks: usize,
    /// $\Theta$ of the cells seen.
    theta_memo: FxHashMap<Gen, Arc<[(PackedXi, Gen)]>>,
    /// The classes in $\Gamma$ of the cycles of $B \otimes F$, by level and degree.
    classes: FxHashMap<(i32, i32), (Reduction, Vec<QMono>, usize)>,
    /// The cells $g$ where $\psi(\Theta g)$ is not a cycle: $\Theta^2 g \neq 0$, or $\psi$ failed
    /// below.
    pub not_cycles: usize,
    /// Zero to leave the free unknowns of the corrections zero, otherwise the state of the
    /// pseudo-random bits they are set to.
    pub random: u64,
}

impl<'a, F: Backbone, T: ThetaSource + ?Sized> TauOne<'a, F, T> {
    /// For cells of degree at most `max_t`.
    pub fn new(f: &'a F, theta: &'a T, max_t: i32) -> Self {
        Self {
            f,
            theta,
            milnor: Milnor::new(max_t),
            spaces: FxHashMap::default(),
            gamma: FxHashMap::default(),
            seconds: [0.0; 4],
            sections: FxHashMap::default(),
            phi: FxHashMap::default(),
            psi: FxHashMap::default(),
            corrections: 0,
            left: 0,
            not_cycles: 0,
            random: 0,
            carried_used: 0,
            carried: Vec::new(),
            theta_memo: FxHashMap::default(),
            carrying: false,
            stuck: false,
            undo: Vec::new(),
            backtracks: 0,
            reach: 2,
            stuck_cells: Vec::new(),
            koszuls: FxHashMap::default(),
            allowed: None,
            depth: 2,
            classes: FxHashMap::default(),
        }
    }

    /// The degree in $X$ of $Sq(R)$ multiplying a generator of degree `tz` into degree `t`.
    fn coefficient_degree(over: Over, t: i32, tz: i32) -> Option<i32> {
        match over {
            Over::A => (t >= tz).then_some(t - tz),
            Over::B => (t >= tz && (t - tz) % 2 == 0).then_some((t - tz) / 2),
        }
    }

    /// The basis of $(X \otimes F_s)_t$.
    fn space(&mut self, over: Over, s: i32, t: i32) -> Arc<Space> {
        let (f, milnor) = (self.f, &self.milnor);
        let space = self.spaces.entry((over, s, t)).or_insert_with(|| {
            let mut blocks = FxHashMap::default();
            let mut order = Vec::new();
            let mut dim = 0;
            if s >= 0 {
                for tz in 0..=t {
                    let Some(d) = Self::coefficient_degree(over, t, tz) else {
                        continue;
                    };
                    for z in 0..f.num_gens(s, tz) as u32 {
                        blocks.insert((tz, z), (dim, d));
                        order.push((dim, (tz, z), d));
                        dim += milnor.dim(d);
                    }
                }
            }
            Arc::new(Space { blocks, order, dim })
        });
        Arc::clone(space)
    }

    /// Adds $Sq(R) v$ to `out`, for $R$ the `i`-th basis element of degree `dr` and `v` in
    /// $(X \otimes F_s)_{t}$, `out` in degree `t` raised by $Sq(R)$.
    fn multiply(
        &mut self,
        over: Over,
        s: i32,
        t: i32,
        (dr, i): (i32, usize),
        v: &FpVector,
        out: &mut FpVector,
    ) {
        let tt = t + if over == Over::A { dr } else { 2 * dr };
        let (from, to) = (self.space(over, s, t), self.space(over, s, tt));
        let Milnor {
            algebra, products, ..
        } = &mut self.milnor;
        let table = products.entry((dr, i)).or_default();
        let mut block = (usize::MAX, 0);
        for (l, _) in v.iter_nonzero() {
            let at = from.order.partition_point(|x| x.0 <= l) - 1;
            if at != block.0 {
                block = (at, to.blocks[&from.order[at].1].0);
            }
            let (start, _, d) = from.order[at];
            for &m in table.get(algebra, (dr, i), (d, l - start)).iter() {
                out.add_basis_element(block.1 + m, 1);
            }
        }
    }

    /// $d$ (over $A$) or $\bar d$ (over $B$, the terms of $d$ whose $R$ is even, halved) of the
    /// basis element $Sq(R) z$, $R$ the `i`-th of degree `dr`, in $(X \otimes F_{s-1})_t$.
    fn differential(
        &mut self,
        over: Over,
        s: i32,
        t: i32,
        z: (i32, u32),
        (dr, i): (i32, usize),
    ) -> FpVector {
        let mut out = FpVector::new(TWO, self.space(over, s - 1, t).dim);
        for (r, z2) in self.f.terms(s, z.0, z.1) {
            let mut r = crate::algebraic_novikov::unpack(r);
            if over == Over::B {
                if r.iter().any(|x| x % 2 == 1) {
                    continue;
                }
                r.iter_mut().for_each(|x| *x /= 2);
            }
            let (dc, c) = self.milnor.labels[&pack(&r)];
            let start = self.space(over, s - 1, t).blocks[&z2].0;
            let product = self.milnor.product((dr, i), (dc, c));
            for &l in product.iter() {
                out.add_basis_element(start + l, 1);
            }
        }
        out
    }

    /// The reduced differential into $(X \otimes F_{s-1})_t$, its rows tagged by the basis of
    /// $(X \otimes F_s)_t$, and after them the `extra` rows.
    fn reduction(&mut self, over: Over, s: i32, t: i32, extra: &[FpVector]) -> Reduction {
        let begin = std::time::Instant::now();
        let red = self.reduction_untimed(over, s, t, extra);
        self.seconds[0] += begin.elapsed().as_secs_f64();
        red
    }

    /// [`Self::reduction`], not timed.
    fn reduction_untimed(&mut self, over: Over, s: i32, t: i32, extra: &[FpVector]) -> Reduction {
        let blocks: Vec<((i32, u32), (usize, i32))> = {
            let space = self.space(over, s, t);
            let mut b: Vec<_> = space.blocks.iter().map(|(&z, &x)| (z, x)).collect();
            b.sort_unstable_by_key(|x| x.1.0);
            b
        };
        let n = self.space(over, s, t).dim;
        let mut red = Reduction::new(n + extra.len());
        for (z, (start, d)) in blocks {
            for i in 0..self.milnor.dim(d) {
                let v = self.differential(over, s, t, z, (d, i));
                red.insert(v, start + i);
            }
        }
        for (j, v) in extra.iter().enumerate() {
            red.insert(v.clone(), n + j);
        }
        red
    }

    /// A preimage of `v` under $d$ or $\bar d$ into $(X \otimes F_{s-1})_t$, if any.
    fn lift(&mut self, over: Over, s: i32, t: i32, v: &FpVector) -> Option<FpVector> {
        if !self.sections.contains_key(&(over, s, t)) {
            let red = self.reduction(over, s, t, &[]);
            self.sections.insert((over, s, t), red);
        }
        self.sections[&(over, s, t)].solve(v)
    }

    /// $\phi(\gamma_K)$ in $(A \otimes F_{|K|})_t$, $t$ the degree of $\gamma_K$.
    fn phi(&mut self, k: QMono) -> FpVector {
        if let Some(v) = self.phi.get(&k) {
            return v.clone();
        }
        let s = qmono_len(&k) as i32;
        let t = gen_degree(&(0, (0, 0), k));
        let v = if s == 0 {
            let mut v = FpVector::new(TWO, self.space(Over::A, 0, t).dim);
            if t == 0 {
                v.add_basis_element(0, 1);
            }
            v
        } else {
            let mut rhs = FpVector::new(TWO, self.space(Over::A, s - 1, t).dim);
            for l in 0..QDOWN_VARS {
                if k[l] == 0 {
                    continue;
                }
                let mut k2 = k;
                k2[l] -= 1;
                let below = self.phi(k2);
                let t2 = gen_degree(&(0, (0, 0), k2));
                let mut q = vec![0; l + 1];
                q[l] = 1;
                let ql = self.milnor.labels[&pack(&q)];
                debug_assert_eq!(ql.0, t - t2);
                self.multiply(Over::A, s - 1, t2, ql, &below, &mut rhs);
            }
            self.lift(Over::A, s, t, &rhs).expect("F is acyclic")
        };
        self.phi.insert(k, v.clone());
        v
    }

    /// $\iota(\gamma_K) = B \otimes \phi(\gamma_K)$ in $(B \otimes F_{|K|})_t$: the terms whose
    /// $R$ is even, halved.
    fn iota(&mut self, k: QMono) -> FpVector {
        let s = qmono_len(&k) as i32;
        let t = gen_degree(&(0, (0, 0), k));
        let phi = self.phi(k);
        let a_blocks: Vec<((i32, u32), (usize, i32))> = self
            .space(Over::A, s, t)
            .blocks
            .iter()
            .map(|(&z, &x)| (z, x))
            .collect();
        let mut out = FpVector::new(TWO, self.space(Over::B, s, t).dim);
        for (z, (start, d)) in a_blocks {
            let Some(&(bstart, bd)) = self.space(Over::B, s, t).blocks.get(&z) else {
                continue;
            };
            for i in 0..self.milnor.dim(d) {
                if phi.entry(start + i) == 0 {
                    continue;
                }
                let e = self.milnor.algebra.basis_element_from_index(d, i);
                let r: Vec<u32> = e.p_part.iter().collect();
                if r.iter().any(|x| x % 2 == 1) {
                    continue;
                }
                let half: Vec<u32> = r.iter().map(|x| x / 2).collect();
                let (hd, hi) = self.milnor.labels[&pack(&half)];
                debug_assert_eq!(hd, bd);
                out.add_basis_element(bstart + hi, 1);
            }
        }
        out
    }

    /// The approximate sizes in GB of the largest stores: sections, classes, psi, carried, Theta.
    pub fn sizes(&self) -> [f64; 5] {
        let v = |x: &FpVector| (x.len() / 8 + 24) as f64;
        let red = |r: &Reduction| r.rows.iter().map(|(a, b)| v(a) + v(b)).sum::<f64>();
        let change = |c: &Change| c.iter().map(|(_, x)| v(x) + 40.0).sum::<f64>();
        let mut seen = FxHashSet::default();
        let gb = 1e-9;
        [
            self.sections.values().map(red).sum::<f64>() * gb,
            self.classes.values().map(|c| red(&c.0)).sum::<f64>() * gb,
            self.psi.values().map(|x| v(x) + 40.0).sum::<f64>() * gb,
            (self.carried.iter().flat_map(|c| c.whole.iter()))
                .filter(|p| seen.insert(Arc::as_ptr(p)))
                .map(|p| change(p))
                .sum::<f64>()
                * gb,
            (self.theta_memo.values())
                .map(|t| (t.len() * std::mem::size_of::<(PackedXi, Gen)>()) as f64)
                .sum::<f64>()
                * gb,
        ]
    }

    /// [`Self::koszul`], computed once.
    fn koszul_cells(&mut self, s: i32, t: i32) -> Arc<[QMono]> {
        let ks = self
            .koszuls
            .entry((s, t))
            .or_insert_with(|| Self::koszul(s, t).into());
        Arc::clone(ks)
    }

    /// The Koszul monomials $\gamma_K$ with $|K| = s$ in degree `t`.
    fn koszul(s: i32, t: i32) -> Vec<QMono> {
        fn go(l: usize, s: i32, t: i32, k: &mut QMono, out: &mut Vec<QMono>) {
            if s == 0 {
                if t == 0 {
                    out.push(*k);
                }
                return;
            }
            if l == QDOWN_VARS {
                return;
            }
            let w = (1 << (l + 1)) - 1;
            for e in 0..=s.min(t / w) {
                k[l] = e as u16;
                go(l + 1, s - e, t - e * w, k, out);
            }
            k[l] = 0;
        }
        let mut out = Vec::new();
        go(0, s, t, &mut QMono::default(), &mut out);
        out.retain(|k| gen_degree(&(0, (0, 0), *k)) == t);
        out
    }

    /// $\sum P(R) \psi(y)$ over $\Theta g$.
    fn psi_theta(&mut self, g: Gen) -> FpVector {
        let begin = std::time::Instant::now();
        let v = self.psi_theta_untimed(g);
        self.seconds[1] += begin.elapsed().as_secs_f64();
        v
    }

    /// [`Self::psi_theta`], not timed.
    fn psi_theta_untimed(&mut self, g: Gen) -> FpVector {
        let (s, t) = (level(&g), gen_degree(&g));
        let mut rhs = FpVector::new(TWO, self.space(Over::B, s - 1, t).dim);
        for &(r, y) in self.theta_of(g).iter() {
            let c = self.milnor.labels[&r];
            let v = self.psi[&y].clone();
            self.multiply(Over::B, s - 1, gen_degree(&y), c, &v, &mut rhs);
        }
        rhs
    }

    /// Adds to `allowed` the cells within `reach + 1` levels below the stuck cells; the number
    /// added.
    fn below_stuck(&mut self, allowed: &mut FxHashSet<Gen>, reach: u32) -> usize {
        let before = allowed.len();
        let mut frontier: Vec<Gen> = self.stuck_cells.clone();
        let mut seen: FxHashSet<Gen> = FxHashSet::default();
        for _ in 0..=reach {
            let mut next = Vec::new();
            for g in frontier {
                for &(_, y) in self.theta_of(g).iter() {
                    allowed.insert(y);
                    if seen.insert(y) {
                        next.push(y);
                    }
                }
            }
            frontier = next;
        }
        allowed.len() - before
    }

    /// Sets $\psi(g)$, keeping the old value in the undo log.
    fn set_psi(&mut self, g: Gen, v: FpVector) {
        let old = self.psi.insert(g, v);
        self.undo.push((g, old));
    }

    /// Adds `v` to $\psi(g)$, keeping the old value in the undo log.
    fn add_psi(&mut self, g: Gen, v: &FpVector) {
        let w = self.psi.get_mut(&g).expect("psi below");
        self.undo.push((g, Some(w.clone())));
        w.add(v, 1);
    }

    /// Lifts $\psi$ on the closure of `seeds` under $\Theta$.
    ///
    /// The levels are corrected with their own cycles alone; a level they cannot correct is
    /// corrected again from [`Self::depth`] levels down to as many levels up, with the changes
    /// left free carried up ([`Self::correct`]).
    pub fn extend(&mut self, seeds: &[Gen]) {
        let mut need: FxHashSet<Gen> = FxHashSet::default();
        let mut stack: Vec<Gen> = seeds.to_vec();
        while let Some(g) = stack.pop() {
            if need.insert(g) {
                stack.extend(self.theta_of(g).iter().map(|x| x.1));
            }
        }
        let mut by_level: Vec<Vec<Gen>> = Vec::new();
        for &g in &need {
            if self.psi.contains_key(&g) {
                continue;
            }
            let s = level(&g) as usize;
            if by_level.len() <= s {
                by_level.resize(s + 1, Vec::new());
            }
            by_level[s].push(g);
        }
        for cells in &mut by_level {
            cells.sort_unstable();
        }
        // the changes made at each level, to undo
        let mut logs: Vec<Vec<(Gen, Option<FpVector>)>> = vec![Vec::new(); by_level.len()];
        let mut carry_until: Option<usize> = None;
        let mut replay_from: Option<usize> = None;
        // the first level whose log is kept
        let mut kept_from = 1;
        // the last replay: first and last level, and the cells whose cycles it carried
        let mut last_window: Option<(usize, usize, FxHashSet<Gen>)> = None;
        // what was carried into each level of the replays, for a replay starting there
        let mut carried_at: FxHashMap<usize, Vec<Carried>> = FxHashMap::default();
        self.carried.clear();
        let mut s = 0;
        while s < by_level.len() {
            self.carrying = carry_until.is_some();
            self.undo.clear();
            for i in 0..by_level[s].len() {
                let g = by_level[s][i];
                if g.0 == 0 || s == 0 {
                    let v = if g.0 == 0 {
                        self.iota(g.2)
                    } else {
                        FpVector::new(TWO, self.space(Over::B, 0, gen_degree(&g)).dim)
                    };
                    self.set_psi(g, v);
                }
            }
            let cells: Vec<Gen> = by_level[s].iter().copied().filter(|g| g.0 != 0).collect();
            if s > 0 && cells.is_empty() {
                self.carried.clear();
            }
            if s > 0 && !cells.is_empty() {
                if self.carrying {
                    carried_at.insert(s, self.carried.clone());
                }
                self.stuck = false;
                self.correct(s as i32, &cells, &by_level[s - 1]);
                // stuck: correct again from depth levels down, carrying the cycles below the stuck
                // cells, and below those stuck then, reaching further down while that adds none
                let widen = self.stuck && carry_until.is_some() && self.allowed.is_some();
                if self.stuck && (carry_until.is_none() || widen) {
                    logs[s] = std::mem::take(&mut self.undo);
                    if std::env::var_os("TAU_ONE_SIZES").is_some() {
                        let logs_gb: f64 = (logs.iter().flatten())
                            .map(|(_, x)| x.as_ref().map_or(0, |x| x.len() / 8 + 64) as f64)
                            .sum::<f64>()
                            * 1e-9;
                        let mut seen = FxHashSet::default();
                        let at_gb: f64 = (carried_at.values().flatten())
                            .flat_map(|c| c.whole.iter())
                            .filter(|p| seen.insert(Arc::as_ptr(p)))
                            .flat_map(|p| p.iter())
                            .map(|(_, x)| (x.len() / 8 + 64) as f64)
                            .sum::<f64>()
                            * 1e-9;
                        eprintln!(
                            "level {s} sizes (GB): sections, classes, psi, carried, theta {:.2?}; logs {logs_gb:.2}, carried at {at_gb:.2}",
                            self.sizes()
                        );
                    }
                    if !widen {
                        self.reach = self.depth;
                    }
                    let mut allowed = self.allowed.take().unwrap_or_default();
                    let mut added = self.below_stuck(&mut allowed, self.reach);
                    // nothing new below the stuck cells: reach further down, then carry all
                    let mut all = false;
                    while widen && added == 0 && !all {
                        if self.reach < 4 * self.depth {
                            self.reach *= 2;
                            added = self.below_stuck(&mut allowed, self.reach);
                        } else {
                            all = true;
                        }
                    }
                    let mut back = s.saturating_sub(self.reach as usize).max(1);
                    if widen {
                        back = back.min(replay_from.unwrap_or(back));
                    }
                    // no further down than the logs kept
                    back = back.max(kept_from);
                    // a replay starting inside the last one starts from what that one carried there
                    if let Some((_, _, cells)) = last_window.as_ref().filter(|w| back <= w.1) {
                        allowed.extend(cells.iter().copied());
                    }
                    self.allowed = (!all).then_some(allowed);
                    replay_from = Some(back);
                    for log in logs[back..=s].iter_mut().rev() {
                        for (g, old) in log.drain(..).rev() {
                            match old {
                                Some(v) => self.psi.insert(g, v),
                                None => self.psi.remove(&g),
                            };
                        }
                    }
                    self.backtracks += 1;
                    self.carried = carried_at.get(&back).cloned().unwrap_or_default();
                    carry_until = Some(s + self.reach as usize);
                    s = back;
                    continue;
                }
                for &g in &cells {
                    let rhs = self.psi_theta(g);
                    let t = gen_degree(&g);
                    let n = self.space(Over::B, s as i32, t).dim;
                    let mut out = FpVector::new(TWO, n);
                    match self.lift(Over::B, s as i32, t, &rhs) {
                        Some(v) => {
                            for (l, _) in v.iter_nonzero().filter(|&(l, _)| l < n) {
                                out.add_basis_element(l, 1);
                            }
                        }
                        None => {
                            if self.left < 5 {
                                eprintln!("psi left a class on g = {g:?}");
                            }
                            self.left += 1;
                        }
                    }
                    self.set_psi(g, out);
                }
            }
            logs[s] = std::mem::take(&mut self.undo);
            if carry_until.is_some_and(|c| c <= s) {
                carry_until = None;
                let cells = self.allowed.take().unwrap_or_default();
                last_window = replay_from.take().map(|start| (start, s, cells));
                self.carried.clear();
            }
            // the logs a replay can reach: depth levels down
            let keep = s.saturating_sub(5 * self.depth as usize).saturating_sub(1);
            carried_at.retain(|&l, _| l >= keep);
            kept_from = kept_from.max(keep);
            for log in &mut logs[..keep] {
                if !log.is_empty() {
                    *log = Vec::new();
                }
            }
            s += 1;
        }
    }

    /// The class in $\Gamma$ of a cycle `v` of $(B \otimes F_l)_t$, by the Koszul monomials there;
    /// `None` if `v` is not a cycle.
    fn class_of(&mut self, l: i32, t: i32, v: &FpVector) -> Option<Vec<QMono>> {
        if !self.classes.contains_key(&(l, t)) {
            let ks = self.koszul_cells(l, t).to_vec();
            let extra: Vec<FpVector> = ks.iter().map(|&k| self.iota(k)).collect();
            let n = self.space(Over::B, l + 1, t).dim;
            let red = self.reduction(Over::B, l + 1, t, &extra);
            self.classes.insert((l, t), (red, ks, n));
        }
        let (red, ks, n) = &self.classes[&(l, t)];
        let c = red.solve(v)?;
        Some(
            (c.iter_nonzero().filter(|&(i, _)| i >= *n))
                .map(|(i, _)| ks[i - n])
                .collect(),
        )
    }

    /// The class in $\Gamma$ of $P(R) \iota(\gamma_K)$.
    fn gamma_class(&mut self, r: PackedXi, k: QMono) -> Arc<[QMono]> {
        if let Some(c) = self.gamma.get(&(r, k)) {
            return Arc::clone(c);
        }
        let (l, t) = (qmono_len(&k) as i32, gen_degree(&(0, (0, 0), k)));
        let c = self.milnor.labels[&r];
        let iota = self.iota(k);
        let tt = t + 2 * c.0;
        let mut moved = FpVector::new(TWO, self.space(Over::B, l, tt).dim);
        self.multiply(Over::B, l, t, c, &iota, &mut moved);
        let class: Arc<[QMono]> = (self.class_of(l, tt, &moved))
            .expect("P(R) of a cycle")
            .into();
        self.gamma.insert((r, k), Arc::clone(&class));
        class
    }

    /// The equations on the changes of $\psi$ on level `s - 1`, the `cycles` and the changes
    /// carried from further down, for the classes of $\psi(\Theta g)$ to vanish on the `cells` of
    /// level `s`, reduced: the pivot rows, as (pivot, the other columns in the row, value), and the
    /// number of equations that cannot hold. A carried change is given by what it forces on the
    /// cells ([`Self::forced`]), whose classes are what it moves them by.
    fn solve_level(
        &mut self,
        s: i32,
        cells: &[Gen],
        cycles: &[(Gen, QMono)],
        carried: &[Change],
    ) -> (Vec<(usize, Vec<usize>, bool)>, usize) {
        let width = cycles.len() + carried.len();
        let not_cycles = self.not_cycles;
        let rows = self.level_rows(s, cells, cycles, carried);
        // the changes some equation is on, in order: the others are free and move no pivot
        let mut used = vec![false; width];
        for (m, _, _) in &rows {
            for (l, _) in m.iter_nonzero() {
                used[l] = true;
            }
        }
        let columns: Vec<usize> = (0..width).filter(|&l| used[l]).collect();
        let mut local = vec![usize::MAX; width];
        for (i, &l) in columns.iter().enumerate() {
            local[l] = i;
        }
        let n = columns.len();
        // reduced with the values as a last column, which is a pivot if some equation cannot hold
        let rows: Vec<FpVector> = (rows.into_iter())
            .filter(|(m, c, _)| *c || !m.is_zero())
            .map(|(m, c, _)| {
                let mut v = FpVector::new(TWO, n + 1);
                for (l, _) in m.iter_nonzero() {
                    v.add_basis_element(local[l], 1);
                }
                if c {
                    v.add_basis_element(n, 1);
                }
                v
            })
            .collect();
        let mut matrix = Matrix::from_rows(TWO, rows, n + 1);
        matrix.row_reduce();
        if matrix.pivots()[n] >= 0 {
            drop(matrix);
            self.not_cycles = not_cycles;
            let rows = self.level_rows(s, cells, cycles, carried);
            return self.eliminate_tracked(rows);
        }
        self.stuck_cells.clear();
        let pivots = (0..n)
            .filter_map(|p| {
                let r = usize::try_from(matrix.pivots()[p]).ok()?;
                let row = matrix.row(r);
                let rest = (row.iter_nonzero())
                    .map(|(l, _)| l)
                    .filter(|&l| l != p && l < n)
                    .map(|l| columns[l]);
                Some((columns[p], rest.collect(), row.entry(n) != 0))
            })
            .collect();
        (pivots, 0)
    }

    /// The rows of the equations of [`Self::solve_level`], as (changes, value, cell), unreduced.
    fn level_rows(
        &mut self,
        s: i32,
        cells: &[Gen],
        cycles: &[(Gen, QMono)],
        carried: &[Change],
    ) -> Vec<(FpVector, bool, Gen)> {
        let width = cycles.len() + carried.len();
        let mut koszul_on: FxHashMap<Gen, Vec<(usize, QMono)>> = FxHashMap::default();
        for (i, &(y, k)) in cycles.iter().enumerate() {
            koszul_on.entry(y).or_default().push((i, k));
        }
        // the classes each carried change moves psi(Theta g) by, read off what it forces on g
        let mut moves: FxHashMap<Gen, Vec<(usize, QMono)>> = FxHashMap::default();
        for (i, forced) in carried.iter().enumerate() {
            for (g, v) in forced {
                let (_, ks, n) = &self.classes[&(s - 1, gen_degree(g))];
                for (l, _) in v.iter_nonzero().filter(|&(l, _)| l >= *n) {
                    moves
                        .entry(*g)
                        .or_default()
                        .push((cycles.len() + i, ks[l - n]));
                }
            }
        }
        let mut rows: Vec<(FpVector, bool, Gen)> = Vec::new();
        for &g in cells {
            let t = gen_degree(&g);
            let rhs = self.psi_theta(g);
            let mut eq: FxHashMap<QMono, (FpVector, bool)> = FxHashMap::default();
            let fresh = || (FpVector::new(TWO, width), false);
            let Some(class) = self.class_of(s - 1, t, &rhs) else {
                if self.not_cycles < 5 {
                    let sq = self.theta_squared(g);
                    eprintln!(
                        "psi(Theta g) is not a cycle for g = {g:?}; Theta^2 g has {} terms",
                        sq.len()
                    );
                }
                self.not_cycles += 1;
                continue;
            };
            for k in class {
                eq.entry(k).or_insert_with(fresh).1 ^= true;
            }
            // a cycle iota(gamma_K) on y moves the class by that of each P(R) iota(gamma_K)
            for &(r, y) in self.theta_of(g).iter() {
                for &(i, k) in koszul_on.get(&y).map_or(&[][..], |v| &v[..]) {
                    for &k2 in self.gamma_class(r, k).iter() {
                        eq.entry(k2).or_insert_with(fresh).0.add_basis_element(i, 1);
                    }
                }
            }
            for &(i, k2) in moves.get(&g).map_or(&[][..], |v| &v[..]) {
                eq.entry(k2).or_insert_with(fresh).0.add_basis_element(i, 1);
            }
            rows.extend(eq.into_values().map(|(m, c)| (m, c, g)));
        }
        rows
    }

    /// [`Self::solve_level`] on the `rows` of [`Self::level_rows`], keeping in
    /// [`Self::stuck_cells`] the cells of the rows combined into each equation that cannot hold.
    fn eliminate_tracked(
        &mut self,
        rows: Vec<(FpVector, bool, Gen)>,
    ) -> (Vec<(usize, Vec<usize>, bool)>, usize) {
        self.stuck_cells.clear();
        let (mut pivots, mut inconsistent) = (Vec::new(), 0);
        let mut reduced: Vec<(usize, FpVector, bool)> = Vec::new();
        // the cell of the equation each pivot row was made from
        let mut pivot_cell: Vec<Gen> = Vec::new();
        for (mut m, mut c, g) in rows {
            let mut used = Vec::new();
            for (i, (p, pm, pc)) in reduced.iter().enumerate() {
                if m.entry(*p) != 0 {
                    m.add(pm, 1);
                    c ^= *pc;
                    used.push(pivot_cell[i]);
                }
            }
            match m.first_nonzero() {
                Some((p, _)) => {
                    for (_, pm, pc) in &mut reduced {
                        if pm.entry(p) != 0 {
                            pm.add(&m, 1);
                            *pc ^= c;
                        }
                    }
                    reduced.push((p, m, c));
                    pivot_cell.push(g);
                }
                None if c => {
                    inconsistent += 1;
                    self.stuck_cells.push(g);
                    self.stuck_cells.extend(used);
                }
                None => {}
            }
        }
        for (p, m, c) in reduced {
            let rest = (m.iter_nonzero()).filter(|&(l, _)| l != p).map(|(l, _)| l);
            pivots.push((p, rest.collect(), c));
        }
        (pivots, inconsistent)
    }

    /// $\Theta g$, computed once.
    fn theta_of(&mut self, g: Gen) -> Arc<[(PackedXi, Gen)]> {
        if let Some(t) = self.theta_memo.get(&g) {
            return Arc::clone(t);
        }
        let t: Arc<[(PackedXi, Gen)]> = self.theta.theta(g).into();
        self.theta_memo.insert(g, Arc::clone(&t));
        t
    }

    /// For each cell, the terms $P(R) y$ of $\Theta g$ it is the $y$ of, for $g$ among `cells`
    /// (not Koszul).
    fn users(&mut self, cells: &[Gen]) -> FxHashMap<Gen, Vec<(Gen, PackedXi)>> {
        let mut users: FxHashMap<Gen, Vec<(Gen, PackedXi)>> = FxHashMap::default();
        for &g in cells.iter().filter(|g| g.0 != 0) {
            for &(r, y) in self.theta_of(g).iter() {
                users.entry(y).or_default().push((g, r));
            }
        }
        users
    }

    /// The change one level up forced by the change `low` of $\psi$, as a combination of the
    /// rows of the reduction of [`Self::class_of`] on each cell of `users`: a preimage under
    /// $\bar d$ and the classes of $\Gamma$ left over. Linear in `low`, so a sum of changes is
    /// forced up by the sum, which is a change of $\psi$ exactly when its classes cancel.
    fn forced(
        &mut self,
        users: &FxHashMap<Gen, Vec<(Gen, PackedXi)>>,
        low: &Change,
    ) -> Option<Change> {
        let mut rhs: FxHashMap<Gen, FpVector> = FxHashMap::default();
        for (y, v) in low {
            let Some(us) = users.get(y) else {
                continue;
            };
            for &(g, r) in us {
                let (s, t) = (level(&g), gen_degree(&g));
                let c = self.milnor.labels[&r];
                let mut out = match rhs.remove(&g) {
                    Some(w) => w,
                    None => FpVector::new(TWO, self.space(Over::B, s - 1, t).dim),
                };
                self.multiply(Over::B, s - 1, gen_degree(y), c, v, &mut out);
                rhs.insert(g, out);
            }
        }
        let mut out = Vec::new();
        for (g, rhs) in rhs {
            if rhs.is_zero() {
                continue;
            }
            let (s, t) = (level(&g), gen_degree(&g));
            self.class_of(s - 1, t, &rhs)?;
            out.push((g, self.classes[&(s - 1, t)].0.solve(&rhs)?));
        }
        out.sort_unstable_by_key(|x| x.0);
        Some(out)
    }

    /// The sum of the forced changes `parts` (from [`Self::forced`]) as a change of $\psi$, or
    /// `None` if their classes do not cancel.
    fn forced_sum(&mut self, parts: &[&Change]) -> Option<Change> {
        let mut sum: FxHashMap<Gen, FpVector> = FxHashMap::default();
        for part in parts {
            for (g, v) in part.iter() {
                match sum.get_mut(g) {
                    Some(w) => w.add(v, 1),
                    None => {
                        sum.insert(*g, v.clone());
                    }
                }
            }
        }
        let mut out = Vec::new();
        for (g, v) in sum {
            let n = self.space(Over::B, level(&g), gen_degree(&g)).dim;
            if v.iter_nonzero().any(|(l, _)| l >= n) {
                return None;
            }
            if v.is_zero() {
                continue;
            }
            let mut w = FpVector::new(TWO, n);
            for (l, _) in v.iter_nonzero() {
                w.add_basis_element(l, 1);
            }
            out.push((g, w));
        }
        out.sort_unstable_by_key(|x| x.0);
        Some(out)
    }

    /// Cancels the classes in $\Gamma$ of $\psi(\Theta g)$ for the `cells` of level `s`.
    ///
    /// The changes of $\psi$ that keep it a chain map below level `s` are the cycles
    /// $\iota(\gamma)$ added on the cells `below`, of level `s - 1` (not on the Koszul cells,
    /// where $\psi$ is given), and the choices left free on lower levels, each with the change it
    /// forces up to level `s - 1`. The classes are linear in both. Of the changes the equations
    /// leave free, those that move a cell of level `s` are carried to the next level; the others
    /// can no longer move a class.
    fn correct(&mut self, s: i32, cells: &[Gen], below: &[Gen]) {
        let carried = std::mem::take(&mut self.carried);
        let mut unknowns: Vec<(Gen, QMono)> = Vec::new();
        for &c in below.iter().filter(|c| c.0 != 0) {
            for &k in self.koszul_cells(s - 1, gen_degree(&c)).iter() {
                unknowns.push((c, k));
            }
        }
        let u = unknowns.len();
        // each column: its change on level s - 1, and on every level
        let mut tops: Vec<Arc<Change>> = (unknowns.iter())
            .map(|&(c, k)| Arc::new(vec![(c, self.iota(k))]))
            .collect();
        let mut wholes: Vec<Arc<[Arc<Change>]>> =
            tops.iter().map(|t| Arc::from([Arc::clone(t)])).collect();
        let mut ages = vec![0; u];
        for Carried { whole, top, age } in carried {
            tops.push(top);
            wholes.push(whole);
            ages.push(age);
        }
        // what each carried change forces on the cells of level s, which gives its equations
        let users = self.users(cells);
        let begin = std::time::Instant::now();
        let carried_parts: Vec<Change> = (tops[u..].iter())
            .map(|top| {
                self.forced(&users, top)
                    .expect("a change of psi by a chain map")
            })
            .collect();
        self.seconds[2] += begin.elapsed().as_secs_f64();
        let begin = std::time::Instant::now();
        let (pivots, inconsistent) = self.solve_level(s, cells, &unknowns, &carried_parts);
        self.seconds[3] += begin.elapsed().as_secs_f64();
        self.stuck |= inconsistent > 0;
        if inconsistent > 0 && !self.carrying {
            return;
        }
        if inconsistent > 0 {
            eprintln!(
                "level {s}: {inconsistent} classes left with {u} cycles and {} choices carried",
                tops.len() - u
            );
        }
        // the free unknowns: zero, or with `random` set, pseudo-random bits for the cycles
        let is_pivot: FxHashSet<usize> = pivots.iter().map(|x| x.0).collect();
        let mut free = vec![false; tops.len()];
        if self.random != 0 {
            for (f, bit) in free.iter_mut().enumerate().take(u) {
                if !is_pivot.contains(&f) {
                    self.random ^= self.random << 13;
                    self.random ^= self.random >> 7;
                    self.random ^= self.random << 17;
                    *bit = self.random & 1 == 1;
                }
            }
        }
        let mut values: Vec<usize> = (0..tops.len()).filter(|&f| free[f]).collect();
        for (p, m, c) in &pivots {
            let moved = m.iter().filter(|&&f| free[f]).count() % 2 == 1;
            if *c ^ moved {
                values.push(*p);
            }
        }
        for &i in &values {
            if i < u {
                self.corrections += 1;
            } else {
                self.carried_used += 1;
            }
            for part in wholes[i].iter() {
                for (y, v) in part.iter() {
                    self.add_psi(*y, v);
                }
            }
        }
        // the free changes, each a free column with the pivots it moves, carried if they move
        // a cell of level s
        if !self.carrying {
            return;
        }
        let mut counts = [0usize; 5];
        // the pivots each free column moves
        let mut moving: Vec<Vec<usize>> = vec![Vec::new(); tops.len()];
        for (p, m, _) in &pivots {
            for &f in m {
                moving[f].push(*p);
            }
        }
        // each column forced up once, the changes carried being sums of columns
        let mut parts: Vec<Option<Change>> = vec![None; u];
        parts.extend(carried_parts.into_iter().map(Some));
        for f in (0..tops.len()).filter(|f| !is_pivot.contains(f)) {
            counts[0] += 1;
            if f < u
                && self
                    .allowed
                    .as_ref()
                    .is_some_and(|a| !a.contains(&unknowns[f].0))
            {
                continue;
            }
            let columns: Vec<usize> = std::iter::once(f)
                .chain(moving[f].iter().copied())
                .collect();
            let age = columns.iter().map(|&i| ages[i]).max().unwrap_or(0) + 1;
            if age > self.reach {
                counts[1] += 1;
                continue;
            }
            let begin = std::time::Instant::now();
            let mut failed = false;
            for &i in &columns {
                if parts[i].is_none() {
                    match self.forced(&users, &tops[i]) {
                        Some(p) => parts[i] = Some(p),
                        None => failed = true,
                    }
                }
            }
            let up = if failed {
                None
            } else {
                let ps: Vec<&Change> = (columns.iter())
                    .map(|&i| parts[i].as_ref().expect("forced above"))
                    .collect();
                self.forced_sum(&ps)
            };
            self.seconds[2] += begin.elapsed().as_secs_f64();
            let Some(up) = up else {
                counts[2] += 1;
                continue;
            };
            if up.is_empty() {
                counts[3] += 1;
                continue;
            }
            counts[4] += 1;
            let up = Arc::new(up);
            let mut whole: Vec<Arc<Change>> = (columns.iter())
                .flat_map(|&i| wholes[i].iter().cloned())
                .collect();
            whole.push(Arc::clone(&up));
            self.carried.push(Carried {
                whole: whole.into(),
                top: up,
                age,
            });
        }
        eprintln!(
            "level {s} carrying: {} free, {} too old, {} not lifted, {} moving nothing, {} carried",
            counts[0], counts[1], counts[2], counts[3], counts[4]
        );
    }

    /// $\Theta^2 g$, as the terms $P(R) y$ with odd coefficient.
    pub fn theta_squared(&mut self, g: Gen) -> Vec<(usize, i32, Gen)> {
        let mut terms: Vec<(usize, i32, Gen)> = Vec::new();
        for &(r, y) in self.theta_of(g).iter() {
            let c = self.milnor.labels[&r];
            for &(r2, y2) in self.theta_of(y).iter() {
                let c2 = self.milnor.labels[&r2];
                for &l in self.milnor.product(c, c2).iter() {
                    terms.push((l, c.0 + c2.0, y2));
                }
            }
        }
        terms.sort_unstable();
        let mut out = Vec::new();
        for run in terms.chunk_by(|a, b| a == b) {
            if run.len() % 2 == 1 {
                out.push(run[0]);
            }
        }
        out
    }

    /// The constant terms of $\psi(g)$: the generators $z$ of $F$ with $1 \cdot z$ in it.
    pub fn constants(&mut self, g: Gen) -> Vec<(i32, u32)> {
        let (s, t) = (level(&g), gen_degree(&g));
        let v = self.psi[&g].clone();
        let space = self.space(Over::B, s, t);
        let mut out: Vec<(i32, u32)> = (space.blocks.iter())
            .filter(|(_, x)| x.1 == 0 && v.entry(x.0) != 0)
            .map(|(&z, _)| z)
            .collect();
        out.sort_unstable();
        out
    }
}

/// Every cell $x \otimes \gamma_K$ of stem at most `max_n` and level at most `max_s`, $x$ a
/// generator of `f`.
pub fn cells_through<F: Backbone>(f: &F, max_n: i32, max_s: i32) -> Vec<Gen> {
    let mut out = Vec::new();
    for a in 0..=max_s {
        // 2t - a <= max_n for the cell x (x) 1, and gamma_K adds at least as much degree as level
        for t in a..=(max_n + a) / 2 {
            for i in 0..f.num_gens(a, t) as u32 {
                for l in 0..=max_s - a {
                    for d in l..=max_n + a + l - 2 * t {
                        for &k in TauOne::<F, dyn ThetaSource>::koszul(l, d).iter() {
                            out.push((a, (t, i), k));
                        }
                    }
                }
            }
        }
    }
    out
}

/// Packs an exponent sequence $R$ as [`ThetaSource::theta`] gives it.
pub fn pack_exponents(r: &[u32]) -> PackedXi {
    pack(r)
}

/// The exponent sequence $R$ packed by [`pack_exponents`], trimmed.
pub fn unpack_exponents(r: PackedXi) -> Vec<u32> {
    unpack(r)
}
