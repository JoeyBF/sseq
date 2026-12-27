//! The comparison at $\tau = 1$ of the tensored resolution with the classical one, over $B = A/\!/E$.

use algebra::{Algebra, MilnorAlgebra};
use fp::{prime::TWO, vector::FpVector};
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
    products: FxHashMap<(i32, usize, i32, usize), Vec<usize>>,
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
    fn product(&mut self, (dr, i): (i32, usize), (ds, j): (i32, usize)) -> &[usize] {
        let algebra = &self.algebra;
        self.products.entry((dr, i, ds, j)).or_insert_with(|| {
            let mut v = FpVector::new(TWO, algebra.dimension(dr + ds));
            algebra.multiply_basis_elements(v.as_slice_mut(), 1, dr, i, ds, j);
            v.iter_nonzero().map(|(l, _)| l).collect()
        })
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

/// The basis of $(X \otimes F_s)_t$: where each generator's block starts and its degree in $X$.
struct Space {
    blocks: FxHashMap<(i32, u32), (usize, i32)>,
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
    spaces: FxHashMap<(Over, i32, i32), Space>,
    /// The differential of $X \otimes F_s \to X \otimes F_{s-1}$ in degree $t$, reduced.
    sections: FxHashMap<(Over, i32, i32), Reduction>,
    phi: FxHashMap<QMono, FpVector>,
    /// $\psi$ on the cells found, on the basis of [`Space`] at (level, degree).
    pub psi: FxHashMap<Gen, FpVector>,
    /// The number of cycles added to cancel classes, and of classes left.
    pub corrections: usize,
    pub left: usize,
}

impl<'a, F: Backbone, T: ThetaSource + ?Sized> TauOne<'a, F, T> {
    /// For cells of degree at most `max_t`.
    pub fn new(f: &'a F, theta: &'a T, max_t: i32) -> Self {
        Self {
            f,
            theta,
            milnor: Milnor::new(max_t),
            spaces: FxHashMap::default(),
            sections: FxHashMap::default(),
            phi: FxHashMap::default(),
            psi: FxHashMap::default(),
            corrections: 0,
            left: 0,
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
    fn space(&mut self, over: Over, s: i32, t: i32) -> &Space {
        let (f, milnor) = (self.f, &self.milnor);
        self.spaces.entry((over, s, t)).or_insert_with(|| {
            let mut blocks = FxHashMap::default();
            let mut dim = 0;
            if s >= 0 {
                for tz in 0..=t {
                    let Some(d) = Self::coefficient_degree(over, t, tz) else {
                        continue;
                    };
                    for z in 0..f.num_gens(s, tz) as u32 {
                        blocks.insert((tz, z), (dim, d));
                        dim += milnor.dim(d);
                    }
                }
            }
            Space { blocks, dim }
        })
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
        let terms: Vec<((i32, u32), i32, usize)> = {
            let space = self.space(over, s, t);
            let mut by_start: Vec<(&(i32, u32), &(usize, i32))> = space.blocks.iter().collect();
            by_start.sort_unstable_by_key(|x| x.1.0);
            let mut terms = Vec::new();
            for (l, _) in v.iter_nonzero() {
                let at = by_start.partition_point(|x| x.1.0 <= l) - 1;
                let (&z, &(start, d)) = by_start[at];
                terms.push((z, d, l - start));
            }
            terms
        };
        for (z, d, j) in terms {
            let start = self.space(over, s, tt).blocks[&z].0;
            let product: Vec<usize> = self.milnor.product((dr, i), (d, j)).to_vec();
            for l in product {
                out.add_basis_element(start + l, 1);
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
            let product: Vec<usize> = self.milnor.product((dr, i), (dc, c)).to_vec();
            for l in product {
                out.add_basis_element(start + l, 1);
            }
        }
        out
    }

    /// The reduced differential into $(X \otimes F_{s-1})_t$, its rows tagged by the basis of
    /// $(X \otimes F_s)_t$, and after them the `extra` rows.
    fn reduction(&mut self, over: Over, s: i32, t: i32, extra: &[FpVector]) -> Reduction {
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
        let (s, t) = (level(&g), gen_degree(&g));
        let mut rhs = FpVector::new(TWO, self.space(Over::B, s - 1, t).dim);
        for (r, y) in self.theta.theta(g) {
            let c = self.milnor.labels[&r];
            let v = self.psi[&y].clone();
            self.multiply(Over::B, s - 1, gen_degree(&y), c, &v, &mut rhs);
        }
        rhs
    }

    /// Lifts $\psi$ on the closure of `seeds` under $\Theta$.
    pub fn extend(&mut self, seeds: &[Gen]) {
        let mut need: FxHashSet<Gen> = FxHashSet::default();
        let mut stack: Vec<Gen> = seeds.to_vec();
        while let Some(g) = stack.pop() {
            if need.insert(g) {
                stack.extend(self.theta.theta(g).into_iter().map(|x| x.1));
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
        for s in 0..by_level.len() {
            for &g in &by_level[s] {
                if g.0 == 0 || s == 0 {
                    let v = if g.0 == 0 {
                        self.iota(g.2)
                    } else {
                        FpVector::new(TWO, self.space(Over::B, 0, gen_degree(&g)).dim)
                    };
                    self.psi.insert(g, v);
                }
            }
            if s == 0 {
                continue;
            }
            let cells: Vec<Gen> = by_level[s].iter().copied().filter(|g| g.0 != 0).collect();
            if cells.is_empty() {
                continue;
            }
            self.correct(s as i32, &cells, &by_level[s - 1]);
            for &g in &cells {
                let rhs = self.psi_theta(g);
                let t = gen_degree(&g);
                let lifted = self.lift(Over::B, s as i32, t, &rhs);
                let v = lifted.unwrap_or_else(|| {
                    self.left += 1;
                    FpVector::new(TWO, self.space(Over::B, s as i32, t).dim + 0)
                });
                let n = self.space(Over::B, s as i32, t).dim;
                let mut out = FpVector::new(TWO, n);
                for (l, _) in v.iter_nonzero().filter(|&(l, _)| l < n) {
                    out.add_basis_element(l, 1);
                }
                self.psi.insert(g, out);
            }
        }
    }

    /// Cancels the classes in $\Gamma$ of $\psi(\Theta g)$ for the `cells` of level `s` by adding
    /// $\iota(\gamma)$ to $\psi$ on the cells `below`, of level `s - 1` (but not on the Koszul
    /// cells, where $\psi$ is given).
    fn correct(&mut self, s: i32, cells: &[Gen], below: &[Gen]) {
        // the unknowns: a Koszul class to add on each cell below
        let mut unknowns: Vec<(Gen, QMono)> = Vec::new();
        for &c in below.iter().filter(|c| c.0 != 0) {
            for k in Self::koszul(s - 1, gen_degree(&c)) {
                unknowns.push((c, k));
            }
        }
        if unknowns.is_empty() {
            return;
        }
        let index: FxHashMap<(Gen, QMono), usize> =
            unknowns.iter().enumerate().map(|(i, &x)| (x, i)).collect();
        // the class of a cycle of (B (x) F_{s-1})_t in Gamma, by the Koszul monomials there
        let mut classes: FxHashMap<i32, (Reduction, Vec<QMono>, usize)> = FxHashMap::default();
        let mut class_of = |this: &mut Self, t: i32, v: &FpVector| -> Vec<QMono> {
            if !classes.contains_key(&t) {
                let ks = Self::koszul(s - 1, t);
                let extra: Vec<FpVector> = ks.iter().map(|&k| this.iota(k)).collect();
                let n = this.space(Over::B, s, t).dim;
                let red = this.reduction(Over::B, s, t, &extra);
                classes.insert(t, (red, ks, n));
            }
            let (red, ks, n) = &classes[&t];
            let c = red
                .solve(v)
                .expect("a cycle of B (x) F, whose homology is Gamma");
            c.iter_nonzero()
                .filter(|&(l, _)| l >= *n)
                .map(|(l, _)| ks[l - n])
                .collect()
        };
        let mut rows: Vec<(FpVector, bool)> = Vec::new();
        for &g in cells {
            let t = gen_degree(&g);
            let rhs = self.psi_theta(g);
            let mut eq: FxHashMap<QMono, (FpVector, bool)> = FxHashMap::default();
            let fresh = || (FpVector::new(TWO, unknowns.len()), false);
            for k in class_of(self, t, &rhs) {
                eq.entry(k).or_insert_with(fresh).1 ^= true;
            }
            for (r, y) in self.theta.theta(g) {
                if y.0 == 0 || level(&y) != s - 1 {
                    continue;
                }
                let c = self.milnor.labels[&r];
                for k in Self::koszul(s - 1, gen_degree(&y)) {
                    let Some(&u) = index.get(&(y, k)) else {
                        continue;
                    };
                    let iota = self.iota(k);
                    let mut moved = FpVector::new(TWO, self.space(Over::B, s - 1, t).dim);
                    self.multiply(Over::B, s - 1, gen_degree(&y), c, &iota, &mut moved);
                    for k2 in class_of(self, t, &moved) {
                        eq.entry(k2).or_insert_with(fresh).0.add_basis_element(u, 1);
                    }
                }
            }
            rows.extend(eq.into_values());
        }
        // solve: the rows reduced, then back substitution with the free unknowns zero
        let mut pivots: Vec<(usize, FpVector, bool)> = Vec::new();
        for (mut m, mut c) in rows {
            for (p, pm, pc) in &pivots {
                if m.entry(*p) != 0 {
                    m.add(pm, 1);
                    c ^= *pc;
                }
            }
            match m.first_nonzero() {
                Some((p, _)) => {
                    for (_, pm, pc) in &mut pivots {
                        if pm.entry(p) != 0 {
                            pm.add(&m, 1);
                            *pc ^= c;
                        }
                    }
                    pivots.push((p, m, c));
                }
                None => self.left += usize::from(c),
            }
        }
        for (p, _, c) in pivots {
            if c {
                let (cell, k) = unknowns[p];
                let iota = self.iota(k);
                self.psi.get_mut(&cell).expect("psi below").add(&iota, 1);
                self.corrections += 1;
            }
        }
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

/// Packs an exponent sequence $R$ as [`ThetaSource::theta`] gives it.
pub fn pack_exponents(r: &[u32]) -> PackedXi {
    pack(r)
}
