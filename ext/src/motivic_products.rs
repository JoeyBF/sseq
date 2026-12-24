//! Products in $\mathrm{Ext}_{A_\mathbb{C}}$ by chain maps on the lifted resolution.

use std::sync::Arc;

use algebra::{
    MotivicMilnorAlgebra,
    milnor_algebra::PPart,
    motivic::milnor::{Bigraded, Dual, Monomial, multiply_closed},
};
use dashmap::DashMap;
use maybe_rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    koszul_lift::{LeanLift, gen_weight},
    motivic_sphere::{gen_h, xor_sorted},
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
    memo: DashMap<u64, Arc<[u32]>>,
}

impl AcMul {
    /// The algebra through degree `max_t`.
    pub fn new(max_t: i32) -> Self {
        let engine = MotivicMilnorAlgebra::new();
        engine.compute_basis(max_t);
        Self {
            engine,
            memo: DashMap::default(),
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

    /// The index in degree $2^j$ of $Q_0$ for `j` zero and of $P^{2^{j-1}}$ otherwise, the dual of
    /// the primitive that $h_j$ is the class of.
    fn dual_of_h(&self, j: u32) -> u32 {
        let x = match j {
            0 => Monomial::new(1, PPart::default()),
            _ => Monomial::from_paper(0, &[0, 1 << (j - 1)]).expect("exponent out of range"),
        };
        self.engine.index_of(1 << j, &Dual(x)).expect("no dual") as u32
    }

    /// The basis elements in $a \cdot b$, the Milnor algebra's order.
    pub fn mul(&self, d1: i32, i1: u32, d2: i32, i2: u32) -> Arc<[u32]> {
        if d1 == 0 {
            return Arc::from([i2]);
        }
        if d2 == 0 {
            return Arc::from([i1]);
        }
        let key = (d1 as u64) << 48 | (i1 as u64) << 32 | (d2 as u64) << 16 | i2 as u64;
        if let Some(v) = self.memo.get(&key) {
            return Arc::clone(&v);
        }
        let (x, y) = (
            *self.engine.basis_element(d2, i2 as usize),
            *self.engine.basis_element(d1, i1 as usize),
        );
        let v: Arc<[u32]> = multiply_closed(x, y)
            .into_iter()
            .map(|z| {
                self.engine
                    .index_of(d1 + d2, &z)
                    .expect("product landed outside the basis") as u32
            })
            .collect();
        self.memo.insert(key, Arc::clone(&v));
        v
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

/// The lifted resolution $\tilde K$ as a complex of free $A_\mathbb{C}$-modules, with a
/// contracting homotopy computed per $(h, d)$ when asked for.
pub struct Ktilde<'a> {
    pub lift: &'a LeanLift,
    pub ac: AcMul,
    /// The weight and the level $a + |K|$ of each generator.
    pub weight: Vec<i32>,
    pub level: Vec<i32>,
    /// The generators of each level, by degree.
    by_level: Vec<Vec<u32>>,
    /// The sign relating the engine's weights to those of the generators.
    sign: i32,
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
        let mut fits = [0usize; 2];
        let mut total = 0;
        for (g, dg) in lift.d.iter().enumerate() {
            for &(g2, c, e) in dg.iter().flatten().chain(&lift.d0[g]) {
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
        }
        let sign = if fits[0] == total {
            1
        } else if fits[1] == total {
            -1
        } else {
            panic!("weights fit neither sign: {fits:?} of {total}")
        };
        Self {
            lift,
            ac,
            weight,
            level,
            by_level,
            sign,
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
            for &(g2, c, e) in self.lift.d[g as usize].iter().flatten() {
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
        self.weight[g as usize] + self.sign * self.ac.weight(d - self.lift.deg[g as usize], b)
    }

    /// The terms of $D g$ as `(g', degree of c, index of c)`, $D_0$ included.
    fn d_of(&self, g: u32) -> impl Iterator<Item = (u32, i32, u32)> + '_ {
        let deg = &self.lift.deg;
        let t = deg[g as usize];
        self.lift.d[g as usize]
            .iter()
            .flatten()
            .chain(&self.lift.d0[g as usize])
            .map(move |&(g2, c, _)| (g2, t - deg[g2 as usize], u32::from(c)))
    }

    /// $D x$ for `x` of degree `d`.
    pub fn apply_d(&self, x: &[Cell], d: i32) -> Vec<Cell> {
        let mut out = Vec::new();
        for &(g, b) in x {
            let bd = d - self.lift.deg[g as usize];
            for (g2, cd, c) in self.d_of(g) {
                for &idx in self.ac.mul(bd, b, cd, c).iter() {
                    out.push((g2, idx));
                }
            }
        }
        normalize(&mut out);
        out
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
        let mut col: Vec<u32> = x
            .iter()
            .map(|c| {
                *block
                    .rows
                    .get(c)
                    .unwrap_or_else(|| panic!("({h}, {d}): {c:?} is not in the image"))
            })
            .collect();
        col.sort_unstable();
        let mut pre: Vec<u32> = Vec::new();
        while let Some(&low) = col.last() {
            let (pc, pp, pw) = block
                .pivots
                .get(&low)
                .unwrap_or_else(|| panic!("({h}, {d}): not a boundary"));
            assert!(*pw <= w, "({h}, {d}): needs a negative power of τ");
            col = xor_sorted(&col, pc);
            pre = xor_sorted(&pre, pp);
        }
        let mut y: Vec<Cell> = pre.iter().map(|&j| block.cols[j as usize]).collect();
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

    /// The chain map $G = g f$ lifting the cocycle with cells `rep` of level `s`, degree `t`
    /// and weight `w`: $G_i$ on generators of stem at most `reach[i]` above that of the cocycle, for
    /// `reach` not increasing.
    ///
    /// $f\colon \tilde K \to B(A_\mathbb{C})$ lifts the cocycle along the contracting homotopy
    /// of the normalized bar resolution and $g\colon B(A_\mathbb{C}) \to \tilde K$ along
    /// [`Self::homotopy`], so $G_i(z) = s\bigl(\sum \theta\, G_{i-1}(z')\bigr)$ over the terms
    /// $\theta z'$ of $D z$ with $\theta$ of positive degree. Each such step lowers the degree
    /// by at least one and the level by one, so $G$ on a generator reads only generators of no
    /// larger stem: a product in stem at most [`Self::max_stem`] is computed inside the box.
    pub fn lift_cocycle(&self, rep: &[u32], (s, t, w): (i32, i32, i32), reach: &[i32]) -> ChainMap {
        let deg = &self.lift.deg;
        let mut levels: Vec<FxHashMap<u32, Vec<Cell>>> = vec![
            rep.iter()
                .filter(|&&z| deg[z as usize] == t)
                .map(|&z| (z, vec![(self.unit, 0)]))
                .collect(),
        ];
        for (i, &reach) in (0..).zip(reach).skip(1) {
            let prev = &levels[i as usize - 1];
            let max_stem = t - s + reach;
            let cells: Vec<u32> = (self.cells_to(s + i, t, t + reach + i, max_stem)).collect();
            let next: FxHashMap<u32, Vec<Cell>> = cells
                .as_slice()
                .into_maybe_par_iter()
                .filter_map(|&z| {
                    let zd = deg[z as usize];
                    let x = self.push_forward(prev, z, t, true);
                    if x.is_empty() {
                        return None;
                    }
                    let y = self.homotopy(i, zd - t, self.weight[z as usize] - w, &x);
                    (!y.is_empty()).then_some((z, y))
                })
                .collect();
            levels.push(next);
        }
        ChainMap {
            degree: (s, t, w),
            levels,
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
        let mut x: Vec<Cell> = Vec::new();
        for (z2, cd, c) in self.d_of(z) {
            if positive && cd == 0 {
                continue;
            }
            let Some(gz) = prev.get(&z2) else { continue };
            let od = deg[z2 as usize] - t;
            for &(g, b) in gz {
                let bd = od - deg[g as usize];
                for &idx in self.ac.mul(cd, c, bd, b).iter() {
                    x.push((g, idx));
                }
            }
        }
        normalize(&mut x);
        x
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
                    .filter(|(z, cd, c)| *cd == d && *c == dual && rep.contains(z))
                    .count()
                    % 2
                    == 1
            })
            .collect();
        out.sort_unstable();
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
}

/// One product of generators of $\mathrm{Ext}_{A_\mathbb{C}}$ as an $\mathbb{F}_2[\tau]$-module:
/// the two factors and the product as `(generator, power of τ)`.
pub type Product = (u32, u32, Vec<(u32, u32)>);

/// The algebra generators and the products of each with every module generator, in stems up
/// to `max_n` and filtrations up to `max_s`.
pub struct Ring {
    /// The module generators that are algebra generators, in the order found.
    pub indecomposables: Vec<u32>,
    /// Every product $a \cdot m$ with $a$ or $m$ indecomposable, each unordered pair once.
    pub products: Vec<Product>,
    /// The chain maps lifted and the generators they were lifted over.
    pub lifts: usize,
    pub lifted_cells: usize,
}

/// An element of the persistence basis $\tau^p g$ of one tridegree: `(generator, p)`.
type Pers = (u32, u32);

/// The stem of $c_0$, the first indecomposable that is not one of the $h_i$ or $\tau$.
const WINDOW: i32 = 8;

/// How a basis monomial was built.
#[derive(Clone, Copy)]
enum Kind {
    /// $\tau m$.
    Tau(usize),
    /// A new algebra generator.
    Gen,
    /// $m \cdot a_k$ with $a_k \leq a_{\mathrm{lo}(m)}$.
    Prod(usize, usize),
}

/// A basis monomial: its tridegree $(n, s, w)$, how it was built, the index of its smallest
/// indecomposable factor ($0$ for $\tau$), and its value in the persistence basis.
struct Mono {
    d: (i32, i32, i32),
    kind: Kind,
    lo: usize,
    value: Vec<Pers>,
}

/// A decided tridegree: its persistence basis, its basis monomials, and the coordinates of each
/// persistence basis vector in the basis monomials, as bits.
#[derive(Default)]
struct Tri {
    col: FxHashMap<Pers, usize>,
    basis: Vec<usize>,
    inv: Vec<Vec<u64>>,
}

/// Lin's method on $\mathrm{Ext}_{A_\mathbb{C}}$ as a trigraded $\mathbb{F}_2$-algebra with
/// $\tau$ its smallest indecomposable, whose products are read off the persistence basis.
struct Lin<'k, 'a> {
    k: &'k Ktilde<'a>,
    ext: &'k crate::motivic_sphere::TauExt,
    max_n: i32,
    max_s: i32,
    /// The generators of each $(n, s)$.
    gens_at: FxHashMap<(i32, i32), Vec<u32>>,
    /// The indecomposables by index, $\tau$ (`None`) first and then by stem, and their basis monomials.
    inds: Vec<Option<u32>>,
    ind_mono: Vec<usize>,
    ind_of: FxHashMap<u32, usize>,
    monos: Vec<Mono>,
    tris: FxHashMap<(i32, i32, i32), Tri>,
    /// $m \cdot a_j$ for $a_j \leq a_{\mathrm{lo}(m)}$, read off the chain map of $m$.
    direct: FxHashMap<(usize, usize), Vec<Pers>>,
    /// The direct products landing in each tridegree, as `(m, j)`.
    landing: FxHashMap<(i32, i32, i32), Vec<(usize, usize)>>,
    memo: FxHashMap<(usize, usize), Vec<Pers>>,
    lifts: usize,
    lifted_cells: usize,
}

/// The sum of two sorted vectors over $\mathbb{F}_2$.
fn xor_pers(a: &[Pers], b: &[Pers]) -> Vec<Pers> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

impl Lin<'_, '_> {
    /// The tridegree of the indecomposable `j`.
    fn ind_d(&self, j: usize) -> (i32, i32, i32) {
        match self.inds[j] {
            None => (0, 0, -1),
            Some(g) => {
                let c = &self.ext.classes[g as usize];
                (c.n(), c.h, c.w)
            }
        }
    }

    /// $\tau v$.
    fn shift(&self, v: &[Pers]) -> Vec<Pers> {
        v.iter()
            .filter(|&&(g, p)| self.ext.classes[g as usize].order.is_none_or(|o| p + 1 < o))
            .map(|&(g, p)| (g, p + 1))
            .collect()
    }

    /// The persistence basis of a tridegree, the multiples of $\tau$ first and then the
    /// generators by decreasing number, the order in which columns become pivots.
    fn cols(&self, (n, s, w): (i32, i32, i32)) -> Vec<Pers> {
        let (mut high, mut low) = (Vec::new(), Vec::new());
        for &g in self.gens_at.get(&(n, s)).into_iter().flatten() {
            let c = &self.ext.classes[g as usize];
            let p = c.w - w;
            if p < 0 || c.order.is_some_and(|o| p as u32 >= o) {
                continue;
            }
            if p == 0 {
                low.push((g, 0));
            } else {
                high.push((g, p as u32));
            }
        }
        high.sort_unstable();
        low.sort_unstable_by(|a, b| b.cmp(a));
        high.extend(low);
        high
    }

    /// Decides a tridegree once every product landing there is known: the candidates are
    /// $\tau$ times the basis above, then the direct products in order of the indecomposable;
    /// the independent ones are basis monomials, and the persistence basis vectors left over,
    /// all generators, are new indecomposables. Returns the new monomials that are not
    /// multiples of $\tau$.
    fn decide(&mut self, d: (i32, i32, i32)) -> Vec<usize> {
        if self.tris.contains_key(&d) {
            return Vec::new();
        }
        let cols = self.cols(d);
        if cols.is_empty() {
            self.tris.insert(d, Tri::default());
            return Vec::new();
        }
        let up = (d.0, d.1, d.2 + 1);
        let mut fresh = self.decide(up);
        let dim = cols.len();
        let words = dim.div_ceil(64);
        let col: FxHashMap<Pers, usize> = cols.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        let bits = |v: &[Pers]| {
            let mut b = vec![0u64; words];
            for c in v {
                let i = col[c];
                b[i / 64] ^= 1 << (i % 64);
            }
            b
        };
        let mut cands: Vec<(Kind, usize, Vec<Pers>)> = self.tris[&up]
            .basis
            .iter()
            .map(|&m| (Kind::Tau(m), 0, self.shift(&self.monos[m].value)))
            .collect();
        let mut landing = self.landing.remove(&d).unwrap_or_default();
        landing.sort_unstable_by_key(|&(m, j)| (j, m));
        for (m, j) in landing {
            cands.push((Kind::Prod(m, j), j, self.direct[&(m, j)].clone()));
        }
        let mut pivot: Vec<Option<Vec<u64>>> = vec![None; dim];
        let mut rows: Vec<Vec<u64>> = Vec::new();
        let mut basis = Vec::new();
        for (kind, lo, value) in cands {
            let mut v = bits(&value);
            loop {
                let Some(c) = (0..words)
                    .find(|&i| v[i] != 0)
                    .map(|i| i * 64 + v[i].trailing_zeros() as usize)
                else {
                    break;
                };
                match &pivot[c] {
                    Some(p) => v.iter_mut().zip(p).for_each(|(a, b)| *a ^= b),
                    None => {
                        pivot[c] = Some(v);
                        rows.push(bits(&value));
                        self.monos.push(Mono { d, kind, lo, value });
                        basis.push(self.monos.len() - 1);
                        if !matches!(kind, Kind::Tau(_)) {
                            fresh.push(self.monos.len() - 1);
                        }
                        break;
                    }
                }
            }
        }
        for (c, p) in pivot.iter().enumerate() {
            if p.is_some() {
                continue;
            }
            let (g, power) = cols[c];
            assert_eq!(
                power, 0,
                "{d:?}: a multiple of tau is not a multiple of tau"
            );
            let j = self.inds.len();
            self.inds.push(Some(g));
            self.ind_of.insert(g, j);
            rows.push(bits(&[(g, 0)]));
            self.monos.push(Mono {
                d,
                kind: Kind::Gen,
                lo: j,
                value: vec![(g, 0)],
            });
            let m = self.monos.len() - 1;
            self.ind_mono.push(m);
            basis.push(m);
            fresh.push(m);
        }
        // The inverse of the matrix of the basis monomials, by Gauss-Jordan.
        let mut aug: Vec<(Vec<u64>, Vec<u64>)> = rows
            .into_iter()
            .enumerate()
            .map(|(i, r)| {
                let mut e = vec![0u64; words];
                e[i / 64] |= 1 << (i % 64);
                (r, e)
            })
            .collect();
        for c in 0..dim {
            let r = (c..dim)
                .find(|&r| aug[r].0[c / 64] >> (c % 64) & 1 == 1)
                .expect("basis monomials dependent");
            aug.swap(c, r);
            let (pr, pe) = aug[c].clone();
            for (r, (a, e)) in aug.iter_mut().enumerate() {
                if r != c && a[c / 64] >> (c % 64) & 1 == 1 {
                    a.iter_mut().zip(&pr).for_each(|(x, y)| *x ^= y);
                    e.iter_mut().zip(&pe).for_each(|(x, y)| *x ^= y);
                }
            }
        }
        let inv = aug.into_iter().map(|(_, e)| e).collect();
        self.tris.insert(d, Tri { col, basis, inv });
        fresh
    }

    /// The $i$ with $a_j = h_i$, if there is one.
    fn hopf(&self, j: usize) -> Option<u32> {
        let (n, s, _) = self.ind_d(j);
        (s == 1).then(|| (n + 1).trailing_zeros())
    }

    /// The indecomposables $a_j \leq a_{\mathrm{lo}(m)}$ whose products with the monomial `m` are in
    /// range, $\tau$ aside.
    fn partners(&self, m: usize) -> impl Iterator<Item = usize> + '_ {
        let (n, s, _) = self.monos[m].d;
        (1..=self.monos[m].lo).filter(move |&j| {
            let (nj, sj, _) = self.ind_d(j);
            n + nj <= self.max_n && s + sj <= self.max_s
        })
    }

    /// The cells of a cocycle of the monomial `m`.
    fn cocycle(&self, m: usize) -> Vec<u32> {
        (self.monos[m].value.iter()).fold(Vec::new(), |rep, &(g, _)| {
            let mut r = self.ext.classes[g as usize].rep.clone();
            r.sort_unstable();
            xor_sorted(&rep, &r)
        })
    }

    /// The class of the cocycle `cells` of $m \cdot a_j$.
    fn classify(&self, (m, j): (usize, usize), cells: &[u32]) -> Vec<Pers> {
        let w = self.monos[m].d.2 + self.ind_d(j).2;
        let v = self.ext.classify(cells, w);
        let mut v = v.unwrap_or_else(|| panic!("monomial {m} * a_{j}: not a cocycle"));
        v.sort_unstable();
        v
    }

    /// Records the product $m \cdot a_j$ for $a_j \leq a_{\mathrm{lo}(m)}$.
    fn record(&mut self, (m, j): (usize, usize), v: Vec<Pers>) {
        let ((n, s, w), (nj, sj, wj)) = (self.monos[m].d, self.ind_d(j));
        let landing = self.landing.entry((n + nj, s + sj, w + wj)).or_default();
        landing.push((m, j));
        self.direct.insert((m, j), v);
    }

    /// Reads the products of the monomial `m` with each $h_i \leq a_{\mathrm{lo}(m)}$ off the
    /// differential.
    fn read_hopf(&mut self, m: usize) {
        let rep = self.cocycle(m);
        let hopf: Vec<(usize, u32)> = (self.partners(m))
            .filter_map(|j| Some((j, self.hopf(j)?)))
            .collect();
        for (j, i) in hopf {
            let v = self.classify((m, j), &self.k.times_h(i, &rep));
            self.record((m, j), v);
        }
    }

    /// The products of the monomial `m` with the other $a_j \leq a_{\mathrm{lo}(m)}$, read off its
    /// chain map, and the number of generators that is lifted over: at each filtration, those that
    /// the $a_j$ of at least that filtration need.
    fn lift(&self, m: usize) -> Option<(Vec<(usize, Vec<Pers>)>, usize)> {
        let partners: Vec<usize> = (self.partners(m))
            .filter(|&j| self.hopf(j).is_none())
            .collect();
        let depth = partners.iter().map(|&j| self.ind_d(j).1).max()?;
        let reach: Vec<i32> = (0..=depth)
            .map(|i| {
                let past = partners.iter().map(|&j| self.ind_d(j));
                past.filter(|d| d.1 >= i).map(|d| d.0).max().unwrap()
            })
            .collect();
        let (n, s, w) = self.monos[m].d;
        let f = (self.k).lift_cocycle(&self.cocycle(m), (s, n + s, w), &reach);
        let products = (partners.into_iter())
            .map(|j| {
                let c = &self.ext.classes[self.inds[j].unwrap() as usize];
                let cells = self.k.product(&f, &c.rep, c.h, c.t);
                (j, self.classify((m, j), &cells))
            })
            .collect();
        Some((products, f.levels.iter().map(FxHashMap::len).sum()))
    }

    /// Lifts the monomials `ms` and records the products read off them.
    fn lift_all(&mut self, ms: &[usize]) {
        let this = &*self;
        let lifted: Vec<_> = (ms.into_maybe_par_iter())
            .map(|&m| (m, this.lift(m)))
            .collect();
        for (m, lifted) in lifted {
            let Some((products, cells)) = lifted else {
                continue;
            };
            self.lifts += 1;
            self.lifted_cells += cells;
            for (j, v) in products {
                self.record((m, j), v);
            }
        }
    }

    /// $m \cdot a_j$: read off the chain map of $m$ if $a_j \leq a_{\mathrm{lo}(m)}$, otherwise
    /// $(m' a_j) a_k$ for $m = m' a_k$.
    fn mul(&mut self, j: usize, m: usize) -> Vec<Pers> {
        if j == 0 {
            return self.shift(&self.monos[m].value);
        }
        if let Some(v) = self.memo.get(&(m, j)) {
            return v.clone();
        }
        let (kind, lo, d) = (self.monos[m].kind, self.monos[m].lo, self.monos[m].d);
        let v = match kind {
            Kind::Tau(m1) => {
                let v = self.mul(j, m1);
                self.shift(&v)
            }
            _ if j <= lo => self.direct[&(m, j)].clone(),
            Kind::Gen => self.mul(lo, self.ind_mono[j]),
            Kind::Prod(m1, k) => {
                let v = self.mul(j, m1);
                let (n1, s1, w1) = self.monos[m1].d;
                let (nj, sj, wj) = self.ind_d(j);
                let _ = d;
                self.mul_vec(k, (n1 + nj, s1 + sj, w1 + wj), &v)
            }
        };
        self.memo.insert((m, j), v.clone());
        v
    }

    /// $v \cdot a_j$ for $v$ in the persistence basis of `d`.
    fn mul_vec(&mut self, j: usize, d: (i32, i32, i32), v: &[Pers]) -> Vec<Pers> {
        if j == 0 || v.is_empty() {
            return if j == 0 { self.shift(v) } else { Vec::new() };
        }
        self.decide(d);
        let tri = &self.tris[&d];
        let mut coords = vec![0u64; tri.basis.len().div_ceil(64)];
        for c in v {
            let row = &tri.inv[tri.col[c]];
            coords.iter_mut().zip(row).for_each(|(a, b)| *a ^= b);
        }
        let ms: Vec<usize> = (0..tri.basis.len())
            .filter(|&i| coords[i / 64] >> (i % 64) & 1 == 1)
            .map(|i| tri.basis[i])
            .collect();
        let mut out = Vec::new();
        for m in ms {
            let p = self.mul(j, m);
            out = xor_pers(&out, &p);
        }
        out
    }
}

impl Ring {
    /// Computes the ring by Lin's method over $\mathbb{F}_2$ with $\tau$ an indecomposable:
    /// tridegrees are decided in order of the stem, each basis monomial not a multiple of $\tau$ is
    /// lifted over the corner of the indecomposables up to its smallest factor, and every other
    /// product follows by commutativity and associativity. Products with the $h_i$ are read off
    /// the differential, so that the products read off a chain map land [`WINDOW`] stems on at
    /// least, and the monomials of that many stems are lifted together. `progress` gets the last
    /// stem done, the indecomposables and the chain maps so far.
    pub fn new(
        k: &Ktilde,
        ext: &crate::motivic_sphere::TauExt,
        max_n: i32,
        max_s: i32,
        mut progress: impl FnMut(i32, usize, usize),
    ) -> Self {
        let classes = &ext.classes;
        let mut gens_at: FxHashMap<(i32, i32), Vec<u32>> = FxHashMap::default();
        let mut tris: Vec<(i32, i32, i32)> = Vec::new();
        for (i, c) in classes.iter().enumerate() {
            if c.h >= 1 && c.n() <= max_n && c.h <= max_s {
                gens_at.entry((c.n(), c.h)).or_default().push(i as u32);
                tris.push((c.n(), c.h, -c.w));
            }
        }
        tris.sort_unstable();
        tris.dedup();
        let mut lin = Lin {
            k,
            ext,
            max_n,
            max_s,
            gens_at,
            inds: vec![None],
            ind_mono: vec![usize::MAX],
            ind_of: FxHashMap::default(),
            monos: Vec::new(),
            tris: FxHashMap::default(),
            direct: FxHashMap::default(),
            landing: FxHashMap::default(),
            memo: FxHashMap::default(),
            lifts: 0,
            lifted_cells: 0,
        };
        for window in tris.chunk_by(|a, b| a.0 / WINDOW == b.0 / WINDOW) {
            let mut fresh = Vec::new();
            for &(n, s, w) in window {
                for m in lin.decide((n, s, -w)) {
                    let shortest = lin.ind_d(lin.monos[m].lo).0;
                    assert!(shortest >= WINDOW || lin.hopf(lin.monos[m].lo).is_some());
                    lin.read_hopf(m);
                    fresh.push(m);
                }
            }
            lin.lift_all(&fresh);
            progress(window[window.len() - 1].0, lin.inds.len() - 1, lin.lifts);
        }
        // The products of each generator with each indecomposable, each unordered pair once.
        let mut order: Vec<u32> = lin.gens_at.values().flatten().copied().collect();
        order.sort_unstable_by_key(|&g| {
            let c = &classes[g as usize];
            (c.t, c.h, c.w, g)
        });
        let mut products = Vec::new();
        for j in 1..lin.inds.len() {
            let a = lin.inds[j].unwrap();
            let (nj, sj, _) = lin.ind_d(j);
            for &g in &order {
                let c = &classes[g as usize];
                if c.n() + nj > max_n || c.h + sj > max_s {
                    continue;
                }
                if lin.ind_of.get(&g).is_some_and(|&i| i > j) {
                    continue;
                }
                let v = lin.mul_vec(j, (c.n(), c.h, c.w), &[(g, 0)]);
                products.push((a, g, v));
            }
        }
        Self {
            indecomposables: lin.inds[1..].iter().map(|g| g.unwrap()).collect(),
            products,
            lifts: lin.lifts,
            lifted_cells: lin.lifted_cells,
        }
    }
}

#[cfg(test)]
mod tests {
    use algebra::{MilnorAlgebra, module::FDModule};
    use bivec::BiVec;
    use fp::prime::TWO;
    use sseq::coordinates::Bidegree;

    use super::*;
    use crate::{
        chain_complex::{ChainComplex, FiniteChainComplex},
        koszul_lift::{Build, KoszulLift},
        motivic_sphere::TauExt,
        resolution::Resolution,
        tau_lift::Resolved,
    };

    /// The products with the $h_j$ read off the differential are those of chain maps.
    #[test]
    fn hopf_products() {
        const MAX_N: i32 = 18;
        let (box_n, max_h) = (MAX_N + 3, MAX_N + 2);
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
        let k = Ktilde::new(&lean, max_t, box_n - 2);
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
                let f = k.lift_cocycle(&c.rep, (c.h, c.t, c.w), &[h.n(); 2]);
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
    }
}
