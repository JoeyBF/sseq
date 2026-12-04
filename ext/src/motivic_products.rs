//! Products in $\mathrm{Ext}_{A_\mathbb{C}}$ by chain maps on the lifted resolution.

use std::sync::Arc;

use algebra::{
    MotivicMilnorAlgebra,
    motivic::milnor::{Bigraded, multiply_closed},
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
        }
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
    /// and weight `w`, through $G_{\mathrm{depth}}$, on generators of degree at most
    /// `t + extra` and stem at most `max_stem`.
    ///
    /// $f\colon \tilde K \to B(A_\mathbb{C})$ lifts the cocycle along the contracting homotopy
    /// of the normalized bar resolution and $g\colon B(A_\mathbb{C}) \to \tilde K$ along
    /// [`Self::homotopy`], so $G_i(z) = s\bigl(\sum \theta\, G_{i-1}(z')\bigr)$ over the terms
    /// $\theta z'$ of $D z$ with $\theta$ of positive degree. Each such step lowers the degree
    /// by at least one and the level by one, so $G$ on a generator reads only generators of no
    /// larger stem: a product in stem at most [`Self::max_stem`] is computed inside the box.
    pub fn lift_cocycle(
        &self,
        rep: &[u32],
        (s, t, w): (i32, i32, i32),
        depth: i32,
        extra: i32,
        max_stem: i32,
    ) -> ChainMap {
        let deg = &self.lift.deg;
        let mut levels: Vec<FxHashMap<u32, Vec<Cell>>> = vec![
            rep.iter()
                .filter(|&&z| deg[z as usize] == t)
                .map(|&z| (z, vec![(self.unit, 0)]))
                .collect(),
        ];
        for i in 1..=depth {
            let prev = &levels[i as usize - 1];
            let cells: Vec<u32> = self.cells_to(s + i, t, t + extra, max_stem).collect();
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

    /// Checks $D G_i = G_{i-1} D$ on the generators of `g` whose $D$ lands where $G$ is known
    /// (stem below [`Self::max_stem`]); returns the generators checked and those that fail.
    pub fn check_chain_map(&self, g: &ChainMap) -> (usize, usize) {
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
                if deg[z as usize] - self.level[z as usize] >= self.max_stem {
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
    /// The module generators that are algebra generators, in order of $(t, s, w)$.
    pub indecomposables: Vec<u32>,
    /// Every product $a \cdot m$ with $a$ or $m$ indecomposable, each unordered pair once.
    pub products: Vec<Product>,
    /// The chain maps lifted and the generators they were lifted over.
    pub lifts: usize,
    pub lifted_cells: usize,
}

impl Ring {
    /// Computes the ring, by $t$: the generators of one $t$ are classified against the products
    /// landing there, then each is lifted once and multiplied by the generators of no larger
    /// $t$, so that one factor of each product is indecomposable.
    pub fn new(
        k: &Ktilde,
        ext: &crate::motivic_sphere::TauExt,
        max_n: i32,
        max_s: i32,
        mut progress: impl FnMut(i32, usize, usize),
    ) -> Self {
        let classes = &ext.classes;
        let mut order: Vec<u32> = (0..classes.len() as u32)
            .filter(|&i| {
                let c = &classes[i as usize];
                c.h >= 1 && c.n() <= max_n && c.h <= max_s
            })
            .collect();
        order.sort_by_key(|&i| {
            let c = &classes[i as usize];
            (c.t, c.h, c.w, i)
        });
        let rank: FxHashMap<u32, usize> = order.iter().enumerate().map(|(r, &i)| (i, r)).collect();
        let mut indecomposable: FxHashSet<u32> = FxHashSet::default();
        let mut indecomposables = Vec::new();
        // The τ^0 parts of the products landing in each tridegree.
        let mut landing: FxHashMap<(i32, i32, i32), Vec<Vec<u32>>> = FxHashMap::default();
        let mut products: Vec<Product> = Vec::new();
        let (mut lifts, mut lifted_cells) = (0, 0);
        let mut start = 0;
        while start < order.len() {
            let t = classes[order[start] as usize].t;
            let end = start
                + order[start..]
                    .iter()
                    .take_while(|&&i| classes[i as usize].t == t)
                    .count();
            // Classify the generators of degree t.
            let mut by_tri: FxHashMap<(i32, i32), Vec<u32>> = FxHashMap::default();
            for &i in &order[start..end] {
                let c = &classes[i as usize];
                by_tri.entry((c.h, c.w)).or_default().push(i);
            }
            let mut tris: Vec<_> = by_tri.into_iter().collect();
            tris.sort();
            for ((s, w), gens) in tris {
                let mut pivots: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
                for row in landing.remove(&(s, t, w)).unwrap_or_default() {
                    let mut row = row;
                    row.sort_unstable_by_key(|&g| rank[&g]);
                    loop {
                        let Some(&top) = row.last() else { break };
                        match pivots.get(&top) {
                            Some(p) => {
                                let mut merged: Vec<u32> = row.iter().chain(p).copied().collect();
                                merged.sort_unstable_by_key(|&g| rank[&g]);
                                let mut out: Vec<u32> = Vec::new();
                                for g in merged {
                                    if out.last() == Some(&g) {
                                        out.pop();
                                    } else {
                                        out.push(g);
                                    }
                                }
                                row = out;
                            }
                            None => {
                                pivots.insert(top, row);
                                break;
                            }
                        }
                    }
                }
                for g in gens {
                    if !pivots.contains_key(&g) {
                        indecomposable.insert(g);
                        indecomposables.push(g);
                    }
                }
            }
            // Lift each generator of degree t and multiply.
            for &x in &order[start..end] {
                let cx = &classes[x as usize];
                let partners: Vec<u32> = order[..end]
                    .iter()
                    .copied()
                    .filter(|&y| {
                        let cy = &classes[y as usize];
                        rank[&y] <= rank[&x]
                            && cx.n() + cy.n() <= max_n
                            && cx.h + cy.h <= max_s
                            && (indecomposable.contains(&x) || indecomposable.contains(&y))
                    })
                    .collect();
                if partners.is_empty() {
                    continue;
                }
                let depth = partners
                    .iter()
                    .map(|&y| classes[y as usize].h)
                    .max()
                    .unwrap();
                let extra = partners
                    .iter()
                    .map(|&y| classes[y as usize].t)
                    .max()
                    .unwrap();
                let reach = partners
                    .iter()
                    .map(|&y| classes[y as usize].n())
                    .max()
                    .unwrap();
                let g = k.lift_cocycle(&cx.rep, (cx.h, cx.t, cx.w), depth, extra, cx.n() + reach);
                lifts += 1;
                lifted_cells += g.levels.iter().map(FxHashMap::len).sum::<usize>();
                let results: Vec<(u32, Vec<(u32, u32)>)> = partners
                    .as_slice()
                    .into_maybe_par_iter()
                    .map(|&y| {
                        let cy = &classes[y as usize];
                        let cells = k.product(&g, &cy.rep, cy.h, cy.t);
                        let v = ext
                            .classify(&cells, cx.w + cy.w)
                            .unwrap_or_else(|| panic!("{x} * {y}: the product is not a cocycle"));
                        (y, v)
                    })
                    .collect();
                for (y, v) in results {
                    let cy = &classes[y as usize];
                    let row: Vec<u32> = v
                        .iter()
                        .filter(|&&(_, p)| p == 0)
                        .map(|&(g, _)| g)
                        .collect();
                    if !row.is_empty() {
                        landing
                            .entry((cx.h + cy.h, cx.t + cy.t, cx.w + cy.w))
                            .or_default()
                            .push(row);
                    }
                    products.push((x, y, v));
                }
            }
            progress(t, indecomposables.len(), products.len());
            start = end;
        }
        Self {
            indecomposables,
            products,
            lifts,
            lifted_cells,
        }
    }
}
