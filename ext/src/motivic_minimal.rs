//! The minimal model of $\tilde K$: its unit entries cancelled by the perturbation lemma.

use std::{
    collections::BTreeMap,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
};

use maybe_rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::{
    koszul_lift::LeanLift,
    motivic_products::{Cell, Ktilde},
};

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

/// Flips bit `i` of `v`.
fn flip(v: &mut [u64], i: usize) {
    v[i / 64] ^= 1 << (i % 64);
}

/// Bit `i` of `v`.
fn bit(v: &[u64], i: usize) -> bool {
    v[i / 64] >> (i % 64) & 1 == 1
}

/// `v ^= w`.
fn xor(v: &mut [u64], w: &[u64]) {
    v.iter_mut().zip(w).for_each(|(a, b)| *a ^= b);
}

/// The set bits of `v`.
fn ones(v: &[u64]) -> impl Iterator<Item = usize> + '_ {
    (0..v.len() * 64).filter(|&i| bit(v, i))
}

/// The values of [`Minimal::transfer`] and [`Minimal::target`], by generator of $\tilde K$, each
/// computed once.
struct Memo {
    r: Vec<OnceLock<Arc<[Cell]>>>,
    t: Vec<OnceLock<Arc<[Cell]>>>,
    /// $D_+ g$, kept from the discovery of what $R(g)$ reads to its computation.
    d_plus: Vec<OnceLock<Box<[Cell]>>>,
}

impl Memo {
    /// Nothing computed yet, for `n` generators.
    fn new(n: usize) -> Self {
        let empty = || (0..n).map(|_| OnceLock::new()).collect();
        Self {
            r: empty(),
            t: empty(),
            d_plus: (0..n).map(|_| OnceLock::new()).collect(),
        }
    }
}

/// What the discovery in [`Minimal::schedule`] shares between its tasks.
struct Discovery<'a, 'k> {
    model: &'a Minimal,
    k: &'a Ktilde<'k>,
    memo: &'a Memo,
    seen: &'a [AtomicBool],
    /// By generator reached, those whose $R$ its $R$ reads.
    deps: &'a [OnceLock<Box<[u32]>>],
}

impl<'a> Discovery<'a, '_> {
    /// Whether `g` is seen for the first time.
    fn visit(&self, g: u32) -> bool {
        !self.seen[g as usize].swap(true, Ordering::Relaxed)
    }

    /// Records what $R(g)$ reads, and starts a task on each of those not seen before.
    fn run(&'a self, g: u32, s: &maybe_rayon::Scope<'a>) {
        let ds = self.model.deps(self.k, self.memo, g);
        for &d in &ds {
            if self.visit(d) {
                s.spawn(move |s| self.run(d, s));
            }
        }
        let _ = self.deps[g as usize].set(ds.into());
    }
}

/// What the computation in [`Minimal::schedule`] shares between its tasks.
struct Schedule<'a, 'k> {
    model: &'a Minimal,
    k: &'a Ktilde<'k>,
    memo: &'a Memo,
    /// The readers of generator `g` are `readers[start[g]..start[g + 1]]`.
    start: &'a [u32],
    readers: &'a [u32],
    /// By generator, the number of generators it reads whose $R$ is not computed yet.
    waiting: &'a [AtomicU32],
}

impl<'a> Schedule<'a, '_> {
    /// Computes $R(g)$, then starts every reader it was the last one missing for.
    fn run(&'a self, g: u32, s: &maybe_rayon::Scope<'a>) {
        self.model.transfer(self.k, self.memo, g);
        let range = self.start[g as usize] as usize..self.start[g as usize + 1] as usize;
        for &r in &self.readers[range] {
            if self.waiting[r as usize].fetch_sub(1, Ordering::AcqRel) == 1 {
                s.spawn(move |s| self.run(r, s));
            }
        }
    }
}

/// The minimal model $M$ of $\tilde K$ and the retraction relating them.
///
/// Write $D = D_u + D_+$ with $D_u$ the entries $1 \cdot g'$, which keep degree and weight. On
/// generators $D_u$ is a complex of $\mathbb{F}_2$-vector spaces in blocks of one level, degree and
/// weight; a basis adapted to it gives a deformation retraction $(\iota, p, h)$ onto its homology,
/// extended $A_\mathbb{C}$-linearly. By the perturbation lemma $M$ is free on that homology with
/// $$D_M = p\, D_+ \textstyle\sum_k (h D_+)^k\, \iota,$$
/// a finite sum: each $h D_+$ lowers the degree of the generator or adds a power of $\tau$, and
/// weights are bounded in each degree. $D_M$ has no unit entries, so $M$ is minimal.
pub struct Minimal {
    /// Each generator of $M$ as a cycle of $D_u$ on the generators of $\tilde K$: $\iota$ on it.
    pub iota: Vec<Vec<u32>>,
    /// The level, degree and weight of each generator of $M$.
    pub level: Vec<i32>,
    pub deg: Vec<i32>,
    pub weight: Vec<i32>,
    /// $D_M$ on each generator of $M$, in its degree: terms $(m', b)$ with $b$ a Milnor basis
    /// element, the power of $\tau$ implicit in the weight as for [`Cell`].
    pub d: Vec<Vec<Cell>>,
    /// $p$ on each generator of $\tilde K$, as generators of $M$.
    pub p: Vec<Vec<u32>>,
    /// $h$ on each generator of $\tilde K$, as generators of the level above.
    pub h: Vec<Vec<u32>>,
    /// The unit entries of $D$ on each generator of $\tilde K$.
    pub unit: Vec<Vec<u32>>,
    /// The entries $\tau^e g'$, $e > 0$, of $D$ on each generator of $\tilde K$: what is left of
    /// $D_+$ on cochains.
    pub tau: Vec<Vec<u32>>,
    /// The generators of $\tilde K$ whose $D$ the reduction read.
    pub reached: usize,
    /// A generator of $\tilde K$ in the block of each generator of $M$, distinct for distinct
    /// generators: the free column its cycle is read from.
    pub cell: Vec<u32>,
    /// The largest degree of a coefficient of $D_M$ computed: the terms of higher degree are
    /// dropped, which changes none of lower degree, since degrees add under composition.
    pub max_coefficient: i32,
}

impl Minimal {
    /// The minimal model of `k`, given the constant terms `delta` of its $D$ as `(g, g', e)` for
    /// $\tau^e g'$ in $D g$, with $D_M$ on the generators of stem at most `max_stem` and level at
    /// most `max_level`; $D$ must be complete through stem `max_stem + 1` and level
    /// `max_level + 1`.
    ///
    /// The generators of stem `max_stem + 1` are those $D_M$ lands on; they carry no $D_M$.
    pub fn new(k: &Ktilde, delta: &[(u32, u32, u8)], max_stem: i32, max_level: i32) -> Self {
        Self::truncated(k, delta, max_stem, max_level, i32::MAX)
    }

    /// [`Self::new`] with the terms of $D_M$ of coefficient degree at most `max_coefficient`.
    pub fn truncated(
        k: &Ktilde,
        delta: &[(u32, u32, u8)],
        max_stem: i32,
        max_level: i32,
        max_coefficient: i32,
    ) -> Self {
        let n_gens = k.lift.gens.len();
        let deg = &k.lift.deg;
        let stem = |g: usize| deg[g] - k.level[g];
        let (mut unit, mut tau): (Vec<Vec<u32>>, Vec<Vec<u32>>) =
            (vec![Vec::new(); n_gens], vec![Vec::new(); n_gens]);
        for &(g, j, e) in delta {
            let to: &mut Vec<Vec<u32>> = if e == 0 { &mut unit } else { &mut tau };
            to[g as usize].push(j);
        }
        unit.iter_mut().chain(&mut tau).for_each(normalize);
        // The blocks of D_u: generators by (level, degree, weight), one stem and one level past
        // those of the generators of M, which read the images out of them.
        let mut blocks: BTreeMap<(i32, i32, i32), Vec<u32>> = BTreeMap::new();
        for g in (0..n_gens).filter(|&g| stem(g) <= max_stem + 2 && k.level[g] <= max_level + 1) {
            blocks
                .entry((k.level[g], deg[g], k.weight[g]))
                .or_default()
                .push(g as u32);
        }
        let pos: FxHashMap<u32, u32> = (blocks.values())
            .flat_map(|v| (0..).zip(v).map(|(i, &g)| (g, i)))
            .collect();
        // Column reduction of D_u out of each block: by block, the reduced images (fully
        // reduced, by lowest row) with their preimages, and the kernel vectors by free column.
        // Blocks are in the order of the generators, so a pivot row is the last of its block,
        // one of largest classical filtration `a`: the zig-zags that start from its preimage
        // under h are the shortest of the orders tried.
        struct Reduced {
            pivots: Vec<(usize, Vec<u64>, Vec<u64>)>,
            kernel: Vec<(usize, Vec<u64>)>,
        }
        let reduce = |key: &(i32, i32, i32), gens: &Vec<u32>| -> Reduced {
            let below = blocks.get(&(key.0 - 1, key.1, key.2));
            let rows = below.map_or(0, Vec::len);
            let words = rows.div_ceil(64).max(1);
            let cwords = gens.len().div_ceil(64).max(1);
            let mut by_low: FxHashMap<usize, (Vec<u64>, Vec<u64>)> = FxHashMap::default();
            let mut kernel = Vec::new();
            for (i, &g) in gens.iter().enumerate() {
                let mut col = vec![0u64; words];
                for &j in &unit[g as usize] {
                    if let Some(&r) = pos.get(&j) {
                        flip(&mut col, r as usize);
                    }
                }
                let mut pre = vec![0u64; cwords];
                flip(&mut pre, i);
                loop {
                    let Some(low) = (0..words).rev().find(|&w| col[w] != 0) else {
                        kernel.push((i, pre));
                        break;
                    };
                    let low = 64 * low + col[low].ilog2() as usize;
                    match by_low.get(&low) {
                        Some((c, p)) => {
                            xor(&mut col, c);
                            xor(&mut pre, p);
                        }
                        None => {
                            by_low.insert(low, (col, pre));
                            break;
                        }
                    }
                }
            }
            // Fully reduce, by increasing low: each pivot row is then in one image only.
            let mut lows: Vec<usize> = by_low.keys().copied().collect();
            lows.sort_unstable();
            let mut pivots: Vec<(usize, Vec<u64>, Vec<u64>)> = Vec::new();
            for &low in &lows {
                let (mut c, mut p) = by_low.remove(&low).unwrap();
                for (l, c2, p2) in pivots.iter().rev() {
                    if bit(&c, *l) {
                        xor(&mut c, c2);
                        xor(&mut p, p2);
                    }
                }
                pivots.push((low, c, p));
            }
            Reduced { pivots, kernel }
        };
        let keys: Vec<(i32, i32, i32)> = blocks.keys().copied().collect();
        let reduced: FxHashMap<(i32, i32, i32), Reduced> = keys
            .clone()
            .into_maybe_par_iter()
            .map(|key| (key, reduce(&key, &blocks[&key])))
            .collect();
        // h on each pivot row: its preimage.
        let mut h: Vec<Vec<u32>> = vec![Vec::new(); n_gens];
        for (key, r) in &reduced {
            let gens = &blocks[key];
            let Some(below) = blocks.get(&(key.0 - 1, key.1, key.2)) else {
                continue;
            };
            for (low, _, pre) in &r.pivots {
                h[below[*low] as usize] = ones(pre).map(|i| gens[i]).collect();
            }
        }
        // The homology: the kernel modulo the images from the block above, in the coordinates
        // of the free columns; p on each generator through those coordinates. By block: the
        // cycles of its generators of M with the cell naming each, and p on each of its
        // generators of K as positions in that list.
        let homology = |key: &(i32, i32, i32)| -> (Vec<(Vec<u32>, u32)>, Vec<(u32, Vec<u32>)>) {
            let gens = &blocks[key];
            let r = &reduced[key];
            let free: Vec<usize> = r.kernel.iter().map(|(i, _)| *i).collect();
            let free_at: FxHashMap<usize, usize> =
                free.iter().enumerate().map(|(a, &i)| (i, a)).collect();
            let fwords = free.len().div_ceil(64).max(1);
            let to_free = |v: &[u64]| {
                let mut out = vec![0u64; fwords];
                for i in ones(v) {
                    if let Some(&a) = free_at.get(&i) {
                        flip(&mut out, a);
                    }
                }
                out
            };
            // Images from above in free coordinates, fully reduced by lowest entry.
            let mut img: Vec<(usize, Vec<u64>)> = Vec::new();
            if let Some(above) = reduced.get(&(key.0 + 1, key.1, key.2)) {
                let mut by_low: FxHashMap<usize, Vec<u64>> = FxHashMap::default();
                for (_, c, _) in &above.pivots {
                    let mut v = to_free(c);
                    loop {
                        let Some(w) = (0..fwords).rev().find(|&w| v[w] != 0) else {
                            panic!("{key:?}: an image of D_u is not a cycle");
                        };
                        let low = 64 * w + v[w].ilog2() as usize;
                        match by_low.get(&low) {
                            Some(u) => xor(&mut v, u),
                            None => {
                                by_low.insert(low, v);
                                break;
                            }
                        }
                    }
                }
                let mut by_low: Vec<(usize, Vec<u64>)> = by_low.into_iter().collect();
                by_low.sort_by_key(|(l, _)| *l);
                for (low, mut v) in by_low {
                    for (l, u) in img.iter().rev() {
                        if bit(&v, *l) {
                            xor(&mut v, u);
                        }
                    }
                    img.push((low, v));
                }
            }
            let hit: FxHashMap<usize, usize> =
                img.iter().enumerate().map(|(a, (l, _))| (*l, a)).collect();
            let mut cycles = Vec::new();
            let mut m_of_free = vec![u32::MAX; free.len()];
            for (a, (i, z)) in r.kernel.iter().enumerate() {
                if !hit.contains_key(&a) {
                    m_of_free[a] = cycles.len() as u32;
                    cycles.push((ones(z).map(|i| gens[i]).collect::<Vec<u32>>(), gens[*i]));
                }
            }
            // p(e_g): remove the preimages of the pivots g hits, read the free coordinates,
            // reduce by the images from above.
            let row_of: FxHashMap<usize, usize> = (r.pivots.iter().enumerate())
                .map(|(a, (l, _, _))| (*l, a))
                .collect();
            let cwords = gens.len().div_ceil(64).max(1);
            let ps = (gens.iter().enumerate())
                .map(|(i, &g)| {
                    let mut v = vec![0u64; cwords];
                    flip(&mut v, i);
                    for &j in &unit[g as usize] {
                        let at = pos.get(&j).and_then(|&r| row_of.get(&(r as usize)));
                        if let Some(&a) = at {
                            xor(&mut v, &r.pivots[a].2);
                        }
                    }
                    let mut f = to_free(&v);
                    for (l, u) in &img {
                        if bit(&f, *l) {
                            xor(&mut f, u);
                        }
                    }
                    (g, ones(&f).map(|a| m_of_free[a]).collect())
                })
                .collect();
            (cycles, ps)
        };
        let kept: Vec<(i32, i32, i32)> = (keys.iter().copied())
            .filter(|key| key.1 - key.0 <= max_stem + 1 && key.0 <= max_level)
            .collect();
        let found: Vec<_> = kept
            .clone()
            .into_maybe_par_iter()
            .map(|key| homology(&key))
            .collect();
        let mut iota = Vec::new();
        let mut m_key = Vec::new();
        let mut cell = Vec::new();
        let mut p: Vec<Vec<u32>> = vec![Vec::new(); n_gens];
        for (key, (cycles, ps)) in kept.iter().zip(found) {
            let first = iota.len() as u32;
            for (z, c) in cycles {
                iota.push(z);
                m_key.push(*key);
                cell.push(c);
            }
            for (g, ms) in ps {
                p[g as usize] = ms.into_iter().map(|m| first + m).collect();
            }
        }
        let level: Vec<i32> = m_key.iter().map(|k| k.0).collect();
        let mdeg: Vec<i32> = m_key.iter().map(|k| k.1).collect();
        let weight: Vec<i32> = m_key.iter().map(|k| k.2).collect();
        let mut out = Self {
            iota,
            level,
            deg: mdeg,
            weight,
            d: Vec::new(),
            p,
            h,
            unit,
            tau,
            cell,
            reached: 0,
            max_coefficient,
        };
        let memo = Memo::new(n_gens);
        let roots: Vec<u32> = (0..out.iota.len())
            .filter(|&m| out.deg[m] - out.level[m] <= max_stem)
            .flat_map(|m| out.iota[m].iter().copied())
            .collect();
        out.schedule(k, &memo, &roots);
        out.d = (0..out.iota.len())
            .into_maybe_par_iter()
            .map(|m| {
                if out.deg[m] - out.level[m] <= max_stem {
                    out.reduced_d(k, &memo, m)
                } else {
                    Vec::new()
                }
            })
            .collect();
        out.reached = memo.r.iter().filter(|v| v.get().is_some()).count();
        out
    }

    /// $D_+ g$ on a generator, computed once.
    fn d_plus_of<'m>(&self, k: &Ktilde, memo: &'m Memo, g: u32) -> &'m [Cell] {
        memo.d_plus[g as usize].get_or_init(|| {
            let deg = &k.lift.deg;
            let d = deg[g as usize];
            let mut y = self.d_plus(k, &[(g, 0)], d);
            y.retain(|&(g2, _)| d - deg[g2 as usize] <= self.max_coefficient);
            y.into()
        })
    }

    /// The generators $g'$ whose $R(g')$ the value $R(g)$ reads: those of $h g''$ for the terms
    /// $c g''$ of $D_+ g$.
    fn deps(&self, k: &Ktilde, memo: &Memo, g: u32) -> Vec<u32> {
        let mut out: Vec<u32> = (self.d_plus_of(k, memo, g).iter())
            .flat_map(|&(g2, _)| self.h[g2 as usize].iter().copied())
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Computes [`Self::transfer`] on every generator reachable from `roots`, each once all those
    /// it reads are there, so that no thread waits on another.
    ///
    /// Threads computing the values on demand block on the values in progress that they share,
    /// the more the more threads there are; here a value is computed only when it is ready.
    fn schedule(&self, k: &Ktilde, memo: &Memo, roots: &[u32]) {
        let n = memo.r.len();
        let discovery = tracing::info_span!("discovery").entered();
        let seen: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
        let deps: Vec<OnceLock<Box<[u32]>>> = (0..n).map(|_| OnceLock::new()).collect();
        let found = Discovery {
            model: self,
            k,
            memo,
            seen: &seen,
            deps: &deps,
        };
        let found = &found;
        maybe_rayon::scope(|s| {
            for &g in roots {
                if found.visit(g) {
                    s.spawn(move |s| found.run(g, s));
                }
            }
        });
        drop(seen);
        let reached: Vec<u32> = (0..n as u32)
            .into_maybe_par_iter()
            .filter(|&g| deps[g as usize].get().is_some())
            .collect();
        // Who reads each generator, numbered by generator read.
        let count: Vec<AtomicU32> = (0..=n).map(|_| AtomicU32::new(0)).collect();
        reached.as_slice().into_maybe_par_iter().for_each(|&g| {
            for &d in deps[g as usize].get().unwrap().iter() {
                count[d as usize + 1].fetch_add(1, Ordering::Relaxed);
            }
        });
        let mut start: Vec<u32> = count.into_iter().map(AtomicU32::into_inner).collect();
        for i in 0..n {
            start[i + 1] += start[i];
        }
        let cursor: Vec<AtomicU32> = start[..n].iter().map(|&c| AtomicU32::new(c)).collect();
        let readers: Vec<AtomicU32> = (0..start[n]).map(|_| AtomicU32::new(0)).collect();
        reached.as_slice().into_maybe_par_iter().for_each(|&g| {
            for &d in deps[g as usize].get().unwrap().iter() {
                let at = cursor[d as usize].fetch_add(1, Ordering::Relaxed);
                readers[at as usize].store(g, Ordering::Relaxed);
            }
        });
        drop(cursor);
        let readers: Vec<u32> = readers.into_iter().map(AtomicU32::into_inner).collect();
        let waiting: Vec<AtomicU32> = (0..n)
            .map(|g| AtomicU32::new(deps[g].get().map_or(0, |d| d.len() as u32)))
            .collect();
        drop(deps);
        drop(discovery);
        let _run = tracing::info_span!("transfer").entered();
        let ctx = Schedule {
            model: self,
            k,
            memo,
            start: &start,
            readers: &readers,
            waiting: &waiting,
        };
        let ctx = &ctx;
        maybe_rayon::scope(|s| {
            for &g in &reached {
                if ctx.waiting[g as usize].load(Ordering::Relaxed) == 0 {
                    s.spawn(move |s| ctx.run(g, s));
                }
            }
        });
    }

    /// $D_+ x$ for `x` of degree `d`.
    fn d_plus(&self, k: &Ktilde, x: &[Cell], d: i32) -> Vec<Cell> {
        let mut y = k.apply_d_once(x, d);
        for &(g, b) in x {
            y.extend(self.unit[g as usize].iter().map(|&j| (j, b)));
        }
        normalize(&mut y);
        y
    }

    /// $D_M$ on generator `m`: $\sum_{g \in \iota(m)} R(g)$.
    fn reduced_d(&self, k: &Ktilde, memo: &Memo, m: usize) -> Vec<Cell> {
        let mut out: Vec<Cell> = (self.iota[m].iter())
            .flat_map(|&g| self.transfer(k, memo, g).to_vec())
            .collect();
        normalize(&mut out);
        out
    }

    /// $R(g) = p D_+ \sum_k (h D_+)^k g$ on a generator $g$ of $\tilde K$, an element of $M$ of the
    /// degree of $g$: $R(g) = \sum c\, T(g'')$ over the terms $c g''$ of $D_+ g$. $R$ is
    /// $A_\mathbb{C}$-linear, so each generator is reduced once however many paths reach it.
    fn transfer(&self, k: &Ktilde, memo: &Memo, g: u32) -> Arc<[Cell]> {
        Arc::clone(memo.r[g as usize].get_or_init(|| {
            let _span = tracing::trace_span!("R").entered();
            self.compute_transfer(k, memo, g)
        }))
    }

    /// [`Self::transfer`] computed.
    fn compute_transfer(&self, k: &Ktilde, memo: &Memo, g: u32) -> Arc<[Cell]> {
        let deg = &k.lift.deg;
        let d = deg[g as usize];
        let y = self.d_plus_of(k, memo, g);
        // By generator of M, its coefficient in the basis of its degree.
        let mut sum: FxHashMap<u32, Vec<u64>> = FxHashMap::default();
        // The terms of D_+ g and of T come sorted, so those on one generator are a run.
        for run in y.chunk_by(|x, y| x.0 == y.0) {
            let g2 = run[0].0;
            let cd = d - deg[g2 as usize];
            let t = self.target(k, memo, g2);
            for terms in t.chunk_by(|x, y| x.0 == y.0) {
                let m = terms[0].0;
                if d - self.deg[m as usize] > self.max_coefficient {
                    continue;
                }
                let ed = deg[g2 as usize] - self.deg[m as usize];
                let len = k.ac.dim(d - self.deg[m as usize]).div_ceil(64);
                let v = sum.entry(m).or_insert_with(|| vec![0; len]);
                for &(_, c) in run {
                    for &(_, e) in terms {
                        k.ac.mul(cd, c, ed, e)
                            .iter()
                            .for_each(|&i| flip(v, i as usize));
                    }
                }
            }
        }
        let mut out: Vec<Cell> = Vec::new();
        for (m, v) in sum {
            for (w, &word) in v.iter().enumerate() {
                let mut x = word;
                while x != 0 {
                    out.push((m, (64 * w) as u32 + x.trailing_zeros()));
                    x &= x - 1;
                }
            }
        }
        out.sort_unstable();
        out.into()
    }

    /// $T(g) = p(g) + \sum_{g' \in h(g)} R(g')$, what a term $c g$ of $D_+$ contributes $c$
    /// times.
    fn target(&self, k: &Ktilde, memo: &Memo, g: u32) -> Arc<[Cell]> {
        Arc::clone(memo.t[g as usize].get_or_init(|| {
            let mut out: Vec<Cell> = self.p[g as usize].iter().map(|&m| (m, 0)).collect();
            for &g2 in &self.h[g as usize] {
                out.extend_from_slice(&self.transfer(k, memo, g2));
            }
            normalize(&mut out);
            out.into()
        }))
    }

    /// The number of generators.
    pub fn len(&self) -> usize {
        self.iota.len()
    }

    /// Whether there are no generators.
    pub fn is_empty(&self) -> bool {
        self.iota.is_empty()
    }

    /// $D_M^2$ on each generator of stem below `max_stem`: the generators where it fails.
    pub fn check(&self, k: &Ktilde, max_stem: i32) -> Vec<u32> {
        (0..self.len() as u32)
            .into_maybe_par_iter()
            .filter(|&m| {
                let m = m as usize;
                if self.deg[m] - self.level[m] >= max_stem {
                    return false;
                }
                let mut y = Vec::new();
                for &(m2, b) in &self.d[m] {
                    let bd = self.deg[m] - self.deg[m2 as usize];
                    for &(m3, c) in &self.d[m2 as usize] {
                        let cd = self.deg[m2 as usize] - self.deg[m3 as usize];
                        y.extend(k.ac.mul(bd, b, cd, c).iter().map(|&i| (m3, i)));
                    }
                }
                normalize(&mut y);
                !y.is_empty()
            })
            .collect()
    }

    /// $M$ as a lift: each generator named by [`Self::cell`], $D_M$ in one part.
    pub fn lean(&self, k: &Ktilde) -> LeanLift {
        let gens: Vec<_> = self.cell.iter().map(|&c| k.lift.gens[c as usize]).collect();
        let id = (0..).zip(&gens).map(|(i, g)| (*g, i)).collect();
        let d = (0..self.len())
            .map(|m| {
                let terms = self.d[m].iter().map(|&(m2, b)| {
                    let w = k.term_weight((self.cell[m2 as usize], b), self.deg[m]);
                    let e = u8::try_from(self.weight[m] - w).expect("a negative power of tau");
                    (m2, u16::try_from(b).expect("index too large"), e)
                });
                vec![terms.collect()]
            })
            .collect();
        LeanLift {
            gens,
            id,
            deg: self.deg.clone(),
            d,
            d0: vec![Vec::new(); self.len()],
        }
    }

    /// $\sum_k (h \delta)^k$ or $\sum_k (\delta h)^k$ on the generators `x` of one degree, with
    /// $\delta$ the entries of $D$ by powers of $\tau$: the part of $\tilde\iota$ or of
    /// $\tilde p$ cochains see.
    fn series(&self, x: Vec<u32>, h_first: bool) -> Vec<u32> {
        let (mut x, mut acc) = (x, Vec::new());
        let step = |v: &[u32], map: &[Vec<u32>]| {
            let mut y: Vec<u32> = v
                .iter()
                .flat_map(|&g| map[g as usize].iter().copied())
                .collect();
            normalize(&mut y);
            y
        };
        while !x.is_empty() {
            acc.extend_from_slice(&x);
            x = if h_first {
                step(&step(&x, &self.tau), &self.h)
            } else {
                step(&step(&x, &self.h), &self.tau)
            };
        }
        normalize(&mut acc);
        acc
    }

    /// The cocycle $c \tilde\iota$ on $M$ of the cocycle with generators `rep` on $\tilde K$, of
    /// level `s` and degree `t`.
    pub fn restrict(&self, rep: &[u32], s: i32, t: i32) -> Vec<u32> {
        let rep: rustc_hash::FxHashSet<u32> = rep.iter().copied().collect();
        (0..self.len() as u32)
            .filter(|&m| self.level[m as usize] == s && self.deg[m as usize] == t)
            .filter(|&m| {
                let x = self.series(self.iota[m as usize].clone(), true);
                x.iter().filter(|g| rep.contains(g)).count() % 2 == 1
            })
            .collect()
    }

    /// The cocycle $c \tilde p$ on $\tilde K$ of the cocycle with generators `rep` on $M$, of
    /// level `s` and degree `t`.
    pub fn extend(&self, k: &Ktilde, rep: &[u32], s: i32, t: i32) -> Vec<u32> {
        let rep: rustc_hash::FxHashSet<u32> = rep.iter().copied().collect();
        let mut out: Vec<u32> = (k.cells_to(s, t, t, i32::MAX))
            .filter(|&g| {
                let x = self.series(vec![g], false);
                let ms = x.iter().flat_map(|&g| self.p[g as usize].iter());
                ms.filter(|m| rep.contains(m)).count() % 2 == 1
            })
            .collect();
        out.sort_unstable();
        out
    }
}
