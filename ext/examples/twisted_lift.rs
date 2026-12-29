//! Whether a motivic Lin chain map can be taken twisted: valued on the cells with $K = 0$ alone.

use std::{path::PathBuf, sync::Mutex, time::Instant};

use algebra::{milnor_algebra::PPart, motivic::milnor::Monomial};
use ext::{
    ctau::pack,
    koszul_lift::{Build, D1Source, KoszulLift, LeanLift},
    motivic_products::{AcMul, Cell, Ktilde},
    motivic_sphere::{SavedBackbone, TauClass, TauExt, xor_sorted},
};
use maybe_rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

/// The $S \le R$ termwise, with $R - S$.
fn splits(r: &[u32]) -> Vec<(Vec<u32>, Vec<u32>)> {
    let mut out = vec![(Vec::new(), Vec::new())];
    for &e in r {
        out = out
            .into_iter()
            .flat_map(|(s, t)| {
                (0..=e).map(move |x| {
                    let (mut s, mut t) = (s.clone(), t.clone());
                    s.push(x);
                    t.push(e - x);
                    (s, t)
                })
            })
            .collect();
    }
    out
}

/// Toggles `c` in the set `out`.
fn toggle(out: &mut FxHashMap<Cell, bool>, c: Cell) {
    *out.entry(c).or_default() ^= true;
}

/// The cells of a toggled set, sorted.
fn cells(out: FxHashMap<Cell, bool>) -> Vec<Cell> {
    let mut v: Vec<Cell> = out.into_iter().filter(|e| e.1).map(|e| e.0).collect();
    v.sort_unstable();
    v
}

/// The context the twisted lift reads: the complex, its generators and the action of $A$ on the
/// divided powers.
struct Twist<'a, 'k, B> {
    lean: &'a LeanLift,
    k: &'k Ktilde<'a>,
    ac: &'k AcMul,
    d1: &'k D1Source<'a, B>,
    /// Whether each generator has $K = 0$.
    plain: Vec<bool>,
}

type K = [u16; 11];

impl<B: Sync + ext::tau_lift::Backbone> Twist<'_, '_, B> {
    /// $x \cdot \gamma_K$ for `x` of degree `d`: $(Q^E P(R)\, c) \cdot \gamma_K = \sum_{S \le R}
    /// Q^E P(S)\, (c \cdot \chi(P(R - S)) \gamma_K)$, of degree `d + dk`.
    fn times_gamma(&self, x: &[Cell], d: i32, kk: &[u16], dk: i32) -> Vec<Cell> {
        let lean = self.lean;
        let mut out = FxHashMap::default();
        let mut kq = K::default();
        kq[..kk.len()].copy_from_slice(kk);
        for &(c, idx) in x {
            let bd = d - lean.deg[c as usize];
            let m = self.ac.basis_element(bd, idx);
            let r: Vec<u32> = m.p_part.iter().collect();
            let gc = lean.gens[c as usize];
            for (s, t) in splits(&r) {
                for k2 in self.d1.act(pack(t.iter().copied()), kq).iter() {
                    let mut sum = gc.2;
                    let mut disjoint = true;
                    for j in 0..sum.len() {
                        disjoint &= sum[j] & k2[j] == 0;
                        sum[j] += k2[j];
                    }
                    if !disjoint {
                        continue;
                    }
                    let Some(&c2) = lean.id.get(&(gc.0, gc.1, sum)) else {
                        continue;
                    };
                    let op = Monomial::new(m.q_part, PPart::from_slice(&s));
                    if let Some(i) = self.ac.index_of(d + dk - lean.deg[c2 as usize], op) {
                        toggle(&mut out, (c2, i));
                    }
                }
            }
        }
        cells(out)
    }

    /// $\sum \theta\, F(g)$ over the terms $\theta g$ of `x` in degree `d`, with $F(g)$ from `f`
    /// in degree $|g| - t$.
    fn apply(&self, x: &[Cell], d: i32, t: i32, f: impl Fn(u32) -> Vec<Cell>) -> Vec<Cell> {
        let deg = &self.lean.deg;
        let mut out = FxHashMap::default();
        for &(g, b) in x {
            let cd = d - deg[g as usize];
            for (h, b2) in f(g) {
                let bd = deg[g as usize] - t - deg[h as usize];
                for &i in self.ac.mul(cd, b, bd, b2) {
                    toggle(&mut out, (h, i));
                }
            }
        }
        cells(out)
    }
}

/// The differential on the span of the cells with $K = 0$ of one level and degree, reduced over
/// $\mathbb{F}_2[\tau]$ as `Ktilde` reduces the whole.
struct Restricted {
    rows: FxHashMap<Cell, u32>,
    cols: Vec<Cell>,
    pivots: FxHashMap<u32, (Vec<u32>, Vec<u32>, i32)>,
}

impl Restricted {
    /// The block of level `h` and degree `d`.
    /// The block of level `h` and degree `d`, on every cell if `all`, the cells with $K = 0$
    /// pivoting first in each weight.
    fn new<B: Sync + ext::tau_lift::Backbone>(
        tw: &Twist<'_, '_, B>,
        h: i32,
        d: i32,
        all: bool,
    ) -> Self {
        let (k, lean) = (tw.k, tw.lean);
        let mut cols: Vec<Cell> = Vec::new();
        for g in k.cells_to(h, 0, d, i32::MAX) {
            if !all && !tw.plain[g as usize] {
                continue;
            }
            for b in 0..tw.ac.dim(d - lean.deg[g as usize]) as u32 {
                cols.push((g, b));
            }
        }
        cols.sort_by_cached_key(|&c| (k.term_weight(c, d), !tw.plain[c.0 as usize], c));
        let images: Vec<Vec<Cell>> = cols.iter().map(|&c| k.apply_d(&[c], d)).collect();
        let mut row_cells: Vec<Cell> = images.iter().flatten().copied().collect();
        row_cells.sort_unstable();
        row_cells.dedup();
        row_cells.sort_by_cached_key(|&c| (k.term_weight(c, d), c));
        let rows: FxHashMap<Cell, u32> = (row_cells.iter().enumerate())
            .map(|(i, &c)| (c, i as u32))
            .collect();
        let mut pivots: FxHashMap<u32, (Vec<u32>, Vec<u32>, i32)> = FxHashMap::default();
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
                pivots.insert(low, (col, pre, k.term_weight(cols[j], d)));
            }
        }
        Self { rows, cols, pivots }
    }

    /// A $y$ of weight `w` on the cells with $K = 0$ with $D y = x$, if there is one.
    fn solve(&self, w: i32, x: &[Cell]) -> Result<Vec<Cell>, u8> {
        let mut col: Vec<u32> = Vec::new();
        for c in x {
            col.push(*self.rows.get(c).ok_or(1u8)?);
        }
        col.sort_unstable();
        let mut pre: Vec<u32> = Vec::new();
        while let Some(&low) = col.last() {
            let (pc, pp, pw) = self.pivots.get(&low).ok_or(2u8)?;
            if *pw > w {
                return Err(3);
            }
            col = xor_sorted(&col, pc);
            pre = xor_sorted(&pre, pp);
        }
        let mut y: Vec<Cell> = pre.iter().map(|&j| self.cols[j as usize]).collect();
        y.sort_unstable();
        Ok(y)
    }
}

/// The exponent vectors $N \le K$ termwise.
fn below(kk: &K) -> Vec<K> {
    let mut out = vec![K::default()];
    for j in 0..kk.len() {
        out = out
            .into_iter()
            .flat_map(|n| {
                (0..=kk[j]).map(move |e| {
                    let mut n = n;
                    n[j] = e;
                    n
                })
            })
            .collect();
    }
    out
}

/// Usage: `twisted_lift <save copy> <max stem> <maps>`.
///
/// For `maps` classes $y$ spread over those of positive filtration and stem at most a third of
/// the range, lifts $y$ to a chain map $\Phi$ with $\Phi(z \otimes \gamma_K) = \sum_{N \le K}
/// \Psi_N(z) \cdot \gamma_{K - N}$ and every $\Psi_N(z)$ on the cells with $K = 0$, solving
/// $D \Psi_K(z) = \Phi(D(z \otimes \gamma_K)) - D \sum_{N < K} \Psi_N(z) \cdot \gamma_{K - N}$
/// cell by cell. Prints the cells where that has no solution, and compares the product of every
/// class with that of the box chain map.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let n_maps: usize = args[3].parse()?;
    let (box_n, max_h) = (max_n + 3, max_n + 2);
    let max_t = box_n + max_h + 1;
    let start = Instant::now();
    let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min((box_n + a) / 2 + 2))?;
    let lean = KoszulLift::new_box(&bb, max_h, max_t, box_n, Build::Lean).lean();
    let ext = TauExt::new(&lean, max_h);
    let k = Ktilde::new(&lean, max_t, box_n - 2);
    let d1 = D1Source::new(&bb, max_h, max_t);
    let plain: Vec<bool> = (lean.gens.iter())
        .map(|g| g.2.iter().all(|&e| e == 0))
        .collect();
    let tw = Twist {
        lean: &lean,
        k: &k,
        ac: &k.ac,
        d1: &d1,
        plain,
    };
    let mut gdeg: FxHashMap<K, i32> = FxHashMap::default();
    for (g, gen_) in lean.gens.iter().enumerate() {
        if let Some(&z) = lean.id.get(&(gen_.0, gen_.1, Default::default())) {
            gdeg.insert(gen_.2, lean.deg[g] - lean.deg[z as usize]);
        }
    }
    let mut by_gdeg: FxHashMap<i32, Vec<K>> = FxHashMap::default();
    for (&kk, &d) in &gdeg {
        by_gdeg.entry(d).or_default().push(kk);
    }
    eprintln!(
        "{} generators, {} classes, {:.1?}",
        lean.gens.len(),
        ext.classes.len(),
        start.elapsed()
    );
    let blocks: Mutex<FxHashMap<(i32, i32, bool), std::sync::Arc<Restricted>>> = Default::default();
    let block = |h: i32, d: i32, all: bool| {
        if let Some(b) = blocks.lock().unwrap().get(&(h, d, all)) {
            return std::sync::Arc::clone(b);
        }
        let b = std::sync::Arc::new(Restricted::new(&tw, h, d, all));
        blocks
            .lock()
            .unwrap()
            .insert((h, d, all), std::sync::Arc::clone(&b));
        b
    };
    // The degree of gamma_K: that of x ⊗ gamma_K less that of x ⊗ 1.
    let gamma_deg = |g: u32| -> i32 {
        let gen_ = lean.gens[g as usize];
        let z = lean.id[&(gen_.0, gen_.1, Default::default())];
        lean.deg[g as usize] - lean.deg[z as usize]
    };

    let positive: Vec<&TauClass> = ext.classes.iter().filter(|c| c.h >= 1).collect();
    let sources: Vec<&TauClass> = (positive.iter())
        .filter(|c| c.n() <= max_n / 3)
        .copied()
        .collect();
    let chosen: Vec<&TauClass> = (sources.iter())
        .step_by(sources.len().div_ceil(n_maps).max(1))
        .copied()
        .collect();
    for y in chosen {
        let t0 = Instant::now();
        let (s, t, w) = (y.h, y.t, y.w);
        let reach = max_n - y.n();
        let top = max_h - s;
        // every cell of degree at most this has stem at most that of the box
        let top_deg = s + k.max_stem;
        // Psi_K(z), by the cell z ⊗ gamma_K
        let mut psi: FxHashMap<u32, Vec<Cell>> = FxHashMap::default();
        for &c in &y.rep {
            if lean.deg[c as usize] == t {
                psi.insert(c, vec![(k.unit, 0)]);
            }
        }
        // Phi on the cells of each level, as computed
        let mut phi_prev: FxHashMap<u32, Vec<Cell>> = FxHashMap::default();
        let phi_of = |psi: &FxHashMap<u32, Vec<Cell>>, c: u32, strict: bool| -> Vec<Cell> {
            let gen_ = lean.gens[c as usize];
            let mut out: FxHashMap<Cell, bool> = FxHashMap::default();
            for n in below(&gen_.2) {
                if strict && n == gen_.2 {
                    continue;
                }
                let Some(&zn) = lean.id.get(&(gen_.0, gen_.1, n)) else {
                    continue;
                };
                let Some(v) = psi.get(&zn) else { continue };
                let mut rest = gen_.2;
                for j in 0..rest.len() {
                    rest[j] -= n[j];
                }
                let d = lean.deg[zn as usize] - t;
                let dk = lean.deg[c as usize] - lean.deg[zn as usize];
                if rest == K::default() {
                    for &x in v {
                        toggle(&mut out, x);
                    }
                } else {
                    for x in tw.times_gamma(v, d, &rest, dk) {
                        toggle(&mut out, x);
                    }
                }
            }
            cells(out)
        };
        for &c in k
            .cells_to(s, t, top_deg, i32::MAX)
            .collect::<Vec<_>>()
            .iter()
        {
            let v = phi_of(&psi, c, false);
            if !v.is_empty() {
                phi_prev.insert(c, v);
            }
        }
        let _ = gamma_deg;
        let mut failures = 0usize;
        let (mut fallback, mut off_terms) = (0usize, 0usize);
        let mut off_k: std::collections::BTreeMap<(i32, i32), usize> = Default::default();
        let mut why: std::collections::BTreeMap<(u8, i32, i32), usize> = Default::default();
        let mut solved = 0usize;
        let mut terms = 0usize;
        let mut levels: Vec<FxHashMap<u32, Vec<Cell>>> = vec![phi_prev.clone()];
        for i in 1..=top {
            let h = s + i;
            let cs: Vec<u32> = k.cells_to(h, t, top_deg, i32::MAX).collect();
            let results: Vec<(u32, Result<Vec<Cell>, u8>)> = cs
                .as_slice()
                .into_maybe_par_iter()
                .map(|&c| {
                    let d = lean.deg[c as usize] - t;
                    let wc = k.weight[c as usize] - w;
                    let dc = k.apply_d(&[(c, 0)], lean.deg[c as usize]);
                    let mut target = tw.apply(&dc, lean.deg[c as usize], t, |g| {
                        phi_prev.get(&g).cloned().unwrap_or_default()
                    });
                    let partial = phi_of(&psi, c, true);
                    if !partial.is_empty() {
                        target = xor_cells(&target, &k.apply_d(&partial, d));
                    }
                    if target.is_empty() {
                        return (c, Ok(Vec::new()));
                    }
                    if !k.apply_d(&target, d).is_empty() {
                        return (c, Err(0));
                    }
                    match block(i, d, false).solve(wc, &target) {
                        Ok(v) => (c, Ok(v)),
                        Err(_) => (c, block(i, d, true).solve(wc, &target).map_err(|e| e + 10)),
                    }
                })
                .collect();
            for (c, r) in results {
                match r {
                    Ok(v) => {
                        solved += 1;
                        if !v.is_empty() {
                            terms += v.len();
                            let off = v.iter().filter(|x| !tw.plain[x.0 as usize]).count();
                            for x in v.iter().filter(|x| !tw.plain[x.0 as usize]) {
                                let kx = lean.gens[x.0 as usize].2;
                                let len: i32 = kx.iter().map(|&e| i32::from(e)).sum();
                                let w_term = k.weight[c as usize] - w;
                                let tau = w_term - k.term_weight(*x, lean.deg[c as usize] - t);
                                *off_k.entry((len, tau)).or_default() += 1;
                            }
                            if off > 0 {
                                fallback += 1;
                                off_terms += off;
                            }
                            psi.insert(c, v);
                        }
                    }
                    Err(e) => {
                        failures += 1;
                        let g = lean.gens[c as usize];
                        let kl: i32 = g.2.iter().map(|&x| i32::from(x)).sum();
                        let stem = lean.deg[c as usize] - k.level[c as usize];
                        let level_of = |c: u32| k.level[c as usize];
                        *why.entry((e, kl.min(3), (top_deg - level_of(c) - stem).min(3)))
                            .or_default() += 1;
                        if std::env::var("SHOW").is_ok() && failures <= 12 {
                            println!(
                                "  fail level {i} cell {c} gen {:?} deg {} stem {stem} weight {} reason {e}",
                                g, lean.deg[c as usize], k.weight[c as usize]
                            );
                        }
                    }
                }
            }
            let next: Vec<(u32, Vec<Cell>)> = cs
                .as_slice()
                .into_maybe_par_iter()
                .map(|&c| (c, phi_of(&psi, c, false)))
                .filter(|e| !e.1.is_empty())
                .collect();
            phi_prev = next.into_iter().collect();
            levels.push(phi_prev.clone());
        }
        if std::env::var("CHECK_H").is_ok() {
            let (checked, matching) = check_h(&tw, &psi, &gdeg, &by_gdeg, s, t, top_deg);
            println!("  generating form: {matching} of {checked} classical generators match");
        }
        // products against the box map
        let mut boxmap = k.chain_map(&y.rep, (s, t, w));
        k.extend(&mut boxmap, (reach, top));
        let (mut agree, mut differ, mut unclass) = (0, 0, 0);
        for x in &positive {
            if x.n() + y.n() > max_n - 2 || x.h > top || t + x.t > top_deg {
                continue;
            }
            let direct = k.product(&boxmap, &x.rep, x.h, x.t);
            let twisted = {
                let rep: FxHashSet<u32> = x.rep.iter().copied().collect();
                let mut out: Vec<u32> = (levels[x.h as usize].iter())
                    .filter(|&(&z, _)| lean.deg[z as usize] == t + x.t)
                    .filter(|(_, v)| {
                        v.iter()
                            .filter(|&&(c, b)| {
                                b == 0 && lean.deg[c as usize] == x.t && rep.contains(&c)
                            })
                            .count()
                            % 2
                            == 1
                    })
                    .map(|(&z, _)| z)
                    .collect();
                out.sort_unstable();
                out
            };
            let a = ext.classify(&direct, w + x.w);
            match ext.classify(&twisted, w + x.w) {
                None => unclass += 1,
                Some(b) if Some(&b) == a.as_ref() => agree += 1,
                Some(_) => differ += 1,
            }
        }
        let box_terms: usize = boxmap
            .levels
            .iter()
            .flat_map(|l| l.values())
            .map(|v| v.len())
            .sum();
        let box_srcs: usize = boxmap.levels.iter().map(|l| l.len()).sum();
        println!(
            "y=({},{},{}) cells solved {solved}, no solution {failures}; psi {} entries {terms} terms \
             (box {box_srcs} sources {box_terms} terms); products agree {agree} differ {differ} \
             not cocycles {unclass}; {:.1?}",
            s,
            y.n(),
            w,
            psi.len(),
            t0.elapsed()
        );
        println!("  entries off K = 0: {fallback}, their terms off K = 0: {off_terms}, by (|K|, tau power) {off_k:?}");
        println!("  failures by (reason, |K|, stems below the top): {why:?}");
    }
    eprintln!("total {:.1?}", start.elapsed());
    Ok(())
}

/// The symmetric difference of two sorted lists of cells.
fn xor_cells(a: &[Cell], b: &[Cell]) -> Vec<Cell> {
    let mut out = FxHashMap::default();
    for &c in a.iter().chain(b) {
        toggle(&mut out, c);
    }
    cells(out)
}

/// The degree of $P(T)$.
fn p_degree(t: &[u32]) -> i32 {
    (0..).zip(t).map(|(j, &e)| e as i32 * 2 * ((2 << j) - 1)).sum()
}

/// Checks on every generator $z$ with $K = 0$ that $D \Psi_M(z)$ is the coefficient of $q^M$ in
/// $\sum b \diamond \tilde\Psi_L(y)$ over the terms $b\, (y \otimes \gamma_L)$ of $D z$, where
/// $\tilde\Psi_L(y) = \sum_{N_1 \le N, L} \binom{N}{N_1} q^{N - N_1}\, \Psi_N(y) \cdot
/// \gamma_{L - N_1}$ and $Q^E P(R) \diamond (w\, q^M) = \sum_{S \le R} Q^E P(S)\, w \otimes
/// \chi(P(R - S))^* q^M$. Returns the generators checked and those that match.
fn check_h<B: Sync + ext::tau_lift::Backbone>(
    tw: &Twist<'_, '_, B>,
    psi: &FxHashMap<u32, Vec<Cell>>,
    gdeg: &FxHashMap<K, i32>,
    by_gdeg: &FxHashMap<i32, Vec<K>>,
    s: i32,
    t: i32,
    top_deg: i32,
) -> (usize, usize) {
    let (lean, k, ac) = (tw.lean, tw.k, tw.ac);
    // theta_T^*(q^M): the K with gamma_M in chi(P(T)) gamma_K
    let theta = |tt: &[u32], m: &K| -> Vec<K> {
        if tt.iter().all(|&e| e == 0) {
            return vec![*m];
        }
        let want = gdeg[m] - p_degree(tt);
        let r = pack(tt.iter().copied());
        let mut out = Vec::new();
        for kk in by_gdeg.get(&want).into_iter().flatten() {
            let odd = tw.d1.act(r, *kk).iter().filter(|x| *x == m).count() % 2 == 1;
            if odd {
                out.push(*kk);
            }
        }
        out
    };
    let zs: Vec<u32> = (s + 1..=k.level.iter().copied().max().unwrap_or(0))
        .flat_map(|h| k.cells_to(h, t, top_deg, i32::MAX).collect::<Vec<_>>())
        .filter(|&z| tw.plain[z as usize])
        .collect();
    let results: Vec<bool> = zs
        .as_slice()
        .into_maybe_par_iter()
        .map(|&z| {
            let gz = lean.gens[z as usize];
            let mut lhs: FxHashMap<K, FxHashMap<Cell, bool>> = FxHashMap::default();
            for (&kk, _) in gdeg {
                let Some(&zm) = lean.id.get(&(gz.0, gz.1, kk)) else { continue };
                if let Some(v) = psi.get(&zm) {
                    let d = lean.deg[zm as usize] - t;
                    let e = lhs.entry(kk).or_default();
                    for c in k.apply_d(v, d) {
                        toggle(e, c);
                    }
                }
            }
            let mut rhs: FxHashMap<K, FxHashMap<Cell, bool>> = FxHashMap::default();
            let dz = k.apply_d(&[(z, 0)], lean.deg[z as usize]);
            for &(g2, b) in &dz {
                let gy = lean.gens[g2 as usize];
                let l = gy.2;
                let bd = lean.deg[z as usize] - lean.deg[g2 as usize];
                let m = ac.basis_element(bd, b);
                let r: Vec<u32> = m.p_part.iter().collect();
                // Psi~_L(y), by q-monomial: (degree, cells)
                let mut tilde: FxHashMap<K, (i32, FxHashMap<Cell, bool>)> = FxHashMap::default();
                for n in gdeg.keys() {
                    let Some(&yn) = lean.id.get(&(gy.0, gy.1, *n)) else { continue };
                    let Some(v) = psi.get(&yn) else { continue };
                    let dv = lean.deg[yn as usize] - t;
                    for n1 in below(n) {
                        if (0..n1.len()).any(|j| n1[j] > l[j] || n1[j] & !n[j] != 0) {
                            continue;
                        }
                        let mut rest = l;
                        let mut qm = *n;
                        for j in 0..rest.len() {
                            rest[j] -= n1[j];
                            qm[j] -= n1[j];
                        }
                        let (w, dw) = if rest == K::default() {
                            (v.clone(), dv)
                        } else {
                            let dk = gdeg[&rest];
                            (tw.times_gamma(v, dv, &rest, dk), dv + dk)
                        };
                        let e = tilde.entry(qm).or_insert_with(|| (dw, FxHashMap::default()));
                        assert_eq!(e.0, dw);
                        for c in w {
                            toggle(&mut e.1, c);
                        }
                    }
                }
                for (qm, (dw, cellsw)) in tilde {
                    let w = cells(cellsw);
                    if w.is_empty() {
                        continue;
                    }
                    for (sp, tp) in splits(&r) {
                        let op = Monomial::new(m.q_part, PPart::from_slice(&sp));
                        let opd = bd - p_degree(&tp);
                        let Some(opi) = ac.index_of(opd, op) else { continue };
                        for kk in theta(&tp, &qm) {
                            let e = rhs.entry(kk).or_default();
                            for &(h, b2) in &w {
                                for &i in ac.mul(opd, opi, dw - lean.deg[h as usize], b2) {
                                    toggle(e, (h, i));
                                }
                            }
                        }
                    }
                }
            }
            // only the coefficients whose cell z ⊗ gamma_K the lift reached
            let inside = |kk: &K| {
                lean.id.get(&(gz.0, gz.1, *kk)).is_some_and(|&c| {
                    lean.deg[c as usize] <= top_deg
                        && lean.deg[c as usize] - k.level[c as usize] <= k.max_stem
                })
            };
            let norm = |m: FxHashMap<K, FxHashMap<Cell, bool>>| -> FxHashMap<K, Vec<Cell>> {
                m.into_iter()
                    .filter(|e| inside(&e.0))
                    .map(|(kk, v)| (kk, cells(v)))
                    .filter(|e| !e.1.is_empty())
                    .collect()
            };
            norm(lhs) == norm(rhs)
        })
        .collect();
    (results.len(), results.iter().filter(|&&x| x).count())
}
