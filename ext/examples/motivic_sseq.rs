//! The $\tau$-Bockstein spectral sequence of a complex saved by `motivic_hpl`, in an [`Sseq`].

use std::io::Write;

use fp::{prime::TWO, vector::FpVector};
use rustc_hash::FxHashMap;
use sseq::{
    Sseq, SseqProfile,
    coordinates::{MultiDegree, MultiDegreeElement},
};

/// The $\tau$-Bockstein spectral sequence on the $C\tau$ $E_1$ page, graded by (homological
/// degree, motivic degree, weight): $d_r$ raises the homological degree by one and the weight
/// by $r$, and a class hit by $d_r$ is $\tau$-torsion of order $r$.
pub struct TauBockstein;

impl SseqProfile<3> for TauBockstein {
    const MIN_R: i32 = 1;

    fn profile(r: i32, b: MultiDegree<3>) -> MultiDegree<3> {
        let [h, t, w] = b.coords();
        [h + 1, t, w + r].into()
    }

    fn profile_inverse(r: i32, b: MultiDegree<3>) -> MultiDegree<3> {
        let [h, t, w] = b.coords();
        [h - 1, t, w - r].into()
    }

    fn differential_length(offset: MultiDegree<3>) -> i32 {
        offset.coords()[2]
    }
}

/// Exclusive or of sorted position lists.
fn xor_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::with_capacity(a.len() + b.len());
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

/// A complex saved by `motivic_hpl`: the weight, homological degree and motivic degree of each
/// cell, the terms $(y, x, e)$ of $\delta$ ($\tau^e y$ in $\delta x$), and the power of $\tau$
/// the differential out of each $(h, t)$ was computed to beyond the first ($h$ = [`ALL_H`] for
/// every $h$ of $t$), and that of each cell computed further than its $(h, t)$.
struct Complex {
    weight: Vec<i32>,
    hdeg: Vec<i32>,
    deg: Vec<i32>,
    delta: Vec<(u32, u32, u32)>,
    caps: FxHashMap<(i32, i32), u32>,
    cell_caps: FxHashMap<u32, u32>,
}

/// The `h` of a power in [`Complex::caps`] that holds for every $h$ of a motivic degree.
const ALL_H: i32 = i32::MIN;

impl Complex {
    /// Reads `cells.csv`, `delta.csv`, `caps.csv` and `cell_caps.csv` from `dir`.
    fn read(dir: &std::path::Path) -> anyhow::Result<Self> {
        let rows = |name: &str| -> anyhow::Result<Vec<Vec<i64>>> {
            let text = std::fs::read_to_string(dir.join(name)).unwrap_or_default();
            text.lines()
                .filter(|l| !l.is_empty())
                .map(|l| Ok(l.split(',').map(str::parse).collect::<Result<_, _>>()?))
                .collect()
        };
        let cells = rows("cells.csv")?;
        Ok(Self {
            weight: cells.iter().map(|r| r[0] as i32).collect(),
            hdeg: cells.iter().map(|r| r[1] as i32).collect(),
            deg: cells.iter().map(|r| r[2] as i32).collect(),
            delta: rows("delta.csv")?
                .iter()
                .map(|r| (r[0] as u32, r[1] as u32, r[2] as u32))
                .collect(),
            caps: rows("caps.csv")?
                .iter()
                .map(|r| match r[..] {
                    [h, t, c] => ((h as i32, t as i32), c as u32),
                    _ => ((ALL_H, r[0] as i32), r[1] as u32),
                })
                .collect(),
            cell_caps: rows("cell_caps.csv")?
                .iter()
                .map(|r| (r[0] as u32, r[1] as u32))
                .collect(),
        })
    }

    /// The power the differential out of cell `x` is exact to.
    fn cell_cap(&self, first: u32, x: u32) -> u32 {
        let c = self.cap(first, self.hdeg[x as usize], self.deg[x as usize]);
        self.cell_caps.get(&x).map_or(c, |&o| o.max(c))
    }

    /// The power the differential out of `(h, t)` is exact to, `first` where none is recorded.
    fn cap(&self, first: u32, h: i32, t: i32) -> u32 {
        self.caps
            .get(&(h, t))
            .or_else(|| self.caps.get(&(ALL_H, t)))
            .copied()
            .unwrap_or(first)
    }
}

/// The towers of $\mathrm{Ext}_{A/\tau}$ by $(a, u)$, each as (id, birth, length), in id order.
type Towers = FxHashMap<(i32, i32), Vec<(u32, i32, i32)>>;

/// Reads `Ctau_towers.csv` (`id,stem,filtration,weight,length`) into [`Towers`].
fn read_towers(path: &std::path::Path) -> anyhow::Result<Towers> {
    let mut out = Towers::default();
    for l in std::fs::read_to_string(path)?.lines().skip(1) {
        let v: Vec<&str> = l.split(',').collect();
        let (id, n, s, w): (u32, i32, i32, i32) =
            (v[0].parse()?, v[1].parse()?, v[2].parse()?, v[3].parse()?);
        let len = if v[4] == "inf" {
            i32::MAX
        } else {
            v[4].parse()?
        };
        let a = 2 * w - n;
        out.entry((a, w)).or_default().push((id, s - a, len));
    }
    for v in out.values_mut() {
        v.sort_unstable();
    }
    Ok(out)
}

/// The ids of the towers of `(a, u)` holding a class at level `k`, which is the basis of the
/// degree $(a + k, 2u + k, u)$ in order.
fn alive(towers: &Towers, a: i32, u: i32, k: i32) -> Vec<u32> {
    towers.get(&(a, u)).map_or_else(Vec::new, |v| {
        v.iter()
            .filter(|&&(_, b, len)| b <= k && (k - b) < len)
            .map(|&(id, _, _)| id)
            .collect()
    })
}

/// The shift of [`TauBockstein`] degrees under $h_j$, $j \le 4$ ($h_0$ moves up a tower).
fn h_shift(j: u32) -> [i32; 3] {
    if j == 0 {
        [1, 1, 0]
    } else {
        [1, 1 << j, 1 << (j - 1)]
    }
}

/// Checks the differentials of `sseq` against multiplication by $h_0, \dots, h_4$ from the
/// `Ctau_towers.csv` and `Ctau_h.csv` of `dir`, on the pages each motivic degree is known to,
/// and reports how much of each page is not an $h_j$-multiple.
fn check_products(
    sseq: &Sseq<3, TauBockstein>,
    dims: &FxHashMap<(i32, i32, i32), usize>,
    max_h: i32,
    cap: &dyn Fn(i32, i32) -> u32,
    dir: &std::path::Path,
) -> anyhow::Result<()> {
    let towers = read_towers(&dir.join("Ctau_towers.csv"))?;
    // The stems the files were computed through: beyond them a product is unknown, not zero
    // (Ctau_h.csv lists only nonzero products, and none whose target is out of range).
    let file_max_n = towers.keys().map(|&(a, u)| 2 * u - a).max().unwrap_or(0);
    // The (a, u) of each tower, and h_j of each.
    let mut key_of: FxHashMap<u32, (i32, i32)> = FxHashMap::default();
    for (&k, v) in &towers {
        for &(id, _, _) in v {
            key_of.insert(id, k);
        }
    }
    let mut h: FxHashMap<(u32, u32), Vec<u32>> = FxHashMap::default();
    for l in std::fs::read_to_string(dir.join("Ctau_h.csv"))?
        .lines()
        .skip(1)
    {
        let v: Vec<&str> = l.split(',').collect();
        let targets = v[2].split(' ').map(str::parse).collect::<Result<_, _>>()?;
        h.insert((v[0].parse()?, v[1].parse()?), targets);
    }
    // The degrees agree with the cells of the complex.
    let mut mismatched = 0;
    for (&(hd, t, w), &n) in dims {
        let k = t - 2 * w;
        if alive(&towers, hd - k, w, k).len() != n {
            mismatched += 1;
        }
    }
    eprintln!(
        "{} degrees, {mismatched} with a different count of towers",
        dims.len()
    );

    // h_j on a degree, as rows over the basis of the target.
    let matrix = |j: u32, b: [i32; 3]| -> Option<fp::matrix::Matrix> {
        let [hd, t, w] = b;
        let k = t - 2 * w;
        let a = hd - k;
        let s = h_shift(j);
        let tb = [hd + s[0], t + s[1], w + s[2]];
        let tdim = *dims.get(&(tb[0], tb[1], tb[2]))?;
        let src = alive(&towers, a, w, k);
        let (ta, tu, tk) = if j == 0 {
            (a, w, k + 1)
        } else {
            (a + 1, w + (1 << (j - 1)), k)
        };
        if 2 * tu - ta > file_max_n || 2 * w - a > file_max_n {
            return None;
        }
        let tgt = alive(&towers, ta, tu, tk);
        if tgt.len() != tdim {
            return None;
        }
        let pos: FxHashMap<u32, usize> = tgt.iter().enumerate().map(|(i, &x)| (x, i)).collect();
        let mut m = fp::matrix::Matrix::new(TWO, src.len(), tdim);
        for (row, &id) in src.iter().enumerate() {
            let targets: &[u32] = if j == 0 {
                std::slice::from_ref(&id)
            } else {
                h.get(&(j, id)).map_or(&[], |v| v)
            };
            for x in targets {
                if let Some(&p) = pos.get(x) {
                    m.row_mut(row).add_basis_element(p, 1);
                }
            }
        }
        let _ = key_of.len();
        Some(m)
    };

    // The page r of a degree, as the last page computed if r is beyond it.
    let page = |b: MultiDegree<3>, r: i32| -> &fp::matrix::Subquotient {
        let p = sseq.page_data(b);
        &p[r.min(p.max_degree())]
    };
    // d_r of an element of page r, as a vector of profile(r, b); zero where none was computed.
    let d = |b: MultiDegree<3>, r: i32, v: &FpVector| -> Option<FpVector> {
        let tb = TauBockstein::profile(r, b);
        let mut out = FpVector::new(TWO, sseq.get_dimension(tb)?);
        let diffs = sseq.differentials(b);
        if diffs.range().contains(&r) {
            diffs[r].evaluate(v.as_slice(), out.as_slice_mut());
        }
        Some(out)
    };
    // The element of page r with the same class as v: its coordinates over the generators.
    let lift = |q: &fp::matrix::Subquotient, v: &FpVector| -> FpVector {
        let mut x = v.clone();
        let coords = q.reduce(x.as_slice_mut());
        let mut out = FpVector::new(TWO, v.len());
        for (g, c) in q.gens().zip(coords) {
            if c != 0 {
                out.add(&g.to_owned(), 1);
            }
        }
        out
    };
    let apply = |m: &fp::matrix::Matrix, v: &FpVector| -> FpVector {
        let mut out = FpVector::new(TWO, m.columns());
        m.apply(out.as_slice_mut(), 1, v.as_slice());
        out
    };

    let max_r = dims.keys().map(|&(h, t, _)| cap(h, t)).max().unwrap_or(1) as i32;
    let degrees: Vec<[i32; 3]> = {
        let mut v: Vec<[i32; 3]> = dims.keys().map(|&(a, b, c)| [a, b, c]).collect();
        v.sort_unstable();
        v
    };
    let (mut checked, mut wrong) = (0usize, 0usize);
    // (page, dim E_r, dim of the h_j-multiples) over the degrees whose t is known to page r.
    let mut economy = vec![(0usize, 0usize); max_r as usize + 1];
    // HJ=<j,...>: the h_j the multiples are counted for (default h_0 .. h_4).
    let economy_hs: Vec<u32> = std::env::var("HJ").map_or_else(
        |_| (0..=4).collect(),
        |v| v.split(',').filter_map(|x| x.parse().ok()).collect(),
    );
    for &bc in &degrees {
        let b: MultiDegree<3> = bc.into();
        if bc[0] > max_h || dims[&(bc[0], bc[1], bc[2])] == 0 {
            continue;
        }
        for r in 1..=max_r {
            if r as u32 > cap(bc[0], bc[1]) {
                break;
            }
            let q = page(b, r);
            // The h_j-multiples landing here, as coordinates over the generators of page r.
            let mut span = fp::matrix::Subspace::new(TWO, q.dimension().max(1));
            for j in economy_hs.iter().copied() {
                let s = h_shift(j);
                let sb = [bc[0] - s[0], bc[1] - s[1], bc[2] - s[2]];
                if !dims.contains_key(&(sb[0], sb[1], sb[2])) {
                    continue;
                }
                let Some(m) = matrix(j, sb) else { continue };
                for g in page(sb.into(), r).gens() {
                    let mut v = apply(&m, &g.to_owned());
                    let coords = q.reduce(v.as_slice_mut());
                    if q.dimension() > 0 {
                        let mut c = FpVector::new(TWO, q.dimension());
                        for (i, x) in coords.into_iter().enumerate() {
                            c.set_entry(i, x);
                        }
                        span.add_vector(c.as_slice());
                    }
                }
            }
            economy[r as usize].0 += q.dimension();
            economy[r as usize].1 += if q.dimension() > 0 {
                span.dimension()
            } else {
                0
            };

            // Leibniz: d_r(h_j g) = h_j d_r(g) on page r, where both sides are known.
            for j in 0..=4u32 {
                let s = h_shift(j);
                let tb = [bc[0] + s[0], bc[1] + s[1], bc[2] + s[2]];
                if tb[0] > max_h
                    || r as u32 > cap(tb[0], tb[1])
                    || !dims.contains_key(&(tb[0], tb[1], tb[2]))
                {
                    continue;
                }
                let Some(m) = matrix(j, bc) else { continue };
                let tdeg: MultiDegree<3> = tb.into();
                let dt = TauBockstein::profile(r, tdeg);
                let ds = TauBockstein::profile(r, b);
                let (Some(mt), true) =
                    (matrix(j, ds.coords()), sseq.defined(dt) && sseq.defined(ds))
                else {
                    continue;
                };
                for g in q.gens() {
                    let g = g.to_owned();
                    let Some(dg) = d(b, r, &g) else { continue };
                    let mut left = apply(&mt, &dg);
                    let hg = lift(page(tdeg, r), &apply(&m, &g));
                    let Some(mut right) = d(tdeg, r, &hg) else {
                        continue;
                    };
                    let z = page(dt, r);
                    z.reduce_by_quotient(left.as_slice_mut());
                    z.reduce_by_quotient(right.as_slice_mut());
                    checked += 1;
                    if left != right {
                        wrong += 1;
                        if wrong <= 5 {
                            eprintln!("Leibniz fails: h_{j} at {bc:?}, page {r}");
                        }
                    }
                }
            }
        }
    }
    eprintln!("Leibniz: {checked} products checked, {wrong} wrong");
    for (r, (total, dec)) in economy.iter().enumerate().skip(1) {
        eprintln!(
            "page {r}: dim {total}, h_j-multiples {dec}, left {} ({:.1}%)",
            total - dec,
            100.0 * (total - dec) as f64 / (*total).max(1) as f64
        );
    }
    Ok(())
}

/// Usage: `motivic_sseq <complex dir> <max h> <first power> <out csv>`. Builds the
/// $\tau$-Bockstein spectral sequence of the complex, the differential out of each $(h, t)$
/// known to the power in `caps.csv` (else `first power`), and writes `n,s,w,order,count` read
/// off its pages.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let max_h: i32 = args[2].parse()?;
    let first: u32 = args[3].parse()?;
    let begin = std::time::Instant::now();
    let c = Complex::read(&dir)?;
    let n = c.weight.len();
    eprintln!(
        "{n} cells, {} terms of delta, {:.1?}",
        c.delta.len(),
        begin.elapsed()
    );

    // The cells of each (h, t), by weight descending then number, as the reduction orders them;
    // the index of each cell within its degree (h, t, w), by number.
    let mut by_ht: FxHashMap<(i32, i32), Vec<u32>> = FxHashMap::default();
    let mut by_htw: FxHashMap<(i32, i32, i32), Vec<u32>> = FxHashMap::default();
    for g in 0..n {
        if c.hdeg[g] <= max_h + 1 {
            by_ht
                .entry((c.hdeg[g], c.deg[g]))
                .or_default()
                .push(g as u32);
            by_htw
                .entry((c.hdeg[g], c.deg[g], c.weight[g]))
                .or_default()
                .push(g as u32);
        }
    }
    for v in by_ht.values_mut() {
        v.sort_by_key(|&g| (-c.weight[g as usize], g));
    }
    let mut local = vec![0u32; n];
    for v in by_htw.values_mut() {
        v.sort_unstable();
        for (i, &g) in v.iter().enumerate() {
            local[g as usize] = i as u32;
        }
    }
    let mut cols: Vec<Vec<u32>> = vec![Vec::new(); n];
    for &(y, x, _) in &c.delta {
        cols[x as usize].push(y);
    }

    let mut sseq = Sseq::<3, TauBockstein>::new(TWO);
    for (&(h, t, w), v) in &by_htw {
        sseq.set_dimension([h, t, w].into(), v.len());
    }

    // The reduction of each (h, t) gives its differentials: a pivot pairs the leading part of
    // the reduced source with the leading part of its coboundary.
    let mut keys: Vec<(i32, i32)> = by_ht.keys().copied().filter(|k| k.0 <= max_h).collect();
    keys.sort_unstable();
    let mut added = 0usize;
    for &(h, t) in &keys {
        let here = &by_ht[&(h, t)];
        let Some(next) = by_ht.get(&(h + 1, t)) else {
            continue;
        };
        let pos: FxHashMap<u32, u32> = next
            .iter()
            .enumerate()
            .map(|(i, &g)| (g, i as u32))
            .collect();
        // A combination of cells has its coboundary exact up to the least weight its cells'
        // are exact to, `top`: entries above it are dropped, and a pivot carries its own.
        let mut pivots: FxHashMap<u32, (Vec<u32>, Vec<u32>, i64)> = FxHashMap::default();
        for &g in here {
            let wg = c.weight[g as usize];
            let mut top = wg as i64 + c.cell_cap(first, g) as i64;
            let first_pos =
                |top: i64| next.partition_point(|&y| c.weight[y as usize] as i64 > top) as u32;
            let mut col: Vec<u32> = cols[g as usize]
                .iter()
                .filter_map(|y| pos.get(y).copied())
                .filter(|&p| p >= first_pos(top))
                .collect();
            col.sort_unstable();
            let mut v = vec![g];
            while let Some(&low) = col.last() {
                let Some((pc, pv, ptop)) = pivots.get(&low) else {
                    break;
                };
                top = top.min(*ptop);
                col = xor_sorted(&col, pc);
                let from = first_pos(top);
                col.retain(|&p| p >= from);
                v = xor_sorted(&v, pv);
            }
            let cap = (top - wg as i64) as u32;
            let Some(&low) = col.last() else {
                // A cycle through the power computed: d_r of its leading part is zero for every
                // r up to it, which the pages need to evaluate d_r on any class.
                let src_b: MultiDegree<3> = [h, t, wg].into();
                let mut src = FpVector::new(TWO, by_htw[&(h, t, wg)].len());
                for &x in &v {
                    if c.weight[x as usize] == wg {
                        src.add_basis_element(local[x as usize] as usize, 1);
                    }
                }
                for r2 in 1..=cap as i32 {
                    let b = TauBockstein::profile(r2, src_b);
                    if !sseq.defined(b) {
                        sseq.set_dimension(b, 0);
                    }
                }
                let tb = TauBockstein::profile(cap as i32, src_b);
                let zero = FpVector::new(TWO, sseq.dimension(tb));
                sseq.add_differential(
                    cap as i32,
                    &MultiDegreeElement::new(src_b, src),
                    zero.as_slice(),
                );
                continue;
            };
            let ylow = next[low as usize];
            let wt = c.weight[ylow as usize];
            let r = wt - wg;
            let src_b: MultiDegree<3> = [h, t, wg].into();
            let tgt_b: MultiDegree<3> = [h + 1, t, wt].into();
            let mut src = FpVector::new(TWO, by_htw[&(h, t, wg)].len());
            for &x in &v {
                if c.weight[x as usize] == wg {
                    src.add_basis_element(local[x as usize] as usize, 1);
                }
            }
            let mut tgt = FpVector::new(TWO, by_htw[&(h + 1, t, wt)].len());
            for &p in &col {
                let y = next[p as usize];
                if c.weight[y as usize] == wt {
                    tgt.add_basis_element(local[y as usize] as usize, 1);
                }
            }
            // The pages between need their degrees to exist.
            for r2 in 1..r {
                let b = TauBockstein::profile(r2, src_b);
                if !sseq.defined(b) {
                    sseq.set_dimension(b, 0);
                }
            }
            let _ = tgt_b;
            sseq.add_differential(r, &MultiDegreeElement::new(src_b, src), tgt.as_slice());
            added += 1;
            pivots.insert(low, (col, v, top));
        }
    }
    sseq.update();
    eprintln!("{added} differentials, {:.1?}", begin.elapsed());
    if let Ok(dir) = std::env::var("PRODUCTS") {
        let dims: FxHashMap<(i32, i32, i32), usize> =
            by_htw.iter().map(|(k, v)| (*k, v.len())).collect();
        let cap = |h: i32, t: i32| c.cap(first, h, t);
        check_products(&sseq, &dims, max_h, &cap, std::path::Path::new(&dir))?;
    }

    // A class of degree b is hit by d_r when the zeros of b grow from page r to page r + 1.
    // What is left on the last page is free only if the differentials out of b and into it are
    // known to every power its t can have (d_{2e+1} lowers the level t - 2w, at least 0, by 2e);
    // else the pages past the power computed are unknown, and it is written >P.
    let mut top: FxHashMap<i32, u32> = FxHashMap::default();
    for x in 0..n {
        let k = c.deg[x] - 2 * c.weight[x];
        let e = top.entry(c.deg[x]).or_default();
        *e = (*e).max(k.max(0) as u32 / 2);
    }
    let mut counts: std::collections::BTreeMap<(i32, i32, i32, String), usize> = Default::default();
    let mut inconsistent = 0;
    for b in sseq.iter_degrees().collect::<Vec<_>>() {
        let [h, t, w] = b.coords();
        if h > max_h || sseq.dimension(b) == 0 {
            continue;
        }
        inconsistent += usize::from(sseq.inconsistent(b));
        let pages = sseq.page_data(b);
        for r in pages.range().skip(1) {
            let hit = pages[r].zeros().dimension() - pages[r - 1].zeros().dimension();
            if hit > 0 {
                *counts
                    .entry((t - h, h, w, (r - 1).to_string()))
                    .or_default() += hit;
            }
        }
        let left = pages.last().unwrap().dimension();
        if left > 0 {
            let p = c.cap(first, h - 1, t).min(c.cap(first, h, t));
            let order = if p < top.get(&t).copied().unwrap_or(0) {
                format!(">{p}")
            } else {
                "free".to_string()
            };
            *counts.entry((t - h, h, w, order)).or_default() += left;
        }
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(&args[4])?);
    writeln!(f, "n,s,w,order,count")?;
    for ((n, s, w, o), k) in &counts {
        writeln!(f, "{n},{s},{w},{o},{k}")?;
    }
    eprintln!(
        "{} degrees, {inconsistent} inconsistent, {:.1?}",
        counts.len(),
        begin.elapsed()
    );
    Ok(())
}
