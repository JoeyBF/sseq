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
/// each motivic degree was computed to beyond the first.
struct Complex {
    weight: Vec<i32>,
    hdeg: Vec<i32>,
    deg: Vec<i32>,
    delta: Vec<(u32, u32, u32)>,
    caps: FxHashMap<i32, u32>,
}

impl Complex {
    /// Reads `cells.csv`, `delta.csv` and `caps.csv` from `dir`.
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
                .map(|r| (r[0] as i32, r[1] as u32))
                .collect(),
        })
    }
}

/// Usage: `motivic_sseq <complex dir> <max h> <first power> <out csv>`. Builds the
/// $\tau$-Bockstein spectral sequence of the complex, each motivic degree $t$ known to the power
/// in `caps.csv` (else `first power`), and writes `n,s,w,order,count` read off its pages.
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
        let cap = c.caps.get(&t).copied().unwrap_or(first);
        let mut pivots: FxHashMap<u32, (Vec<u32>, Vec<u32>)> = FxHashMap::default();
        for &g in here {
            let wg = c.weight[g as usize];
            let top = wg as i64 + cap as i64;
            let first_pos = next.partition_point(|&y| c.weight[y as usize] as i64 > top) as u32;
            let mut col: Vec<u32> = cols[g as usize]
                .iter()
                .filter_map(|y| pos.get(y).copied())
                .filter(|&p| p >= first_pos)
                .collect();
            col.sort_unstable();
            let mut v = vec![g];
            while let Some(&low) = col.last() {
                let Some((pc, pv)) = pivots.get(&low) else {
                    break;
                };
                col = xor_sorted(&col, pc);
                col.retain(|&p| p >= first_pos);
                v = xor_sorted(&v, pv);
            }
            let Some(&low) = col.last() else {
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
            pivots.insert(low, (col, v));
        }
    }
    sseq.update();
    eprintln!("{added} differentials, {:.1?}", begin.elapsed());

    // A class of degree b is hit by d_r when the zeros of b grow from page r to page r + 1;
    // what is left on the last page is free, or of order above the power computed.
    let mut counts: std::collections::BTreeMap<(i32, i32, i32, u32), usize> = Default::default();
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
                *counts.entry((t - h, h, w, (r - 1) as u32)).or_default() += hit;
            }
        }
        let free = pages.last().unwrap().dimension();
        if free > 0 {
            *counts.entry((t - h, h, w, 0)).or_default() += free;
        }
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(&args[4])?);
    writeln!(f, "n,s,w,order,count")?;
    for ((n, s, w, o), k) in &counts {
        if *o == 0 {
            writeln!(f, "{n},{s},{w},,{k}")?;
        } else {
            writeln!(f, "{n},{s},{w},{o},{k}")?;
        }
    }
    eprintln!(
        "{} degrees, {inconsistent} inconsistent, {:.1?}",
        counts.len(),
        begin.elapsed()
    );
    Ok(())
}
