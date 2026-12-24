//! $Sq^0$ on the classical $\mathrm{Ext}$ of the sphere, over a saved resolution.

use std::{io::Write, path::PathBuf, sync::Arc, time::Instant};

use algebra::{Algebra, MilnorAlgebra, milnor_algebra::MilnorBasisElement};
use ext::{
    ctau::OpTable,
    ctau_scale::{BackboneSource, Slice},
    save::ZarrSaveStore,
};
use fp::{
    matrix::{AugmentedMatrix, QuasiInverse},
    prime::TWO,
    vector::FpVector,
};
use maybe_rayon::prelude::*;
use rustc_hash::FxHashMap;

/// A generator, by degree and number.
type Label = (i32, u32);

/// The differentials of the generators of one filtration, each as terms $Sq(R) x$ with $Sq(R)$ by
/// degree and index.
type Terms = FxHashMap<Label, Vec<(i32, usize, Label)>>;

/// Files `slice` under the generators it holds the differentials of, with `index` giving each
/// operation.
fn by_source(slice: &Slice, index: impl Fn(u128) -> (i32, usize)) -> Terms {
    let mut out = Terms::default();
    for (&(t, i), terms) in slice {
        for (op, _, sources) in terms.ops(i32::MAX) {
            let (d, op) = index(op);
            for &(z, l) in sources {
                (out.entry((z as i32, l)).or_default()).push((d, op, (t as i32, i)));
            }
        }
    }
    out
}

/// The free module on the generators of one filtration in one degree: where each starts.
struct Degree {
    start: FxHashMap<Label, usize>,
    dim: usize,
}

impl Degree {
    /// Degree `d` of $P_a$.
    fn new(algebra: &MilnorAlgebra, source: &BackboneSource, a: i32, d: i32) -> Self {
        let (mut start, mut dim) = (FxHashMap::default(), 0);
        for t in 0..=d {
            for i in 0..source.gens(a, t) as u32 {
                start.insert((t, i), dim);
                dim += algebra.dimension(d - t);
            }
        }
        Self { start, dim }
    }
}

/// Usage: `classical_sq0 <save copy> <max stem> <out csv>`. Writes `s,t,i,terms`: $Sq^0$ of the
/// dual of generator `i` of $P_s$ in degree `t`, which is a sum of duals of generators in degree
/// `2t`, given by number. Through `max stem` of the value.
///
/// It is the chain map from the resolution $P$ to its double, where $Sq(R)$ acts by $Sq(R/2)$ and
/// by zero if $R$ is not even, that lifts the identity.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let [_, dir, max_n, out] = &args[..] else {
        anyhow::bail!("usage: classical_sq0 <save copy> <max stem> <out csv>");
    };
    let max_n: i32 = max_n.parse()?;
    // Above this Ext is zero in the stems of the values.
    let max_s = max_n / 2 + 2;
    let store = ZarrSaveStore::create(&PathBuf::from(dir))?;
    let algebra = Arc::new(MilnorAlgebra::new(TWO, false));
    algebra.compute_basis(max_n + max_s + 1);
    let ops = OpTable::new(Arc::clone(&algebra));
    let (full_t, half_t) = (|a: i32| max_n + a, |a: i32| (max_n + a) / 2);
    let full = BackboneSource::open(&store, &algebra, &ops, max_s, &full_t, None)?;
    let half = BackboneSource::open(&store, &algebra, &ops, max_s, &half_t, None)?;
    let exponents = |mut r: u128| {
        let mut out = Vec::new();
        while r != 0 {
            out.push((r & 0xfff) as u16);
            r >>= 12;
        }
        out
    };
    let index = |r: Vec<u16>| -> (i32, usize) {
        let degree = (r.iter().enumerate())
            .map(|(j, &e)| ((2 << j) - 1) * e as i32)
            .sum();
        let element = MilnorBasisElement {
            q_part: 0,
            p_part: r.into_iter().map(Into::into).collect(),
            degree,
        };
        (degree, algebra.basis_element_to_index(&element))
    };
    let even = |r: u128| exponents(r).iter().all(|e| e % 2 == 0);

    let begin = Instant::now();
    let mut file = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(file, "s,t,i,terms")?;
    // The nonzero values of the chain map on the generators of the last filtration, on one of
    // degree 2e in degree e.
    let mut last: FxHashMap<Label, FpVector> = FxHashMap::default();
    last.insert((0, 0), FpVector::from_slice(TWO, &[1]));
    writeln!(file, "0,0,0,0")?;
    for a in 1..=max_s {
        let halves = by_source(&full.slice(a, &even)?, |r| {
            index(exponents(r).into_iter().map(|e| e / 2).collect())
        });
        let differential = by_source(&half.slice(a, &|_| true)?, |r| index(exponents(r)));
        let degrees: Vec<Degree> = (0..=(max_n + a) / 2)
            .map(|d| Degree::new(&algebra, &half, a - 1, d))
            .collect();
        let found: Vec<(Label, FpVector)> = (0..=(max_n + a) / 2)
            .into_maybe_par_iter()
            .flat_map_iter(|d| {
                let target = &degrees[d as usize];
                // What the value on each generator of degree 2d must have as its differential.
                let mut wanted: Vec<(Label, FpVector)> = Vec::new();
                for i in 0..full.gens(a, 2 * d) as u32 {
                    let z = (2 * d, i);
                    let mut w = FpVector::new(TWO, target.dim);
                    for &(dr, op, x) in halves.get(&z).into_iter().flatten() {
                        let Some(value) = last.get(&x) else { continue };
                        let of = &degrees[(x.0 / 2) as usize];
                        for (y, &at) in &of.start {
                            let dc = x.0 / 2 - y.0;
                            let c = value.slice(at, at + algebra.dimension(dc));
                            if !c.is_zero() {
                                let to = target.start[y];
                                algebra.multiply_basis_element_by_element(
                                    w.slice_mut(to, to + algebra.dimension(dr + dc)),
                                    1,
                                    dr,
                                    op,
                                    dc,
                                    c,
                                );
                            }
                        }
                    }
                    if !w.is_zero() {
                        wanted.push((z, w));
                    }
                }
                if wanted.is_empty() {
                    return Vec::new();
                }
                let source = Degree::new(&algebra, &half, a, d);
                let mut m = AugmentedMatrix::<2>::new(TWO, source.dim, [target.dim, source.dim]);
                for (y, &at) in &source.start {
                    let dr = d - y.0;
                    for row in 0..algebra.dimension(dr) {
                        let mut row_at = m.row_segment_mut(at + row, 0, 0);
                        for &(dc, op, x) in &differential[y] {
                            let to = target.start[&x];
                            algebra.multiply_basis_elements(
                                row_at.slice_mut(to, to + algebra.dimension(dr + dc)),
                                1,
                                dr,
                                row,
                                dc,
                                op,
                            );
                        }
                    }
                }
                m.segment(1, 1).add_identity();
                m.row_reduce();
                let inverse: QuasiInverse = m.compute_quasi_inverse();
                (wanted.into_iter())
                    .map(|(z, w)| {
                        let mut value = FpVector::new(TWO, source.dim);
                        inverse.apply(value.as_slice_mut(), 1, w.as_slice());
                        (z, value)
                    })
                    .collect()
            })
            .collect();
        let mut dual: std::collections::BTreeMap<Label, Vec<u32>> = Default::default();
        for ((t, z), value) in &found {
            let of = Degree::new(&algebra, &half, a, t / 2);
            for i in 0..half.gens(a, t / 2) as u32 {
                if value.entry(of.start[&(t / 2, i)]) != 0 {
                    dual.entry((t / 2, i)).or_default().push(*z);
                }
            }
        }
        for ((t, i), mut terms) in dual {
            terms.sort_unstable();
            let terms: Vec<String> = terms.iter().map(u32::to_string).collect();
            writeln!(file, "{a},{t},{i},{}", terms.join(" "))?;
        }
        eprintln!("s = {a}: {} values, {:.1?}", found.len(), begin.elapsed());
        last = found.into_iter().collect();
    }
    file.flush()?;
    Ok(())
}
