//! Exports the ring $\Ext(k, k)$ by W. Lin's method: indecomposables, basis monomials, products.
//!
//! The module is asked for as by [`query_module`] (with a save directory, the resolution can be
//! extended later instead of recomputed), then `RING_OUT=<dir>` receives, with generators named by
//! `(n, s, idx)` in the resolution's basis:
//!
//! - `indecomposables.csv`: `j,n,s,idx`, the indecomposables `a_j` in the order found;
//! - `basis.csv`: `n,s,factors,vec`, Lin's basis monomials, `factors` the `j` of their
//!   indecomposable factors separated by `.` (empty for the unit), `vec` their coordinates;
//! - `products.csv`: `n,s,idx,j,product`, every nonzero `x_(n, s, idx) · a_j` in range, `product`
//!   the coordinates in bidegree `(n, s) + |a_j|`.
//!
//! Every product follows from these: write each factor in the basis monomials and multiply by
//! their indecomposable factors one at a time.

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    sync::Arc,
    time::Instant,
};

use ext::{chain_complex::FreeChainComplex, ext_algebra::ExtAlgebra, utils::query_module};
use sseq::coordinates::Bidegree;

/// Joins the entries of a vector with `.`.
fn coords(v: impl Iterator<Item = u32>) -> String {
    v.map(|c| c.to_string()).collect::<Vec<_>>().join(".")
}

/// Resolves the module asked for and writes its ring.
fn main() -> anyhow::Result<()> {
    ext::utils::init_logging()?;
    let out = PathBuf::from(std::env::var("RING_OUT").unwrap_or_else(|_| "ring".into()));
    std::fs::create_dir_all(&out)?;
    let start = Instant::now();
    let res = Arc::new(query_module(None, true)?);
    eprintln!("resolved: {:.1?}", start.elapsed());
    let alg = ExtAlgebra::new(Arc::clone(&res));
    let degrees: Vec<Bidegree> = res.iter_nonzero_stem().collect();
    let top = Bidegree::n_s(
        degrees.iter().map(|b| b.n()).max().unwrap_or(0),
        degrees.iter().map(|b| b.s()).max().unwrap_or(0),
    );
    let gens = alg
        .indecomposables(top)
        .ok_or_else(|| anyhow::anyhow!("Lin's method did not cover {top}"))?;
    eprintln!(
        "ring decided through {top}: {} indecomposables, {:.1?}",
        gens.len(),
        start.elapsed()
    );

    let mut w = BufWriter::new(File::create(out.join("indecomposables.csv"))?);
    writeln!(w, "j,n,s,idx")?;
    for (j, g) in gens.iter().enumerate() {
        writeln!(w, "{j},{},{},{}", g.n(), g.s(), g.idx())?;
    }
    drop(w);

    alg.with_lin(top, |lin| -> anyhow::Result<()> {
        let mut w = BufWriter::new(File::create(out.join("basis.csv"))?);
        writeln!(w, "n,s,factors,vec")?;
        for m in &lin.basis {
            let factors = m
                .factors
                .iter()
                .map(|j| j.to_string())
                .collect::<Vec<_>>()
                .join(".");
            writeln!(
                w,
                "{},{},{factors},{}",
                m.degree.n(),
                m.degree.s(),
                coords(m.vec.iter())
            )?;
        }
        Ok(())
    })
    .ok_or_else(|| anyhow::anyhow!("no Lin ring"))??;

    // The indecomposables by bidegree, as (j, index within the bidegree).
    let mut at: std::collections::BTreeMap<(i32, i32), Vec<(usize, usize)>> = Default::default();
    for (j, g) in gens.iter().enumerate() {
        at.entry((g.n(), g.s())).or_default().push((j, g.idx()));
    }
    let at: Vec<(Bidegree, Vec<(usize, usize)>)> = at
        .into_iter()
        .map(|((n, s), js)| (Bidegree::n_s(n, s), js))
        .collect();
    let mut w = BufWriter::new(File::create(out.join("products.csv"))?);
    writeln!(w, "n,s,idx,j,product")?;
    let mut count = 0usize;
    for &a in &degrees {
        for x in alg.basis(a) {
            let elt = alg.generator(x);
            for (c, js) in &at {
                let c = *c;
                let Some(rows) = alg.multiply_into(&elt, c) else {
                    continue;
                };
                for &(j, idx) in js {
                    let row = rows.row(idx);
                    if row.iter().any(|v| v != 0) {
                        writeln!(
                            w,
                            "{},{},{},{j},{}",
                            a.n(),
                            a.s(),
                            x.idx(),
                            coords(row.iter())
                        )?;
                        count += 1;
                    }
                }
            }
        }
    }
    drop(w);
    eprintln!(
        "{count} nonzero products by indecomposables, {:.1?}",
        start.elapsed()
    );
    Ok(())
}
