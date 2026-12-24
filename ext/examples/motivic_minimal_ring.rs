//! The ring $\mathrm{Ext}_{A_\mathbb{C}}$ by Lin's method on a minimal resolution.

use std::{sync::Arc, time::Instant};

use algebra::{MilnorAlgebra, MotivicMilnorAlgebra, module::FDModule};
use bivec::BiVec;
use ext::{
    chain_complex::ChainComplex,
    ext_algebra::lin::{Lin, LinRange},
    motivic::{Cohomology, Differential, Minimal, MotivicProducts},
};
use sseq::coordinates::Bidegree;

/// Usage: `motivic_minimal_ring <max stem>`.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let max_n: i32 = args[1].parse()?;
    let max_s = max_n / 2 + 3;
    let milnor = Arc::new(MilnorAlgebra::motivic_mod_tau(Default::default(), false));
    let mut dims = BiVec::new(0);
    dims.push(1);
    let unit = Arc::new(FDModule::new(milnor, String::new(), dims));
    let start = Instant::now();
    let cc: ext::chain_complex::FiniteChainComplex<FDModule<MilnorAlgebra>> =
        ext::chain_complex::FiniteChainComplex::ccdz(unit);
    let cc = Arc::new(cc);
    let res = ext::resolution::Resolution::new(cc);
    // A box, of which only the stems up to `max_n` are lifted.
    res.compute_through_bidegree(Bidegree::n_s(max_n, max_s));
    eprintln!("resolved: {:.1?}", start.elapsed());
    let engine = MotivicMilnorAlgebra::new();
    let max = Bidegree::n_s(max_n, max_s);
    let minimal = Minimal::new(&engine, &res, max);
    let d = Differential::new(&minimal);
    let ext = Cohomology::through_stem(&d, max_n);
    eprintln!("lifted: {:.1?}", start.elapsed());
    let range = LinRange {
        min_n: 0,
        max_n,
        max_s: max_s - 1,
    };
    let mut ring = Lin::ring(MotivicProducts::new(&d, &ext, range));
    ring.extend(range, None)?;
    eprintln!(
        "ring: {} indecomposables, {} maps, {:.1?}",
        ring.gens.iter().filter(|g| g.s() > 0).count(),
        ring.maps(),
        start.elapsed()
    );
    for g in &ring.gens {
        let [n, s, w] = g.degree().coords();
        println!("{n},{s},{w}");
    }
    Ok(())
}
