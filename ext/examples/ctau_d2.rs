//! The $d_2$ of the $C\tau$ Adams spectral sequence with values in the basis of $h_0$-towers.

use std::{io::Write, path::PathBuf, sync::Arc, time::Instant};

use ext::{
    algebraic_novikov::unit_module,
    chain_complex::ChainComplex,
    ctau_scale::{NEVER, ScaledExt},
    novikov_lift::{BpModI2, LiftedBackbone, novikov_d2_on_towers},
    save::ZarrSaveStore,
};
use sseq::coordinates::Bidegree;

/// Usage: `ctau_d2 <save copy> <max stem> <out file>`.
///
/// Writes `id,stem,filtration,weight,length,d2` for each tower, numbered as in `Ctau_towers.csv`
/// of `motivic_ring`: `length` is `inf` for an infinite tower, and `d2` lists the towers whose
/// classes two filtrations up the value on the generator is the sum of. A save without
/// quasi-inverses needs `EXT_NASSAU_RECOMPUTE_QI=1`.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let start = Instant::now();
    let (q, bb, ctau) = ScaledExt::read_sphere(&ZarrSaveStore::create(&dir)?, max_n)?;
    eprintln!("{} towers, {:.1?}", ctau.num_towers(), start.elapsed());

    let max_s = max_n + 1;
    let res = ext::nassau::Resolution::new_with_save(Arc::new(unit_module()), Some(dir))?;
    res.compute_through_bidegree(Bidegree::s_t(max_s, max_n));
    eprintln!("backbone read, {:.1?}", start.elapsed());
    let bp = BpModI2::new(max_n);
    let lifted = LiftedBackbone::new(&res, &bp, max_s);
    eprintln!("backbone lifted, {:.1?}", start.elapsed());
    let d2 = novikov_d2_on_towers(&bp, &lifted, &q, &bb, &ctau);
    eprintln!(
        "{} nonzero values, {:.1?}",
        d2.iter().filter(|v| !v.is_empty()).count(),
        start.elapsed()
    );

    let mut f = std::io::BufWriter::new(std::fs::File::create(&args[3])?);
    writeln!(f, "id,stem,filtration,weight,length,d2")?;
    for (id, value) in d2.iter().enumerate() {
        let (a, u, i) = ctau.locate(id as u32);
        let (birth, length) = ctau.reduced(a, u).unwrap().tower(i);
        let length = if length == NEVER {
            "inf".to_string()
        } else {
            length.to_string()
        };
        let value: Vec<String> = value.iter().map(u32::to_string).collect();
        writeln!(
            f,
            "{id},{},{},{u},{length},{}",
            2 * u - a,
            a + i32::from(birth),
            value.join(" ")
        )?;
    }
    Ok(())
}
