//! Counts the constant terms of a saved lifted differential by τ-exponent and by D-part.

use std::collections::BTreeMap;

/// Usage: `motivic_delta_stats <lift.bin>`; prints the number of terms τ^e g' of δ by e, and by
/// the change in (a, |K|) of the term.
fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).expect("lift file");
    let lift = ext::motivic_sphere::load_lift(std::path::Path::new(&path))?;
    let mut by_e: BTreeMap<u32, usize> = BTreeMap::new();
    let mut by_shape: BTreeMap<(u32, i32, i32), usize> = BTreeMap::new();
    for (g, g2, e) in lift.delta() {
        let (a, _, k) = lift.gens[g as usize];
        let (a2, _, k2) = lift.gens[g2 as usize];
        let len = |k: &[u16]| k.iter().map(|&x| x as i32).sum::<i32>();
        *by_e.entry(e as u32).or_default() += 1;
        *by_shape
            .entry((e as u32, a2 - a, len(&k2) - len(&k)))
            .or_default() += 1;
    }
    println!("constant terms by tau exponent: {by_e:?}");
    println!("by (e, change in a, change in |K|):");
    for (k, v) in by_shape {
        println!("  {k:?}: {v}");
    }
    Ok(())
}
