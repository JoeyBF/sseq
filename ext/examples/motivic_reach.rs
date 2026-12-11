//! Measures how much of a saved lift an on-demand lift would reach from the class cocycles.

use ext::motivic_sphere::{TauExt, load_lift};

/// Usage: `motivic_reach <lift.bin> <max h>`: the cells of the class cocycles and their closure
/// under the targets of D, against all cells and all terms.
fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let lift = load_lift(std::path::Path::new(&args.next().expect("lift file")))?;
    let max_h: i32 = args.next().expect("max h").parse()?;
    let ext = TauExt::new(&lift, max_h);
    let n = lift.gens.len();
    let mut seen = vec![false; n];
    let mut stack: Vec<u32> = Vec::new();
    let mut seeds = 0;
    for c in &ext.classes {
        for &g in &c.rep {
            if !seen[g as usize] {
                seen[g as usize] = true;
                seeds += 1;
                stack.push(g);
            }
        }
    }
    let mut terms = 0usize;
    while let Some(g) = stack.pop() {
        let g = g as usize;
        let targets = lift.d0[g]
            .iter()
            .chain(lift.d[g].iter().flatten())
            .map(|t| t.0);
        for t in targets {
            terms += 1;
            if !seen[t as usize] {
                seen[t as usize] = true;
                stack.push(t);
            }
        }
    }
    let reached = seen.iter().filter(|&&b| b).count();
    let all_terms: usize = (0..n)
        .map(|g| lift.d0[g].len() + lift.d[g].iter().map(Vec::len).sum::<usize>())
        .sum();
    println!(
        "{} classes; cocycle cells {seeds}; closure {reached} of {n} cells ({:.1}%), \
         {terms} of {all_terms} terms ({:.1}%)",
        ext.classes.len(),
        100.0 * reached as f64 / n as f64,
        100.0 * terms as f64 / all_terms as f64
    );
    Ok(())
}
