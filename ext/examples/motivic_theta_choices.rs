//! The choices of starting values the equation for the $\theta_p$ leaves.

use ext::{
    koszul_lift::D1Source,
    motivic::tensored::theta::{Start, Thetas},
    motivic_sphere::SavedBackbone,
};

/// Usage: `motivic_theta_choices <save copy> <max stem> <max p>`. Prints the choices for
/// each $p$, by the stem they are restricted to.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let max_p: u32 = args[3].parse()?;
    let box_n = max_n + 3;
    let max_h = max_n + 2;
    let top_t = box_n + max_h + 1;
    let sbb = SavedBackbone::read(&dir, max_h + 1, |a| top_t.min((box_n + a) / 2 + 2))?;
    let source = D1Source::new(&sbb, max_h, top_t);
    let start = Start::Solved {
        max_n: box_n,
        flips: vec![],
    };
    let thetas = Thetas::new(&source, &sbb, max_p, top_t / 2, start);
    for p in 1..=max_p {
        let max_t = (max_n + 2 * p as i32 + 1) / 2;
        let left: Vec<(i32, usize)> = (10..=max_t)
            .rev()
            .step_by(8)
            .map(|low| {
                (
                    2 * low - 2 * p as i32 - 1,
                    thetas.lift().choices(p, 2 * max_t, 2 * low),
                )
            })
            .collect();
        println!("theta_{p}, solved through stem {max_n}: (stem, choices left) {left:?}");
    }
    Ok(())
}
