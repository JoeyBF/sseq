//! The choices of starting values the equation for the $\\theta_p$ leaves.

use ext::{
    koszul_lift::{Build, D1Source, D1Terms, KoszulLift, Orders},
    motivic_sphere::SavedBackbone,
    motivic_theta::Thetas,
    tau_lift::Gen,
};

/// Usage: `motivic_theta_choices <save copy> <max stem> <max p>`. Prints [`Thetas::choices`] for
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
    let lift = KoszulLift::new_box(&sbb, max_h, top_t, box_n, Build::Bare);
    let source = D1Source::new(&sbb, max_h, top_t);
    let d1 = |g: Gen| -> D1Terms {
        let mut v = Vec::new();
        source.terms(g, false, &mut |r, g2| v.push((r, g2)));
        v.into()
    };
    let act = |r, k| source.act(r, k);
    let orders = Orders::new(&lift, &d1, 0).with_transport(&act);
    let thetas = Thetas::new(&orders, &source, &sbb, max_p, top_t / 2);
    for p in 1..=max_p {
        let max_t = (max_n + 2 * p as i32 + 1) / 2;
        let left: Vec<(i32, usize)> = (10..=max_t)
            .rev()
            .step_by(8)
            .map(|low| (2 * low - 2 * p as i32 - 1, thetas.choices(p, max_t, low)))
            .collect();
        println!("theta_{p}, solved through stem {max_n}: (stem, choices left) {left:?}");
    }
    Ok(())
}
