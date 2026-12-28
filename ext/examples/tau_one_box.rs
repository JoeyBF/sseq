//! Checks the comparison at $\tau = 1$ that [`TauOne`] lifts against the genuine one, on the box.

use std::{path::PathBuf, time::Instant};

use ext::{
    koszul_lift::D1Source,
    koszul_lift::{Build, KoszulLift, LeanLift},
    motivic::{
        tau_one::{Lazy, TauOne, ThetaSource, pack_exponents},
        tensored::theta::Thetas,
    },
    motivic_products::Ktilde,
    motivic_sphere::SavedBackbone,
    tau_lift::Gen,
};

/// $\Theta$ read off the lifted box: the terms of $D$ with no $Q_i$, $\tau$ set to 1.
struct Boxed<'a> {
    lean: &'a LeanLift,
    k: &'a Ktilde<'a>,
}

impl ThetaSource for Boxed<'_> {
    fn theta(&self, g: Gen) -> Vec<(u128, Gen)> {
        let id = self.lean.id[&g] as usize;
        let t = self.lean.deg[id];
        let mut terms: Vec<(u128, Gen)> = (self.lean.d[id].iter().flatten())
            .chain(&self.lean.d0[id])
            .filter_map(|&(y, c, _)| {
                let m = self
                    .k
                    .ac
                    .basis_element(t - self.lean.deg[y as usize], u32::from(c));
                if m.q_part != 0 {
                    return None;
                }
                let r: Vec<u32> = (0..m.p_part.len()).map(|i| m.p_part.get(i)).collect();
                Some((pack_exponents(&r), self.lean.gens[y as usize]))
            })
            .collect();
        terms.sort_unstable();
        let mut out: Vec<(u128, Gen)> = Vec::new();
        for run in terms.chunk_by(|a, b| a == b) {
            if run.len() % 2 == 1 {
                out.push(run[0]);
            }
        }
        out
    }
}

/// Usage: `tau_one_box <save copy> <box stem> <checked stem> [lazy]`: with `lazy`, $\Theta$ is the
/// transfer's ([`Lazy`]), compared with the box's first.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let check_n: i32 = args[3].parse()?;
    let (box_n, max_h) = (max_n + 3, max_n + 2);
    let max_t = box_n + max_h + 1;
    let max_s = max_n + 1;
    let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min((box_n + a) / 2 + 2))?;
    let lean = KoszulLift::new_box(&bb, max_h, max_t, box_n, Build::Lean).lean();
    let mut k = Ktilde::new(&lean, max_t, box_n - 2).with_koszul();
    let classical = SavedBackbone::read(&dir, max_s + 1, |a| max_n + a + 1)?;
    let maps = k.from_classical(&classical, max_n, max_s);
    let boxed = Boxed { lean: &lean, k: &k };
    let d1 = D1Source::new(&bb, max_h, max_t);
    let thetas = Thetas::new(&d1, &bb, max_t / 2, box_n);
    let lazy_mode = args.get(4).is_some_and(|a| a == "lazy");
    let max_p = (max_h / 2) as u32;
    if lazy_mode {
        thetas.prepare(max_p);
    }
    let lazy = Lazy::new(&d1, &thetas, max_p);
    if lazy_mode {
        let (mut same, mut differ) = (0, 0);
        for (i, g) in lean.gens.iter().enumerate() {
            if lean.deg[i] - k.level[i] > check_n + 4 {
                continue;
            }
            if boxed.theta(*g) == lazy.theta(*g) {
                same += 1;
            } else {
                differ += 1;
            }
        }
        println!("Theta of the transfer against the box's: {same} cells agree, {differ} differ");
    }
    let source: &dyn ThetaSource = if lazy_mode { &lazy } else { &boxed };
    let begin = Instant::now();
    let mut tau_one = TauOne::new(&classical, source, max_t);
    // TAU_ONE_RANDOM=<seed>: the free choices of the corrections at random.
    if let Ok(d) = std::env::var("TAU_ONE_DEPTH") {
        tau_one.depth = d.parse()?;
    }
    if let Ok(seed) = std::env::var("TAU_ONE_RANDOM") {
        tau_one.random = seed.parse()?;
    }
    let mut seeds = Vec::new();
    for (s, level) in maps.iter().enumerate().take(max_s as usize) {
        for (&(t, _), cells) in level {
            if s >= 1 && t - (s as i32) <= check_n {
                seeds.extend(cells.iter().map(|&(g, _)| lean.gens[g as usize]));
            }
        }
    }
    // TAU_ONE_SEED=a,t,i,k_0,k_1,...: more cells to lift on.
    if let Ok(v) = std::env::var("TAU_ONE_SEED") {
        for cell in v.split(';') {
            let x: Vec<i32> = cell.split(',').map(|e| e.parse().unwrap()).collect();
            let mut g: Gen = (x[0], (x[1], x[2] as u32), Default::default());
            for (j, &e) in x[3..].iter().enumerate() {
                g.2[j] = e as u16;
            }
            seeds.push(g);
        }
    }
    seeds.sort_unstable();
    seeds.dedup();
    tau_one.extend(&seeds);
    let (mut bad, mut total) = (0, 0);
    for (s, level) in maps.iter().enumerate().take(max_s as usize).skip(1) {
        for (&(t, z), cells) in level {
            if t - (s as i32) > check_n {
                continue;
            }
            let mut value: Vec<(i32, u32)> = Vec::new();
            for &(g, b) in cells {
                if lean.deg[g as usize] != t || b != 0 {
                    continue;
                }
                for c in tau_one.constants(lean.gens[g as usize]) {
                    match value.iter().position(|&x| x == c) {
                        Some(i) => {
                            value.swap_remove(i);
                        }
                        None => value.push(c),
                    }
                }
            }
            total += 1;
            bad += usize::from(value != [(t, z)]);
        }
    }
    println!(
        "stem {check_n} (box {max_n}): psi on {} cells, {} corrections, {} classes left; psi o chi0 \
         off the identity at {bad} of {total}: {:.1?}",
        tau_one.psi.len(),
        tau_one.corrections,
        tau_one.left,
        begin.elapsed()
    );
    Ok(())
}
