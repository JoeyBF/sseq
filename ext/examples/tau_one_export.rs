//! Exports the data of the comparison at $\tau = 1$ reduced to $B = A /\!/ E$.

use std::{io::Write, path::PathBuf};

use ext::{
    ctau::unpack,
    koszul_lift::{Build, KoszulLift},
    motivic_products::Ktilde,
    motivic_sphere::{SavedBackbone, TauExt},
    tau_lift::Backbone,
};

/// Usage: `tau_one_export <save copy> <max stem> <out dir>`.
///
/// Writes, in the out dir:
/// - `cells.txt`: `g level deg` for each generator of $\tilde K$;
/// - `theta.txt`: `g y r_1,r_2,..` for each term $P(R) y$ of $D g$ with no $Q_i$ (the terms that
///   survive in $B \otimes_A \tilde K$), $\tau$ set to 1;
/// - `classical.txt`: `s t z t' z' r_1,r_2,..` for each term $Sq(R) z'$ of $d z$ in the classical
///   resolution;
/// - `phi.txt`: `s t z g` for each generator $g$ of degree $t$ in the comparison of $z$ into
///   $\tilde K$ at $\tau = 1$ (its constant terms);
/// - `phi_b.txt`: `s t z g r_1,r_2,..` for each term $P(R) g$ of that comparison with no $Q_i$;
/// - `classes.txt`: `h t w order g_1 g_2 ..` for each class of $\mathrm{Ext}_{A_\mathbb{C}}$, with
///   the generators of its cocycle (`free` for a $\tau$-free class);
/// - `koszul.txt`: `g y r_1,r_2,..` for each term of $D g$ on a generator $g$ with $a = 0$, its
///   coefficient $Q(E) P(R')$ written as the classical $Sq(R)$, $R = E + 2R'$, that it is at
///   $\tau = 1$;
/// - `hj.txt`: `i j c:e ..` for each $\tau$-free class $i$ (its line in `classes.txt`) and each
///   $h_j$ in range, with $h_j \cdot i = \sum \tau^e c$ (classes $c$ by line).
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let out = PathBuf::from(&args[3]);
    std::fs::create_dir_all(&out)?;
    let (box_n, max_h) = (max_n + 3, max_n + 2);
    let max_t = box_n + max_h + 1;
    let max_s = max_n + 1;
    let lean = {
        let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min((box_n + a) / 2 + 2))?;
        KoszulLift::new_box(&bb, max_h, max_t, box_n, Build::Lean).lean()
    };
    let k = Ktilde::new(&lean, max_t, box_n - 2).with_koszul();
    let file = |name: &str| -> anyhow::Result<_> {
        Ok(std::io::BufWriter::new(std::fs::File::create(
            out.join(name),
        )?))
    };
    let mut f = file("cells.txt")?;
    for g in 0..lean.gens.len() {
        writeln!(f, "{g} {} {}", k.level[g], lean.deg[g])?;
    }
    f.flush()?;
    let mut f = file("theta.txt")?;
    for g in 0..lean.gens.len() {
        let t = lean.deg[g];
        for &(y, c, _) in lean.d[g].iter().flatten().chain(&lean.d0[g]) {
            let d = t - lean.deg[y as usize];
            let m = k.ac.basis_element(d, u32::from(c));
            if m.q_part != 0 {
                continue;
            }
            let r: Vec<String> = (0..m.p_part.len())
                .map(|j| m.p_part.get(j).to_string())
                .collect();
            writeln!(f, "{g} {y} {}", r.join(","))?;
        }
    }
    f.flush()?;
    let classical = SavedBackbone::read(&dir, max_s + 1, |a| max_n + a + 1)?;
    let mut f = file("classical.txt")?;
    for s in 1..=max_s {
        for t in s..=max_n + s {
            for z in 0..classical.num_gens(s, t) as u32 {
                for (r, (t2, z2)) in classical.terms(s, t, z) {
                    let r: Vec<String> = unpack(r).iter().map(u32::to_string).collect();
                    writeln!(f, "{s} {t} {z} {t2} {z2} {}", r.join(","))?;
                }
            }
        }
    }
    f.flush()?;
    let maps = k.from_classical(&classical, max_n, max_s);
    let mut f = file("phi.txt")?;
    for (s, level) in maps.iter().enumerate() {
        for (&(t, z), cells) in level {
            for &(g, _) in cells {
                if lean.deg[g as usize] == t {
                    writeln!(f, "{s} {t} {z} {g}")?;
                }
            }
        }
    }
    f.flush()?;
    let mut f = file("phi_b.txt")?;
    for (s, level) in maps.iter().enumerate() {
        for (&(t, z), cells) in level {
            for &(g, b) in cells {
                let m = k.ac.basis_element(t - lean.deg[g as usize], b);
                if m.q_part != 0 {
                    continue;
                }
                let r: Vec<String> = (0..m.p_part.len())
                    .map(|j| m.p_part.get(j).to_string())
                    .collect();
                writeln!(f, "{s} {t} {z} {g} {}", r.join(","))?;
            }
        }
    }
    f.flush()?;
    let ext = TauExt::new(&lean, max_h);
    let mut f = file("classes.txt")?;
    for c in &ext.classes {
        let order = c.order.map_or("free".to_string(), |o| o.to_string());
        let rep: Vec<String> = c.rep.iter().map(u32::to_string).collect();
        writeln!(f, "{} {} {} {order} {}", c.h, c.t, c.w, rep.join(" "))?;
    }
    f.flush()?;
    let mut f = file("koszul.txt")?;
    for g in (0..lean.gens.len()).filter(|&g| lean.gens[g].0 == 0) {
        let t = lean.deg[g];
        for &(y, c, _) in lean.d[g].iter().flatten().chain(&lean.d0[g]) {
            let m = k.ac.basis_element(t - lean.deg[y as usize], u32::from(c));
            let len = m.p_part.len().max(32 - m.q_part.leading_zeros() as usize);
            let r: Vec<String> = (0..len)
                .map(|j| {
                    let p = if j < m.p_part.len() {
                        m.p_part.get(j)
                    } else {
                        0
                    };
                    ((m.q_part >> j & 1) + 2 * p).to_string()
                })
                .collect();
            writeln!(f, "{g} {y} {}", r.join(","))?;
        }
    }
    f.flush()?;
    // h_j y on the cochains: the terms of D whose coefficient is the indecomposable of h_j, which
    // is Q_0 for j = 0 and P(2^{j - 1}) otherwise
    let mut by_degree: std::collections::HashMap<(i32, i32), Vec<usize>> = Default::default();
    for g in 0..lean.gens.len() {
        by_degree
            .entry((k.level[g], lean.deg[g]))
            .or_default()
            .push(g);
    }
    let is_h = |j: u32, d: i32, c: u16| {
        let m = k.ac.basis_element(d, u32::from(c));
        let p: Vec<u32> = (0..m.p_part.len()).map(|i| m.p_part.get(i)).collect();
        let p = &p[..p.iter().rposition(|&x| x != 0).map_or(0, |i| i + 1)];
        if j == 0 {
            m.q_part == 1 && p.is_empty()
        } else {
            m.q_part == 0 && p == [1 << (j - 1)]
        }
    };
    let mut f = file("hj.txt")?;
    for (i, c) in ext.classes.iter().enumerate() {
        if c.order.is_some() {
            continue;
        }
        let rep: std::collections::HashSet<u32> = c.rep.iter().copied().collect();
        for j in 0..8u32 {
            let (t, w) = (c.t + (1 << j), c.w + if j == 0 { 0 } else { 1 << (j - 1) });
            if t - c.h - 1 > max_n {
                break;
            }
            let mut cells = Vec::new();
            for &g in by_degree.get(&(c.h + 1, t)).into_iter().flatten() {
                let odd = (lean.d[g].iter().flatten().chain(&lean.d0[g]))
                    .filter(|&&(y, cf, _)| {
                        rep.contains(&y) && is_h(j, t - lean.deg[y as usize], cf)
                    })
                    .count()
                    % 2
                    == 1;
                if odd {
                    cells.push(g as u32);
                }
            }
            let Some(classes) = ext.classify(&cells, w) else {
                writeln!(f, "{i} {j} ?")?;
                continue;
            };
            let terms: Vec<String> = classes.iter().map(|(c, e)| format!("{c}:{e}")).collect();
            writeln!(f, "{i} {j} {}", terms.join(" "))?;
        }
    }
    f.flush()?;
    // the terms of D_m, and those with no Q_i, by m
    let mut stats: Vec<(usize, usize)> = Vec::new();
    for g in 0..lean.gens.len() {
        let t = lean.deg[g];
        for (m, dm) in std::iter::once(&lean.d0[g]).chain(&lean.d[g]).enumerate() {
            if stats.len() <= m {
                stats.resize(m + 1, (0, 0));
            }
            for &(y, c, _) in dm {
                let q =
                    k.ac.basis_element(t - lean.deg[y as usize], u32::from(c))
                        .q_part;
                stats[m].0 += 1;
                stats[m].1 += usize::from(q == 0);
            }
        }
    }
    eprintln!("terms of D_m (all, with no Q_i) by m: {stats:?}");
    eprintln!("{} generators", lean.gens.len());
    Ok(())
}
