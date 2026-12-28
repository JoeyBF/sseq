//! Exports the data of the comparison at $\tau = 1$ reduced to $B = A /\!/ E$.

use std::{io::Write, path::PathBuf};

use ext::{
    ctau::pack,
    ctau::unpack,
    koszul_lift::{Build, D1Source, KoszulLift},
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
    let bb = SavedBackbone::read(&dir, max_h + 1, |a| max_t.min((box_n + a) / 2 + 2))?;
    let lean = KoszulLift::new_box(&bb, max_h, max_t, box_n, Build::Lean).lean();
    let mut k = Ktilde::new(&lean, max_t, box_n - 2).with_koszul();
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
    // D with no Q_i on x (x) gamma_K against its untwisting from D(x (x) 1): each term
    // tau^e P(R) (x' (x) gamma_L) gives P(R_1) (x' (x) gamma_L gamma_K') for each split
    // R = R_1 + R_2 and each gamma_K' in chi(P(R_2)) gamma_K
    let source = D1Source::new(&bb, max_h, max_t);
    let q_free = |g: usize| -> Vec<(Vec<u32>, u32, u8)> {
        let t = lean.deg[g];
        let mut v: Vec<(Vec<u32>, u32, u8)> = (lean.d[g].iter().flatten().chain(&lean.d0[g]))
            .filter_map(|&(y, c, e)| {
                let m = k.ac.basis_element(t - lean.deg[y as usize], u32::from(c));
                if m.q_part != 0 {
                    return None;
                }
                let mut r: Vec<u32> = (0..m.p_part.len()).map(|i| m.p_part.get(i)).collect();
                while r.last() == Some(&0) {
                    r.pop();
                }
                Some((r, y, e))
            })
            .collect();
        v.sort_unstable();
        v.dedup_by(|a, b| a == b);
        v
    };
    let (mut same, mut differ, mut missing) = (0, 0, 0);
    for g in 0..lean.gens.len() {
        let (a, x, kk) = lean.gens[g];
        if kk.iter().all(|&x| x == 0) {
            continue;
        }
        let Some(&g0) = lean.id.get(&(a, x, Default::default())) else {
            missing += 1;
            continue;
        };
        let mut predicted: std::collections::BTreeMap<(Vec<u32>, u32, u8), u8> = Default::default();
        let mut complete = true;
        for (r, y, e) in q_free(g0 as usize) {
            let (ya, yx, l) = lean.gens[y as usize];
            // every R_1 <= R entrywise
            let mut r1 = vec![0u32; r.len()];
            loop {
                let r2: Vec<u32> = r.iter().zip(&r1).map(|(a, b)| a - b).collect();
                for k2 in source.act(pack(r2.iter().copied()), kk).iter() {
                    let mut m = l;
                    let mut odd = true;
                    for j in 0..m.len() {
                        odd &= m[j] & k2[j] == 0;
                        m[j] += k2[j];
                    }
                    if !odd {
                        continue;
                    }
                    let Some(&y2) = lean.id.get(&(ya, yx, m)) else {
                        complete = false;
                        continue;
                    };
                    let mut key = r1.clone();
                    while key.last() == Some(&0) {
                        key.pop();
                    }
                    *predicted.entry((key, y2, e)).or_default() ^= 1;
                }
                // next R_1
                let mut i = 0;
                while i < r1.len() && r1[i] == r[i] {
                    r1[i] = 0;
                    i += 1;
                }
                if i == r1.len() {
                    break;
                }
                r1[i] += 1;
            }
        }
        let predicted: Vec<_> = predicted
            .into_iter()
            .filter(|x| x.1 == 1)
            .map(|x| x.0)
            .collect();
        if !complete {
            missing += 1;
        } else if predicted == q_free(g) {
            same += 1;
        } else {
            differ += 1;
            if differ <= 3 {
                eprintln!(
                    "cell {g} {:?}: predicted {predicted:?}, actual {:?}",
                    lean.gens[g],
                    q_free(g)
                );
            }
        }
    }
    eprintln!(
        "untwisted D with no Q_i: {same} cells agree, {differ} differ, {missing} reach past the box"
    );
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
