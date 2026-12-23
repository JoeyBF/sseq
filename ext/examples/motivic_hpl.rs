//! The C-motivic Adams $E_2$ page as an $\mathbb{F}_2[\tau]$-module, by perturbation from $E_1$.

use std::{io::Write, time::Instant};

use algebra::MilnorAlgebra;
use ext::{
    ctau::{OpTable, QAlgebra, QMono as CtauMono},
    ctau_dual::{DualOptions, Exported, Maps},
    ctau_scale::{
        BackboneSource, Complex, NEVER, OpTables, Reduced, ScaledExt, Space, StreamedBackbone,
        cancel_pairs, needed_operations, pullback_column, set_keep_combos,
    },
    koszul_lift::{Build, D1Source, D1Terms, KoszulLift, Orders, Prepared},
    motivic::tensored::theta::{Start, Thetas},
    motivic_sphere::{SavedBackbone, TauClass, TauExt},
    save::ZarrSaveStore,
    tau_lift::Gen,
};
use fp::matrix::SparseWorkspace;
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// A space of cochains read at one level: filtration, weight, level.
type Key = (i32, i32, i32);

/// The cell of the cochain at `pos` of `space` (filtration `a`) read at level `k`, and the cell
/// of the complex it is on.
fn cell(q: &QAlgebra, space: &Space, a: i32, pos: u32, k: i32) -> (Gen, usize) {
    let (c, t, i, m, level): (usize, u16, u32, CtauMono, u16) = space.decode(q, pos);
    let mut g: Gen = (a, (t as i32, i), Default::default());
    g.2[0] = (k - level as i32) as u16;
    for (j, &e) in m.iter().enumerate() {
        if e > 0 {
            g.2[j + 1] = e;
        }
    }
    (g, c)
}

/// The position of a cell on cell `c` of the complex in `space`, if its $q_0$-free part is a
/// monomial of it.
fn position(q: &QAlgebra, space: &Space, g: &Gen, c: usize) -> u32 {
    let mut m: CtauMono = Default::default();
    for j in 1..g.2.len() {
        if g.2[j] > 0 {
            m[j - 1] = g.2[j];
        }
    }
    space.pos(q, c, g.1.0 as u16, g.1.1, &m)
}

/// The resident memory of this process, in GB.
fn rss_gb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    let pages: f64 = s
        .split_whitespace()
        .nth(1)
        .and_then(|x| x.parse().ok())
        .unwrap_or(0.0);
    pages * 4096.0 / 1e9
}

/// CPU seconds this process has used, user and system, from `/proc/self/stat`.
fn cpu_secs() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    // The fields after the command name, which is in parentheses and may hold spaces.
    let rest = stat.rsplit_once(')').map_or("", |x| x.1);
    let f: Vec<&str> = rest.split_whitespace().collect();
    let ticks: f64 = [11, 12]
        .iter()
        .filter_map(|&i| f.get(i)?.parse::<f64>().ok())
        .sum();
    ticks / 100.0
}

/// Exclusive or of sorted position lists.
fn xor(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut v: Vec<u32> = a.iter().chain(b).copied().collect();
    cancel_pairs(&mut v);
    v
}

/// Everything the perturbation reads.
struct Hpl<'a> {
    q: &'a QAlgebra,
    bb: &'a StreamedBackbone,
    cx: Complex,
    ext: &'a ScaledExt,
    lift: &'a KoszulLift,
    source: &'a D1Source<'a, SavedBackbone>,
    orders: Orders<'a>,
    /// The terms of $D(x \otimes 1)$ with $\tau^e$, $e \ge 1$, for each classical generator.
    bases: FxHashMap<(i32, (i32, u32)), Arc<Prepared>>,
    /// As `bases`, filled by [`Self::base`] from threads sharing the lift, each with the power of
    /// $\tau$ it is exact to.
    #[allow(clippy::type_complexity)]
    live: dashmap::DashMap<(i32, (i32, u32)), (Arc<Prepared>, u32), rustc_hash::FxBuildHasher>,
    /// For a space at a level and a power $e$: source position to target positions of
    /// $\delta_e$ into that space.
    transposed: FxHashMap<(Key, u32), Arc<FxHashMap<u32, Vec<u32>>>>,
    /// Cells transported.
    transported: usize,
    /// Wall time in computing $D(x \otimes 1)$ for classical generators, in transporting it to
    /// cells, and in sorting the transported terms into tables.
    timers: [std::time::Duration; 3],
    /// The classical differential of each generator, for $\delta_0^T$ by [`Self::push_ready`].
    classical: dashmap::DashMap<(i32, (i32, u32)), Arc<Prepared>, rustc_hash::FxBuildHasher>,
    /// The power of $\tau$ `orders` and `bases` are exact to.
    cap: u32,
    /// With `HPL_THETA`, what gives the lift in place of `orders`.
    thetas: Option<&'a Thetas<'a, SavedBackbone>>,
}

impl Hpl<'_> {
    /// Makes the lift exact to $\tau^{\mathtt{cap}}$. The tables of $\delta_e$ already made stay:
    /// truncation above a power leaves the terms up to it exact.
    fn raise(&mut self, cap: u32) {
        if cap > self.cap {
            self.orders.raise(cap);
            if let Some(thetas) = self.thetas {
                thetas.prepare(cap);
            }
            self.bases.clear();
            self.cap = cap;
        }
    }

    /// $D(x \otimes 1)$ exact to $\tau^{\mathtt{pow}}$ for the classical generator `x`.
    fn lifted(&self, x: (i32, (i32, u32)), pow: u32) -> Prepared {
        match self.thetas {
            Some(thetas) => thetas.prepared(x, pow),
            None => {
                let total = self.orders.total_to((x.0, x.1, Default::default()), pow);
                self.lift.prepare_transport(&total, x, 1)
            }
        }
    }

    /// The cochains of filtration `a`, weight `u`.
    fn space(&self, a: i32, u: i32) -> Arc<Space> {
        self.ext.space(self.q, self.bb, a, u)
    }

    /// Computes $D(x \otimes 1)$ for each classical generator of `cells` not yet in `bases`, in
    /// parallel.
    fn fill_bases(&mut self, cells: &[Gen]) {
        use maybe_rayon::prelude::*;
        let mut need: Vec<(i32, (i32, u32))> = cells
            .iter()
            .map(|g| (g.0, g.1))
            .filter(|x| !self.bases.contains_key(x))
            .collect();
        need.sort_unstable();
        need.dedup();
        let this = &*self;
        let start = Instant::now();
        let n = need.len();
        let made: Vec<_> = need
            .into_maybe_par_iter()
            .map(|(a, x)| {
                let t = Instant::now();
                let made = Arc::new(this.lifted((a, x), this.cap));
                ((a, x), made, t.elapsed())
            })
            .collect();
        // HPL_LIFT_TIMES=1: the slowest lifts of each call, against the call's wall time.
        if std::env::var("HPL_LIFT_TIMES").is_ok() && n > 0 {
            let mut times: Vec<_> = made.iter().map(|(g, _, t)| (*t, *g)).collect();
            times.sort_unstable_by(|x, y| y.0.cmp(&x.0));
            let total: std::time::Duration = times.iter().map(|t| t.0).sum();
            eprintln!(
                "  lifts: {n} generators to tau^{} in {:.1?} wall, {:.1?} summed; slowest {:?}",
                self.cap,
                start.elapsed(),
                total,
                times
                    .iter()
                    .take(5)
                    .map(|(t, g)| format!("{g:?} {t:.1?}"))
                    .collect::<Vec<_>>()
            );
        }
        self.bases.extend(made.into_iter().map(|(g, b, _)| (g, b)));
    }

    /// $\delta_e$ into the space `key`, transposed: for each position of the source space
    /// $(a - 2e - 1, u - e, k + 2e)$, the positions of `key` it reaches.
    fn transposed(&mut self, key: Key, e: u32) -> Arc<FxHashMap<u32, Vec<u32>>> {
        if let Some(t) = self.transposed.get(&(key, e)) {
            return Arc::clone(t);
        }
        let (a, u, k) = key;
        let tgt = self.space(a, u);
        let mut by_power: FxHashMap<u32, FxHashMap<u32, Vec<u32>>> = FxHashMap::default();
        let end = if k < 0 { 0 } else { tgt.level_end(k as usize) };
        let placed: Vec<(Gen, usize)> = (0..end as u32)
            .map(|p| cell(self.q, &tgt, a, p, k))
            .collect();
        let cells: Vec<Gen> = placed.iter().map(|x| x.0).collect();
        let clock = Instant::now();
        self.fill_bases(&cells);
        self.timers[0] += clock.elapsed();
        let clock = Instant::now();
        self.transported += cells.len();
        // A term of $D$ reaches the cochains on the same cell, and through each action of the
        // complex into this cell, those on the cell it comes from.
        let moved: Vec<Vec<((Gen, usize), u32)>> = {
            use maybe_rayon::prelude::*;
            let (lift, source, bases, cx) = (self.lift, self.source, &self.bases, &self.cx);
            placed
                .as_slice()
                .into_maybe_par_iter()
                .map(|&(g, c)| {
                    let prep = &bases[&(g.0, g.1)];
                    let mut v: Vec<((Gen, usize), u32)> = lift
                        .transport_prepared(source, prep, g)
                        .into_iter()
                        .map(|(g2, f)| ((g2, c), f))
                        .collect();
                    for &(r, c_from, c_to) in &cx.actions {
                        if c_to == c {
                            v.extend(
                                lift.transport_prepared_less(source, prep, g, r)
                                    .into_iter()
                                    .map(|(g2, f)| ((g2, c_from), f)),
                            );
                        }
                    }
                    v
                })
                .collect()
        };
        self.timers[1] += clock.elapsed();
        let clock = Instant::now();
        for (p, (g, terms)) in cells.iter().zip(moved).enumerate() {
            let p = p as u32;
            for ((g2, c2), f) in terms {
                if f == 0 {
                    continue;
                }
                let src = self.space(g2.0, u - f as i32);
                assert_eq!(
                    g2.0,
                    a - 2 * f as i32 - 1,
                    "delta_{f} of {g:?} reached {g2:?}"
                );
                let sp = position(self.q, &src, &g2, c2);
                by_power
                    .entry(f)
                    .or_default()
                    .entry(sp)
                    .or_default()
                    .push(p);
            }
        }
        for (f, mut t) in by_power {
            for v in t.values_mut() {
                cancel_pairs(v);
            }
            t.retain(|_, v| !v.is_empty());
            self.transposed.insert((key, f), Arc::new(t));
        }
        self.timers[2] += clock.elapsed();
        for f in 1..=self.cap.max(e) {
            self.transposed
                .entry((key, f))
                .or_insert_with(|| Arc::new(FxHashMap::default()));
        }
        Arc::clone(&self.transposed[&(key, e)])
    }

    /// The spaces at a level the transfer of an element at `(a, u, k)` up to $\tau^{\mathtt{cap}}$
    /// reads $\delta$ into, the $e$-th of them for $\delta_f$ with $f \le e$.
    fn keys(&self, a: i32, u: i32, k: i32, cap: u32) -> Vec<Key> {
        let mut out = Vec::new();
        for e in 1..=cap {
            let tk = k - 2 * e as i32;
            if tk < 0 {
                break;
            }
            let key = (a + 2 * e as i32 + 1, u + e as i32, tk);
            if self.ext.reduced(key.0, key.1).is_none() {
                break;
            }
            out.push(key);
        }
        out
    }

    /// Makes the tables of $\delta_f$ into `key` for $f \le e$, for each `(key, e)` of `need`.
    /// A table made with the lift exact to a power is exact up to it, so one made for $e$ serves.
    fn prepare(&mut self, need: impl IntoIterator<Item = (Key, u32)>) {
        let mut need: Vec<(Key, u32)> = need
            .into_iter()
            .filter(|x| !self.transposed.contains_key(x))
            .collect();
        need.sort_unstable();
        need.dedup();
        for (key, e) in need {
            self.transposed(key, e);
        }
    }

    /// $\delta_0$ of a cochain of `key`, into filtration `a + 1`.
    fn delta0(&self, key: Key, v: &[u32]) -> Vec<u32> {
        let (a, u, _) = key;
        let (src, tgt) = (self.space(a, u), self.space(a + 1, u));
        let mut out = Vec::new();
        for &p in v {
            pullback_column(self.q, self.bb, &self.cx, &src, &tgt, p, 0, &mut out);
        }
        cancel_pairs(&mut out);
        out
    }

    /// Reduces `v` by `red` with workspaces `ws`: what is left, and the columns used.
    fn reduce(
        ws: &mut FxHashMap<usize, SparseWorkspace>,
        red: &Reduced,
        v: Vec<u32>,
    ) -> (Vec<u32>, Vec<u32>) {
        let rows = red.echelon.rows();
        let ws = ws.entry(rows).or_insert_with(|| SparseWorkspace::new(rows));
        let mut used = Vec::new();
        let rest = red.echelon.reduce(ws, v, Some(&mut used));
        (rest, used)
    }

    /// The contraction at `key` of a cochain `w` there: its class, as towers alive at the
    /// level, and $h w$, a cochain of filtration `a - 1`.
    fn split(
        &self,
        ws: &mut FxHashMap<usize, SparseWorkspace>,
        key: Key,
        w: Vec<u32>,
    ) -> (Vec<u32>, Vec<u32>) {
        let (a, u, k) = key;
        let level = k as u16;
        // The part of w in the complement of the cocycles: z with delta_0 z = delta_0 w, from
        // the coboundaries out of key.
        let dw = self.delta0(key, &w);
        let mut w = w;
        if !dw.is_empty() {
            let out = self
                .ext
                .reduced(a + 1, u)
                .unwrap_or_else(|| panic!("no reduction at {:?}", (a + 1, u)));
            assert!(out.has_combos());
            let (rest, used) = Self::reduce(ws, out, dw);
            assert!(rest.is_empty(), "delta_0 w is no coboundary at {key:?}");
            for c in used {
                let (_, death) = out.levels(c as usize);
                assert!(death <= level, "the complement leaves level {level}");
                w = xor(&w, out.combo(c as usize));
            }
        }
        if w.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let red = self
            .ext
            .reduced(a, u)
            .unwrap_or_else(|| panic!("no reduction at {:?}", (a, u)));
        assert!(red.has_combos());
        let (rest, used) = Self::reduce(ws, red, w);
        assert!(rest.is_empty(), "not a cocycle at {key:?}");
        let (mut class, mut y) = (Vec::new(), Vec::new());
        for c in used {
            let (_, death) = red.levels(c as usize);
            if death > level {
                class.push(
                    red.tower_of(c as usize)
                        .expect("an alive column is a tower"),
                );
            } else {
                y = xor(&y, red.combo(c as usize));
            }
        }
        class.sort_unstable();
        (class, y)
    }

    /// $\delta_f^T$ of the chain with coordinates `chain` at `key`: the coordinates it reaches
    /// at filtration `a - 2f - 1`, weight `u - f`. Only the cells of the chain are lifted.
    fn push(&mut self, key: Key, chain: &[u32], f: u32) -> Vec<u32> {
        self.fill_bases(&self.cells_of(key, chain));
        self.push_ready(key, chain, f)
    }

    /// $D(x \otimes 1)$ exact to $\tau^{\mathtt{pow}}$ for the classical generator `x`, from `bases`
    /// or computed into `live`. No lock is held while it is computed, so two threads may both
    /// compute it.
    fn base(&self, x: (i32, (i32, u32)), pow: u32) -> Arc<Prepared> {
        if pow == 0 {
            if let Some(b) = self.classical.get(&x) {
                return Arc::clone(&b);
            }
            let b = Arc::new(self.source.classical(x));
            self.classical.insert(x, Arc::clone(&b));
            return b;
        }
        if let Some(b) = self.bases.get(&x) {
            return Arc::clone(b);
        }
        if let Some(b) = self.live.get(&x).filter(|b| b.1 >= pow) {
            return Arc::clone(&b.0);
        }
        let b = Arc::new(self.lifted(x, pow));
        self.live.insert(x, (Arc::clone(&b), pow));
        b
    }

    /// The classical generators under the coordinates `chain` of `key`.
    fn cells_of(&self, (a, u, k): Key, chain: &[u32]) -> Vec<Gen> {
        let tgt = self.space(a, u);
        chain
            .iter()
            .map(|&p| cell(self.q, &tgt, a, p, k).0)
            .collect()
    }

    /// Has [`Thetas`] compute what [`Self::push_ready`] reads for each `(key, chain, f)`, through
    /// $\delta_f$.
    fn fill<'c>(&self, pushes: impl Iterator<Item = (Key, &'c [u32], u32)>) {
        let Some(thetas) = self.thetas else {
            return;
        };
        let mut want: FxHashMap<(i32, (i32, u32)), u32> = FxHashMap::default();
        for ((a, u, k), chain, f) in pushes {
            let space = self.space(a, u);
            for &p in chain {
                let (g, _) = cell(self.q, &space, a, p, k);
                let most = want.entry((g.0, g.1)).or_default();
                *most = f.max(*most);
            }
        }
        thetas.lift().fill(want.into_iter().collect());
    }

    /// [`Self::push`], lifting by [`Self::base`] what [`Self::fill_bases`] has not.
    fn push_ready(&self, key: Key, chain: &[u32], f: u32) -> Vec<u32> {
        let (a, u, k) = key;
        let tgt = self.space(a, u);
        let placed: Vec<(Gen, usize)> =
            chain.iter().map(|&p| cell(self.q, &tgt, a, p, k)).collect();
        let src = self.space(a - 2 * f as i32 - 1, u - f as i32);
        let mut out = Vec::new();
        for &(g, c) in &placed {
            let prep = &*self.base((g.0, g.1), f);
            let mut terms: Vec<((Gen, usize), u32)> = self
                .lift
                .transport_prepared(self.source, prep, g)
                .into_iter()
                .map(|(g2, e)| ((g2, c), e))
                .collect();
            for &(r, c_from, c_to) in &self.cx.actions {
                if c_to == c {
                    terms.extend(
                        self.lift
                            .transport_prepared_less(self.source, prep, g, r)
                            .into_iter()
                            .map(|(g2, e)| ((g2, c_from), e)),
                    );
                }
            }
            for ((g2, c2), e) in terms {
                if e == f {
                    out.push(position(self.q, &src, &g2, c2));
                }
            }
        }
        out.sort_unstable();
        cancel_pairs(&mut out);
        out
    }

    /// $h^T$ at `key` of a chain of filtration `a - 1`: the coordinates $q$ of `key` with
    /// $\langle$ `v`, $h e_q \rangle = 1$, for the homotopy $h$ of [`Self::split`].
    ///
    /// With $E$, $C$ the columns into `key` and their sources, $E'$, $C'$ those out of it, $h$ is
    /// $C E^{-1} (1 + C' E'^{-1} \delta_0)$ on the columns dead at the level, so its transpose is
    /// two solves for functionals and one $\delta_0^T$.
    fn h_transpose(&self, key: Key, v: &[u32]) -> Vec<u32> {
        let (a, u, k) = key;
        let Some(red) = self.ext.reduced(a, u) else {
            return Vec::new();
        };
        if v.is_empty() {
            return Vec::new();
        }
        assert!(self.cx.attach.is_empty(), "delta_0^T has no attaching maps");
        let level = k as usize;
        let odd = |of: &[bool], on: &[u32]| on.iter().filter(|&&p| of[p as usize]).count() % 2 == 1;
        let support = |of: &[bool]| -> Vec<u32> {
            (0..of.len() as u32).filter(|&p| of[p as usize]).collect()
        };
        let mut of = vec![false; self.space(a - 1, u).dim()];
        for &p in v {
            of[p as usize] = true;
        }
        let end = self.space(a, u).level_end(level);
        let mut on = red.echelon.solve_transposed(end, |c| {
            red.levels(c).1 as usize <= level && odd(&of, red.combo(c))
        });
        let mut out = support(&on);
        if let Some(next) = self.ext.reduced(a + 1, u) {
            let end = self.space(a + 1, u).level_end(level);
            on.resize(self.space(a, u).dim(), false);
            let back = next
                .echelon
                .solve_transposed(end, |c| odd(&on, next.combo(c)));
            out = xor(&out, &self.push_ready((a + 1, u, k), &support(&back), 0));
        }
        if *H_CHECK {
            let want = h_transpose_with(&self.homotopy_columns(key), v);
            assert_eq!(out, want, "h^T at {key:?}");
        }
        out
    }

    /// $h e_q$ for every basis cochain $e_q$ of `key`, the homotopy of [`Self::split`] being
    /// linear: the reference for [`Self::h_transpose`].
    fn homotopy_columns(&self, key: Key) -> Vec<Vec<u32>> {
        use maybe_rayon::prelude::*;
        let (a, u, k) = key;
        let end = self.space(a, u).level_end(k as usize) as u32;
        (0..end)
            .into_maybe_par_iter()
            .map_init(FxHashMap::default, |ws, q| {
                let mut y = self.split(ws, key, vec![q]).1;
                y.sort_unstable();
                y
            })
            .collect()
    }

    /// The transferred differential on the class of tower `i` of `(a, u)` at level `k`: for
    /// each power $e$ up to `cap`, the towers of $(a + 2e + 1, u + e)$ at level $k - 2e$ it
    /// reaches.
    /// The tables of [`Self::keys`] must have been made by [`Self::prepare`].
    fn transfer(
        &self,
        ws: &mut FxHashMap<usize, SparseWorkspace>,
        (a, u, i, k): (i32, i32, u32, i32),
        cap: u32,
    ) -> Vec<(u32, Vec<u32>)> {
        assert!(cap <= self.cap);
        let red = self.ext.reduced(a, u).unwrap();
        let mut us: Vec<Vec<u32>> = vec![red.generator(i as usize).to_vec()];
        let mut out = Vec::new();
        for (key, e) in self.keys(a, u, k, cap).into_iter().zip(1..) {
            let mut w: Vec<u32> = Vec::new();
            for f in 1..=e {
                let from = &us[(e - f) as usize];
                if from.is_empty() {
                    continue;
                }
                let t = &self.transposed[&(key, f)];
                for p in from {
                    if let Some(v) = t.get(p) {
                        w.extend_from_slice(v);
                    }
                }
            }
            cancel_pairs(&mut w);
            let (class, y) = self.split(ws, key, w);
            if !class.is_empty() {
                out.push((e, class));
            }
            us.push(y);
        }
        out
    }
}

/// Usage: `motivic_hpl <save copy> <max stem> <first power> <out dir>`. Computes the
/// transferred differential to $\tau^{\mathtt{first\ power}}$ everywhere and, with
/// `RANKS=<rank.csv>`, raises the power out of the two $(h, t)$ next to each $(n, s)$ whose
/// classes free or of order above it outnumber classical Ext, until none do. Writes
/// `<out dir>/generators.csv` as `n,s,w,order` for stems up to `max stem` and filtrations up to
/// `max stem + 1`, `order` empty for $\tau$-free, and the transferred complex beside it after
/// every round. With `HPL_COMPLEX=<dir>`, reads that complex from `<dir>` instead of computing
/// it; with `HPL_RESUME=<dir>`, starts the rounds from it.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let max_n: i32 = args[2].parse()?;
    let first: u32 = args[3].parse()?;
    let out = std::path::PathBuf::from(&args[4]);
    std::fs::create_dir_all(&out)?;
    let begin = Instant::now();
    let ranks: Option<FxHashMap<(i32, i32), usize>> = match std::env::var("RANKS") {
        Ok(path) => {
            let mut ranks = FxHashMap::default();
            for l in std::fs::read_to_string(&path)?.lines().skip(1) {
                let v: Vec<i32> = l.split(',').map(|x| x.parse().unwrap()).collect();
                ranks.insert((v[0], v[1]), v[2] as usize);
            }
            // rank.csv lists every nonzero rank in its range; beyond it a rank is unknown.
            let max_s = ranks.keys().map(|&(_, s)| s).max().unwrap_or(0);
            let max_stem = ranks.keys().map(|&(n, _)| n).max().unwrap_or(0);
            anyhow::ensure!(
                max_n + 1 <= max_s && max_n <= max_stem,
                "{path} covers stems to {max_stem} and filtrations to {max_s}, short of \
                 ({max_n}, {})",
                max_n + 1
            );
            Some(ranks)
        }
        Err(_) => None,
    };
    if let Ok(from) = std::env::var("HPL_COMPLEX") {
        let (weight, hdeg, deg, delta, caps, cell_caps) =
            load_complex(std::path::Path::new(&from))?;
        let ecap = cell_powers(&caps, &cell_caps, first, &hdeg, &deg);
        let (bad, _, _) = report(
            &out,
            max_n,
            &ecap,
            &weight,
            &hdeg,
            &deg,
            &delta,
            ranks.as_ref(),
        )?;
        eprintln!("{} bidegrees unresolved", bad.len());
        return Ok(());
    }
    let n_e1 = max_n + 1;
    let max_s = max_n + 2;
    // HPL_CX=Ceta computes Ext of the cofiber of eta, on the resolution of the sphere tensored
    // with it.
    let cx = match std::env::var("HPL_CX").as_deref() {
        Ok("Ceta") => Complex::hopf("Ceta", 0),
        Ok(other) => anyhow::bail!("HPL_CX={other}: only Ceta is known"),
        Err(_) => Complex::sphere(),
    };
    // The coboundary's operations, and each with a cell action taken off.
    let mut shifts: Vec<u128> = std::iter::once(0)
        .chain(cx.actions.iter().map(|x| x.0))
        .collect();
    // The functionals of HPL_CHAIN are exported with the products, which read these.
    let chain_side = std::env::var("HPL_CHAIN_SIDE").is_ok_and(|v| v == "1");
    if std::env::var("HPL_CHAIN").is_ok() || chain_side {
        shifts.extend([1, 2, 3, 4, 5, 6, 8, 9, 10, 12]);
    }

    // E_1 with the source combination of every column.
    set_keep_combos(true);
    let store = ZarrSaveStore::create(&dir)?;
    let algebra = std::sync::Arc::new(MilnorAlgebra::new(fp::prime::TWO, false));
    let ops = OpTable::new(std::sync::Arc::clone(&algebra));
    let (max_a, max_t) = ScaledExt::backbone_range(n_e1);
    let bb = StreamedBackbone::read(&store, &algebra, &ops, max_a, &max_t)?;
    let q_degree = n_e1 / 2 + 2;
    let mut q = QAlgebra::new(q_degree, q_degree as u32);
    q.set_memo_limit(1 << 31);
    let tables = OpTables::new(
        &q,
        Some(&needed_operations(
            bb.operations(ScaledExt::reach(n_e1)),
            &shifts,
        )),
        q_degree,
    );
    q.clear_memo();
    let ext = ScaledExt::new(&q, &bb, &tables, cx.clone(), n_e1);
    eprintln!(
        "E_1: {} towers, {:.1?}, rss {:.1} GB",
        ext.num_towers(),
        begin.elapsed(),
        rss_gb()
    );

    let box_n = n_e1 + 3;
    let max_h = n_e1 + 2;
    let top_t = box_n + max_h + 1;
    // HPL_THETA_MARGIN=<m>: solves for the starting values this many stems further, which rules out
    // more of the choices that do not come from the lift over the whole algebra.
    let margin: i32 = std::env::var("HPL_THETA_MARGIN").map_or(0, |v| v.parse().unwrap());
    let sbb = SavedBackbone::read(&dir, max_h + 1, |a| top_t.min((box_n + margin + a) / 2 + 2))?;
    // The starting values solved for leave nothing to the lift over the whole algebra.
    let alone = ["HPL_THETA", "HPL_THETA_CHOOSE", "HPL_CHAIN_SIDE"]
        .iter()
        .all(|v| std::env::var(v).is_ok());
    let build = if alone { Build::Unused } else { Build::Bare };
    let lift = KoszulLift::new_box(&sbb, max_h, top_t, box_n, build);
    eprintln!("lift box: rss {:.1} GB", rss_gb());
    let source = D1Source::new(&sbb, max_h, top_t);
    let d1 = |g: Gen| -> D1Terms {
        let mut v = Vec::new();
        source.terms(g, false, &mut |r, g2| v.push((r, g2)));
        v.into()
    };
    let act = |r, k| source.act(r, k);
    // HPL_THETA=<p>: the lift from `Thetas`, seeded for powers of tau through p.
    let theta_orders = Orders::new(&lift, &d1, 0).with_transport(&act);
    let thetas = std::env::var("HPL_THETA").ok().map(|p| {
        let p = p.parse().expect("HPL_THETA is a power of tau");
        // HPL_THETA_CHOOSE=[p:i,...]: starting values solved for, with these classes added.
        let start = match std::env::var("HPL_THETA_CHOOSE") {
            Ok(flips) => Start::Solved {
                max_n: box_n + margin,
                flips: (flips.split(','))
                    .filter_map(|f| f.split_once(':'))
                    .map(|(p, i)| (p.parse().unwrap(), i.parse().unwrap()))
                    .collect(),
            },
            Err(_) => Start::Recursion(&theta_orders),
        };
        let thetas = Thetas::new(&source, &sbb, p, top_t / 2, start);
        thetas.prepare(first);
        thetas
    });
    let mut hpl = Hpl {
        q: &q,
        bb: &bb,
        cx,
        ext: &ext,
        lift: &lift,
        source: &source,
        orders: Orders::new(&lift, &d1, first).with_transport(&act),
        bases: FxHashMap::default(),
        live: Default::default(),
        classical: Default::default(),
        transposed: FxHashMap::default(),
        transported: 0,
        timers: Default::default(),
        cap: first,
        thetas: thetas.as_ref(),
    };
    eprintln!(
        "lift setup: {:.1?}, rss {:.1} GB",
        begin.elapsed(),
        rss_gb()
    );

    // The elements of E_1: each tower at each level it lives at, with filtration at most max_s.
    let mut id: FxHashMap<(i32, i32, u32, i32), u32> = FxHashMap::default();
    let (mut weight, mut hdeg, mut deg) = (Vec::new(), Vec::new(), Vec::new());
    let mut elems: Vec<(i32, i32, u32, i32)> = Vec::new();
    for &(a, u) in ext.keys() {
        let red = ext.reduced(a, u).unwrap();
        for i in 0..red.towers.len() {
            let (b, len) = red.tower(i);
            let end = if len == NEVER {
                i32::MAX
            } else {
                b as i32 + len as i32
            };
            for k in b as i32..end.min(max_s - a + 1) {
                if !in_shard(2 * u + k) {
                    continue;
                }
                id.insert((a, u, i as u32, k), elems.len() as u32);
                elems.push((a, u, i as u32, k));
                weight.push(u);
                hdeg.push(a + k);
                deg.push(2 * u + k);
            }
        }
    }
    eprintln!("E_1 elements: {}", elems.len());
    if let Ok(from) = std::env::var("HPL_CHAIN") {
        return chain_check(
            &mut hpl,
            &from,
            &store,
            &algebra,
            &ops,
            &tables,
            n_e1,
            &elems,
            &id,
            (&weight, &hdeg, &deg),
            begin,
        );
    }
    // With HPL_CHAIN_SIDE=1, the raises compute the transferred differential on the chain side
    // (see chain_check), from the functionals of the towers.
    let dual = if chain_side {
        let (max_a, max_t) = ScaledExt::backbone_range(n_e1);
        let bsource = BackboneSource::open(&store, &algebra, &ops, max_a, &max_t, None)?;
        let scratch =
            std::env::temp_dir().join(format!("motivic_hpl_chain_{}", std::process::id()));
        std::fs::create_dir_all(&scratch)?;
        let (dual, _) = ext::ctau_dual::export(
            &q,
            &bsource,
            &tables,
            &hpl.cx,
            n_e1,
            &Maps::Products,
            &|_| true,
            &scratch,
            &DualOptions {
                in_flight: 8,
                products: Vec::new(),
            },
        )?;
        std::fs::remove_dir_all(&scratch)?;
        eprintln!("functionals: {:.1?}", begin.elapsed());
        Some(dual)
    } else {
        None
    };
    let mut chains = ChainSide::default();
    // The column of D on each element, as (y, e) for tau^e y.
    let mut cols: Vec<Vec<(u32, u32)>> = vec![Vec::new(); elems.len()];
    let transfer = |hpl: &mut Hpl,
                    cols: &mut Vec<Vec<(u32, u32)>>,
                    xs: &[usize],
                    cap: &(dyn Fn(usize) -> u32 + Sync)| {
        use maybe_rayon::prelude::*;
        let xs: Vec<usize> = xs
            .iter()
            .copied()
            .filter(|&x| 2 * elems[x].1 - elems[x].0 >= 1)
            .collect();
        let keys: Vec<(Key, u32)> = xs
            .iter()
            .flat_map(|&x| {
                let (a, u, _, k) = elems[x];
                hpl.keys(a, u, k, cap(x)).into_iter().zip(1..)
            })
            .collect();
        hpl.prepare(keys);
        eprintln!(
            "  tables for {} elements: {} cells transported, chi actions (since cleared, \
             clears) {:?}, {:.1?} (bases, transport, sorting: {:.1?})",
            xs.len(),
            hpl.transported,
            hpl.source.act_stats(),
            begin.elapsed(),
            hpl.timers
        );
        let hpl: &Hpl = hpl;
        let found: Vec<(usize, Vec<(u32, u32)>)> = xs
            .into_maybe_par_iter()
            .map_init(FxHashMap::default, |ws, x| {
                let (a, u, _, k) = elems[x];
                let mut col = Vec::new();
                for (e, class) in hpl.transfer(ws, elems[x], cap(x)) {
                    let key = (a + 2 * e as i32 + 1, u + e as i32);
                    let tk = k - 2 * e as i32;
                    for t in class {
                        match id.get(&(key.0, key.1, t, tk)) {
                            Some(&y) => col.push((y, e)),
                            // Only targets above the filtrations kept are left out: within
                            // them a missing element would make a term of D read as zero.
                            None => assert!(
                                key.0 + tk > max_s,
                                "delta_{e} of {:?} reached ({}, {}, {t}, {tk}), not an element",
                                elems[x],
                                key.0,
                                key.1
                            ),
                        }
                    }
                }
                (x, col)
            })
            .collect();
        for (x, col) in found {
            cols[x] = col;
        }
    };
    // The power the differential of each element is exact to.
    let mut ecap: Vec<u32> = vec![first; elems.len()];
    if let Ok(from) = std::env::var("HPL_RESUME") {
        // A complex saved by an earlier run on the same E_1 stands for the rounds it made.
        let (w0, h0, d0, delta, saved, cell_saved) = load_complex(std::path::Path::new(&from))?;
        anyhow::ensure!(
            w0 == weight && h0 == hdeg && d0 == deg,
            "{from} was saved from other E_1 elements"
        );
        for (y, x, e) in delta {
            cols[x as usize].push((y, e));
        }
        ecap = cell_powers(&saved, &cell_saved, first, &hdeg, &deg);
        eprintln!(
            "resumed from {from}: {} elements above tau^{first}",
            ecap.iter().filter(|&&c| c > first).count()
        );
    } else if let Ok(from) = std::env::var("HPL_D3") {
        // delta_1 from motivic_d3_ctau's DELTA_OUT: tower i of (a, u) at level k to tower j of
        // (a + 3, u + 1) at level k - 2.
        let mut read = 0usize;
        let mut missing = [0usize; 4];
        for l in std::fs::read_to_string(&from)?.lines() {
            let v: Vec<i32> = l.split(',').map(str::parse).collect::<Result<_, _>>()?;
            let [a, u, i, k, j] = v[..] else {
                anyhow::bail!("{from}: {l}");
            };
            let x = id.get(&(a, u, i as u32, k));
            let y = id.get(&(a + 3, u + 1, j as u32, k - 2));
            if let (Some(&x), Some(&y)) = (x, y) {
                cols[x as usize].push((y, 1));
                read += 1;
            } else {
                missing[usize::from(x.is_some()) + 2 * usize::from(y.is_some())] += 1;
                if missing.iter().sum::<usize>() <= 5 {
                    eprintln!("  not an element: {l} (source {x:?}, target {y:?})");
                }
            }
        }
        eprintln!("delta_1 from {from}: {read} entries, missing {missing:?}");
    } else {
        let all: Vec<usize> = (0..elems.len()).collect();
        if let Some(dual) = &dual {
            let powers = vec![first; elems.len()];
            chains.transfer(
                &mut hpl, dual, &elems, &id, n_e1, &all, 1, &powers, &mut cols,
            );
        } else {
            transfer(&mut hpl, &mut cols, &all, &|_| first);
        }
    }
    for round in 0.. {
        let delta: Vec<(u32, u32, u32)> = cols
            .iter()
            .enumerate()
            .flat_map(|(x, c)| c.iter().map(move |&(y, e)| (y, x as u32, e)))
            .collect();
        let mut by_power: std::collections::BTreeMap<u32, usize> = Default::default();
        for &(_, _, e) in &delta {
            *by_power.entry(e).or_default() += 1;
        }
        let table_entries: usize = hpl
            .transposed
            .values()
            .map(|t| t.values().map(|v| v.len()).sum::<usize>())
            .sum();
        let base_terms: usize = hpl.bases.values().map(|b| b.len()).sum();
        eprintln!(
            "round {round}: transferred differential {by_power:?} entries by power, {} cells \
             transported, {:.1?}, rss {:.1} GB ({} tables, {table_entries} entries; {} bases, \
             {base_terms} terms; {} D_m memoised)",
            hpl.transported,
            begin.elapsed(),
            rss_gb(),
            hpl.transposed.len(),
            hpl.bases.len(),
            hpl.orders.memo_len()
        );
        save_complex(&out, &weight, &hdeg, &deg, &delta, &ecap, first)?;
        let (bad, short, tau_ext) = report(
            &out,
            max_n,
            &ecap,
            &weight,
            &hdeg,
            &deg,
            &delta,
            ranks.as_ref(),
        )?;
        anyhow::ensure!(
            short.is_empty(),
            "fewer classes free or of order above the power computed than classical Ext at \
             {short:?}"
        );
        if bad.is_empty() {
            break;
        }
        // An excess at (n, s) is a class of (s, t), t = n + s, that supports a differential or
        // is hit by one beyond the powers known; both ends are classes of (s - 1, t) or (s, t)
        // whose cocycles are known to be cocycles only to a power. Of those next to an excess,
        // the ones known to the least power get one power more: once the classes of low order
        // are found the classical count settles the rest, which would cost the lift at high
        // powers to decide. The cells raised are all those whose differentials entered the
        // reduction of the cocycle, even if they cancelled from it, since the power it is known
        // to is the least of theirs. A cell at weight w_c enters a class at weight w with
        // tau^{w_c - w}, so it needs that much less, and none past the powers it can have.
        let mut open: FxHashMap<(i32, i32), Vec<&TauClass>> = FxHashMap::default();
        for c in &tau_ext.classes {
            if c.order.is_none() && c.known_out != u32::MAX {
                open.entry((c.h, c.t)).or_default().push(c);
            }
        }
        let mut chosen: rustc_hash::FxHashSet<(i32, i32, i32)> = Default::default();
        for &(n, s) in &bad {
            let t = n + s;
            let near: Vec<&TauClass> = [(s - 1, t), (s, t)]
                .iter()
                .flat_map(|k| open.get(k).into_iter().flatten().copied())
                .collect();
            if let Some(least) = near.iter().map(|c| c.known_out).min() {
                for c in near.into_iter().filter(|c| c.known_out == least) {
                    chosen.insert((c.h, c.t, c.cell as i32));
                }
            }
        }
        let mut xs: Vec<usize> = Vec::new();
        for c in &tau_ext.classes {
            if c.order.is_some() || !chosen.contains(&(c.h, c.t, c.cell as i32)) {
                continue;
            }
            for &x in &c.touched {
                let x = x as usize;
                let reach = ((deg[x] - 2 * weight[x]).max(0) / 2) as u32;
                let need = (c.known_out + 1)
                    .saturating_sub((weight[x] - c.w) as u32)
                    .min(reach);
                if need > ecap[x] {
                    ecap[x] = need;
                    xs.push(x);
                }
            }
        }
        xs.sort_unstable();
        xs.dedup();
        anyhow::ensure!(
            !xs.is_empty(),
            "excess at {:?} with every cocycle next to it known to every power",
            &bad[..bad.len().min(20)]
        );
        // A table into (a, u) at level k serves only elements of motivic degree 2u + k.
        let raised_t: rustc_hash::FxHashSet<i32> = xs.iter().map(|&x| deg[x]).collect();
        hpl.transposed
            .retain(|((_, u, k), _), _| raised_t.contains(&(2 * u + k)));
        let need = xs.iter().map(|&x| ecap[x]).max().unwrap();
        if dual.is_none() {
            hpl.raise(need);
        }
        let ht: rustc_hash::FxHashSet<(i32, i32)> = xs.iter().map(|&x| (hdeg[x], deg[x])).collect();
        eprintln!(
            "raising {} elements in {} (h, t), {} motivic degrees, up to tau^{need}",
            xs.len(),
            ht.len(),
            raised_t.len()
        );
        let powers = ecap.clone();
        if let Some(dual) = &dual {
            chains.transfer(
                &mut hpl, dual, &elems, &id, n_e1, &xs, 2, &powers, &mut cols,
            );
        } else {
            transfer(&mut hpl, &mut cols, &xs, &|x| powers[x]);
        }
    }
    eprintln!("done, {:.1?}", begin.elapsed());
    // HPL_MEMO_DUMP=<file>: every memoised D_m, by Orders::memo_dump.
    if let Ok(p) = std::env::var("HPL_MEMO_DUMP") {
        hpl.orders.memo_dump(std::path::Path::new(&p))?;
    }
    Ok(())
}

/// Writes the transferred complex to `<out>/cells.csv` (weight, filtration, motivic degree of
/// each $E_1$ element), `<out>/delta.csv` (`y,x,e`: $\tau^e y$ in $D x$) and the power each
/// element's differential is exact to, in `<out>/caps.csv` and `<out>/cell_caps.csv`.
fn save_complex(
    out: &std::path::Path,
    weight: &[i32],
    hdeg: &[i32],
    deg: &[i32],
    delta: &[(u32, u32, u32)],
    ecap: &[u32],
    first: u32,
) -> anyhow::Result<()> {
    // caps.csv: the least power over the elements of each (h, t), where above `first`;
    // cell_caps.csv: each element's own power, where above that.
    let mut least: FxHashMap<(i32, i32), u32> = FxHashMap::default();
    for x in 0..ecap.len() {
        let l = least.entry((hdeg[x], deg[x])).or_insert(u32::MAX);
        *l = (*l).min(ecap[x]);
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("caps.csv"))?);
    for ((h, t), c) in &least {
        if *c > first {
            writeln!(f, "{h},{t},{c}")?;
        }
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("cell_caps.csv"))?);
    for x in 0..ecap.len() {
        if ecap[x] > least[&(hdeg[x], deg[x])].max(first) {
            writeln!(f, "{x},{}", ecap[x])?;
        }
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("cells.csv"))?);
    for i in 0..weight.len() {
        writeln!(f, "{},{},{}", weight[i], hdeg[i], deg[i])?;
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("delta.csv"))?);
    for &(y, x, e) in delta {
        writeln!(f, "{y},{x},{e}")?;
    }
    Ok(())
}

/// `HPL_SHARD=i/k`: whether motivic degree `t` is this run's, `t` congruent to `i` mod `k`;
/// every `t` without it. The transferred complex is a sum over `t`, so shards are independent and
/// their generators together are those of one run.
fn in_shard(t: i32) -> bool {
    static SHARD: std::sync::LazyLock<Option<(i32, i32)>> = std::sync::LazyLock::new(|| {
        std::env::var("HPL_SHARD").ok().map(|v| {
            let (i, k) = v.split_once('/').expect("HPL_SHARD=i/k");
            (
                i.parse().expect("HPL_SHARD=i/k"),
                k.parse().expect("HPL_SHARD=i/k"),
            )
        })
    });
    SHARD.is_none_or(|(i, k)| t.rem_euclid(k) == i)
}

/// The key of [`cap_of`] for a power that holds for every $h$ of a motivic degree.
const ALL_H: i32 = i32::MIN;

/// The power the differential out of `(h, t)` is exact to: that of `(h, t)`, else of all of
/// `t`, else `first`.
fn cap_of(caps: &FxHashMap<(i32, i32), u32>, first: u32, h: i32, t: i32) -> u32 {
    caps.get(&(h, t))
        .or_else(|| caps.get(&(ALL_H, t)))
        .copied()
        .unwrap_or(first)
}

/// Reads what [`save_complex`] wrote.
#[allow(clippy::type_complexity)]
fn load_complex(
    dir: &std::path::Path,
) -> anyhow::Result<(
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Vec<(u32, u32, u32)>,
    FxHashMap<(i32, i32), u32>,
    FxHashMap<u32, u32>,
)> {
    let mut cell_caps = FxHashMap::default();
    if let Ok(text) = std::fs::read_to_string(dir.join("cell_caps.csv")) {
        for l in text.lines() {
            let (x, c) = l
                .split_once(',')
                .ok_or_else(|| anyhow::anyhow!("cell_caps.csv: {l}"))?;
            cell_caps.insert(x.parse()?, c.parse()?);
        }
    }
    let mut caps = FxHashMap::default();
    if let Ok(text) = std::fs::read_to_string(dir.join("caps.csv")) {
        for l in text.lines() {
            let v: Vec<i32> = l.split(',').map(|x| x.parse().unwrap()).collect();
            match v[..] {
                [h, t, c] => caps.insert((h, t), c as u32),
                [t, c] => caps.insert((ALL_H, t), c as u32),
                _ => anyhow::bail!("caps.csv: {l}"),
            };
        }
    }
    let (mut weight, mut hdeg, mut deg) = (Vec::new(), Vec::new(), Vec::new());
    for l in std::fs::read_to_string(dir.join("cells.csv"))?.lines() {
        let v: Vec<i32> = l.split(',').map(|x| x.parse().unwrap()).collect();
        weight.push(v[0]);
        hdeg.push(v[1]);
        deg.push(v[2]);
    }
    let mut delta = Vec::new();
    for l in std::fs::read_to_string(dir.join("delta.csv"))?.lines() {
        let v: Vec<u32> = l.split(',').map(|x| x.parse().unwrap()).collect();
        delta.push((v[0], v[1], v[2]));
    }
    Ok((weight, hdeg, deg, delta, caps, cell_caps))
}

/// With `HPL_CHAIN=<dir>`, the transferred differential on the chain side: for each element whose
/// differential the run saved in `dir` made exact to $\tau^2$ or more, and each power $e \ge 2$
/// up to it, the coefficient on each tower alive at the target is $\langle \psi_z, \delta^E_e u_0
/// \rangle = \langle C_0, u_0 \rangle$ for the chain $C_0$ of [`ChainSide::sweep`], with $\psi_z$
/// the tower's functional and $u_0$ the element's cocycle, so that $D$ is lifted only on the
/// cells of the chains pushed. `HPL_CHAIN_CAP` sets the power the lift is made exact to. Compares
/// with the saved differential and reports the sizes.
#[allow(clippy::too_many_arguments)]
fn chain_check(
    hpl: &mut Hpl,
    from: &str,
    store: &ZarrSaveStore,
    algebra: &Arc<MilnorAlgebra>,
    ops: &OpTable,
    tables: &OpTables,
    n_e1: i32,
    elems: &[(i32, i32, u32, i32)],
    id: &FxHashMap<(i32, i32, u32, i32), u32>,
    (weight, hdeg, deg): (&[i32], &[i32], &[i32]),
    begin: Instant,
) -> anyhow::Result<()> {
    let (w0, h0, d0, delta, saved, cell_saved) = load_complex(std::path::Path::new(from))?;
    anyhow::ensure!(
        w0 == weight && h0 == hdeg && d0 == deg,
        "{from} was saved from other E_1 elements"
    );
    anyhow::ensure!(hpl.cap >= 2, "the first power must be at least 2");
    let ecap = cell_powers(&saved, &cell_saved, 1, hdeg, deg);
    let (max_a, max_t) = ScaledExt::backbone_range(n_e1);
    let bsource = BackboneSource::open(store, algebra, ops, max_a, &max_t, None)?;
    let scratch = std::env::temp_dir().join(format!("motivic_hpl_chain_{}", std::process::id()));
    std::fs::create_dir_all(&scratch)?;
    let (dual, _) = ext::ctau_dual::export(
        hpl.q,
        &bsource,
        tables,
        &hpl.cx,
        n_e1,
        &Maps::Products,
        &|_| true,
        &scratch,
        &DualOptions {
            in_flight: 8,
            products: Vec::new(),
        },
    )?;
    std::fs::remove_dir_all(&scratch)?;
    eprintln!("functionals: {:.1?}", begin.elapsed());
    if let Ok(v) = std::env::var("HPL_CHAIN_SHOW") {
        let (a, u) = v.split_once(',').unwrap();
        let (a, u): (i32, i32) = (a.parse()?, u.parse()?);
        let red = hpl.ext.reduced(a, u).unwrap();
        let sp = hpl.space(a, u);
        for i in 0..red.towers.len() {
            let g = red.generator(i);
            eprintln!(
                "ext tower {i}: {:?}, leading {:?} at level {}",
                red.tower(i),
                g.iter().max(),
                sp.level(*g.iter().max().unwrap())
            );
        }
        for (j, z) in dual.towers_at(a, u).iter().enumerate() {
            eprintln!(
                "functional {j}: birth {}, death {}, own {} , {} coordinates",
                sp.level(z.psi()[0]),
                z.death(),
                z.psi()[0],
                z.psi().len()
            );
        }
        return Ok(());
    }
    let start = Instant::now();
    if let Some(cap) = std::env::var("HPL_CHAIN_CAP")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        hpl.raise(cap);
    }
    let mut chains = ChainSide::default();
    let (mut checked, mut agree, mut differ, mut missing) = (0usize, 0usize, 0usize, 0usize);
    let mut want: FxHashMap<(u32, u32), Vec<u32>> = FxHashMap::default();
    for &(y, x, e) in &delta {
        if e >= 2 {
            want.entry((x, e)).or_default().push(y);
        }
    }
    let mut xs: Vec<usize> = (0..elems.len()).filter(|&x| ecap[x] >= 2).collect();
    // By the power each needs, so that the lift is raised only for the elements that need it.
    xs.sort_unstable_by_key(|&x| (ecap[x], elems[x]));
    for x in xs {
        let (a, u, i, k) = elems[x];
        if 2 * u - a < 1 {
            continue;
        }
        if ecap[x] > hpl.cap {
            eprintln!(
                "  raising the lift to tau^{} after {:.1?}: {} classical generators so far",
                ecap[x],
                start.elapsed(),
                hpl.bases.len()
            );
            hpl.raise(ecap[x]);
        }
        let cap = ecap[x].min(hpl.cap);
        let reach = hpl.keys(a, u, k, cap).len() as u32;
        let u0: rustc_hash::FxHashSet<u32> = hpl
            .ext
            .reduced(a, u)
            .unwrap()
            .generator(i as usize)
            .iter()
            .copied()
            .collect();
        for e in 2..=reach {
            let (tk, ta, tu) = (k - 2 * e as i32, a + 2 * e as i32 + 1, u + e as i32);
            let vals = chains.values(hpl, &dual, (a, u, k), e, &u0);
            let mut got = Vec::new();
            for t in chains.towers(hpl, &dual, (ta, tu, tk), &vals) {
                match id.get(&(ta, tu, t as u32, tk)) {
                    Some(&y) => got.push(y),
                    // As in the transfer, targets above the filtrations kept are left out.
                    None if ta + tk > n_e1 + 1 => {}
                    None => {
                        missing += 1;
                        if missing <= 5 {
                            eprintln!(
                                "element {x} {:?}: delta_{e} reaches tower {t} of {:?} at level \
                                 {tk}, not an element",
                                elems[x],
                                (ta, tu)
                            );
                        }
                    }
                }
            }
            got.sort_unstable();
            let mut w = want.remove(&(x as u32, e)).unwrap_or_default();
            w.sort_unstable();
            checked += 1;
            if got == w {
                agree += 1;
            } else {
                differ += 1;
                if differ <= 5 {
                    eprintln!(
                        "element {x} {:?}, delta_{e}: chain side {got:?}, saved {w:?}",
                        elems[x]
                    );
                }
            }
        }
    }
    eprintln!(
        "delta_e, e >= 2, on {checked} (element, e): {agree} agree, {differ} differ, {missing} \
         targets missing; {} saved entries not reached; {:.1?}\n  {} chains swept, {} coordinates \
         pushed, h^T on {} coordinates; {} classical generators lifted; \
         {} D_m memoised, rss {:.1} GB",
        want.len(),
        start.elapsed(),
        chains.swept.len(),
        chains.pushed,
        chains.transposed,
        hpl.bases.len(),
        hpl.orders.memo_len(),
        rss_gb()
    );
    Ok(())
}

/// $h^T$ of the chain `v` given $h e_q$ for every basis cochain $e_q$: the coordinates $q$ with
/// $\langle$ `v`, $h e_q \rangle = 1$.
fn h_transpose_with(cols: &[Vec<u32>], v: &[u32]) -> Vec<u32> {
    let vset: rustc_hash::FxHashSet<u32> = v.iter().copied().collect();
    cols.iter()
        .enumerate()
        .filter(|(_, y)| y.iter().filter(|p| vset.contains(p)).count() % 2 == 1)
        .map(|(q, _)| q as u32)
        .collect()
}

/// Whether `HPL_H_CHECK=1` asks [`Hpl::h_transpose`] to check itself against
/// [`Hpl::homotopy_columns`].
static H_CHECK: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("HPL_H_CHECK").is_ok_and(|v| v == "1"));

/// What the chain side of the transfer keeps between elements.
#[derive(Default)]
struct ChainSide {
    /// For a source key and a power $e$: for each functional alive at the target, its index and
    /// the chain $C_0$ of [`ChainSide::sweep`].
    swept: FxHashMap<(Key, u32), Arc<Vec<(usize, Vec<u32>)>>>,
    /// For a target key: the tower of each functional alive there and the inverse of their
    /// matrix on the tower generators.
    #[allow(clippy::type_complexity)]
    basis: FxHashMap<Key, Arc<(Vec<usize>, Vec<Vec<bool>>)>>,
    /// Coordinates pushed, and coordinates $h^T$ produced.
    pushed: usize,
    transposed: usize,
}

impl ChainSide {
    /// The columns of D on the elements `xs` to the powers `cap`: the powers below `low` kept,
    /// the others computed by [`Self::values`], raising the lift as the powers need.
    #[allow(clippy::too_many_arguments)]
    fn transfer(
        &mut self,
        hpl: &mut Hpl,
        dual: &Exported,
        elems: &[(i32, i32, u32, i32)],
        id: &FxHashMap<(i32, i32, u32, i32), u32>,
        n_e1: i32,
        xs: &[usize],
        low: u32,
        cap: &[u32],
        cols: &mut [Vec<(u32, u32)>],
    ) {
        let start = Instant::now();
        let cpu = cpu_secs();
        let mut xs: Vec<usize> = xs.to_vec();
        xs.sort_unstable_by_key(|&x| (cap[x], elems[x]));
        if std::env::var("HPL_CHAIN_SERIAL").is_err() {
            // The sweeps of the elements needing each power, all at once.
            let mut by_cap: std::collections::BTreeMap<u32, Vec<(Key, u32)>> = Default::default();
            for &x in &xs {
                let (a, u, _, k) = elems[x];
                if 2 * u - a < 1 {
                    continue;
                }
                let reach = hpl.keys(a, u, k, cap[x]).len() as u32;
                for e in low..=reach {
                    by_cap.entry(cap[x]).or_default().push(((a, u, k), e));
                }
            }
            for (c, mut need) in by_cap {
                if c > hpl.cap {
                    hpl.raise(c);
                }
                need.sort_unstable();
                need.dedup();
                need.retain(|ke| !self.swept.contains_key(ke));
                self.sweep_all(hpl, dual, &need);
            }
        }
        eprintln!("  swept in {:.1?}", start.elapsed());
        for x in xs {
            let (a, u, i, k) = elems[x];
            cols[x].retain(|&(_, e)| e < low);
            if 2 * u - a < 1 {
                continue;
            }
            if cap[x] > hpl.cap {
                hpl.raise(cap[x]);
            }
            let reach = hpl.keys(a, u, k, cap[x]).len() as u32;
            let u0: rustc_hash::FxHashSet<u32> = hpl
                .ext
                .reduced(a, u)
                .unwrap()
                .generator(i as usize)
                .iter()
                .copied()
                .collect();
            for e in low..=reach {
                let (tk, ta, tu) = (k - 2 * e as i32, a + 2 * e as i32 + 1, u + e as i32);
                let vals = self.values(hpl, dual, (a, u, k), e, &u0);
                for t in self.towers(hpl, dual, (ta, tu, tk), &vals) {
                    match id.get(&(ta, tu, t as u32, tk)) {
                        Some(&y) => cols[x].push((y, e)),
                        // As in the transfer, targets above the filtrations kept are left out.
                        None => assert!(
                            ta + tk > n_e1 + 1,
                            "delta_{e} of {:?} reached tower {t} of {:?} at level {tk}, not an \
                             element",
                            elems[x],
                            (ta, tu)
                        ),
                    }
                }
            }
        }
        eprintln!(
            "  chain side: {:.1?}, {:.0} s CPU; {} chains swept, {} coordinates pushed, h^T on {} \
             coordinates, lift exact to tau^{}; act: {:?} computed (since \
             cleared, clears)",
            start.elapsed(),
            cpu_secs() - cpu,
            self.swept.len(),
            self.pushed,
            self.transposed,
            hpl.cap,
            hpl.source.act_stats()
        );
        if let Some(thetas) = hpl.thetas {
            eprintln!("  {}", thetas.report());
        }
    }

    /// [`Self::sweep`] for every functional alive at the target of each `(key, e)` of `need`,
    /// one step of all the chains at a time.
    fn sweep_all(&mut self, hpl: &Hpl, dual: &Exported, need: &[(Key, u32)]) {
        use maybe_rayon::prelude::*;
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        let mut jobs: Vec<((Key, u32), usize, Vec<u32>)> = Vec::new();
        for &((a, u, k), e) in need {
            let e_ = e as i32;
            let (ta, tu, tk) = (a + 2 * e_ + 1, u + e_, k - 2 * e_);
            let tspace = hpl.space(ta, tu);
            for (j, z) in dual.towers_at(ta, tu).iter().enumerate() {
                let birth = tspace.level(z.psi()[0]) as i32;
                if !(birth <= tk && tk < z.death() as i32) {
                    continue;
                }
                let psi: Vec<u32> = z
                    .psi()
                    .iter()
                    .copied()
                    .filter(|&p| tspace.level(p) as i32 <= tk)
                    .collect();
                jobs.push((((a, u, k), e), j, psi));
            }
        }
        let (pushed, transposed) = (AtomicUsize::new(0), AtomicUsize::new(0));
        // All the chains take each step together, so that the lifts a step reads are computed
        // before it, each once.
        let target = |((a, u, k), e): (Key, u32)| -> Key {
            let e = e as i32;
            (a + 2 * e + 1, u + e, k - 2 * e)
        };
        hpl.fill(
            jobs.iter()
                .map(|(ke, _, psi)| (target(*ke), &psi[..], ke.1)),
        );
        let mut chains: Vec<Vec<Vec<u32>>> = (&jobs)
            .into_maybe_par_iter()
            .map(|(ke, _, psi)| {
                pushed.fetch_add(psi.len() * ke.1 as usize, Relaxed);
                let push = |m: u32| hpl.push_ready(target(*ke), psi, ke.1 - m);
                (0..ke.1).map(push).collect()
            })
            .collect();
        let top = jobs.iter().map(|(ke, ..)| ke.1).max().unwrap_or(0);
        for m in (1..top).rev() {
            let lifted: Vec<(usize, Key, Vec<u32>)> = (0..jobs.len())
                .filter(|&i| chains[i].get(m as usize).is_some_and(|c| !c.is_empty()))
                .collect::<Vec<_>>()
                .into_maybe_par_iter()
                .map(|i| {
                    let key = target((jobs[i].0.0, m));
                    (i, key, hpl.h_transpose(key, &chains[i][m as usize]))
                })
                .collect();
            hpl.fill(lifted.iter().map(|(_, key, hv)| (*key, &hv[..], m)));
            let pushes: Vec<(usize, Vec<Vec<u32>>)> = lifted
                .into_maybe_par_iter()
                .map(|(i, key, hv)| {
                    transposed.fetch_add(hv.len(), Relaxed);
                    pushed.fetch_add(hv.len() * m as usize, Relaxed);
                    let push = |n: u32| hpl.push_ready(key, &hv, m - n);
                    (i, (0..m).map(push).collect())
                })
                .collect();
            for (i, vs) in pushes {
                for (c, v) in chains[i].iter_mut().zip(vs) {
                    *c = xor(c, &v);
                }
            }
        }
        let done = jobs
            .into_iter()
            .zip(chains)
            .map(|((ke, j, _), mut c)| (ke, j, std::mem::take(&mut c[0])));
        self.pushed += pushed.into_inner();
        self.transposed += transposed.into_inner();
        let mut swept: FxHashMap<(Key, u32), Vec<(usize, Vec<u32>)>> = FxHashMap::default();
        for &ke in need {
            swept.entry(ke).or_default();
        }
        for (ke, j, c0) in done {
            swept.get_mut(&ke).unwrap().push((j, c0));
        }
        self.swept
            .extend(swept.into_iter().map(|(ke, v)| (ke, Arc::new(v))));
    }

    /// The chain $C_0$ on `(a, u)` at level `k` with $\langle C_0, u_0 \rangle = \langle \psi,
    /// \delta^E_e u_0 \rangle$ for every cocycle $u_0$ there, $\psi$ a functional at
    /// $(a + 2e + 1, u + e)$ read at level $k - 2e$: the transpose of the perturbation series,
    /// $C_{e - f} \mathrel{+}= \delta_f^T \psi$, then from $m = e - 1$ down,
    /// $C_{m - f} \mathrel{+}= \delta_f^T h^T C_m$, with $C_m$ on $(a + 2m, u + m)$.
    fn sweep(&mut self, hpl: &mut Hpl, (a, u, k): Key, e: u32, psi: &[u32]) -> Vec<u32> {
        let e_ = e as i32;
        let tkey: Key = (a + 2 * e_ + 1, u + e_, k - 2 * e_);
        let mut c: Vec<Vec<u32>> = vec![Vec::new(); e as usize];
        for f in 1..=e {
            let v = hpl.push(tkey, psi, f);
            self.pushed += psi.len();
            c[(e - f) as usize] = xor(&c[(e - f) as usize], &v);
        }
        for m in (1..e).rev() {
            if c[m as usize].is_empty() {
                continue;
            }
            let m_ = m as i32;
            let hkey: Key = (a + 2 * m_ + 1, u + m_, k - 2 * m_);
            let hv = hpl.h_transpose(hkey, &c[m as usize]);
            self.transposed += hv.len();
            for f in 1..=m {
                let v = hpl.push(hkey, &hv, f);
                self.pushed += hv.len();
                c[(m - f) as usize] = xor(&c[(m - f) as usize], &v);
            }
        }
        std::mem::take(&mut c[0])
    }

    /// The values on $\delta^E_e u_0$ of the functionals alive at the target of `(a, u, k)`, in
    /// their order, for `u0` a cocycle there.
    fn values(
        &mut self,
        hpl: &mut Hpl,
        dual: &Exported,
        key: Key,
        e: u32,
        u0: &rustc_hash::FxHashSet<u32>,
    ) -> Vec<bool> {
        let (a, u, k) = key;
        let e_ = e as i32;
        if !self.swept.contains_key(&(key, e)) {
            let (ta, tu, tk) = (a + 2 * e_ + 1, u + e_, k - 2 * e_);
            let tspace = hpl.space(ta, tu);
            let mut all = Vec::new();
            for (j, z) in dual.towers_at(ta, tu).iter().enumerate() {
                let birth = tspace.level(z.psi()[0]) as i32;
                if !(birth <= tk && tk < z.death() as i32) {
                    continue;
                }
                let psi: Vec<u32> = z
                    .psi()
                    .iter()
                    .copied()
                    .filter(|&p| tspace.level(p) as i32 <= tk)
                    .collect();
                all.push((j, self.sweep(hpl, key, e, &psi)));
            }
            self.swept.insert((key, e), Arc::new(all));
        }
        self.swept[&(key, e)]
            .iter()
            .map(|(_, c)| c.iter().filter(|p| u0.contains(p)).count() % 2 == 1)
            .collect()
    }

    /// The towers of `key` whose coordinates sum to the functional values `vals`, given in the
    /// order of the functionals alive there: they are dual to the towers only up to a
    /// unitriangular change of basis, as in motivic_d3_ctau's DELTA_OUT.
    fn towers(&mut self, hpl: &Hpl, dual: &Exported, key: Key, vals: &[bool]) -> Vec<usize> {
        let (ta, tu, tk) = key;
        let basis = Arc::clone(self.basis.entry(key).or_insert_with(|| {
            let tspace = hpl.space(ta, tu);
            let funcs = dual.towers_at(ta, tu);
            let js: Vec<usize> = (0..funcs.len())
                .filter(|&j| {
                    let birth = tspace.level(funcs[j].psi()[0]) as i32;
                    birth <= tk && tk < funcs[j].death() as i32
                })
                .collect();
            let tred = hpl.ext.reduced(ta, tu).unwrap();
            let tower: Vec<usize> = js
                .iter()
                .map(|&j| {
                    let c = tred.echelon.pivot_column(funcs[j].psi()[0] as usize)?;
                    Some(tred.tower_of(c)? as usize)
                })
                .collect::<Option<_>>()
                .expect("a functional without a tower");
            let m: Vec<Vec<bool>> = js
                .iter()
                .map(|&j| {
                    tower
                        .iter()
                        .map(|&t| {
                            let g: rustc_hash::FxHashSet<u32> =
                                tred.generator(t).iter().copied().collect();
                            funcs[j].psi().iter().filter(|p| g.contains(p)).count() % 2 == 1
                        })
                        .collect()
                })
                .collect();
            Arc::new((
                tower,
                invert(&m).expect("functionals not dual to the towers"),
            ))
        }));
        let (tower, inv) = &*basis;
        assert_eq!(inv.len(), vals.len());
        inv.iter()
            .enumerate()
            .filter(|(_, row)| row.iter().zip(vals).filter(|&(&r, &v)| r && v).count() % 2 == 1)
            .map(|(c, _)| tower[c])
            .collect()
    }
}

/// The inverse over $\mathbb{F}_2$ of a square matrix given by its rows, if it is invertible.
fn invert(m: &[Vec<bool>]) -> Option<Vec<Vec<bool>>> {
    let n = m.len();
    let mut a: Vec<Vec<bool>> = m
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let mut row = r.clone();
            row.extend((0..n).map(|j| j == i));
            row
        })
        .collect();
    for c in 0..n {
        let p = (c..n).find(|&r| a[r][c])?;
        a.swap(c, p);
        for r in 0..n {
            if r != c && a[r][c] {
                let pivot = a[c].clone();
                for (x, y) in a[r].iter_mut().zip(pivot) {
                    *x ^= y;
                }
            }
        }
    }
    Some(a.into_iter().map(|r| r[n..].to_vec()).collect())
}

/// The power each element's differential is exact to, from what [`load_complex`] read.
fn cell_powers(
    caps: &FxHashMap<(i32, i32), u32>,
    cell_caps: &FxHashMap<u32, u32>,
    first: u32,
    hdeg: &[i32],
    deg: &[i32],
) -> Vec<u32> {
    (0..hdeg.len())
        .map(|x| {
            let c = cap_of(caps, first, hdeg[x], deg[x]);
            cell_caps.get(&(x as u32)).map_or(c, |&o| o.max(c))
        })
        .collect()
}

/// The $\mathbb{F}_2[\tau]$-module of the transferred complex, with the differential of each
/// element `x` modulo $\tau^{P + 1}$ for $P$ = `ecap[x]`: writes `<out>/generators.csv` and,
/// given the classical ranks, returns the $(n, s)$ where the classes free or of order above the
/// powers known outnumber them, those where they are fewer, and the module. Inverting $\tau$
/// gives classical Ext, so an excess is a differential not computed, and a shortfall cannot
/// happen.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn report(
    out: &std::path::Path,
    max_n: i32,
    ecap: &[u32],
    weight: &[i32],
    hdeg: &[i32],
    deg: &[i32],
    delta: &[(u32, u32, u32)],
    ranks: Option<&FxHashMap<(i32, i32), usize>>,
) -> anyhow::Result<(Vec<(i32, i32)>, Vec<(i32, i32)>, TauExt)> {
    let max_s = max_n + 2;
    let tau_ext = TauExt::from_complex_truncated(
        weight.to_vec(),
        hdeg.to_vec(),
        deg.to_vec(),
        delta.iter().copied(),
        max_s,
        &|x| ecap[x as usize],
    );
    let mut orders: std::collections::BTreeMap<String, usize> = Default::default();
    let mut free: FxHashMap<(i32, i32), usize> = FxHashMap::default();
    let mut rows = Vec::new();
    for c in &tau_ext.classes {
        if c.n() > max_n || c.h > max_n + 1 || c.n() < 0 {
            continue;
        }
        let order = match c.order {
            Some(o) => o.to_string(),
            None => {
                *free.entry((c.n(), c.h)).or_default() += 1;
                match c.known {
                    u32::MAX => "free".to_string(),
                    p => format!(">{p}"),
                }
            }
        };
        *orders.entry(order.clone()).or_default() += 1;
        rows.push((c.n(), c.h, c.w, order));
    }
    eprintln!("generators by order: {orders:?}");
    // `HPL_REPS=<file>`: the cocycle of each class not hit by the differentials computed, as
    // `h,t,w,cells`, for whatever decides which cells a raise must transfer.
    if let Ok(path) = std::env::var("HPL_REPS") {
        let mut r = std::io::BufWriter::new(std::fs::File::create(path)?);
        for c in tau_ext.classes.iter().filter(|c| c.order.is_none()) {
            let cells: Vec<String> = c.rep.iter().map(u32::to_string).collect();
            writeln!(r, "{},{},{},{}", c.h, c.t, c.w, cells.join(" "))?;
        }
    }
    let (mut bad, mut short) = (Vec::new(), Vec::new());
    if let Some(ranks) = ranks {
        for n in 0..=max_n {
            for s in (0..=max_n + 1).filter(|&s| in_shard(n + s)) {
                let want = ranks.get(&(n, s)).copied().unwrap_or(0);
                let got = free.get(&(n, s)).copied().unwrap_or(0);
                if got > want {
                    bad.push((n, s));
                } else if got < want {
                    short.push((n, s));
                }
            }
        }
        eprintln!(
            "against classical: excess at {} bidegrees {:?}",
            bad.len(),
            &bad[..bad.len().min(20)]
        );
    }
    // `count`: whether the classes free or of order above the power computed in (n, s) are as
    // many as classical Ext there, which makes each of them free.
    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("generators.csv"))?);
    writeln!(f, "n,s,w,order,count")?;
    for (n, h, w, order) in rows {
        let matches = ranks.is_some_and(|r| {
            free.get(&(n, h)).copied().unwrap_or(0) == r.get(&(n, h)).copied().unwrap_or(0)
        });
        writeln!(
            f,
            "{n},{h},{w},{order},{}",
            if matches { "matches" } else { "" }
        )?;
    }
    Ok((bad, short, tau_ext))
}
