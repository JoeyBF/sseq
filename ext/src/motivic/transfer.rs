//! The $E_1$ page of the filtration by powers of $v_0$ with the differential of $A_\mathbb{C}$.

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
};

use maybe_rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use super::tensored::{
    doubled::{DashMap, DoubledLift},
    theta::Thetas,
};
use crate::{
    ctau::{QAlgebra, QMono as CtauMono},
    ctau_dual::Exported,
    ctau_scale::{Complex, NEVER, ScaledExt, Space, StreamedBackbone, cancel_pairs},
    koszul_lift::{Classical, D1Source, Prepared, gen_degree},
    tau_lift::{Backbone, Gen},
};

/// A space of cochains read at one level: filtration, weight, level.
type Key = (i32, i32, i32);

/// A class of $E_1$: filtration, weight, tower and level.
pub type Element = (i32, i32, u32, i32);

/// The elements of $E_1$: each tower at each level it lives at.
pub struct Elements {
    list: Vec<Element>,
    index: FxHashMap<Element, u32>,
    /// The largest filtration of $\mathrm{Ext}$ kept.
    max_s: i32,
}

impl Elements {
    /// Those of filtration at most `max_s` in the motivic degrees that `keep` keeps.
    pub fn new(ext: &ScaledExt, max_s: i32, keep: impl Fn(i32) -> bool) -> Self {
        let mut list: Vec<Element> = Vec::new();
        for &(a, u) in ext.keys() {
            let red = ext.reduced(a, u).unwrap();
            for i in 0..red.towers.len() {
                let (b, len) = red.tower(i);
                let end = if len == NEVER {
                    i32::MAX
                } else {
                    b as i32 + len as i32
                };
                let levels = (b as i32..end.min(max_s - a + 1)).filter(|&k| keep(2 * u + k));
                list.extend(levels.map(|k| (a, u, i as u32, k)));
            }
        }
        let index = (list.iter().zip(0..)).map(|(&x, i)| (x, i)).collect();
        Self { list, index, max_s }
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.list.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// The element of index `i`.
    pub fn get(&self, i: u32) -> Element {
        self.list[i as usize]
    }

    /// The index of an element.
    pub fn index(&self, x: &Element) -> Option<u32> {
        self.index.get(x).copied()
    }

    /// The weights.
    pub fn weights(&self) -> Vec<i32> {
        self.list.iter().map(|x| x.1).collect()
    }

    /// The filtrations in $\mathrm{Ext}$.
    pub fn filtrations(&self) -> Vec<i32> {
        self.list.iter().map(|x| x.0 + x.3).collect()
    }

    /// The motivic degrees.
    pub fn degrees(&self) -> Vec<i32> {
        self.list.iter().map(|x| 2 * x.1 + x.3).collect()
    }
}

/// For each functional alive at the target, its index and the chain $C_0$ of [`Transfer::sweep`].
type Swept = Vec<(usize, Vec<u32>)>;

/// The differential $\sum \tau^e \delta^E_e$ that $D = \sum \tau^e \delta_e$ gives on
/// $E_1 = H(\delta_0)$, by homological perturbation.
///
/// The coefficient of $\delta^E_e u_0$ on a tower is $\langle \psi, \delta^E_e u_0 \rangle =
/// \langle C_0, u_0 \rangle$, for $\psi$ the functional of the tower and $C_0$ a chain that the
/// transpose of the perturbation series makes of it. So $D$ is needed only on the cells of the
/// chains, and there without its terms with a $Q_i$, which [`Thetas`] gives.
pub struct Transfer<'a, B> {
    q: &'a QAlgebra,
    bb: &'a StreamedBackbone,
    cx: &'a Complex,
    ext: &'a ScaledExt,
    source: &'a D1Source<'a, B>,
    thetas: &'a Thetas<'a, B>,
    /// The functionals of the towers.
    dual: &'a Exported,
    /// The classical differential of each generator.
    classical: DashMap<Classical, Arc<Prepared>>,
    /// The terms of $D(x \otimes 1)$ with a power of $\tau$, and the power it is exact to.
    lifted: DashMap<Classical, (Arc<Prepared>, u32)>,
    /// By source and power $e$.
    swept: FxHashMap<(Key, u32), Swept>,
    /// At a key: the functionals alive there, the tower of each, their matrix on the tower
    /// generators and its inverse.
    basis: DashMap<Key, Arc<Pairing>>,
    /// Coordinates pushed, and coordinates $h^T$ produced.
    pushed: usize,
    transposed: usize,
    /// The terms $\tau^p P(R) g$, $p \geq 1$, of $D(x \otimes 1)$ from another lift than
    /// [`Thetas`], so that this transfers the same $D$ as that lift.
    lifts: Option<Box<dyn Fn(Classical) -> Prepared + Sync + 'a>>,
}

impl<'a, B: Backbone + Sync> Transfer<'a, B> {
    /// The transfer to `ext` of the lift `thetas` gives.
    pub fn new(
        (q, bb, cx, ext): (
            &'a QAlgebra,
            &'a StreamedBackbone,
            &'a Complex,
            &'a ScaledExt,
        ),
        source: &'a D1Source<'a, B>,
        thetas: &'a Thetas<'a, B>,
        dual: &'a Exported,
    ) -> Self {
        assert!(cx.attach.is_empty(), "delta_0^T has no attaching maps");
        Self {
            q,
            bb,
            cx,
            ext,
            source,
            thetas,
            dual,
            classical: Default::default(),
            lifted: Default::default(),
            swept: Default::default(),
            basis: Default::default(),
            pushed: 0,
            transposed: 0,
            lifts: None,
        }
    }

    /// The same transfer, with the terms of $D(x \otimes 1)$ with a power of $\tau$ from `lifts`
    /// (all of them, each power at least one), in place of [`Thetas`].
    pub fn with_lifts(mut self, lifts: impl Fn(Classical) -> Prepared + Sync + 'a) -> Self {
        self.lifts = Some(Box::new(lifts));
        self
    }

    /// The columns of the differential on the elements `xs`, as `(y, e)` for $\tau^e y$, for the $e$
    /// from `low` to `cap[x]`.
    pub fn columns(
        &mut self,
        elements: &Elements,
        xs: &[usize],
        low: u32,
        cap: &[u32],
    ) -> Vec<(usize, Vec<(u32, u32)>)> {
        let mut xs: Vec<usize> = xs.to_vec();
        xs.sort_unstable_by_key(|&x| (cap[x], elements.list[x]));
        // Below stem 1 there is nothing to hit.
        let powers = |this: &Self, x: usize| {
            let (a, u, _, k) = elements.list[x];
            let reach = if 2 * u - a < 1 {
                0
            } else {
                this.reach(a, u, k, cap[x])
            };
            low..=reach
        };
        let mut by_cap: BTreeMap<u32, Vec<(Key, u32)>> = Default::default();
        for &x in &xs {
            let (a, u, _, k) = elements.list[x];
            for e in powers(self, x) {
                by_cap.entry(cap[x]).or_default().push(((a, u, k), e));
            }
        }
        for (c, mut need) in by_cap {
            self.thetas.prepare(c);
            need.sort_unstable();
            need.dedup();
            need.retain(|ke| !self.swept.contains_key(ke));
            self.sweep(&need);
        }
        xs.into_iter()
            .map(|x| {
                let (a, u, i, k) = elements.list[x];
                let red = self.ext.reduced(a, u).expect("a tower's space");
                let u0: FxHashSet<u32> = red.generator(i as usize).iter().copied().collect();
                let mut column = Vec::new();
                for e in powers(self, x) {
                    let (ta, tu, tk) = target((a, u, k), e);
                    let values: Vec<bool> = (self.swept[&((a, u, k), e)].iter())
                        .map(|(_, c)| c.iter().filter(|p| u0.contains(p)).count() % 2 == 1)
                        .collect();
                    for t in self.towers((ta, tu, tk), &values) {
                        match elements.index(&(ta, tu, t as u32, tk)) {
                            Some(y) => column.push((y, e)),
                            // Within the filtrations kept, a missing element would make a term
                            // read as zero.
                            None => assert!(
                                ta + tk > elements.max_s,
                                "delta_{e} of {:?} reached tower {t} of {:?} at level {tk}, not \
                                 an element",
                                elements.list[x],
                                (ta, tu)
                            ),
                        }
                    }
                }
                (x, column)
            })
            .collect()
    }

    /// The sizes of what was computed.
    pub fn report(&self) -> String {
        format!(
            "{} chains swept, {} coordinates pushed, h^T on {} coordinates; act: {:?} computed \
             (since cleared, clears)\n  {}",
            self.swept.len(),
            self.pushed,
            self.transposed,
            self.source.act_stats(),
            self.thetas.report()
        )
    }

    /// The cochains of filtration `a`, weight `u`.
    fn space(&self, a: i32, u: i32) -> Arc<Space> {
        self.ext.space(self.q, self.bb, a, u)
    }

    /// The largest $e$ at most `cap` for which $\delta^E_e$ can be nonzero on an element.
    fn reach(&self, a: i32, u: i32, k: i32, cap: u32) -> u32 {
        let within = |e: &u32| {
            let (a, u, k) = target((a, u, k), *e);
            k >= 0 && self.ext.reduced(a, u).is_some()
        };
        (1..=cap).take_while(within).count() as u32
    }

    /// The terms $\tau^p P(R) g$ of $D(x \otimes 1)$ without a $Q_i$: those with $p = 0$ for `pow`
    /// zero, and otherwise those with $1 \leq p \leq$ `pow` and maybe others above. No lock is held
    /// while it is computed, so two threads may both compute it.
    fn lifted(&self, x: Classical, pow: u32) -> Arc<Prepared> {
        if pow == 0 {
            if let Some(b) = self.classical.get(&x) {
                return Arc::clone(&b);
            }
            let b = Arc::new(self.source.classical(x));
            self.classical.insert(x, Arc::clone(&b));
            return b;
        }
        if let Some(b) = self.lifted.get(&x).filter(|b| b.1 >= pow) {
            return Arc::clone(&b.0);
        }
        if let Some(lifts) = &self.lifts {
            let b = Arc::new(lifts(x));
            self.lifted.insert(x, (Arc::clone(&b), u32::MAX));
            return b;
        }
        let b = Arc::new(self.thetas.prepared(x, pow));
        self.lifted.insert(x, (Arc::clone(&b), pow));
        b
    }

    /// Has [`Thetas`] compute what [`Self::push`] reads for each `(key, chain, f)`, through
    /// $\delta_f$.
    fn fill<'c>(&self, pushes: impl Iterator<Item = (Key, &'c [u32], u32)>) {
        if self.lifts.is_some() {
            return;
        }
        let mut want: FxHashMap<Classical, u32> = FxHashMap::default();
        for ((a, u, k), chain, f) in pushes {
            let space = self.space(a, u);
            for &p in chain {
                let (g, _) = cell(self.q, &space, a, p, k);
                let most = want.entry((g.0, g.1)).or_default();
                *most = f.max(*most);
            }
        }
        self.thetas.lift().fill(want.into_iter().collect());
    }

    /// $\delta_f^T$ of the chain with coordinates `chain` at `key`: the coordinates it reaches
    /// at filtration `a - 2f - 1`, weight `u - f`.
    ///
    /// A term of $D$ reaches the cochains on the same cell of the complex, and through each action
    /// into that cell, those on the cell it comes from.
    fn push(&self, key: Key, chain: &[u32], f: u32) -> Vec<u32> {
        let (a, u, k) = key;
        let tgt = self.space(a, u);
        let src = self.space(a - 2 * f as i32 - 1, u - f as i32);
        let mut out = Vec::new();
        for &p in chain {
            let (g, c) = cell(self.q, &tgt, a, p, k);
            let lifted = self.lifted((g.0, g.1), f);
            let actions = self.cx.actions.iter().filter(|x| x.2 == c);
            let through = actions.map(|&(r, from, _)| (r, from));
            for (r, c) in std::iter::once((0, c)).chain(through) {
                for (g2, e) in self.source.transport(&lifted, g, r) {
                    if e == f {
                        out.push(position(self.q, &src, &g2, c));
                    }
                }
            }
        }
        out.sort_unstable();
        cancel_pairs(&mut out);
        out
    }

    /// $h^T$ at `key` of a chain of filtration `a - 1`: the coordinates $q$ of `key` with
    /// $\langle$ `v`, $h e_q \rangle = 1$, for the homotopy $h$ that takes a cochain, less the
    /// combination of columns into `a + 1` with the same $\delta_0$, to the combination of
    /// columns into `key`, dead at the level, that it is.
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
            out = xor(&out, &self.push((a + 1, u, k), &support(&back), 0));
        }
        out
    }

    /// Computes, for each `((a, u, k), e)` of `need` and functional $\psi$ alive at the target of
    /// $\delta^E_e$, the chain $C_0$ with $\langle C_0, u_0 \rangle = \langle \psi, \delta^E_e u_0
    /// \rangle$ for every cocycle $u_0$ there.
    ///
    /// It is the transpose of the perturbation series: $C_{e - f} \mathrel{+}= \delta_f^T \psi$,
    /// then from $m = e - 1$ down, $C_{m - f} \mathrel{+}= \delta_f^T h^T C_m$, with $C_m$ on
    /// $(a + 2m, u + m)$. All the chains take each step together, so that the lifts a step reads
    /// are computed before it, each once.
    fn sweep(&mut self, need: &[(Key, u32)]) {
        let mut jobs: Vec<((Key, u32), usize, Vec<u32>)> = Vec::new();
        for &((a, u, k), e) in need {
            let (ta, tu, tk) = target((a, u, k), e);
            let tspace = self.space(ta, tu);
            for (j, z) in self.dual.towers_at(ta, tu).iter().enumerate() {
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
        self.fill(
            jobs.iter()
                .map(|(ke, _, psi)| (target(ke.0, ke.1), &psi[..], ke.1)),
        );
        let mut chains: Vec<Vec<Vec<u32>>> = (&jobs)
            .into_maybe_par_iter()
            .map(|(ke, _, psi)| {
                pushed.fetch_add(psi.len() * ke.1 as usize, Relaxed);
                let push = |m: u32| self.push(target(ke.0, ke.1), psi, ke.1 - m);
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
                    let key = target(jobs[i].0.0, m);
                    (i, key, self.h_transpose(key, &chains[i][m as usize]))
                })
                .collect();
            self.fill(lifted.iter().map(|(_, key, hv)| (*key, &hv[..], m)));
            let pushes: Vec<(usize, Vec<Vec<u32>>)> = lifted
                .into_maybe_par_iter()
                .map(|(i, key, hv)| {
                    transposed.fetch_add(hv.len(), Relaxed);
                    pushed.fetch_add(hv.len() * m as usize, Relaxed);
                    let push = |n: u32| self.push(key, &hv, m - n);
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
        self.swept.extend(need.iter().map(|&ke| (ke, Vec::new())));
        for (ke, j, c0) in done {
            self.swept.entry(ke).or_default().push((j, c0));
        }
    }

    /// The towers of `key` whose coordinates sum to the functional values `vals`, given in the
    /// order of the functionals alive there: they are dual to the towers only up to a
    /// unitriangular change of basis, as in motivic_d3_ctau's DELTA_OUT.
    fn towers(&self, key: Key, vals: &[bool]) -> Vec<usize> {
        let basis = self.pairing(key);
        assert_eq!(basis.inverse.len(), vals.len());
        (basis.inverse.iter().enumerate())
            .filter(|(_, row)| row.iter().zip(vals).filter(|&(&r, &v)| r && v).count() % 2 == 1)
            .map(|(c, _)| basis.tower[c])
            .collect()
    }

    /// The functionals alive at `key` and how they pair with the towers there.
    fn pairing(&self, key: Key) -> Arc<Pairing> {
        let (ta, tu, tk) = key;
        let (q, bb, ext, dual) = (self.q, self.bb, self.ext, self.dual);
        if let Some(hit) = self.basis.get(&key) {
            return Arc::clone(&hit);
        }
        Arc::clone(&self.basis.entry(key).or_insert_with(|| {
            let tspace = ext.space(q, bb, ta, tu);
            let funcs = dual.towers_at(ta, tu);
            let alive: Vec<usize> = (0..funcs.len())
                .filter(|&j| {
                    let birth = tspace.level(funcs[j].psi()[0]) as i32;
                    birth <= tk && tk < funcs[j].death() as i32
                })
                .collect();
            let tred = ext.reduced(ta, tu).unwrap();
            let tower: Vec<usize> = alive
                .iter()
                .map(|&j| {
                    let c = tred.echelon.pivot_column(funcs[j].psi()[0] as usize)?;
                    Some(tred.tower_of(c)? as usize)
                })
                .collect::<Option<_>>()
                .expect("a functional without a tower");
            let matrix: Vec<Vec<bool>> = alive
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
            let inverse = invert(&matrix).expect("functionals not dual to the towers");
            Arc::new(Pairing {
                alive,
                tower,
                matrix,
                inverse,
            })
        }))
    }

    /// The elements whose sum is the class of the cocycle with the positions `cocycle` of the
    /// space at filtration `a` and weight `u`, read at level `k`: the values of the functionals
    /// alive there on it, taken to towers. Positions above level `k` are zero there.
    pub fn classify(&self, elements: &Elements, (a, u, k): Key, cocycle: &[u32]) -> Vec<u32> {
        if self.ext.reduced(a, u).is_none_or(|r| r.towers.is_empty()) {
            return Vec::new();
        }
        let space = self.ext.space(self.q, self.bb, a, u);
        let set: rustc_hash::FxHashSet<u32> = (cocycle.iter())
            .copied()
            .filter(|&p| space.level(p) as i32 <= k)
            .collect();
        let basis = self.pairing((a, u, k));
        let funcs = self.dual.towers_at(a, u);
        let vals: Vec<bool> = (basis.alive.iter())
            .map(|&j| funcs[j].psi().iter().filter(|p| set.contains(p)).count() % 2 == 1)
            .collect();
        self.towers((a, u, k), &vals)
            .into_iter()
            .filter_map(|t| elements.index(&(a, u, t as u32, k)))
            .collect()
    }

    /// For each functional $\psi$ alive at `key`, the cells of the chain
    /// $p_\infty^T \psi = \sum_n (h^T \delta'^T)^n \psi$ at $\tau = 1$, for $p_\infty = p \sum_n
    /// (\delta' h)^n$ the projection that homological perturbation makes of $p$: the value of
    /// $p_\infty$ of a cocycle on $\psi$ is the sum of its values on those cells. A step
    /// $h^T \delta_f^T$ goes from $(a, u, k)$ to $(a - 2f, u - f, k + 2f)$, keeping the stem and
    /// filtration, so the chains are added
    /// at each key before they leave it, by decreasing $a$. The $\theta_p$ are readied through
    /// `cap`.
    pub fn projection_cells(&self, key: Key, cap: u32) -> Vec<Vec<Gen>> {
        self.thetas.prepare(cap);
        let (a, u, k) = key;
        if self.ext.reduced(a, u).is_none_or(|r| r.towers.is_empty()) {
            return Vec::new();
        }
        let space = self.space(a, u);
        let funcs = self.dual.towers_at(a, u);
        let basis = self.pairing(key);
        let mut out = Vec::new();
        for &j in &basis.alive {
            let psi: Vec<u32> = (funcs[j].psi().iter().copied())
                .filter(|&p| space.level(p) as i32 <= k)
                .collect();
            let mut pending: BTreeMap<(std::cmp::Reverse<i32>, i32, i32), Vec<u32>> =
                BTreeMap::new();
            pending.insert((std::cmp::Reverse(a), u, k), psi);
            let mut cells = Vec::new();
            while let Some(((std::cmp::Reverse(a), u, k), chain)) = pending.pop_first() {
                if chain.is_empty() {
                    continue;
                }
                let here = self.space(a, u);
                for &p in &chain {
                    if here.level(p) as i32 > k {
                        continue;
                    }
                    let (g, c) = cell(self.q, &here, a, p, k);
                    assert_eq!(c, 0, "the comparison at tau = 1 is for the sphere");
                    cells.push(g);
                }
                for f in 1..=cap.min(((a - 1) / 2).max(0) as u32) {
                    let (a2, u2, k2) = (a - 2 * f as i32, u - f as i32, k + 2 * f as i32);
                    if self.ext.reduced(a2, u2).is_none() {
                        continue;
                    }
                    self.fill(std::iter::once(((a, u, k), &chain[..], f)));
                    let pushed = self.push((a, u, k), &chain, f);
                    if pushed.is_empty() {
                        continue;
                    }
                    let lifted = self.h_transpose((a2, u2, k2), &pushed);
                    let slot = pending.entry((std::cmp::Reverse(a2), u2, k2)).or_default();
                    *slot = xor(slot, &lifted);
                }
            }
            out.push(cells);
        }
        out
    }

    /// The elements whose sum has the values `vals` on the functionals alive at `key`, in the order
    /// of [`Self::projection_cells`].
    pub fn elements_of(&self, elements: &Elements, key: Key, vals: &[bool]) -> Vec<u32> {
        let (a, u, k) = key;
        (self.towers(key, vals).into_iter())
            .filter_map(|t| elements.index(&(a, u, t as u32, k)))
            .collect()
    }

    /// The product of the element `x` by a class of $\mathrm{Ext}$ over $A_\mathbb{C}/\tau$ born
    /// at level `shift`, as elements: `map` takes each tower of the export (by filtration,
    /// weight and number) to the towers whose functionals pulled back along the product contain
    /// its own, as the export writes products. The product raises the level by `shift`.
    pub fn product(
        &self,
        elements: &Elements,
        map: &FxHashMap<(i32, i32, u32), Vec<(i32, i32, u32)>>,
        x: Element,
        shift: i32,
    ) -> Vec<u32> {
        let (a, u, t, k) = x;
        let source = self.pairing((a, u, k));
        let Some(col) = source.tower.iter().position(|&s| s == t as usize) else {
            return Vec::new();
        };
        // The values on the product of the functionals at the target, by their number there.
        let mut target: Option<(i32, i32)> = None;
        let mut values: FxHashMap<u32, bool> = FxHashMap::default();
        for (row, &j) in source.alive.iter().enumerate() {
            if !source.matrix[row][col] {
                continue;
            }
            for &(a2, u2, i2) in map.get(&(a, u, j as u32)).map_or(&[][..], Vec::as_slice) {
                assert!(
                    target.is_none_or(|t| t == (a2, u2)),
                    "a product into two spaces"
                );
                target = Some((a2, u2));
                *values.entry(i2).or_default() ^= true;
            }
        }
        let Some((a2, u2)) = target else {
            return Vec::new();
        };
        let k2 = k + shift;
        let tgt = self.pairing((a2, u2, k2));
        let vals: Vec<bool> = (tgt.alive.iter())
            .map(|&j| values.get(&(j as u32)).copied().unwrap_or(false))
            .collect();
        self.towers((a2, u2, k2), &vals)
            .into_iter()
            .filter_map(|t2| elements.index(&(a2, u2, t2 as u32, k2)))
            .collect()
    }
}

impl<B: Backbone + Sync> Transfer<'_, B> {
    /// The part of $H_j^T$ with $\tau^b$ of the chain with coordinates `chain` at `key`, for
    /// $H_j$ the product by $h_j$, $j \geq 1$, on cochains: it reads the coefficient
    /// $\tau^b P^{2^{j-1}}$ of each term of $D$, so it reaches filtration `a - 2b - 1`, weight
    /// `u - b - 2^(j-1)`, level `k + 2b`.
    fn push_h(&self, key: Key, chain: &[u32], j: u32, b: u32) -> Vec<u32> {
        let (a, u, k) = key;
        let tgt = self.space(a, u);
        let src = self.space(a - 2 * b as i32 - 1, u - b as i32 - (1 << (j - 1)));
        let s = crate::ctau::pack([1u32 << (j - 1)]);
        let mut out = Vec::new();
        for &p in chain {
            let (g, c) = cell(self.q, &tgt, a, p, k);
            let lifted = self.lifted((g.0, g.1), b);
            for (g2, e) in self.source.transport(&lifted, g, s) {
                if e == b {
                    out.push(position(self.q, &src, &g2, c));
                }
            }
        }
        out.sort_unstable();
        cancel_pairs(&mut out);
        out
    }

    /// $\iota_\infty^T$ of the chain with coordinates `chain` at `key`: the chains at
    /// $(a - 2j, u - j, k + 2j)$ for each $j \geq 0$, so that the value on the chain of
    /// $\iota_\infty u$, for $u$ a cocycle of $E_1$, is the sum of those of the parts of $u$ there
    /// on them. $\iota_\infty = \sum (h \delta')^n \iota$, so each step is $h^T$ at
    /// $(a + 1, u, k)$ and then $\delta_n^T$.
    pub fn iota_transpose(&self, key: Key, chain: &[u32]) -> Vec<(Key, Vec<u32>)> {
        let (a, u, k) = key;
        let depth = (a.max(0) / 2) as usize;
        let mut chains: Vec<Vec<u32>> = vec![Vec::new(); depth + 1];
        chains[0] = chain.to_vec();
        let at = |j: usize| (a - 2 * j as i32, u - j as i32, k + 2 * j as i32);
        for j in 0..depth {
            if chains[j].is_empty() {
                continue;
            }
            let (aj, uj, kj) = at(j);
            let up = (aj + 1, uj, kj);
            let hv = self.h_transpose(up, &chains[j]);
            if hv.is_empty() {
                continue;
            }
            for n in 1..=(depth - j) as u32 {
                self.fill(std::iter::once((up, &hv[..], n)));
                let v = self.push(up, &hv, n);
                let slot = &mut chains[j + n as usize];
                *slot = xor(slot, &v);
            }
        }
        (chains.into_iter().enumerate())
            .filter(|(_, c)| !c.is_empty())
            .map(|(j, c)| (at(j), c))
            .collect()
    }

    /// The key and coordinate of a cell of the sphere's complex: its space has the filtration of
    /// its classical generator, and the level is the length of its monomial.
    pub fn locate(&self, g: &Gen, deg: i32) -> Option<(Key, u32)> {
        let k: i32 = g.2.iter().map(|&e| e as i32).sum();
        if (deg - k) % 2 != 0 {
            return None;
        }
        let key = (g.0, (deg - k) / 2, k);
        self.ext.reduced(key.0, key.1)?;
        let space = self.space(key.0, key.1);
        Some((key, position(self.q, &space, g, 0)))
    }

    /// The coordinates of the cocycle of the element `x`: its tower's generator.
    pub fn element_cochain(&self, elements: &Elements, x: u32) -> (Key, Vec<u32>) {
        let (a, u, i, k) = elements.get(x);
        let red = self.ext.reduced(a, u).expect("a tower's space");
        let space = self.space(a, u);
        let mut v: Vec<u32> = (red.generator(i as usize).iter().copied())
            .filter(|&p| space.level(p) as i32 <= k)
            .collect();
        v.sort_unstable();
        ((a, u, k), v)
    }

    /// The cells of the cocycle of the element `x` (its tower's generator), as a cocycle of the
    /// sphere's complex: an element of level at most one has no corrections from
    /// $\iota_\infty$.
    pub fn element_cells(&self, elements: &Elements, x: u32) -> Vec<Gen> {
        let ((a, u, k), v) = self.element_cochain(elements, x);
        let space = self.space(a, u);
        v.iter().map(|&p| cell(self.q, &space, a, p, k).0).collect()
    }

    /// The columns of $H_j^E = p_\infty H_j \iota_\infty$, the product by $h_j$ that homological
    /// perturbation transfers to $E_1$, on the elements that `keep` keeps, as `(y, e)` for
    /// $\tau^e y$, for $e$ through `cap`.
    ///
    /// $H_j$ commutes with $D$ since $P^{2^{j-1}}$ is dual to a primitive, so this is a chain map
    /// of the transferred complex. A functional $\psi$ at the target pulls back to the chain
    /// $\iota_\infty^T H_j^T p_\infty^T \psi$, built like that of [`Self::sweep`]: $p_\infty^T$
    /// takes $(a, u, k)$ to $(a - 2F, u - F, k + 2F)$ by the steps $h^T \delta_f^T$, then
    /// [`Self::push_h`], then $\iota_\infty^T$ down to the source.
    pub fn h_columns(
        &self,
        elements: &Elements,
        j: u32,
        cap: u32,
        keep: impl Fn(Element) -> bool,
    ) -> Vec<(u32, Vec<(u32, u32)>)> {
        assert!(j >= 1, "h_0 reads Q_0, which the lifts leave out");
        let push = |key: Key, chain: &[u32], b: u32| self.push_h(key, chain, j, b);
        self.columns_by(elements, (1, 1 << (j - 1), 0), &push, cap, keep)
    }

    /// The part of $H_g^T$ with $	au^b$ of the chain with coordinates `chain` at `key`, for
    /// $H_g$ the pullback along the map $\Phi$ of `map`: the constant terms of $\Phi_b$ on each
    /// cell, of degree that of the cell less `t`.
    fn push_map(
        &self,
        key: Key,
        chain: &[u32],
        map: &(dyn DoubledLift<B> + '_),
        t: i32,
        b: u32,
    ) -> Vec<u32> {
        let (a, u, k) = key;
        let tgt = self.space(a, u);
        let mut out = Vec::new();
        let mut src: Option<(Key, Arc<Space>)> = None;
        for &p in chain {
            let (g, c) = cell(self.q, &tgt, a, p, k);
            for (g2, _) in map.on_cell(b, g).iter() {
                let d2 = gen_degree(g2);
                if d2 != gen_degree(&g) - t {
                    continue;
                }
                let k2: i32 = g2.2.iter().map(|&e| e as i32).sum();
                let key2 = (g2.0, (d2 - k2) / 2, k2);
                let space = match &src {
                    Some((key, space)) if *key == key2 => Arc::clone(space),
                    Some((key, _)) => panic!("a map into {key:?} and {key2:?}"),
                    None => {
                        let space = self.space(key2.0, key2.1);
                        src = Some((key2, Arc::clone(&space)));
                        space
                    }
                };
                out.push(position(self.q, &space, g2, c));
            }
        }
        out.sort_unstable();
        cancel_pairs(&mut out);
        out
    }

    /// The columns of $H_g^E = p_\infty H_g \iota_\infty$, for $H_g$ the pullback along the map of
    /// `map` (a [`super::tensored::map::CellMap`] of a class of filtration `s`, degree `t` and
    /// level `k`), as [`Self::h_columns`] gives them for $h_j$.
    pub fn map_columns(
        &self,
        elements: &Elements,
        map: &(dyn DoubledLift<B> + '_),
        (s, t, k): (i32, i32, i32),
        cap: u32,
        keep: impl Fn(Element) -> bool,
    ) -> Vec<(u32, Vec<(u32, u32)>)> {
        let push = |key: Key, chain: &[u32], b: u32| self.push_map(key, chain, map, t, b);
        self.columns_by(elements, (s - k, (t - k) / 2, k), &push, cap, keep)
    }

    /// The columns of $p_\infty H \iota_\infty$ for an $H$ on cochains that raises the key
    /// $(a, u, k)$ with no power of $\tau$ by `shift` and is pulled back by `push` (the part
    /// with $\tau^b$ of $H^T$ on a chain), on the elements that `keep` keeps, as `(y, e)` for
    /// $\tau^e y$, for $e$ through `cap`.
    fn columns_by(
        &self,
        elements: &Elements,
        (da, du, dk): Key,
        push: &(dyn Fn(Key, &[u32], u32) -> Vec<u32> + Sync),
        cap: u32,
        keep: impl Fn(Element) -> bool,
    ) -> Vec<(u32, Vec<(u32, u32)>)> {
        assert!(self.cx.actions.is_empty(), "products on the sphere only");
        self.thetas.prepare(cap);
        let mut keys: Vec<Key> = (0..elements.len() as u32)
            .map(|i| elements.get(i))
            .filter(|&x| keep(x))
            .map(|(a, u, _, k)| (a, u, k))
            .collect();
        keys.sort_unstable();
        keys.dedup();
        // A job: source key, power, functional number at the target, and the chains at each
        // F of p_infty^T.
        struct Job {
            key: Key,
            e: u32,
            psi: usize,
            p: Vec<Vec<u32>>,
            c: Vec<Vec<u32>>,
        }
        let target = |(a, u, k): Key, e: u32| -> Key {
            let e = e as i32;
            (a + da + 2 * e, u + du + e, k + dk - 2 * e)
        };
        let mut jobs: Vec<Job> = Vec::new();
        for &key in &keys {
            for e in 0..=cap {
                let (ta, tu, tk) = target(key, e);
                if tk < 0 || self.ext.reduced(ta, tu).is_none() {
                    continue;
                }
                let tspace = self.space(ta, tu);
                for (n, z) in self.dual.towers_at(ta, tu).iter().enumerate() {
                    let birth = tspace.level(z.psi()[0]) as i32;
                    if !(birth <= tk && tk < z.death() as i32) {
                        continue;
                    }
                    let psi: Vec<u32> = (z.psi().iter().copied())
                        .filter(|&p| tspace.level(p) as i32 <= tk)
                        .collect();
                    let mut p = vec![Vec::new(); e as usize + 1];
                    p[0] = psi;
                    jobs.push(Job {
                        key,
                        e,
                        psi: n,
                        p,
                        c: vec![Vec::new(); e as usize + 1],
                    });
                }
            }
        }
        let at = |job: &Job, f: u32| -> Key {
            let (ta, tu, tk) = target(job.key, job.e);
            (ta - 2 * f as i32, tu - f as i32, tk + 2 * f as i32)
        };
        // p_infty^T: the chain at F gathers h^T delta_f^T of those at F - f.
        let top = jobs.iter().map(|x| x.e).max().unwrap_or(0);
        for big_f in 1..=top {
            self.fill(jobs.iter().filter(|x| x.e >= big_f).flat_map(|x| {
                (1..=big_f).map(move |f| (at(x, big_f - f), &x.p[(big_f - f) as usize][..], f))
            }));
            let new: Vec<Vec<u32>> = (&jobs)
                .into_maybe_par_iter()
                .map(|x| {
                    if x.e < big_f {
                        return Vec::new();
                    }
                    let mut acc = Vec::new();
                    for f in 1..=big_f {
                        let from = at(x, big_f - f);
                        let chain = &x.p[(big_f - f) as usize];
                        if chain.is_empty()
                            || self
                                .ext
                                .reduced(from.0 - 2 * f as i32, from.1 - f as i32)
                                .is_none()
                        {
                            continue;
                        }
                        let pushed = self.push(from, chain, f);
                        let to = at(x, big_f);
                        acc = xor(&acc, &self.h_transpose(to, &pushed));
                    }
                    acc
                })
                .collect();
            for (x, v) in jobs.iter_mut().zip(new) {
                if x.e >= big_f {
                    x.p[big_f as usize] = v;
                }
            }
        }
        // H_j^T at tau^b from F lands on the chain C_{e - F - b} of the source.
        self.fill(jobs.iter().flat_map(|x| {
            (0..=x.e)
                .flat_map(move |f| (0..=x.e - f).map(move |b| (at(x, f), &x.p[f as usize][..], b)))
        }));
        let hs: Vec<Vec<Vec<u32>>> = (&jobs)
            .into_maybe_par_iter()
            .map(|x| {
                let mut c = vec![Vec::new(); x.e as usize + 1];
                for f in 0..=x.e {
                    if x.p[f as usize].is_empty() {
                        continue;
                    }
                    for b in 0..=x.e - f {
                        let v = push(at(x, f), &x.p[f as usize], b);
                        let m = (x.e - f - b) as usize;
                        c[m] = xor(&c[m], &v);
                    }
                }
                c
            })
            .collect();
        for (x, c) in jobs.iter_mut().zip(hs) {
            x.c = c;
        }
        // iota_infty^T: from m down, C_{m - n} gathers delta_n^T h^T C_m.
        for m in (1..=top).rev() {
            let lifted: Vec<(usize, Key, Vec<u32>)> = (0..jobs.len())
                .filter(|&i| jobs[i].c.get(m as usize).is_some_and(|c| !c.is_empty()))
                .collect::<Vec<_>>()
                .into_maybe_par_iter()
                .map(|i| {
                    let (a, u, k) = jobs[i].key;
                    let key = (a + 2 * m as i32 + 1, u + m as i32, k - 2 * m as i32);
                    (i, key, self.h_transpose(key, &jobs[i].c[m as usize]))
                })
                .collect();
            self.fill(
                lifted
                    .iter()
                    .flat_map(|(_, key, hv)| (1..=m).map(move |n| (*key, &hv[..], n))),
            );
            let pushes: Vec<(usize, Vec<Vec<u32>>)> = lifted
                .into_maybe_par_iter()
                .map(|(i, key, hv)| (i, (1..=m).map(|n| self.push(key, &hv, n)).collect()))
                .collect();
            for (i, vs) in pushes {
                for (n, v) in (1..=m).zip(vs) {
                    let slot = &mut jobs[i].c[(m - n) as usize];
                    *slot = xor(slot, &v);
                }
            }
        }
        // The values of the functionals on each element of a source key, taken to towers.
        let mut by: FxHashMap<(Key, u32), Vec<(usize, Vec<u32>)>> = FxHashMap::default();
        for x in jobs {
            by.entry((x.key, x.e))
                .or_default()
                .push((x.psi, std::mem::take(&mut x.c.into_iter().next().unwrap())));
        }
        let mut out = Vec::new();
        for x in 0..elements.len() as u32 {
            let el = elements.get(x);
            if !keep(el) {
                continue;
            }
            let (a, u, i, k) = el;
            let red = self.ext.reduced(a, u).expect("a tower's space");
            let u0: FxHashSet<u32> = red.generator(i as usize).iter().copied().collect();
            let mut column = Vec::new();
            for e in 0..=cap {
                let Some(list) = by.get(&((a, u, k), e)) else {
                    continue;
                };
                let (ta, tu, tk) = target((a, u, k), e);
                let mut list = list.clone();
                list.sort_unstable_by_key(|x| x.0);
                let values: Vec<bool> = (list.iter())
                    .map(|(_, c)| c.iter().filter(|p| u0.contains(p)).count() % 2 == 1)
                    .collect();
                for t in self.towers((ta, tu, tk), &values) {
                    match elements.index(&(ta, tu, t as u32, tk)) {
                        Some(y) => column.push((y, e)),
                        None => assert!(
                            ta + tk > elements.max_s,
                            "tau^{e} of {el:?} reached tower {t} of {:?}, not an element",
                            (ta, tu, tk)
                        ),
                    }
                }
            }
            out.push((x, column));
        }
        out
    }
}

/// How the functionals alive at a key pair with the towers there.
struct Pairing {
    /// The functionals alive, by their number in the export.
    alive: Vec<usize>,
    /// The tower each of them pivots on.
    tower: Vec<usize>,
    /// Their values on the generators of those towers, by functional then tower.
    matrix: Vec<Vec<bool>>,
    /// The inverse of `matrix`.
    inverse: Vec<Vec<bool>>,
}

/// Where $\delta_e$ takes a space at a level.
fn target((a, u, k): Key, e: u32) -> Key {
    let e = e as i32;
    (a + 2 * e + 1, u + e, k - 2 * e)
}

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

/// Exclusive or of sorted position lists.
fn xor(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut v: Vec<u32> = a.iter().chain(b).copied().collect();
    cancel_pairs(&mut v);
    v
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
