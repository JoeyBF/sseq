//! The first $\tau$-Bockstein differential on $\mathrm{Ext}_P(Q)$ in the Koszul gauge.

use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
};

use algebra::{
    Algebra, MilnorAlgebra, MotivicMilnorAlgebra,
    milnor_algebra::{MilnorBasisElement, PPart},
    motivic::milnor::{Bigraded, product_via_classical},
};
use fp::{prime::TWO, vector::FpVector};
use rustc_hash::FxHashMap;

use crate::{
    algebraic_novikov::{
        ActMemo, ChiTable, Convention, PackedXi, QDOWN_VARS, QDown, QMono, XI_BITS, monomials,
        pack, packed_fits, qmono_len, unpack, v_degree,
    },
    tau_lift::{Backbone, Gen},
};

/// An element of the free $A/\tau$-module on the generators: each generator's coefficient, an
/// element of $A/\tau$ in the Milnor basis.
type Elem = FxHashMap<Gen, FpVector>;

/// A coefficient in $A_\mathbb{C}$: by power of $\tau$, an element of one degree of the basis.
pub type TauCoef = BTreeMap<u32, FpVector>;

/// An element of the free $A_\mathbb{C}$-module on the generators.
pub type TElem = FxHashMap<Gen, TauCoef>;

/// Below this many $P(R)$ in one degree [`D1Source::transport`] acts by each alone, and
/// from it on by all that act nontrivially in the degree: higher makes fewer entries of
/// [`D1Source::acting`], each made for every operation of its degree.
const FEW_OPERATIONS: usize = 4;

/// The $P(R)$ of one degree acting nontrivially on a monomial: the index of $R$ in the Milnor
/// basis, $R$, and what it gives.
pub type Acting = Arc<[(usize, PackedXi, Arc<[QMono]>)]>;

/// The terms of a $D(x \otimes 1)$ that give constants on the cells over $x$, by
/// [`KoszulLift::prepare_transport`].
pub struct Prepared {
    by_r: Vec<(PackedXi, Vec<(Gen, u32)>)>,
    /// The positions in `by_r` by halved degree of $R$, and by $R$.
    by_degree: BTreeMap<i32, Vec<u32>>,
    position: FxHashMap<PackedXi, u32>,
}

impl Prepared {
    /// The terms $\tau^p P(R) g$, given as $(R, g, p)$.
    pub fn new(terms: Vec<(PackedXi, Gen, u32)>) -> Self {
        let mut by_r: FxHashMap<PackedXi, Vec<(Gen, u32)>> = FxHashMap::default();
        for (r, g, p) in terms {
            by_r.entry(r).or_default().push((g, p));
        }
        Self::by_exponents(by_r)
    }

    /// The terms $\tau^p P(R) g$, as $(R, g, p)$.
    pub fn terms(&self) -> impl Iterator<Item = (PackedXi, Gen, u32)> + '_ {
        (self.by_r.iter()).flat_map(|(r, gs)| gs.iter().map(move |&(g, p)| (*r, g, p)))
    }

    /// The terms by their $R$.
    fn by_exponents(by_r: FxHashMap<PackedXi, Vec<(Gen, u32)>>) -> Self {
        let mut by_r: Vec<_> = by_r.into_iter().collect();
        by_r.sort_unstable_by_key(|(r, _)| *r);
        let mut by_degree: BTreeMap<i32, Vec<u32>> = BTreeMap::new();
        for (i, (r, _)) in by_r.iter().enumerate() {
            by_degree.entry(rdeg(*r)).or_default().push(i as u32);
        }
        let position = (by_r.iter().enumerate())
            .map(|(i, (r, _))| (*r, i as u32))
            .collect();
        Self {
            by_r,
            by_degree,
            position,
        }
    }

    /// The number of terms kept.
    pub fn len(&self) -> usize {
        self.by_r.iter().map(|(_, v)| v.len()).sum()
    }

    /// Whether no term was kept.
    pub fn is_empty(&self) -> bool {
        self.by_r.is_empty()
    }
}

/// Adds $\tau^e w$ to the coefficient of `g`.
fn add_tau(e: &mut TElem, g: Gen, pow: u32, w: &FpVector) {
    let c = e.entry(g).or_default();
    match c.get_mut(&pow) {
        Some(v) => {
            v.add(w, 1);
            if v.is_zero() {
                c.remove(&pow);
            }
        }
        None => {
            if !w.is_zero() {
                c.insert(pow, w.clone());
            }
        }
    }
    if c.is_empty() {
        e.remove(&g);
    }
}

/// The halved degree of a monomial in the $v_i$.
fn qdeg(k: &QMono) -> i32 {
    k.iter()
        .enumerate()
        .map(|(i, &e)| e as i32 * v_degree(i))
        .sum()
}

/// The halved degree of a packed $P(R)$.
fn rdeg(r: PackedXi) -> i32 {
    unpack(r)
        .iter()
        .enumerate()
        .map(|(j, &e)| e as i32 * v_degree(j + 1))
        .sum()
}

/// The sub-exponent vectors $R' \leq R$, packed.
pub(crate) fn splits(r: PackedXi) -> Vec<PackedXi> {
    let mut out = vec![0];
    for (j, e) in unpack(r).into_iter().enumerate() {
        let unit = pack(&[vec![0; j], vec![1]].concat());
        out = out
            .into_iter()
            .flat_map(|s| (0..=e as u128).map(move |k| s + k * unit))
            .collect();
    }
    out
}

/// The motivic degree of a generator.
pub fn gen_degree(g: &Gen) -> i32 {
    2 * g.1.0 + 2 * qdeg(&g.2) + qmono_len(&g.2) as i32
}

/// The motivic weight of a generator.
pub fn gen_weight(g: &Gen) -> i32 {
    g.1.0 + qdeg(&g.2)
}

/// The untwisted resolution with the $\tau$-correction built by homological perturbation along
/// the Koszul contraction, so that each correction is a local expression in the backbone.
///
/// Writing $A/\tau$ in the basis $P(R) Q^E$, the Koszul part $D_0$ is right multiplication by the
/// $Q_i$, contracted by $h(P(R) Q^E \otimes \gamma_K) = P(R) Q^{E - e_i} \otimes \gamma_{K + e_i}$
/// for $i$ the first index in $E$ or $K$, when it is in $E$. With $W = D_1^2 / \tau$, the
/// $\tau$-part of the $A_\mathbb{C}$ products of the backbone part $D_1$, the correction is
/// $D_2 + D_3 + \dots$ with
/// $$D_2 = h(W + D_2 D_0), \qquad D_3 = h(D_1 D_2 + D_2 D_1 + D_3 D_0)$$
/// on generators, by induction on the length of $K$. The constant terms of $D_3$ are
/// $\delta_1$.
pub struct KoszulLift {
    /// $A/\tau$.
    algebra: MilnorAlgebra,
    /// The generators by homological degree $a + |K|$ and motivic degree.
    pub gens: Vec<BTreeMap<i32, Vec<Gen>>>,
    /// The terms $P(R') \cdot g'$ of $D_1$ on each generator, for the legacy pages.
    d1: FxHashMap<Gen, Vec<(PackedXi, Gen)>>,
    /// $D_1$ by number, for [`Self::lean`].
    compact: Option<CompactD1>,
    /// $D_2$ and $D_3$ on each generator.
    d2: FxHashMap<Gen, Elem>,
    d3: FxHashMap<Gen, Elem>,
    /// Per degree, built when first asked for by [`Self::bases`]: $P(R) Q^E$ in the Milnor
    /// basis, by Milnor basis label, and the Milnor basis in the basis $P(R) Q^E$.
    bases: Vec<std::sync::OnceLock<(Vec<FpVector>, Vec<FpVector>)>>,
    /// The Milnor indices of the $\tau^1$ part of each $P(R_1) P(R_2)$ asked for, shared by
    /// every [`Pruned`] and cleared past [`TAU_PARTS_LIMIT`] entries.
    tau_parts: dashmap::DashMap<(PackedXi, PackedXi), Arc<[usize]>>,
}

/// How many products [`KoszulLift::tau_parts`] holds before it is cleared: higher keeps more
/// repeats cached, at the cost of memory.
const TAU_PARTS_LIMIT: usize = 1 << 24;

/// $D_1$ on the generators of a box by number: the generators in the order of
/// [`LeanLift::gens`], and on each the terms $P(R') g'$ as the Milnor index of $P(R')$ and the
/// number of $g'$.
struct CompactD1 {
    order: Vec<Gen>,
    id: FxHashMap<Gen, u32>,
    terms: Vec<Vec<(u16, u32)>>,
}

impl KoszulLift {
    /// The lift through homological degree `max_h` and motivic degree `max_t`.
    pub fn new<B: Backbone + Sync>(res: &B, max_h: i32, max_t: i32) -> Self {
        Self::new_box(res, max_h, max_t, i32::MAX, Build::Full)
    }

    /// [`Self::new`] with only the generators of stem at most `max_n`, building what `build`
    /// asks for.
    pub fn new_box<B: Backbone + Sync>(
        res: &B,
        max_h: i32,
        max_t: i32,
        max_n: i32,
        build: Build,
    ) -> Self {
        let algebra = MilnorAlgebra::motivic_mod_tau(Default::default(), false);
        algebra.compute_basis(max_t);

        let source = D1Source::new(res, max_h, max_t);
        let max_d = max_t / 2;

        // Generators, by homological degree and motivic degree.
        let mut gens: Vec<BTreeMap<i32, Vec<Gen>>> = Vec::new();
        let top_h = if build == Build::Bare { -1 } else { max_h + 1 };
        for h in 0..=top_h {
            let mut by_t: BTreeMap<i32, Vec<Gen>> = BTreeMap::new();
            for a in 0..=h {
                let j = (h - a) as u32;
                for t_z in 0..=max_t / 2 {
                    for z in 0..res.num_gens(a, t_z) as u32 {
                        for dd in 0..=max_d {
                            let t = 2 * t_z + 2 * dd + j as i32;
                            if t > max_t {
                                break;
                            }
                            for &k in source.q_by().get(&(j, dd)).into_iter().flatten() {
                                if t - h > max_n {
                                    continue;
                                }
                                by_t.entry(t).or_default().push((a, (t_z, z), k));
                            }
                        }
                    }
                }
            }
            for t in 0..=max_t {
                by_t.entry(t).or_default().sort();
            }
            gens.push(by_t);
        }

        // D_1 on each generator: for the legacy pages by tuple, otherwise by number, with the
        // targets outside the box dropped.
        let terms_of = |g: Gen, out: &mut dyn FnMut(PackedXi, Gen)| source.terms(g, false, out);
        let mut d1: FxHashMap<Gen, Vec<(PackedXi, Gen)>> = FxHashMap::default();
        let mut compact = None;
        if matches!(build, Build::D1 | Build::Full) {
            for by_t in &gens {
                for list in by_t.values() {
                    for &g in list {
                        let mut terms = Vec::new();
                        terms_of(g, &mut |r1, g1| terms.push((r1, g1)));
                        d1.insert(g, terms);
                    }
                }
            }
        } else if matches!(build, Build::Lean | Build::Cells) {
            use maybe_rayon::prelude::*;
            let mut order: Vec<Gen> = gens
                .iter()
                .flat_map(|by_t| by_t.values().flatten().copied())
                .collect();
            order.sort_by_key(|g| (g.0, qmono_len(&g.2), *g));
            let id: FxHashMap<Gen, u32> = order
                .iter()
                .enumerate()
                .map(|(i, g)| (*g, i as u32))
                .collect();
            let p_index: dashmap::DashMap<PackedXi, u16> = Default::default();
            let terms: Vec<Vec<(u16, u32)>> = if build == Build::Cells {
                vec![Vec::new(); order.len()]
            } else {
                order
                    .as_slice()
                    .into_maybe_par_iter()
                    .map(|&g| {
                        let mut v: Vec<(u16, u32)> = Vec::new();
                        terms_of(g, &mut |r1, g1| {
                            let Some(&target) = id.get(&g1) else { return };
                            let pi = *p_index.entry(r1).or_insert_with(|| {
                                let p: Vec<_> = unpack(r1).into_iter().map(|x| x as _).collect();
                                let mut e = MilnorBasisElement {
                                    q_part: 0,
                                    p_part: PPart::from_slice(&p),
                                    degree: 0,
                                };
                                algebra.compute_degree(&mut e);
                                u16::try_from(algebra.basis_element_to_index(&e))
                                    .expect("Milnor index past u16")
                            });
                            v.push((pi, target));
                        });
                        v.shrink_to_fit();
                        v
                    })
                    .collect()
            };
            compact = Some(CompactD1 { order, id, terms });
        }
        if std::env::var("KOSZUL_STATS").is_ok() {
            let n: usize = d1.values().map(Vec::len).sum::<usize>()
                + compact
                    .as_ref()
                    .map_or(0, |c: &CompactD1| c.terms.iter().map(Vec::len).sum());
            eprintln!(
                "new_box: {n} D_1 terms; act memo {} entries; {} up-action blocks",
                source.cached().0,
                source.cached().1
            );
        }

        let mut lift = Self {
            algebra,
            gens,
            d1,
            compact,
            d2: FxHashMap::default(),
            d3: FxHashMap::default(),
            bases: (0..=max_t).map(|_| std::sync::OnceLock::new()).collect(),
            tau_parts: Default::default(),
        };
        if build != Build::Full {
            return lift;
        }
        let engine = MotivicMilnorAlgebra::new();
        engine.compute_basis(max_t);

        // W(g): the τ-part of the A_C products along D_1 D_1.
        let p_index = |algebra: &MilnorAlgebra, r: PackedXi| -> (i32, usize) {
            let p: Vec<_> = unpack(r).into_iter().map(|x| x as _).collect();
            let mut e = MilnorBasisElement {
                q_part: 0,
                p_part: PPart::from_slice(&p),
                degree: 0,
            };
            algebra.compute_degree(&mut e);
            (e.degree, algebra.basis_element_to_index(&e))
        };
        let mut order: Vec<Gen> = lift.d1.keys().copied().collect();
        order.sort_by_key(|g| (g.0, qmono_len(&g.2), *g));
        for &g in &order {
            let mut w = Elem::default();
            for &(r1, g1) in &lift.d1[&g] {
                let (o1, i1) = p_index(&lift.algebra, r1);
                for &(r2, g2) in lift.d1.get(&g1).into_iter().flatten() {
                    let (o2, i2) = p_index(&lift.algebra, r2);
                    // The engine orders its factors oppositely to the Milnor algebra.
                    for idx in engine.product_indexed(o2, i2, o1, i1) {
                        if engine.tau_exponent(o2, i2, o1, i1, idx) == 1 {
                            let dim = lift.algebra.dimension(o1 + o2);
                            w.entry(g2)
                                .or_insert_with(|| FpVector::new(TWO, dim))
                                .add_basis_element(idx, 1);
                        }
                    }
                }
            }
            // D_2 = h(W + Σ Q_i D_2(g_i)).
            let mut arg = w;
            for (i, gi) in lower(&g) {
                if let Some(e) = lift.d2.get(&gi) {
                    let qe = lift.q_mul(i, e, gen_degree(&gi));
                    add_elem(&mut arg, &qe);
                }
            }
            let d2 = lift.contract(&arg, gen_degree(&g));
            lift.d2.insert(g, d2);
        }
        for &g in &order {
            // D_3 = h(D_1 D_2 + D_2 D_1 + Σ Q_i D_3(g_i)).
            let t = gen_degree(&g);
            let mut arg = lift.apply_d1(&lift.d2[&g], t);
            for &(r1, g1) in &lift.d1[&g] {
                if let Some(e) = lift.d2.get(&g1) {
                    let pe = lift.p_mul(r1, e, gen_degree(&g1));
                    add_elem(&mut arg, &pe);
                }
            }
            for (i, gi) in lower(&g) {
                if let Some(e) = lift.d3.get(&gi) {
                    let qe = lift.q_mul(i, e, gen_degree(&gi));
                    add_elem(&mut arg, &qe);
                }
            }
            let d3 = lift.contract(&arg, t);
            lift.d3.insert(g, d3);
        }
        lift
    }

    /// The change of basis between $Q^E P(R)$ (Milnor) and $P(R) Q^E$ in degree `d`: the second
    /// in the first, by Milnor label, and its inverse.
    fn bases(&self, d: usize) -> &(Vec<FpVector>, Vec<FpVector>) {
        self.bases[d].get_or_init(|| {
            let algebra = &self.algebra;
            let d = d as i32;
            let dim = algebra.dimension(d);
            let rows: Vec<FpVector> = (0..dim)
                .map(|i| {
                    let e = algebra.basis_element_from_index(d, i);
                    let mut pe = MilnorBasisElement {
                        q_part: 0,
                        p_part: e.p_part,
                        degree: 0,
                    };
                    algebra.compute_degree(&mut pe);
                    let mut qe = MilnorBasisElement {
                        q_part: e.q_part,
                        p_part: PPart::from_slice(&[]),
                        degree: 0,
                    };
                    algebra.compute_degree(&mut qe);
                    let mut v = FpVector::new(TWO, dim);
                    algebra.multiply_basis_elements(
                        v.as_slice_mut(),
                        1,
                        pe.degree,
                        algebra.basis_element_to_index(&pe),
                        qe.degree,
                        algebra.basis_element_to_index(&qe),
                    );
                    v
                })
                .collect();
            let inverse = invert(&rows);
            (rows, inverse)
        })
    }

    /// The degrees whose change of basis [`Self::bases`] has built, and their dimensions.
    pub fn bases_built(&self) -> Vec<(i32, usize)> {
        (0..self.bases.len())
            .filter(|&d| self.bases[d].get().is_some())
            .map(|d| (d as i32, self.algebra.dimension(d as i32)))
            .collect()
    }

    /// $c \cdot e$ for $c$ the basis element `(deg, idx)`, with `e` of total degree `t`.
    fn left_mul(&self, deg: i32, idx: usize, e: &Elem, t: i32) -> Elem {
        let mut out = Elem::default();
        for (g, v) in e {
            let vd = t - gen_degree(g);
            let dim = self.algebra.dimension(deg + vd);
            let mut w = FpVector::new(TWO, dim);
            for (j, _) in v.iter_nonzero() {
                self.algebra
                    .multiply_basis_elements(w.as_slice_mut(), 1, deg, idx, vd, j);
            }
            if !w.is_zero() {
                add_term(&mut out, *g, &w);
            }
        }
        out
    }

    /// $Q_i \cdot e$, with `e` of total degree `t`.
    fn q_mul(&self, i: usize, e: &Elem, t: i32) -> Elem {
        let mut q = MilnorBasisElement {
            q_part: 1 << i,
            p_part: PPart::from_slice(&[]),
            degree: 0,
        };
        self.algebra.compute_degree(&mut q);
        self.left_mul(q.degree, self.algebra.basis_element_to_index(&q), e, t)
    }

    /// $P(R) \cdot e$, with `e` of total degree `t`.
    fn p_mul(&self, r: PackedXi, e: &Elem, t: i32) -> Elem {
        let p: Vec<_> = unpack(r).into_iter().map(|x| x as _).collect();
        let mut pe = MilnorBasisElement {
            q_part: 0,
            p_part: PPart::from_slice(&p),
            degree: 0,
        };
        self.algebra.compute_degree(&mut pe);
        self.left_mul(pe.degree, self.algebra.basis_element_to_index(&pe), e, t)
    }

    /// $D_1$ on an element of total degree `t`: each coefficient times the terms of $D_1$ on
    /// its generator.
    fn apply_d1(&self, e: &Elem, t: i32) -> Elem {
        let mut out = Elem::default();
        for (g, v) in e {
            let vd = t - gen_degree(g);
            for &(r1, g1) in self.d1.get(g).into_iter().flatten() {
                let p: Vec<_> = unpack(r1).into_iter().map(|x| x as _).collect();
                let mut pe = MilnorBasisElement {
                    q_part: 0,
                    p_part: PPart::from_slice(&p),
                    degree: 0,
                };
                self.algebra.compute_degree(&mut pe);
                let pidx = self.algebra.basis_element_to_index(&pe);
                let mut w = FpVector::new(TWO, self.algebra.dimension(vd + pe.degree));
                for (j, _) in v.iter_nonzero() {
                    self.algebra.multiply_basis_elements(
                        w.as_slice_mut(),
                        1,
                        vd,
                        j,
                        pe.degree,
                        pidx,
                    );
                }
                if !w.is_zero() {
                    add_term(&mut out, g1, &w);
                }
            }
        }
        out
    }

    /// The Koszul contraction $h$ on an element of total degree `t`.
    fn contract(&self, e: &Elem, t: i32) -> Elem {
        let mut out = Elem::default();
        for (g, v) in e {
            let d = (t - gen_degree(g)) as usize;
            // Into the basis P(R) Q^E.
            let mut pq = FpVector::new(TWO, v.len());
            for (j, _) in v.iter_nonzero() {
                pq.add(&self.bases(d).1[j], 1);
            }
            for (l, _) in pq.iter_nonzero() {
                let elt = self.algebra.basis_element_from_index(d as i32, l);
                let (q, k) = (elt.q_part, g.2);
                let first = (0..QDOWN_VARS).find(|&i| q >> i & 1 == 1 || k[i] > 0);
                let Some(i) = first else { continue };
                if q >> i & 1 == 0 {
                    continue;
                }
                let mut k2 = k;
                k2[i] += 1;
                let g2 = (g.0, g.1, k2);
                let mut rest = MilnorBasisElement {
                    q_part: q & !(1 << i),
                    p_part: elt.p_part,
                    degree: 0,
                };
                self.algebra.compute_degree(&mut rest);
                let ri = self.algebra.basis_element_to_index(&rest);
                let w = &self.bases(rest.degree as usize).0[ri];
                add_term(&mut out, g2, w);
            }
        }
        out
    }

    /// The map `targets` from the generators of $M_h$ in degree `t` to those of $M_{h-1}$, by
    /// number, keyed by the target as [`Self::constants`] is.
    fn constants_of(
        &self,
        h: usize,
        t: i32,
        targets: impl Fn(&Gen) -> Vec<Gen>,
    ) -> FxHashMap<usize, Vec<usize>> {
        let index: FxHashMap<Gen, usize> = self.gens[h - 1][&t]
            .iter()
            .enumerate()
            .map(|(i, g)| (*g, i))
            .collect();
        let mut m: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for (i, g) in self.gens[h][&t].iter().enumerate() {
            for g2 in targets(g) {
                if let Some(&j) = index.get(&g2) {
                    m.entry(j).or_default().push(i);
                }
            }
        }
        m
    }

    /// The generators $g'$ of $M_{h-1}$ in degree `t` with $\delta_0 g'^* \ni g^*$ ($D_1$ has a
    /// constant $g'$ on $g$), and likewise for $\delta_1$ from $D_3$.
    fn constants(&self, h: usize, t: i32, which: u8) -> Vec<FxHashMap<usize, Vec<usize>>> {
        let index: FxHashMap<Gen, usize> = self.gens[h - 1][&t]
            .iter()
            .enumerate()
            .map(|(i, g)| (*g, i))
            .collect();
        let mut m: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for (i, g) in self.gens[h][&t].iter().enumerate() {
            let targets: Vec<Gen> = if which == 0 {
                let mut c: FxHashMap<Gen, u8> = FxHashMap::default();
                for &(r, g2) in &self.d1[g] {
                    if r == 0 {
                        *c.entry(g2).or_default() ^= 1;
                    }
                }
                c.into_iter()
                    .filter(|&(_, x)| x == 1)
                    .map(|(g2, _)| g2)
                    .collect()
            } else {
                self.d3
                    .get(g)
                    .into_iter()
                    .flatten()
                    .filter(|(g2, v)| gen_degree(g2) == gen_degree(g) && v.entry(0) == 1)
                    .map(|(g2, _)| *g2)
                    .collect()
            };
            for g2 in targets {
                if let Some(&j) = index.get(&g2) {
                    m.entry(j).or_default().push(i);
                }
            }
        }
        vec![m]
    }

    /// $\dim E_1$ and the rank of $d_1$ out of it by (stem, $s$, weight), for $s$ below the top.
    pub fn pages(&self) -> BTreeMap<(i32, i32, i32), (usize, usize)> {
        self.pages_with(None)
    }

    /// [`Self::pages`] with $\delta_1$ given by generator, as from [`Self::full_delta1`], in
    /// place of the lift's own.
    pub fn pages_with(
        &self,
        delta1: Option<&FxHashMap<Gen, Vec<Gen>>>,
    ) -> BTreeMap<(i32, i32, i32), (usize, usize)> {
        let top = self.gens.len() - 2;
        let mut out = BTreeMap::new();
        let max_t = *self.gens[0].keys().max().unwrap();
        for t in 0..=max_t {
            let n = |h: usize| self.gens[h][&t].len();
            let d0: Vec<FxHashMap<usize, Vec<usize>>> = (0..=top + 1)
                .map(|h| {
                    if h == 0 {
                        FxHashMap::default()
                    } else {
                        self.constants(h, t, 0).remove(0)
                    }
                })
                .collect();
            let d1: Vec<FxHashMap<usize, Vec<usize>>> = (0..=top + 1)
                .map(|h| {
                    if h == 0 {
                        FxHashMap::default()
                    } else if let Some(delta1) = delta1 {
                        self.constants_of(h, t, |g| delta1.get(g).cloned().unwrap_or_default())
                    } else {
                        self.constants(h, t, 1).remove(0)
                    }
                })
                .collect();
            for h in 0..top {
                let mut bound = Echelon::default();
                for g in 0..n(h) {
                    let mut v = FpVector::new(TWO, n(h + 1));
                    for &g2 in d0[h + 1].get(&g).into_iter().flatten() {
                        v.add_basis_element(g2, 1);
                    }
                    bound.insert(v);
                }
                let b_rank = bound.rows.len();
                let weights: std::collections::BTreeSet<i32> =
                    self.gens[h][&t].iter().map(gen_weight).collect();
                for w in weights {
                    let here: Vec<usize> = (0..n(h))
                        .filter(|&g| gen_weight(&self.gens[h][&t][g]) == w)
                        .collect();
                    let incoming: Vec<Vec<usize>> = if h == 0 {
                        Vec::new()
                    } else {
                        (0..n(h - 1))
                            .map(|g| d0[h].get(&g).cloned().unwrap_or_default())
                            .collect()
                    };
                    let reps = cohomology(
                        &here,
                        |g| d0[h + 1].get(&g).cloned().unwrap_or_default(),
                        n(h + 1),
                        incoming,
                        n(h),
                    );
                    if reps.is_empty() {
                        continue;
                    }
                    let mut ech = bound.clone();
                    for rep in &reps {
                        let mut img = FpVector::new(TWO, n(h + 1));
                        for (g, _) in rep.iter_nonzero() {
                            for &g2 in d1[h + 1].get(&g).into_iter().flatten() {
                                img.add_basis_element(g2, 1);
                            }
                        }
                        ech.insert(img);
                    }
                    out.insert(
                        (t - h as i32, h as i32, w),
                        (reps.len(), ech.rows.len() - b_rank),
                    );
                }
            }
        }
        out
    }

    /// Checks $D_0 D_2 + D_2 D_0 = W$ is consistent, by $\delta_0 \delta_1 + \delta_1 \delta_0 = 0$
    /// on cochains: returns the number of generators where it fails.
    pub fn check_cocycle(&self) -> usize {
        let mut bad = 0;
        let top = self.gens.len() - 2;
        let max_t = *self.gens[0].keys().max().unwrap();
        for t in 0..=max_t {
            for h in 1..top {
                // (δ_0 δ_1 + δ_1 δ_0) on each cochain g^* of M_{h-1}, read on M_{h+1}.
                let d0a = self.constants(h, t, 0).remove(0);
                let d1a = self.constants(h, t, 1).remove(0);
                let d0b = self.constants(h + 1, t, 0).remove(0);
                let d1b = self.constants(h + 1, t, 1).remove(0);
                for g in 0..self.gens[h - 1][&t].len() {
                    let mut acc: FxHashMap<usize, u8> = FxHashMap::default();
                    for &m in d0a.get(&g).into_iter().flatten() {
                        for &x in d1b.get(&m).into_iter().flatten() {
                            *acc.entry(x).or_default() ^= 1;
                        }
                    }
                    for &m in d1a.get(&g).into_iter().flatten() {
                        for &x in d0b.get(&m).into_iter().flatten() {
                            *acc.entry(x).or_default() ^= 1;
                        }
                    }
                    if acc.values().any(|&x| x == 1) {
                        bad += 1;
                    }
                }
            }
        }
        bad
    }
}

impl KoszulLift {
    /// The differential of the untwisted resolution lifted to all of $A_\mathbb{C}$, by the same
    /// perturbation to every order: $D_m = h(\sum_{i + j = m} D_i D_j + D_m D_0)$ for $m \geq 2$,
    /// with every product exact in $A_\mathbb{C}$. Returns, for each generator $g$, the
    /// generators $g'$ with a constant $\tau^e g'$ in $D g$: the cochain differential
    /// $\delta = \sum_e \tau^e \delta_e$.
    pub fn all_orders(&self) -> FxHashMap<Gen, Vec<(Gen, u32)>> {
        self.all_orders_capped(i32::MAX / 4, 0)
    }

    /// [`Self::all_orders`], holding each $D_m$ only in coefficient degrees at most `cap` and
    /// forming the arguments of the contraction only in degrees at most `cap + margin`.
    pub fn all_orders_capped(&self, cap: i32, margin: i32) -> FxHashMap<Gen, Vec<(Gen, u32)>> {
        self.all_orders_parts(cap, margin).0
    }

    /// [`Self::all_orders`] and, against it, the same differential predicted from $D(x \otimes 1)$
    /// alone: each term $\tau^e c\, (x' \otimes \gamma_L)$ of it with $c = P(R)$ gives
    /// $\tau^e x' \otimes \gamma_L \gamma_{K'}$ in $\delta(x \otimes \gamma_K)$ for each
    /// $\gamma_{K'}$ in $\chi(P(R)) \gamma_K$. Also returns, by power of $\tau$, how many terms of
    /// the $D(x \otimes 1)$ have a $Q$ in their coefficient, which the prediction drops.
    pub fn all_orders_transported<B: Backbone>(
        &self,
        source: &D1Source<B>,
    ) -> (
        FxHashMap<Gen, Vec<(Gen, u32)>>,
        FxHashMap<Gen, Vec<(Gen, u32)>>,
        BTreeMap<u32, usize>,
    ) {
        let (exact, d) = self.all_orders_parts(i32::MAX / 4, 0);
        // D(x (x) 1) on the cells with K = 0, summed over m.
        let mut base: FxHashMap<Gen, TElem> = FxHashMap::default();
        for dm in &d {
            for (g, e) in dm {
                if g.2.iter().any(|&x| x > 0) {
                    continue;
                }
                let b = base.entry(*g).or_default();
                for (g2, c) in e {
                    for (&pow, v) in c {
                        add_tau(b, *g2, pow, v);
                    }
                }
            }
        }
        let mut with_q: BTreeMap<u32, usize> = BTreeMap::new();
        for (g, e) in &base {
            for (g2, c) in e {
                let deg = gen_degree(g) - gen_degree(g2);
                for (&pow, v) in c {
                    for (i, _) in v.iter_nonzero() {
                        if self.algebra.basis_element_from_index(deg, i).q_part != 0 {
                            *with_q.entry(pow).or_default() += 1;
                        }
                    }
                }
            }
        }
        let empty = TElem::default();
        let predicted = exact
            .keys()
            .chain(self.d1.keys())
            .copied()
            .collect::<rustc_hash::FxHashSet<Gen>>()
            .into_iter()
            .map(|g| {
                let b = base.get(&(g.0, g.1, Default::default())).unwrap_or(&empty);
                (g, self.transport(source, b, g))
            })
            .filter(|(_, v)| !v.is_empty())
            .collect();
        (exact, predicted, with_q)
    }

    /// The cochain differential on the cell $g = x \otimes \gamma_K$, as `(g', e)` with
    /// $\tau^e g'$ in $D g$ constant, from `base` $= D(x \otimes 1)$: each term
    /// $\tau^e P(R) (x' \otimes \gamma_L)$ of it gives $\tau^e x' \otimes \gamma_L \gamma_{K'}$
    /// for each $\gamma_{K'}$ in $\chi(P(R)) \gamma_K$. Terms with a $Q$ give no constants.
    pub fn transport<B: Backbone>(
        &self,
        source: &D1Source<B>,
        base: &TElem,
        g: Gen,
    ) -> Vec<(Gen, u32)> {
        let t = gen_degree(&(g.0, g.1, Default::default()));
        let mut c: FxHashMap<(Gen, u32), u8> = FxHashMap::default();
        for (g2, coef) in base {
            let deg = t - gen_degree(g2);
            for (&pow, v) in coef {
                for (i, _) in v.iter_nonzero() {
                    let e = self.algebra.basis_element_from_index(deg, i);
                    if e.q_part != 0 {
                        continue;
                    }
                    let p: Vec<u32> = e.p_part.iter().map(|x| x as u32).collect();
                    for &k2 in source.act(pack(&p), g.2).iter() {
                        let mut k = g2.2;
                        let mut odd = true;
                        for j in 0..k.len() {
                            odd &= k[j] & k2[j] == 0;
                            k[j] += k2[j];
                        }
                        if odd {
                            *c.entry(((g2.0, g2.1, k), pow)).or_default() ^= 1;
                        }
                    }
                }
            }
        }
        let mut v: Vec<(Gen, u32)> = c
            .into_iter()
            .filter(|&(_, x)| x == 1)
            .map(|(k, _)| k)
            .collect();
        v.sort_unstable();
        v
    }

    /// The constant terms of [`Self::all_orders_capped`] and every $D_m$ it built, $m \ge 1$.
    fn all_orders_parts(
        &self,
        cap: i32,
        margin: i32,
    ) -> (FxHashMap<Gen, Vec<(Gen, u32)>>, Vec<FxHashMap<Gen, TElem>>) {
        let arg_cap = cap + margin;
        let max_t = *self.gens[0].keys().max().unwrap();
        let engine = MotivicMilnorAlgebra::new();
        engine.compute_basis(max_t);
        // a · b in A_C, the Milnor algebra's order: the engine's is opposite.
        let mul = |d1: i32, i1: usize, d2: i32, i2: usize| -> Vec<(usize, u32)> {
            engine
                .product_indexed(d2, i2, d1, i1)
                .into_iter()
                .map(|idx| (idx, engine.tau_exponent(d2, i2, d1, i1, idx)))
                .collect()
        };
        let dim = |d: i32| self.algebra.dimension(d);
        // c · e, for c a coefficient of degree dc and e of total degree t.
        let left = |c: &TauCoef, dc: i32, e: &TElem, t: i32, arg_cap: i32| -> TElem {
            let mut out = TElem::default();
            for (g, v) in e {
                let vd = t - gen_degree(g);
                if dc + vd > arg_cap {
                    continue;
                }
                for (&e1, cv) in c {
                    for (i1, _) in cv.iter_nonzero() {
                        for (&e2, w) in v {
                            for (i2, _) in w.iter_nonzero() {
                                for (idx, x) in mul(dc, i1, vd, i2) {
                                    let mut u = FpVector::new(TWO, dim(dc + vd));
                                    u.set_entry(idx, 1);
                                    add_tau(&mut out, *g, e1 + e2 + x, &u);
                                }
                            }
                        }
                    }
                }
            }
            out
        };
        let unit = |d: i32, idx: usize| -> TauCoef {
            let mut v = FpVector::new(TWO, dim(d));
            v.set_entry(idx, 1);
            [(0, v)].into_iter().collect()
        };
        let p_of = |r: PackedXi| -> (i32, usize) {
            let p: Vec<_> = unpack(r).into_iter().map(|x| x as _).collect();
            let mut e = MilnorBasisElement {
                q_part: 0,
                p_part: PPart::from_slice(&p),
                degree: 0,
            };
            self.algebra.compute_degree(&mut e);
            (e.degree, self.algebra.basis_element_to_index(&e))
        };
        let q_of = |i: usize| -> (i32, usize) {
            let mut e = MilnorBasisElement {
                q_part: 1 << i,
                p_part: PPart::from_slice(&[]),
                degree: 0,
            };
            self.algebra.compute_degree(&mut e);
            (e.degree, self.algebra.basis_element_to_index(&e))
        };
        // D_1 on an element of total degree t: each coefficient times P(R') at the target.
        let apply_d1 = |e: &TElem, t: i32| -> TElem {
            let mut out = TElem::default();
            for (g, v) in e {
                let vd = t - gen_degree(g);
                for &(r1, g1) in self.d1.get(g).into_iter().flatten() {
                    let (pd, pi) = p_of(r1);
                    if vd + pd > arg_cap {
                        continue;
                    }
                    for (&e1, w) in v {
                        for (i, _) in w.iter_nonzero() {
                            for (idx, x) in mul(vd, i, pd, pi) {
                                let mut u = FpVector::new(TWO, dim(vd + pd));
                                u.set_entry(idx, 1);
                                add_tau(&mut out, g1, e1 + x, &u);
                            }
                        }
                    }
                }
            }
            out
        };
        // The Koszul contraction, power by power of τ.
        let contract = |e: &TElem, t: i32| -> TElem {
            let mut out = TElem::default();
            for (g, c) in e {
                for (&pow, w) in c {
                    let single: Elem = [(*g, w.clone())].into_iter().collect();
                    for (g2, v) in self.contract(&single, t) {
                        add_tau(&mut out, g2, pow, &v);
                    }
                }
            }
            out
        };

        let mut order: Vec<Gen> = self.d1.keys().copied().collect();
        order.sort_by_key(|g| (g.0, qmono_len(&g.2), *g));
        let max_a = order.iter().map(|g| g.0).max().unwrap_or(0) as usize;
        // d[m][g] = D_m(g), for m >= 1.
        let mut d: Vec<FxHashMap<Gen, TElem>> = vec![FxHashMap::default(); max_a + 1];
        for &g in &order {
            let _ = gen_degree(&g);
            let mut e = TElem::default();
            for &(r1, g1) in &self.d1[&g] {
                let (pd, pi) = p_of(r1);
                if pd > cap {
                    continue;
                }
                for (pow, v) in unit(pd, pi) {
                    add_tau(&mut e, g1, pow, &v);
                }
            }
            d[1].insert(g, e);
        }
        for &g in &order {
            let t = gen_degree(&g);
            for m in 2..=g.0 as usize {
                let mut arg = TElem::default();
                for i in 1..m {
                    let inner = &d[m - i][&g];
                    let term = if i == 1 {
                        apply_d1(inner, t)
                    } else {
                        let mut acc = TElem::default();
                        for (g2, c) in inner {
                            let dc = t - gen_degree(g2);
                            if let Some(dg2) = d[i].get(g2) {
                                for (g3, v) in left(c, dc, dg2, gen_degree(g2), arg_cap) {
                                    for (pow, w) in v {
                                        add_tau(&mut acc, g3, pow, &w);
                                    }
                                }
                            }
                        }
                        acc
                    };
                    for (g3, v) in term {
                        for (pow, w) in v {
                            add_tau(&mut arg, g3, pow, &w);
                        }
                    }
                }
                for (i, gi) in lower(&g) {
                    if let Some(dm) = d[m].get(&gi) {
                        let (qd, qi) = q_of(i);
                        for (g3, v) in left(&unit(qd, qi), qd, dm, gen_degree(&gi), i32::MAX) {
                            for (pow, w) in v {
                                add_tau(&mut arg, g3, pow, &w);
                            }
                        }
                    }
                }
                let mut dm = contract(&arg, t);
                dm.retain(|g3, _| t - gen_degree(g3) <= cap);
                d[m].insert(g, dm);
            }
        }

        if std::env::var("KOSZUL_POWERS").is_ok() {
            // Nonzero entries of each D_m by power of tau, on all cells and on those with K = 0.
            for (m, dm) in d.iter().enumerate() {
                let mut all: BTreeMap<u32, usize> = BTreeMap::new();
                let mut base: BTreeMap<u32, usize> = BTreeMap::new();
                for (g, e) in dm {
                    for c in e.values() {
                        for (&pow, v) in c {
                            let n = v.iter_nonzero().count();
                            *all.entry(pow).or_default() += n;
                            if g.2.iter().all(|&x| x == 0) {
                                *base.entry(pow).or_default() += n;
                            }
                        }
                    }
                }
                eprintln!("D_{m} by power of tau: all {all:?}; K = 0 {base:?}");
            }
        }
        if std::env::var("KOSZUL_STATS").is_ok() {
            for (m, dm) in d.iter().enumerate() {
                let (mut gens, mut terms, mut nz, mut bits) = (0usize, 0usize, 0usize, 0usize);
                let mut maxdeg = 0;
                for (g, e) in dm {
                    if e.is_empty() {
                        continue;
                    }
                    gens += 1;
                    for (g2, c) in e {
                        maxdeg = maxdeg.max(gen_degree(g) - gen_degree(g2));
                        for v in c.values() {
                            terms += 1;
                            nz += v.iter_nonzero().count();
                            bits += v.len();
                        }
                    }
                }
                eprintln!(
                    "D_{m}: {gens} gens, {terms} (g', tau) terms, {nz} nonzero, {bits} bits, max coefficient degree {maxdeg}"
                );
            }
        }
        // The constant terms of every D_m.
        let mut delta: FxHashMap<Gen, Vec<(Gen, u32)>> = FxHashMap::default();
        for dm in &d {
            for (g, e) in dm {
                for (g2, c) in e {
                    if gen_degree(g2) != gen_degree(g) {
                        continue;
                    }
                    for (&pow, v) in c {
                        if v.entry(0) == 1 {
                            delta.entry(*g).or_default().push((*g2, pow));
                        }
                    }
                }
            }
        }
        (delta, d)
    }

    /// $\mathrm{Ext}$ of the cochain complex with differential $\delta$ at $\tau = 1$, by
    /// (stem, $s$), for $s$ below the top: the classical $\mathrm{Ext}_A$.
    pub fn classical(
        &self,
        delta: &FxHashMap<Gen, Vec<(Gen, u32)>>,
    ) -> BTreeMap<(i32, i32), usize> {
        let top = self.gens.len() - 2;
        let max_t = *self.gens[0].keys().max().unwrap();
        let mut out = BTreeMap::new();
        for t in 0..=max_t {
            let n = |h: usize| self.gens[h][&t].len();
            let rank = |h: usize| -> usize {
                // δ: V^h → V^{h+1}, row g2 (in V^h) has entries at the g in V^{h+1}.
                let index: FxHashMap<Gen, usize> = self.gens[h][&t]
                    .iter()
                    .enumerate()
                    .map(|(i, g)| (*g, i))
                    .collect();
                let mut rows = vec![FpVector::new(TWO, n(h + 1)); n(h)];
                for (j, g) in self.gens[h + 1][&t].iter().enumerate() {
                    for (g2, _) in delta.get(g).into_iter().flatten() {
                        if let Some(&i) = index.get(g2) {
                            rows[i].add_basis_element(j, 1);
                        }
                    }
                }
                let mut ech = Echelon::default();
                rows.into_iter().filter(|r| ech.insert(r.clone())).count()
            };
            let ranks: Vec<usize> = (0..=top).map(rank).collect();
            for h in 0..top {
                let dim = n(h) - ranks[h] - if h > 0 { ranks[h - 1] } else { 0 };
                if dim > 0 {
                    out.insert((t - h as i32, h as i32), dim);
                }
            }
        }
        out
    }
}

/// The generators $g$ with $K$ lowered by one $v_i$, and the $i$.
fn lower(g: &Gen) -> Vec<(usize, Gen)> {
    (0..QDOWN_VARS)
        .filter(|&i| g.2[i] > 0)
        .map(|i| {
            let mut k = g.2;
            k[i] -= 1;
            (i, (g.0, g.1, k))
        })
        .collect()
}

/// Adds `w` to the coefficient of `g`.
fn add_term(e: &mut Elem, g: Gen, w: &FpVector) {
    match e.get_mut(&g) {
        Some(v) => {
            v.add(w, 1);
            if v.is_zero() {
                e.remove(&g);
            }
        }
        None => {
            if !w.is_zero() {
                e.insert(g, w.clone());
            }
        }
    }
}

/// `a += b`.
fn add_elem(a: &mut Elem, b: &Elem) {
    for (g, v) in b {
        add_term(a, *g, v);
    }
}

/// The inverse of an invertible matrix over $\mathbb{F}_2$ given by its rows.
fn invert(rows: &[FpVector]) -> Vec<FpVector> {
    let n = rows.len();
    let mut m: Vec<FpVector> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let mut v = FpVector::new(TWO, 2 * n);
            for (j, _) in r.iter_nonzero() {
                v.set_entry(j, 1);
            }
            v.set_entry(n + i, 1);
            v
        })
        .collect();
    for col in 0..n {
        let p = (col..n)
            .find(|&i| m[i].entry(col) == 1)
            .expect("invertible");
        m.swap(col, p);
        let pivot = m[col].clone();
        for (i, row) in m.iter_mut().enumerate() {
            if i != col && row.entry(col) == 1 {
                row.add(&pivot, 1);
            }
        }
    }
    // Row operations took [M | I] to [I | M^{-1}]: row i expresses basis element i.
    m.iter()
        .map(|row| {
            let mut v = FpVector::new(TWO, n);
            for j in 0..n {
                if row.entry(n + j) == 1 {
                    v.set_entry(j, 1);
                }
            }
            v
        })
        .collect()
}

/// Row-echelon form over $\mathbb{F}_2$.
#[derive(Default, Clone)]
struct Echelon {
    /// Rows with distinct pivots.
    rows: Vec<(usize, FpVector)>,
}

impl Echelon {
    /// Adds `v`, returning whether it was independent of the rows.
    fn insert(&mut self, mut v: FpVector) -> bool {
        for (p, row) in &self.rows {
            if v.entry(*p) == 1 {
                v.add(row, 1);
            }
        }
        match v.first_nonzero() {
            Some((p, _)) => {
                self.rows.push((p, v));
                true
            }
            None => false,
        }
    }
}

/// Representatives of $\ker \delta_0 / \operatorname{im} \delta_0$ on the cochains `here`.
fn cohomology(
    here: &[usize],
    out: impl Fn(usize) -> Vec<usize>,
    next_dim: usize,
    incoming: Vec<Vec<usize>>,
    dim: usize,
) -> Vec<FpVector> {
    let mut ech: Vec<(usize, FpVector)> = Vec::new();
    let mut kernel = Vec::new();
    for &g in here {
        let mut v = FpVector::new(TWO, next_dim + dim);
        for g2 in out(g) {
            v.add_basis_element(g2, 1);
        }
        v.add_basis_element(next_dim + g, 1);
        for (p, row) in &ech {
            if v.entry(*p) == 1 {
                v.add(row, 1);
            }
        }
        match v.first_nonzero() {
            Some((p, _)) if p < next_dim => ech.push((p, v)),
            _ => {
                let mut k = FpVector::new(TWO, dim);
                for (j, _) in v.iter_nonzero() {
                    k.set_entry(j - next_dim, 1);
                }
                kernel.push(k);
            }
        }
    }
    let mut basis = Echelon::default();
    for gs in incoming {
        let mut v = FpVector::new(TWO, dim);
        for g in gs {
            v.add_basis_element(g, 1);
        }
        basis.insert(v);
    }
    kernel
        .into_iter()
        .filter(|k| basis.insert(k.clone()))
        .collect()
}

/// A term $\tau^e\, b \cdot g$ of an element of the free $A_\mathbb{C}$-module on the generators:
/// the generator's number in [`LeanLift::gens`], the index of the Milnor basis element $b$ in its
/// degree (fixed by the generator and the element's degree), and $e$.
pub type Term = (u32, u16, u8);

/// Sorts `v` and cancels equal terms in pairs.
fn normalize(v: &mut Vec<Term>) {
    v.sort_unstable();
    let mut out = 0;
    let mut i = 0;
    while i < v.len() {
        let mut j = i;
        while j < v.len() && v[j] == v[i] {
            j += 1;
        }
        if (j - i) % 2 == 1 {
            v[out] = v[i];
            out += 1;
        }
        i = j;
    }
    v.truncate(out);
}

/// The lifted differential $D = D_0 + D_1 + D_2 + \cdots$ of the untwisted resolution over
/// $A_\mathbb{C}$, on every generator of a box, with sparse terms.
pub struct LeanLift {
    /// The generators, by $(a, |K|)$ and then as tuples.
    pub gens: Vec<Gen>,
    /// The number of each generator.
    pub id: FxHashMap<Gen, u32>,
    /// The motivic degree of each generator.
    pub deg: Vec<i32>,
    /// $D_m(g)$ at `d[g][m - 1]`, each sorted.
    pub d: Vec<Vec<Vec<Term>>>,
    /// The Koszul part $D_0(g) = \sum_l Q_l g_l$, with $g_l$ the generator with $K$ lowered by
    /// $v_l$; the terms whose $Q_l$ lies above the box are omitted.
    pub d0: Vec<Vec<Term>>,
}

impl LeanLift {
    /// The constant terms of $D$: $\delta = \sum_e \tau^e \delta_e$ on the cochains, as
    /// `(g, g', e)` with $\tau^e g'$ in $D g$.
    pub fn delta(&self) -> Vec<(u32, u32, u8)> {
        let mut out = Vec::new();
        for (g, dg) in self.d.iter().enumerate() {
            for dm in dg {
                for &(g2, idx, e) in dm {
                    if self.deg[g2 as usize] == self.deg[g] {
                        debug_assert_eq!(idx, 0);
                        out.push((g as u32, g2, e));
                    }
                }
            }
        }
        out
    }

    /// The number of terms held.
    pub fn num_terms(&self) -> usize {
        self.d.iter().flatten().map(Vec::len).sum()
    }
}

/// Values computed once each, by a degree, a number below a bound, and an index that has a range
/// for each such pair, allocated when the pair is first asked for.
pub(crate) struct Slots<T> {
    bound: usize,
    pairs: Vec<OnceLock<Box<[OnceLock<Short<T>>]>>>,
}

/// A short slice held in place, a longer one on the heap: most products and contractions have a
/// term or two, and reading one in place saves following a pointer.
enum Short<T> {
    Inline(u8, [T; SHORT]),
    Heap(Box<[T]>),
}

/// The longest slice a [`Short`] holds in place.
const SHORT: usize = 3;

impl<T: Copy + Default> Short<T> {
    /// `v`, in place if it is short enough.
    fn new(v: Box<[T]>) -> Self {
        if v.len() <= SHORT {
            let mut a = [T::default(); SHORT];
            a[..v.len()].copy_from_slice(&v);
            Self::Inline(v.len() as u8, a)
        } else {
            Self::Heap(v)
        }
    }

    /// The slice held.
    fn get(&self) -> &[T] {
        match self {
            Self::Inline(n, a) => &a[..*n as usize],
            Self::Heap(v) => v,
        }
    }
}

impl<T: Copy + Default> Slots<T> {
    /// No values yet, for degrees below `degrees` and numbers below `bound`.
    pub(crate) fn new(degrees: usize, bound: usize) -> Self {
        Self {
            bound,
            pairs: (0..degrees * bound).map(|_| OnceLock::new()).collect(),
        }
    }

    /// The value at `at` for the degree and number `pair`, of the `len()` there are.
    pub(crate) fn get(
        &self,
        (d, i): (i32, usize),
        len: impl FnOnce() -> usize,
        at: usize,
        make: impl FnOnce() -> Box<[T]>,
    ) -> &[T] {
        let pair = self.pairs[d as usize * self.bound + i]
            .get_or_init(|| (0..len()).map(|_| OnceLock::new()).collect());
        pair[at].get_or_init(|| Short::new(make())).get()
    }
}

/// The positions of the ones of `v`.
pub(crate) fn ones(v: &[u64]) -> impl Iterator<Item = u32> + '_ {
    (0..).zip(v).flat_map(|(i, &word)| {
        let next = |w: &u64| Some(w & (w - 1)).filter(|&w| w != 0);
        let rest = std::iter::successors(Some(word).filter(|&w| w != 0), next);
        rest.map(move |w| 64 * i + w.trailing_zeros())
    })
}

impl KoszulLift {
    /// [`Self::all_orders`] with sparse terms, memoised products and the generators of one
    /// $(a, |K|)$ in parallel, keeping every $D_m$; takes $D_1$ out of `self`.
    pub fn lean(&mut self) -> LeanLift {
        self.lean_with(true)
    }

    /// [`Self::lean`] without the higher $D_m$: the generators, their degrees and $D_0$ only.
    pub fn lean_cells(&mut self) -> LeanLift {
        self.lean_with(false)
    }

    /// [`Self::lean`], computing the higher $D_m$ only if `higher`.
    fn lean_with(&mut self, higher: bool) -> LeanLift {
        use maybe_rayon::prelude::*;

        let compact = self.compact.take();
        let (gens, id) = match &compact {
            Some(c) => (c.order.clone(), c.id.clone()),
            None => {
                let mut gens: Vec<Gen> = self.d1.keys().copied().collect();
                gens.sort_by_key(|g| (g.0, qmono_len(&g.2), *g));
                let id: FxHashMap<Gen, u32> = gens
                    .iter()
                    .enumerate()
                    .map(|(i, g)| (*g, i as u32))
                    .collect();
                (gens, id)
            }
        };
        let deg: Vec<i32> = gens.iter().map(gen_degree).collect();
        let max_t = *self.gens[0].keys().max().unwrap();
        let engine = MotivicMilnorAlgebra::new();
        engine.compute_basis(max_t);

        let p_of = |r: PackedXi| -> (i32, u16) {
            let p: Vec<_> = unpack(r).into_iter().map(|x| x as _).collect();
            let mut e = MilnorBasisElement {
                q_part: 0,
                p_part: PPart::from_slice(&p),
                degree: 0,
            };
            self.algebra.compute_degree(&mut e);
            (e.degree, self.algebra.basis_element_to_index(&e) as u16)
        };
        let q_of: Vec<(i32, u16)> = (0..QDOWN_VARS)
            .map(|i| {
                let mut e = MilnorBasisElement {
                    q_part: 1 << i,
                    p_part: PPart::from_slice(&[]),
                    degree: 0,
                };
                self.algebra.compute_degree(&mut e);
                if e.degree > max_t {
                    return (e.degree, u16::MAX);
                }
                (e.degree, self.algebra.basis_element_to_index(&e) as u16)
            })
            .collect();
        // D_1 by number: (degree and index of P(R'), target), targets outside the box dropped.
        let d1: Vec<Vec<(i32, u16, u32)>> = match compact {
            Some(c) => c
                .terms
                .into_iter()
                .enumerate()
                .map(|(g, v)| {
                    v.into_iter()
                        .map(|(pi, t)| (deg[g] - deg[t as usize], pi, t))
                        .collect()
                })
                .collect(),
            None => gens
                .iter()
                .map(|g| {
                    self.d1[g]
                        .iter()
                        .filter_map(|&(r, g1)| {
                            let &t = id.get(&g1)?;
                            let (pd, pi) = p_of(r);
                            Some((pd, pi, t))
                        })
                        .collect()
                })
                .collect(),
        };
        self.d1 = FxHashMap::default();
        let this: &Self = self;

        let dim = |d: i32| this.algebra.dimension(d);
        // a · b in A_C, the powers of τ given by the weights; the engine's order is opposite.
        let products = Slots::new((max_t + 1) as usize, (max_t + 1) as usize);
        let mul = |d1: i32, i1: u16, d2: i32, i2: u16| -> &[u16] {
            let make = || {
                let (x, y) = (
                    *engine.basis_element(d2, i2 as usize),
                    *engine.basis_element(d1, i1 as usize),
                );
                product_via_classical(y.0, x.0)
                    .into_iter()
                    .map(|(z, _)| {
                        let idx = engine.index_of(d1 + d2, &z);
                        let idx = idx.expect("product landed outside the basis");
                        u16::try_from(idx).expect("Milnor index past u16")
                    })
                    .collect()
            };
            let at = i1 as usize * dim(d2) + i2 as usize;
            products.get((d1, d2 as usize), || dim(d1) * dim(d2), at, make)
        };
        // The Koszul contraction of b in degree d on a generator whose K first has index
        // `min_k`: for each term, the index i moved into K and the Milnor indices of the rest.
        let contractions = Slots::new((max_t + 1) as usize, QDOWN_VARS + 1);
        let make_contraction = |d: i32, c: u16, min_k: u8| -> Box<[(u8, u16)]> {
            let mut out = Vec::new();
            for (l, _) in this.bases(d as usize).1[c as usize].iter_nonzero() {
                let elt = this.algebra.basis_element_from_index(d, l);
                let q = elt.q_part;
                if q == 0 {
                    continue;
                }
                let low_q = q.trailing_zeros() as u8;
                if low_q > min_k {
                    continue;
                }
                let i = low_q as u32;
                let mut rest = MilnorBasisElement {
                    q_part: q & !(1 << i),
                    p_part: elt.p_part,
                    degree: 0,
                };
                this.algebra.compute_degree(&mut rest);
                let ri = this.algebra.basis_element_to_index(&rest);
                for (j, _) in this.bases(rest.degree as usize).0[ri].iter_nonzero() {
                    out.push((i as u8, j as u16));
                }
            }
            out.into()
        };
        let contract_basis = |d: i32, c: u16, min_k: u8| -> &[(u8, u16)] {
            let make = || make_contraction(d, c, min_k);
            contractions.get((d, min_k as usize), || dim(d), c as usize, make)
        };
        let min_k =
            |k: &QMono| -> u8 { (0..QDOWN_VARS).find(|&i| k[i] > 0).unwrap_or(QDOWN_VARS) as u8 };
        // The power of τ on a term follows from the weights: that of an operation is its number
        // of ξ's, which the engine may count negatively.
        let weight: Vec<i32> = gens.iter().map(gen_weight).collect();
        let operation_weights: Vec<Vec<i32>> = (0..=max_t)
            .map(|d| {
                (0..dim(d))
                    .map(|i| engine.basis_element(d, i).bidegree().1.abs())
                    .collect()
            })
            .collect();
        let zeros = |d: i32| -> Box<[u64]> { vec![0; dim(d).div_ceil(64)].into() };

        let mut layers: Vec<Vec<u32>> = Vec::new();
        let mut last = None;
        for (i, g) in gens.iter().enumerate() {
            let key = (g.0, qmono_len(&g.2));
            if last != Some(key) {
                layers.push(Vec::new());
                last = Some(key);
            }
            layers.last_mut().unwrap().push(i as u32);
        }
        let d: Vec<std::sync::OnceLock<Vec<Vec<Term>>>> = (0..gens.len())
            .map(|_| std::sync::OnceLock::new())
            .collect();
        let get = |g: u32, m: usize| -> &[Term] {
            d[g as usize]
                .get()
                .and_then(|v| v.get(m - 1))
                .map_or(&[], Vec::as_slice)
        };
        for layer in layers.iter().filter(|_| higher) {
            layer.into_maybe_par_iter().for_each(|&gi| {
                let g = gens[gi as usize];
                let t = deg[gi as usize];
                let mut dm: Vec<Vec<Term>> = Vec::new();
                let mut first: Vec<Term> = d1[gi as usize]
                    .iter()
                    .map(|&(_, pi, g1)| (g1, pi, 0))
                    .collect();
                normalize(&mut first);
                dm.push(first);
                let lowered: Vec<(usize, u32)> = lower(&g)
                    .into_iter()
                    .filter_map(|(l, gl)| Some((l, *id.get(&gl)?)))
                    .collect();
                for m in 2..=g.0 as usize {
                    // By generator, the basis elements on it.
                    let mut arg: FxHashMap<u32, Box<[u64]>> = FxHashMap::default();
                    // Adds each of `left`, of degree `dl`, times the terms `right` on `g2`.
                    let mut add = |dl: i32, left: &[Term], g2: u32, right: &[Term]| {
                        for right in right.chunk_by(|a, b| a.0 == b.0) {
                            let g3 = right[0].0;
                            let dr = deg[g2 as usize] - deg[g3 as usize];
                            let v = arg.entry(g3).or_insert_with(|| zeros(dl + dr));
                            for &(_, c, _) in left {
                                for &(_, c2, _) in right {
                                    for &idx in mul(dl, c, dr, c2) {
                                        v[idx as usize / 64] ^= 1 << (idx % 64);
                                    }
                                }
                            }
                        }
                    };
                    for i in 1..m {
                        for left in dm[m - i - 1].chunk_by(|a, b| a.0 == b.0) {
                            let g2 = left[0].0;
                            add(t - deg[g2 as usize], left, g2, get(g2, i));
                        }
                    }
                    for &(l, gl) in &lowered {
                        let (qd, qi) = q_of[l];
                        add(qd, &[(gl, qi, 0)], gl, get(gl, m));
                    }
                    let mut sum: FxHashMap<u32, Box<[u64]>> = FxHashMap::default();
                    for (g3, v) in arg {
                        let gen3 = gens[g3 as usize];
                        let dd = t - deg[g3 as usize];
                        let min_k = min_k(&gen3.2);
                        // The generator with K raised by each v_i, once needed.
                        let mut raised = [None; QDOWN_VARS];
                        for c in ones(&v) {
                            for &(i, j) in contract_basis(dd, c as u16, min_k) {
                                let g4 = *raised[i as usize].get_or_insert_with(|| {
                                    let mut k2 = gen3.2;
                                    k2[i as usize] += 1;
                                    id.get(&(gen3.0, gen3.1, k2)).copied()
                                });
                                if let Some(g4) = g4 {
                                    let v = sum.entry(g4);
                                    let v = v.or_insert_with(|| zeros(t - deg[g4 as usize]));
                                    v[j as usize / 64] ^= 1 << (j % 64);
                                }
                            }
                        }
                    }
                    let mut out: Vec<Term> = Vec::new();
                    for (&g4, v) in &sum {
                        let power = weight[gi as usize] - weight[g4 as usize];
                        let weights = &operation_weights[(t - deg[g4 as usize]) as usize];
                        out.extend(ones(v).map(|j| {
                            let e = u8::try_from(power - weights[j as usize]);
                            (g4, j as u16, e.expect("a negative power of tau"))
                        }));
                    }
                    out.sort_unstable();
                    out.shrink_to_fit();
                    dm.push(out);
                }
                while dm.last().is_some_and(Vec::is_empty) && dm.len() > 1 {
                    dm.pop();
                }
                dm.shrink_to_fit();
                d[gi as usize].set(dm).unwrap();
            });
        }
        let d0 = gens
            .iter()
            .map(|g| {
                let mut v: Vec<Term> = lower(g)
                    .into_iter()
                    .filter(|&(l, _)| q_of[l].1 != u16::MAX)
                    .filter_map(|(l, gl)| Some((*id.get(&gl)?, q_of[l].1, 0)))
                    .collect();
                v.sort_unstable();
                v
            })
            .collect();
        LeanLift {
            gens,
            id,
            deg,
            d: d.into_iter()
                .map(|x| x.into_inner().unwrap_or_default())
                .collect(),
            d0,
        }
    }
}

/// What [`KoszulLift::new_box`] builds beyond the generators.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Build {
    /// Only the algebra and its tables, for [`KoszulLift::delta1_on`] with a [`D1Source`].
    Bare,
    /// The generators only, for [`KoszulLift::d3_by_cocycles`] with a [`D1Source`].
    Gens,
    /// $D_1$ by number only, for [`KoszulLift::lean`].
    Lean,
    /// The generators by number only, for [`KoszulLift::lean_cells`], which needs no $D_1$.
    Cells,
    /// $D_1$ by generator only.
    D1,
    /// $D_1$ by generator, $W$, $D_2$ and $D_3$, for [`KoszulLift::pages`].
    Full,
}

/// The terms $P(R') g'$ of $D_1$ on one cell.
pub type D1Terms = Arc<[(PackedXi, Gen)]>;

/// A generator $x$ of the backbone $P_a$, as `(a, (t, index))`.
pub type Classical = (i32, (i32, u32));

/// The up-action of one $P(S)$ on the monomials of one length and degree: for each $K$, the $K'$
/// whose down-action contains it.
type UpBlock = FxHashMap<QMono, Vec<QMono>>;

/// $D_1$ on any cell, computed from the backbone when asked: each term $P(R) x$ of $dz$ gives
/// $P(R_1) (a - 1, x, K')$ for each split $R = R_1 + R_2$, each $S$ in $\chi(R_2)$ and each $K'$
/// that the down-action of $P(S)$ takes to $K$.
pub struct D1Source<'r, B> {
    res: &'r B,
    /// The range the monomial tables cover: `max_h` and `max_t` of [`Self::new`].
    range: (i32, i32),
    /// The monomials by length and halved degree, $v_0$ explicit, built on first use by
    /// [`Self::q_by`].
    q_by: std::sync::OnceLock<FxHashMap<(u32, i32), Vec<QMono>>>,
    /// The down-action, built on first use: only [`Self::up_by_blocks`] reads it.
    q_down: std::sync::OnceLock<QDown>,
    memo: ActMemo,
    /// The up-action by $(S, |K|, \deg)$, built a block at a time and shared by the threads.
    blocks: dashmap::DashMap<(PackedXi, u32, i32), Arc<UpBlock>>,
    chi: ChiTable,
    /// $\chi(\xi^S)$ for the $S$ that [`Self::acting`] met.
    conjugates: dashmap::DashMap<PackedXi, Arc<[PackedXi]>>,
    acting: dashmap::DashMap<(QMono, i32), Acting, rustc_hash::FxBuildHasher>,
    /// [`Self::act`] by $(R, K)$, cleared past [`ACT_LIMIT`] entries.
    acted: dashmap::DashMap<(PackedXi, QMono), Arc<[QMono]>, rustc_hash::FxBuildHasher>,
    /// Entries put in `acted` since it was last cleared, and how many times it was cleared.
    acted_count: (
        std::sync::atomic::AtomicUsize,
        std::sync::atomic::AtomicUsize,
    ),
}

/// How many results [`D1Source::act`] keeps: higher saves recomputing the up-action of a
/// $\chi(P(R))$ on a $\gamma_K$ seen before, at the cost of memory.
/// `ACT_LIMIT=<k>` sets it to $2^k$.
static ACT_LIMIT: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
    1 << std::env::var("ACT_LIMIT")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(25)
});

impl<'r, B: Backbone> D1Source<'r, B> {
    /// For the cells of homological degree through `max_h` and motivic degree through `max_t`.
    pub fn new(res: &'r B, max_h: i32, max_t: i32) -> Self {
        Self {
            res,
            range: (max_h, max_t),
            q_by: Default::default(),
            q_down: Default::default(),
            memo: ActMemo::default(),
            blocks: Default::default(),
            chi: ChiTable::new(max_t / 2),
            conjugates: Default::default(),
            acting: Default::default(),
            acted: Default::default(),
            acted_count: Default::default(),
        }
    }

    /// The monomials by length and halved degree, $v_0$ explicit.
    pub fn q_by(&self) -> &FxHashMap<(u32, i32), Vec<QMono>> {
        self.q_by.get_or_init(|| self.build_q_by())
    }

    /// The down-action on the monomials of the range.
    fn q_down(&self) -> &QDown {
        let (max_h, max_t) = self.range;
        self.q_down
            .get_or_init(|| QDown::new(max_h as u32 + 2, |_| max_t / 2, Convention::Xi))
    }

    /// The table [`Self::q_by`] returns.
    fn build_q_by(&self) -> FxHashMap<(u32, i32), Vec<QMono>> {
        let (max_h, max_t) = self.range;
        let max_d = max_t / 2;
        let mut q_by: FxHashMap<(u32, i32), Vec<QMono>> = FxHashMap::default();
        for (d, bucket) in monomials(max_h as u32 + 2, |_| max_d).iter().enumerate() {
            for m in bucket {
                let len: u32 = m.iter().sum();
                for j in len..=max_h as u32 + 2 {
                    if 2 * d as i32 + j as i32 > max_t {
                        break;
                    }
                    let mut q = [0u16; QDOWN_VARS];
                    for (i, &e) in m.iter().enumerate() {
                        q[i] = e as u16;
                    }
                    q[0] += (j - len) as u16;
                    q_by.entry((j, d as i32)).or_default().push(q);
                }
            }
        }
        q_by
    }

    /// The terms $P(R) y$ of $dx$, as [`Prepared`] terms at $\tau^0$.
    pub fn classical(&self, x: Classical) -> Prepared {
        let terms = self.res.terms(x.0, x.1.0, x.1.1);
        Prepared::new(
            terms
                .into_iter()
                .map(|(r, y)| (r, (x.0 - 1, y, Default::default()), 0))
                .collect(),
        )
    }

    /// The terms $\tau^p g'$ on the cochain on `g` of the differential whose terms on its classical
    /// generator are `prep`, for a cochain on a cell of a module: of each $P(R)$ with
    /// $R \ge S$, the part $P(S)$ acts on the module cell (by the Cartan formula, through
    /// $\chi(P(S))$, which the caller reads off the module) and $\chi(P(R - S))$ on $\gamma_K$.
    pub fn transport(&self, prep: &Prepared, g: Gen, s: PackedXi) -> Vec<(Gen, u32)> {
        let mut all: Vec<(Gen, u32)> = Vec::new();
        let mut add = |terms: &[(Gen, u32)], k2s: &[QMono]| {
            for k2 in k2s {
                for &(g2, pow) in terms {
                    let mut k = g2.2;
                    let mut odd = true;
                    for j in 0..k.len() {
                        odd &= k[j] & k2[j] == 0;
                        k[j] += k2[j];
                    }
                    if odd {
                        all.push(((g2.0, g2.1, k), pow));
                    }
                }
            }
        };
        let ds = rdeg(s);
        for (&d, of_d) in prep.by_degree.range(ds..) {
            if of_d.len() < FEW_OPERATIONS {
                for &i in of_d {
                    let (r, terms) = &prep.by_r[i as usize];
                    if packed_fits(s, *r) {
                        add(terms, &self.act(*r - s, g.2));
                    }
                }
            } else {
                for (_, r, k2s) in self.acting(g.2, d - ds).iter() {
                    if let Some(&i) = prep.position.get(&(r + s)) {
                        add(&prep.by_r[i as usize].1, k2s);
                    }
                }
            }
        }
        all.sort_unstable();
        all.chunk_by(|a, b| a == b)
            .filter(|run| run.len() % 2 == 1)
            .map(|run| run[0])
            .collect()
    }

    /// The monomials $K'$ that the down-action of $P(S)$ takes to `k`.
    pub fn up(&self, s: PackedXi, k: QMono) -> Vec<QMono> {
        if s == 0 {
            return vec![k];
        }
        let direct = up_direct(s, &k);
        if !*UP_CHECK {
            return direct;
        }
        let mut want = self.up_by_blocks(s, k);
        want.sort_unstable();
        let mut got = direct.clone();
        got.sort_unstable();
        assert_eq!(got, want, "up_direct({s:#x}, {k:?})");
        direct
    }

    /// [`Self::up`] by transposing the down-action over a whole bucket of monomials, cached per
    /// bucket: the reference [`up_direct`] is checked against with `UP_CHECK=1`.
    fn up_by_blocks(&self, s: PackedXi, k: QMono) -> Vec<QMono> {
        let key = (s, qmono_len(&k), qdeg(&k) + rdeg(s));
        let block = match self.blocks.get(&key) {
            Some(b) => Arc::clone(&b),
            None => {
                let (s, len, d2) = key;
                let mut block = UpBlock::default();
                for k2 in self.q_by().get(&(len, d2)).into_iter().flatten() {
                    for out in self.q_down().act_memo(s, k2, &self.memo, 1 << 22).iter() {
                        let mut out = *out;
                        out[0] += (len - qmono_len(&out)) as u16;
                        block.entry(out).or_default().push(*k2);
                    }
                }
                let block = Arc::new(block);
                self.blocks.insert(key, Arc::clone(&block));
                block
            }
        };
        block.get(&k).cloned().unwrap_or_default()
    }

    /// $\chi(P(R))$ acting on $\gamma_K$, as $D_1$ untwists $P(R) (x' \otimes \gamma_K)$: the
    /// $\gamma_{K'}$ with odd coefficient.
    pub fn act(&self, r: PackedXi, k: QMono) -> Arc<[QMono]> {
        if let Some(v) = self.acted.get(&(r, k)) {
            return Arc::clone(&v);
        }
        let mut all: Vec<QMono> = Vec::new();
        for &s in self.chi.get(r) {
            all.extend(self.up(s, k));
        }
        all.sort_unstable();
        let v: Arc<[QMono]> = all
            .chunk_by(|a, b| a == b)
            .filter(|run| run.len() % 2 == 1)
            .map(|run| run[0])
            .collect();
        use std::sync::atomic::Ordering::Relaxed;
        if self.acted_count.0.fetch_add(1, Relaxed) > *ACT_LIMIT {
            self.acted_count.0.store(0, Relaxed);
            self.acted_count.1.fetch_add(1, Relaxed);
            self.acted.clear();
        }
        self.acted.insert((r, k), Arc::clone(&v));
        v
    }

    /// [`Self::act`] on `k` of every $P(R)$ of halved degree `d`.
    pub fn acting(&self, k: QMono, d: i32) -> Acting {
        if let Some(v) = self.acting.get(&(k, d)) {
            return Arc::clone(&v);
        }
        let rs = self.chi.exponents(d);
        let mut all: FxHashMap<PackedXi, Vec<QMono>> = FxHashMap::default();
        for &s in rs {
            let ks = self.up(s, k);
            if ks.is_empty() {
                continue;
            }
            let conjugates = match self.conjugates.get(&s) {
                Some(v) => Arc::clone(&v),
                None => {
                    let v: Arc<[PackedXi]> = self.chi.conjugate(&unpack(s)).into();
                    self.conjugates.insert(s, Arc::clone(&v));
                    v
                }
            };
            for &r in conjugates.iter() {
                all.entry(r).or_default().extend(&ks);
            }
        }
        let v: Acting = if all.is_empty() {
            Arc::default()
        } else {
            (rs.iter().enumerate())
                .filter_map(|(i, r)| {
                    let mut ks = all.remove(r)?;
                    ks.sort_unstable();
                    let ks: Arc<[QMono]> = ks
                        .chunk_by(|a, b| a == b)
                        .filter(|run| run.len() % 2 == 1)
                        .map(|run| run[0])
                        .collect();
                    (!ks.is_empty()).then_some((i, *r, ks))
                })
                .collect()
        };
        self.acting.insert((k, d), Arc::clone(&v));
        v
    }

    /// How many `(monomial, degree)` [`Self::acting`] holds, and the operations in them.
    pub fn acting_stats(&self) -> (usize, usize) {
        let ops = self.acting.iter().map(|v| v.value().len()).sum();
        (self.acting.len(), ops)
    }

    /// The terms of $D_1$ on `g`, passed to `out`; only those with $R_1 = 0$, which give
    /// $\delta_0$, when `constants`.
    pub fn terms(&self, g: Gen, constants: bool, out: &mut dyn FnMut(PackedXi, Gen)) {
        let (a, (t_z, z), k) = g;
        if a == 0 {
            return;
        }
        for (r, x) in self.res.terms(a, t_z, z) {
            for r1 in splits(r) {
                if constants && r1 != 0 {
                    continue;
                }
                for &s in self.chi.get(r - r1) {
                    for &k2 in self.up(s, k).iter() {
                        out(r1, (a - 1, x, k2));
                    }
                }
            }
        }
    }

    /// The cells $g'$ with $g'^*$ in $\delta_0 g^*$: the terms of $D_1$ on `g` with $R_1 = 0$,
    /// counted mod 2.
    pub fn constants(&self, g: Gen) -> Vec<Gen> {
        let mut c: FxHashMap<Gen, u8> = FxHashMap::default();
        self.terms(g, true, &mut |_, g2| *c.entry(g2).or_default() ^= 1);
        let mut v: Vec<Gen> = c
            .into_iter()
            .filter(|&(_, x)| x == 1)
            .map(|(g2, _)| g2)
            .collect();
        v.sort_unstable();
        v
    }

    /// For each generator $x$ of the backbone through filtration `max_a` and degree `max_t`, the
    /// generators $z$ with $x$ in $dz$.
    pub fn classical_up(&self, max_a: i32, max_t: i32) -> FxHashMap<Classical, Vec<Classical>> {
        let mut up: FxHashMap<Classical, Vec<Classical>> = FxHashMap::default();
        for a in 1..=max_a {
            for t in 0..=max_t {
                for z in 0..self.res.num_gens(a, t) as u32 {
                    for (_, x) in self.res.terms(a, t, z) {
                        up.entry((a - 1, x)).or_default().push((a, (t, z)));
                    }
                }
            }
        }
        up
    }

    /// How many results [`Self::act`] computed since its memo was last cleared, and how many
    /// times it was cleared.
    pub fn act_stats(&self) -> (usize, usize) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            self.acted_count.0.load(Relaxed),
            self.acted_count.1.load(Relaxed),
        )
    }

    /// The number of cached monomial actions and up-action blocks.
    pub fn cached(&self) -> (usize, usize) {
        (self.memo.len(), self.blocks.len())
    }
}

/// The cells $(a, x, K')$ with $K' \leq K$ for some $(a, x, K)$ in `cells`.
fn down_closure(cells: impl IntoIterator<Item = Gen>) -> rustc_hash::FxHashSet<Gen> {
    let mut out = rustc_hash::FxHashSet::default();
    let mut stack: Vec<Gen> = cells.into_iter().collect();
    while let Some(g) = stack.pop() {
        if out.insert(g) {
            stack.extend(lower(&g).into_iter().map(|(_, g2)| g2));
        }
    }
    out
}

/// The first-order lift on demand, keeping only the terms that can still reach a set of cells:
/// $D_3$ with targets in its down-closure $R_3$, and $D_2$ with targets in $R_3$ or on a
/// generator $x'$ whose $dx'$ meets the generators of $R_3$. Products and multiplications by
/// $Q_l$ keep the target of a term and the contraction only raises its $K$, so a term dropped
/// never comes back; and $D_1$ on $(a, x, K)$ lands on the generators of $dx$ whatever $K$ is.
struct Pruned<'a> {
    lift: &'a KoszulLift,
    engine: &'a MotivicMilnorAlgebra,
    d1: &'a (dyn Fn(Gen) -> D1Terms + Sync),
    r3: rustc_hash::FxHashSet<Gen>,
    /// The generators $x'$ whose $dx'$ meets those of $R_3$.
    above: rustc_hash::FxHashSet<Classical>,
    d2: FxHashMap<Gen, Elem>,
    d3: FxHashMap<Gen, Elem>,
    /// The products of $D_1$ coefficients formed for $W$.
    products: usize,
    /// The cells whose $D_1$ was read.
    touched: rustc_hash::FxHashSet<Gen>,
    /// The terms of $D_1$ on each cell that [`Self::keep2`] keeps.
    kept: FxHashMap<Gen, D1Terms>,
    /// The $\tau^1$ part of $P(R_1) P(R_2)$ in $A_\mathbb{C}$, by Milnor index.
    tau_part: FxHashMap<(PackedXi, PackedXi), Arc<[usize]>>,
    /// The degree and index of each $P(R)$.
    p_index: FxHashMap<PackedXi, (i32, usize)>,
    /// Whether every target is kept, for [`KoszulLift::d3_bases`].
    all: bool,
}

impl Pruned<'_> {
    /// The degree and index of $P(R)$, remembered.
    fn p_index(&mut self, r: PackedXi) -> (i32, usize) {
        let lift = self.lift;
        *self.p_index.entry(r).or_insert_with(|| lift.p_index(r))
    }

    /// The terms of $D_1$ on `g` that can reach $R_3$ through one more step of $D_2$.
    fn kept(&mut self, g: Gen) -> D1Terms {
        if let Some(v) = self.kept.get(&g) {
            return D1Terms::clone(v);
        }
        let v: D1Terms = (self.d1)(g)
            .iter()
            .filter(|(_, g2)| self.keep2(g2))
            .copied()
            .collect();
        self.kept.insert(g, D1Terms::clone(&v));
        v
    }

    /// The Milnor indices of the $\tau^1$ part of $P(R_1) P(R_2)$.
    fn tau_part(&mut self, r1: PackedXi, r2: PackedXi) -> Arc<[usize]> {
        if let Some(v) = self.tau_part.get(&(r1, r2)) {
            return Arc::clone(v);
        }
        if let Some(v) = self.lift.tau_parts.get(&(r1, r2)) {
            let v = Arc::clone(&v);
            self.tau_part.insert((r1, r2), Arc::clone(&v));
            return v;
        }
        let t = self.p_index(r1).0 + self.p_index(r2).0;
        let ppart = |r: PackedXi| {
            let v: Vec<_> = unpack(r).into_iter().map(|x| x as _).collect();
            algebra::milnor_algebra::PPart::from_slice(&v)
        };
        let engine = self.engine;
        let v: Arc<[usize]> = algebra::motivic::milnor::tau1_part(ppart(r1), ppart(r2))
            .iter()
            .map(|z| engine.index_of(t, z).expect("a product lands in the basis"))
            .collect();
        self.tau_part.insert((r1, r2), Arc::clone(&v));
        if self.lift.tau_parts.len() > TAU_PARTS_LIMIT {
            self.lift.tau_parts.clear();
        }
        self.lift.tau_parts.insert((r1, r2), Arc::clone(&v));
        v
    }

    /// Whether a term of $D_2$ on `g` can reach $R_3$.
    fn keep2(&self, g: &Gen) -> bool {
        self.all || self.r3.contains(g) || self.above.contains(&(g.0, g.1))
    }

    /// Whether `g` is in $R_3$, or everything is kept.
    fn in_r3(&self, g: &Gen) -> bool {
        self.all || self.r3.contains(g)
    }

    /// $D_1$ on an element of total degree `t`, read from `d1`.
    fn apply_d1(&mut self, e: &Elem, t: i32) -> Elem {
        let lift = self.lift;
        let mut out = Elem::default();
        for (g, v) in e {
            let vd = t - gen_degree(g);
            self.touched.insert(*g);
            for &(r1, g1) in (self.d1)(*g).iter() {
                let (od, pidx) = lift.p_index(r1);
                let mut w = FpVector::new(TWO, lift.algebra.dimension(vd + od));
                for (j, _) in v.iter_nonzero() {
                    lift.algebra
                        .multiply_basis_elements(w.as_slice_mut(), 1, vd, j, od, pidx);
                }
                if !w.is_zero() {
                    add_term(&mut out, g1, &w);
                }
            }
        }
        out
    }

    /// $D_2(g)$ with the targets [`Self::keep2`] keeps.
    fn d2(&mut self, g: Gen) -> Elem {
        if let Some(e) = self.d2.get(&g) {
            return e.clone();
        }
        let lift = self.lift;
        let mut w = Elem::default();
        self.touched.insert(g);
        for &(r1, g1) in (self.d1)(g).iter() {
            let o1 = self.p_index(r1).0;
            self.touched.insert(g1);
            for &(r2, g2) in self.kept(g1).iter() {
                let o2 = self.p_index(r2).0;
                self.products += 1;
                let part = self.tau_part(r1, r2);
                if part.is_empty() {
                    continue;
                }
                let dim = lift.algebra.dimension(o1 + o2);
                let v = w.entry(g2).or_insert_with(|| FpVector::new(TWO, dim));
                for &idx in part.iter() {
                    v.add_basis_element(idx, 1);
                }
            }
        }
        w.retain(|_, v| !v.is_zero());
        for (i, gi) in lower(&g) {
            let e = self.d2(gi);
            add_elem(&mut w, &lift.q_mul(i, &e, gen_degree(&gi)));
        }
        let mut d2 = lift.contract(&w, gen_degree(&g));
        d2.retain(|g2, _| self.keep2(g2));
        self.d2.insert(g, d2.clone());
        d2
    }

    /// $D_3(g)$ with targets in $R_3$.
    fn d3(&mut self, g: Gen) -> Elem {
        if let Some(e) = self.d3.get(&g) {
            return e.clone();
        }
        let lift = self.lift;
        let t = gen_degree(&g);
        let d2 = self.d2(g);
        let mut arg = self.apply_d1(&d2, t);
        arg.retain(|g2, _| self.in_r3(g2));
        for &(r1, g1) in (self.d1)(g).iter() {
            let mut e = self.d2(g1);
            e.retain(|g2, _| self.in_r3(g2));
            if !e.is_empty() {
                add_elem(&mut arg, &lift.p_mul(r1, &e, gen_degree(&g1)));
            }
        }
        for (i, gi) in lower(&g) {
            let e = self.d3(gi);
            add_elem(&mut arg, &lift.q_mul(i, &e, gen_degree(&gi)));
        }
        let mut d3 = lift.contract(&arg, t);
        d3.retain(|g2, _| self.in_r3(g2));
        self.d3.insert(g, d3.clone());
        d3
    }
}

/// Whether `UP_CHECK=1` asks [`D1Source::up`] to check [`up_direct`] against the blocks.
static UP_CHECK: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("UP_CHECK").is_ok_and(|v| v == "1"));

/// The monomials $K'$ with $\xi^S \otimes q^K$ of odd coefficient in $\psi(q^{K'})$, where
/// $\psi(q_n) = \sum_i \xi_{n-i}^{2^i} \otimes q_i$.
///
/// A term of $\psi(q^{K'})$ sends $x_{m,i}$ of the factors $q_{i+m}$ to $q_i$, so it is a matrix
/// with $\sum_i 2^i x_{m,i} = s_m$ for each $m \ge 1$ and column $i$ summing to $k_i$, the rest
/// of the column on the diagonal. Row $n$ sums to $k'_n$, and the multinomial it contributes is
/// odd exactly when its entries have disjoint binary digits.
pub fn up_direct(s: PackedXi, k: &QMono) -> Vec<QMono> {
    let mut sv = [0u32; QDOWN_VARS];
    let mut len = 0;
    let mut rest = s;
    while rest != 0 {
        sv[len] = (rest & ((1 << XI_BITS) - 1)) as u32;
        rest >>= XI_BITS;
        len += 1;
    }
    let sv = &sv[..len];
    let mut budget = *k;
    // x[m][i]: how many q_{i+m} go to q_i.
    let mut x = [[0u16; QDOWN_VARS]; QDOWN_VARS + 1];
    let mut out: Vec<QMono> = Vec::new();
    up_fill(
        sv,
        1,
        0,
        sv.first().copied().unwrap_or(0),
        &mut budget,
        &mut x,
        &mut out,
    );
    // Different matrices can give the same K', so keep those reached an odd number of times.
    out.sort_unstable();
    let mut odd = Vec::with_capacity(out.len());
    for run in out.chunk_by(|a, b| a == b) {
        if run.len() % 2 == 1 {
            odd.push(run[0]);
        }
    }
    odd
}

/// One step of [`up_direct`]: choose `x[m][i..]` to make up `left` of $s_m$.
fn up_fill(
    sv: &[u32],
    m: usize,
    i: usize,
    left: u32,
    budget: &mut QMono,
    x: &mut [[u16; QDOWN_VARS]],
    out: &mut Vec<QMono>,
) {
    if m > sv.len() {
        // Every s_m is made up: the diagonal takes the rest of each column.
        let mut k2 = [0u16; QDOWN_VARS];
        for n in 0..QDOWN_VARS {
            let mut row = budget[n];
            let mut seen = budget[n];
            for (mm, xm) in x.iter().enumerate().skip(1) {
                if mm > n {
                    break;
                }
                let e = xm[n - mm];
                if seen & e != 0 {
                    return;
                }
                seen |= e;
                row += e;
            }
            k2[n] = row;
        }
        out.push(k2);
        return;
    }
    if left == 0 {
        let next = sv.get(m).copied().unwrap_or(0);
        up_fill(sv, m + 1, 0, next, budget, x, out);
        return;
    }
    // q_{i+m} must exist, and 2^i x_{m,i} can only use what is left of s_m.
    if i + m >= QDOWN_VARS || (left >> i) == 0 {
        return;
    }
    // The bits of `left` below 2^{i+1} must come from x_{m,0..=i}, so x_{m,i} is fixed mod 2
    // once the lower ones are chosen: `left` is a multiple of 2^i here.
    let most = (left >> i).min(budget[i] as u32);
    let bit = (left >> i) & 1;
    let mut v = bit;
    while v <= most {
        x[m][i] = v as u16;
        budget[i] -= v as u16;
        let rest = left - (v << i);
        up_fill(sv, m, i + 1, rest, budget, x, out);
        budget[i] += v as u16;
        v += 2;
    }
    x[m][i] = 0;
}

/// $D_1$, $\delta_0$ and the backbone's up-index, as [`KoszulLift::d3_by_cocycles`] reads them.
pub struct CocycleInputs<'a> {
    /// $D_1$ on a cell.
    pub d1: &'a (dyn Fn(Gen) -> D1Terms + Sync),
    /// The cells $g'$ with $g'^* \in \delta_0 g^*$.
    pub constants: &'a (dyn Fn(Gen) -> Vec<Gen> + Sync),
    /// See [`D1Source::classical_up`].
    pub classical_up: &'a FxHashMap<Classical, Vec<Classical>>,
}

impl KoszulLift {
    /// The constant terms of $D_3$ by generator: the generators $g'$ with $g'^* \in \delta_1 g^*$.
    pub fn full_delta1(&self) -> FxHashMap<Gen, Vec<Gen>> {
        self.d3
            .iter()
            .map(|(g, e)| {
                let mut v: Vec<Gen> = e
                    .iter()
                    .filter(|(g2, v)| gen_degree(g2) == gen_degree(g) && v.entry(0) == 1)
                    .map(|(g2, _)| *g2)
                    .collect();
                v.sort_unstable();
                (*g, v)
            })
            .collect()
    }

    /// The number of terms $P(R) g'$ of $D_3(g)$.
    pub fn d3_size(&self, g: &Gen) -> usize {
        self.d3
            .get(g)
            .into_iter()
            .flatten()
            .map(|(_, v)| v.iter_nonzero().count())
            .sum()
    }

    /// [`Self::delta1_twisted`] from this lift's own $D_3(x \otimes 1)$.
    pub fn predicted_delta1<B: Backbone>(&self, source: &D1Source<B>, g: Gen) -> Vec<Gen> {
        let base: Gen = (g.0, g.1, Default::default());
        self.delta1_twisted(source, self.d3.get(&base).unwrap_or(&Elem::default()), g)
    }

    /// The degree and index of $P(R)$.
    fn p_index(&self, r: PackedXi) -> (i32, usize) {
        let p: Vec<_> = unpack(r).into_iter().map(|x| x as _).collect();
        let mut e = MilnorBasisElement {
            q_part: 0,
            p_part: PPart::from_slice(&p),
            degree: 0,
        };
        self.algebra.compute_degree(&mut e);
        (e.degree, self.algebra.basis_element_to_index(&e))
    }

    /// The rank of $d_3$ out of each tridegree $(n, s, w)$ with $n \leq$ `max_n`, at the cocycle
    /// level: $\langle \delta_1 x_i, z_j \rangle = \langle x_i, D_3 z_j \rangle$ for the $E_1$
    /// cocycles $x_i$ there and the cycles $z_j$ of the dual complex spanning $E_1$ at
    /// $(n - 1, s + 1, w + 1)$, with the first-order lift built only where it can join their
    /// supports.
    pub fn d3_by_cocycles(
        &self,
        max_n: i32,
        input: &CocycleInputs,
    ) -> BTreeMap<(i32, i32, i32), D3Entry> {
        let engine = MotivicMilnorAlgebra::new();
        engine.compute_basis(*self.gens[0].keys().max().unwrap());
        let mut out = BTreeMap::new();
        let top = self.gens.len() - 2;
        let max_t = *self.gens[0].keys().max().unwrap();
        let empty = BTreeMap::new();
        for t in 0..=max_t {
            let cells = |h: usize| -> &[Gen] {
                self.gens
                    .get(h)
                    .unwrap_or(&empty)
                    .get(&t)
                    .map_or(&[], Vec::as_slice)
            };
            // d0[h]: cochain j of M_{h-1} to the cochains of M_h in its coboundary, and the
            // boundary of the dual chains, cell i of M_h to cells of M_{h-1}.
            let mut d0: Vec<FxHashMap<usize, Vec<usize>>> = vec![FxHashMap::default(); top + 2];
            let mut boundary: Vec<Vec<Vec<usize>>> = vec![Vec::new(); top + 2];
            for h in 1..=top + 1 {
                let index: FxHashMap<Gen, usize> = cells(h - 1)
                    .iter()
                    .enumerate()
                    .map(|(i, g)| (*g, i))
                    .collect();
                boundary[h] = vec![Vec::new(); cells(h).len()];
                if index.is_empty() || (h as i32) < t - max_n {
                    continue;
                }
                for (i, g) in cells(h).iter().enumerate() {
                    for g2 in (input.constants)(*g) {
                        if let Some(&j) = index.get(&g2) {
                            d0[h].entry(j).or_default().push(i);
                            boundary[h][i].push(j);
                        }
                    }
                }
            }
            for h in 0..top {
                let t_n = t - h as i32;
                let (here_gens, next_gens) = (cells(h), cells(h + 1));
                if t_n > max_n || here_gens.is_empty() || next_gens.is_empty() {
                    continue;
                }
                let weights: std::collections::BTreeSet<i32> =
                    here_gens.iter().map(gen_weight).collect();
                for w in weights {
                    let here: Vec<usize> = (0..here_gens.len())
                        .filter(|&g| gen_weight(&here_gens[g]) == w)
                        .collect();
                    let incoming: Vec<Vec<usize>> = (0..cells(h.wrapping_sub(1)).len())
                        .map(|g| d0[h].get(&g).cloned().unwrap_or_default())
                        .collect();
                    let reps = cohomology(
                        &here,
                        |g| d0[h + 1].get(&g).cloned().unwrap_or_default(),
                        next_gens.len(),
                        if h == 0 { Vec::new() } else { incoming },
                        here_gens.len(),
                    );
                    if reps.is_empty() {
                        continue;
                    }
                    let there: Vec<usize> = (0..next_gens.len())
                        .filter(|&g| gen_weight(&next_gens[g]) == w + 1)
                        .collect();
                    let cycles = cohomology(
                        &there,
                        |g| boundary[h + 1][g].clone(),
                        here_gens.len(),
                        boundary[h + 2].clone(),
                        next_gens.len(),
                    );
                    let mut entry = D3Entry {
                        e1: reps.len(),
                        ..Default::default()
                    };
                    if !cycles.is_empty() {
                        let gather = |vs: &[FpVector], gens: &[Gen]| -> Vec<Gen> {
                            let mut s: Vec<usize> = vs
                                .iter()
                                .flat_map(|r| r.iter_nonzero().map(|(i, _)| i))
                                .collect();
                            s.sort_unstable();
                            s.dedup();
                            s.into_iter().map(|i| gens[i]).collect()
                        };
                        let support = gather(&reps, here_gens);
                        let sources = gather(&cycles, next_gens);
                        let (d, counts) = self.delta1_on(&engine, input, &support, &sources);
                        let index: FxHashMap<Gen, usize> =
                            here_gens.iter().enumerate().map(|(i, g)| (*g, i)).collect();
                        let mut ech = Echelon::default();
                        for x in &reps {
                            let mut row = FpVector::new(TWO, cycles.len());
                            for (j, z) in cycles.iter().enumerate() {
                                let mut c = 0;
                                for (gi, _) in z.iter_nonzero() {
                                    for g2 in &d[&next_gens[gi]] {
                                        c ^= x.entry(index[g2]);
                                    }
                                }
                                if c == 1 {
                                    row.add_basis_element(j, 1);
                                }
                            }
                            ech.insert(row);
                        }
                        entry.rank = ech.rows.len();
                        entry.cells = [support.len(), sources.len()];
                        entry.counts = counts;
                    }
                    out.insert((t_n, h as i32, w), entry);
                }
            }
        }
        out
    }

    /// For each of `sources`, the constant terms of $D_3$ on it that land in `support`, with
    /// the first-order lift built by [`Pruned`]. Also returns the numbers of $D_2$ and $D_3$
    /// terms held, of products formed and of cells whose $D_1$ was read.
    pub fn delta1_on(
        &self,
        engine: &MotivicMilnorAlgebra,
        input: &CocycleInputs,
        support: &[Gen],
        sources: &[Gen],
    ) -> (FxHashMap<Gen, Vec<Gen>>, [usize; 4]) {
        let r3 = down_closure(support.iter().copied());
        let classical: rustc_hash::FxHashSet<Classical> = r3.iter().map(|g| (g.0, g.1)).collect();
        let above = classical
            .iter()
            .flat_map(|x| input.classical_up.get(x).into_iter().flatten().copied())
            .collect();
        let mut p = Pruned {
            lift: self,
            engine,
            d1: input.d1,
            r3,
            above,
            d2: FxHashMap::default(),
            d3: FxHashMap::default(),
            products: 0,
            touched: Default::default(),
            kept: FxHashMap::default(),
            tau_part: FxHashMap::default(),
            p_index: FxHashMap::default(),
            all: false,
        };
        let support: rustc_hash::FxHashSet<Gen> = support.iter().copied().collect();
        let out = sources
            .iter()
            .map(|&g| {
                let mut v: Vec<Gen> = p
                    .d3(g)
                    .iter()
                    .filter(|(g2, v)| {
                        support.contains(g2) && gen_degree(g2) == gen_degree(&g) && v.entry(0) == 1
                    })
                    .map(|(g2, _)| *g2)
                    .collect();
                v.sort_unstable();
                (g, v)
            })
            .collect();
        let held = |m: &FxHashMap<Gen, Elem>| m.values().map(|e| e.len()).sum::<usize>();
        (out, [held(&p.d2), held(&p.d3), p.products, p.touched.len()])
    }
}

impl KoszulLift {
    /// $D_3$ in full on cells with $K = 0$, the input of [`Self::delta1_twisted`], with the
    /// number of products of $D_1$ coefficients formed for $W$.
    pub fn d3_bases(
        &self,
        engine: &MotivicMilnorAlgebra,
        input: &CocycleInputs,
        gens: &[Gen],
    ) -> (FxHashMap<Gen, FxHashMap<Gen, FpVector>>, usize) {
        let mut p = Pruned {
            lift: self,
            engine,
            d1: input.d1,
            r3: Default::default(),
            above: Default::default(),
            d2: FxHashMap::default(),
            d3: FxHashMap::default(),
            products: 0,
            touched: Default::default(),
            kept: FxHashMap::default(),
            tau_part: FxHashMap::default(),
            p_index: FxHashMap::default(),
            all: true,
        };
        let out = gens.iter().map(|&g| (g, p.d3(g))).collect();
        (out, p.products)
    }

    /// $\delta_1(x \otimes \gamma_K)$ from `base` $= D_3(x \otimes 1)$: each term
    /// $P(R) (x' \otimes \gamma_L)$ of it gives $x' \otimes \gamma_L \gamma_{K'}$ for the
    /// $\gamma_{K'}$ in $\chi(P(R)) \gamma_K$, the constant part of $P(R)(x' \otimes \gamma_L)
    /// \otimes \gamma_K$ in the diagonal module. Terms with a $Q$ give no constants.
    pub fn delta1_twisted<B: Backbone>(
        &self,
        source: &D1Source<B>,
        base: &FxHashMap<Gen, FpVector>,
        g: Gen,
    ) -> Vec<Gen> {
        let t = 2 * g.1.0;
        let mut c: FxHashMap<Gen, u8> = FxHashMap::default();
        for (g2, v) in base {
            let deg = t - gen_degree(g2);
            for (i, _) in v.iter_nonzero() {
                let e = self.algebra.basis_element_from_index(deg, i);
                if e.q_part != 0 {
                    continue;
                }
                let p: Vec<u32> = e.p_part.iter().map(|x| x as u32).collect();
                for &k2 in source.act(pack(&p), g.2).iter() {
                    let mut k = g2.2;
                    let mut odd = true;
                    for j in 0..k.len() {
                        odd &= k[j] & k2[j] == 0;
                        k[j] += k2[j];
                    }
                    if odd {
                        *c.entry((g2.0, g2.1, k)).or_default() ^= 1;
                    }
                }
            }
        }
        let mut v: Vec<Gen> = c
            .into_iter()
            .filter(|&(_, x)| x == 1)
            .map(|(g2, _)| g2)
            .collect();
        v.sort_unstable();
        v
    }
}

/// One tridegree of [`KoszulLift::d3_by_cocycles`].
#[derive(Clone, Debug, Default)]
pub struct D3Entry {
    /// $\dim E_1$.
    pub e1: usize,
    /// The rank of $d_3$ out of it.
    pub rank: usize,
    /// The cells in the supports of the cocycles and of the dual cycles.
    pub cells: [usize; 2],
    /// The $D_2$ and $D_3$ terms held, the products formed and the cells whose $D_1$ was read.
    pub counts: [usize; 4],
}
