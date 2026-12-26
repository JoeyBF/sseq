//! The $C\tau$ Adams $E_2$ page, with products and cofibers, from a resolution of the classical sphere.

use std::sync::Arc;

use algebra::{
    Algebra, MilnorAlgebra,
    milnor_algebra::{MilnorBasisElement, PPart},
    module::{Module, homomorphism::ModuleHomomorphism},
};
use dashmap::DashMap;
use fp::{
    matrix::{AugmentedMatrix, Matrix, QuasiInverse, Subquotient, Subspace},
    prime::TWO,
    vector::{FpSlice, FpVector},
};
use rustc_hash::{FxHashMap, FxHashSet};
use sseq::coordinates::Bidegree;

use crate::chain_complex::FreeChainComplex;

/// The number of polynomial generators $q_1, q_2, \dots$ a [`QMono`] holds.
///
/// It bounds the weights [`QAlgebra::new`] accepts: the first generator left out must not fit.
pub const Q_VARS: usize = 9;

/// A monomial in $q_1, q_2, \dots$ as [`Q_VARS`] exponents; the power of $q_0$ is implicit.
///
/// $Q = \mathbb{F}_2[q_0, q_1, \dots]$ is graded by polynomial degree $k$, and $m \mapsto
/// q_0^{k - |m|} m$ identifies the $q_0$-free monomials of length at most $k$ with a basis of
/// $Q_k$.
pub type QMono = [u16; Q_VARS];

/// A polynomial in the $q_i$ over $\mathbb{F}_2$: the monomials with coefficient 1.
pub type QPoly = Vec<QMono>;

/// The hasher of the maps here, whose keys are small and not adversarial.
type FxBuild = std::hash::BuildHasherDefault<rustc_hash::FxHasher>;

/// A monomial $\xi^R$, equivalently the Milnor basis element $P(R)$, as [`XI_BITS`]-bit exponents
/// of $\xi_1, \xi_2, \dots$, so that multiplying monomials is adding.
pub type PackedXi = u128;

/// The bits per exponent of a [`PackedXi`]; [`QAlgebra::new`] checks that degrees stay in range.
pub const XI_BITS: u32 = 12;

/// The degree of $q_i$ in halved degrees, which is also that of $\xi_i$.
pub fn q_degree(i: usize) -> i32 {
    (1 << i) - 1
}

/// The degree of a monomial, in halved degrees.
pub fn mono_degree(m: &QMono) -> i32 {
    m.iter()
        .enumerate()
        .map(|(i, &e)| e as i32 * q_degree(i + 1))
        .sum()
}

/// The length of a monomial, the least $k$ with $m \in Q_k$.
pub fn mono_len(m: &QMono) -> u32 {
    m.iter().map(|&e| e as u32).sum()
}

/// The product of two monomials.
pub fn mono_mul(a: &QMono, b: &QMono) -> QMono {
    let mut r = *a;
    for (x, y) in r.iter_mut().zip(b) {
        *x += y;
    }
    r
}

/// Packs an exponent sequence.
pub fn pack(r: impl IntoIterator<Item = u32>) -> PackedXi {
    r.into_iter()
        .enumerate()
        .fold(0, |acc, (j, e)| acc | (e as u128) << (j as u32 * XI_BITS))
}

/// Unpacks into a trimmed exponent sequence.
pub fn unpack(mut r: PackedXi) -> Vec<u32> {
    let mut v = Vec::new();
    while r != 0 {
        v.push((r & ((1 << XI_BITS) - 1)) as u32);
        r >>= XI_BITS;
    }
    v
}

/// The degree of $\xi^R$.
pub fn xi_degree(r: PackedXi) -> i32 {
    unpack(r)
        .iter()
        .enumerate()
        .map(|(j, &e)| e as i32 * q_degree(j + 1))
        .sum()
}

/// Whether every exponent of `s` is at most that of `r`, so that $P(R - S)$ exists.
pub fn fits(s: PackedXi, r: PackedXi) -> bool {
    let mask = (1u128 << XI_BITS) - 1;
    (0..128 / XI_BITS).all(|j| (s >> (j * XI_BITS)) & mask <= (r >> (j * XI_BITS)) & mask)
}

/// Adds `x` to a set of terms with coefficient 1, over $\mathbb{F}_2$.
fn toggle<T: Eq + std::hash::Hash>(set: &mut FxHashSet<T>, x: T) {
    if !set.remove(&x) {
        set.insert(x);
    }
}

/// Adds `x` to a polynomial.
fn poly_add(p: &mut FxHashSet<QMono>, x: impl IntoIterator<Item = QMono>) {
    for m in x {
        toggle(p, m);
    }
}

/// $\chi \xi_j$ for `j` in `0..=max` as sets of packed monomials, from $\sum_{i=0}^{j}
/// \xi_{j-i}^{2^i} \chi\xi_i = 0$.
fn conjugates(max: usize) -> Vec<FxHashSet<PackedXi>> {
    let mut chi: Vec<FxHashSet<PackedXi>> = vec![std::iter::once(0).collect()];
    for j in 1..=max {
        let mut c = FxHashSet::default();
        for (i, chi_i) in chi.iter().enumerate() {
            // ξ_{j-i}^{2^i}
            let x = 1u128 << ((j - i - 1) as u32 * XI_BITS + i as u32);
            for &m in chi_i {
                toggle(&mut c, m + x);
            }
        }
        chi.push(c);
    }
    chi
}

/// The monomials $m$ with $m'$ in $\chi(P(R)) \cdot m$, each with its drop $|m| - |m'|$, for
/// drops in `drops`; a monomial listed twice cancels.
///
/// With $q_n \leftrightarrow \xi_n$ the coaction on $Q$ is the coproduct of $P_*$ followed by
/// $\chi$ on the left factor, so the coefficient of $m'$ in $\chi(P(R)) \cdot m$ is that of $P(m)$
/// in the Milnor product $P(R) P(m')$. Its Milnor matrices $x$ have row $i \geq 1$ summing to
/// $r_i$ with weights $2^j$ and column $j \geq 1$ summing to $m'_j$; the diagonal $i + j = n$
/// sums to the exponent of $q_n$ in $m$, with coefficient 1 when its entries have disjoint binary
/// digits, so that the sum is their union. The drop is the sum of column 0, which is what $q_0$
/// absorbs.
pub fn milnor_sources(
    r: PackedXi,
    g: &QMono,
    drops: std::ops::Range<u32>,
    out: &mut Vec<(QMono, u32)>,
) {
    let mut search = MilnorSearch {
        rows: [0; Q_VARS + 2],
        rows_n: 0,
        col: [0; Q_VARS + 1],
        diag: [0; Q_VARS + 1],
        floor: [0; Q_VARS + 2],
        ceil: [0; Q_VARS + 2],
        drops,
        out,
    };
    let mut rest = r;
    while rest != 0 {
        if search.rows_n == Q_VARS {
            return;
        }
        search.rows_n += 1;
        search.rows[search.rows_n] = (rest & ((1 << XI_BITS) - 1)) as u32;
        rest >>= XI_BITS;
    }
    for j in 1..=Q_VARS {
        search.col[j] = g[j - 1] as u32;
    }
    for i in (1..=search.rows_n).rev() {
        let room: u64 = (1..=Q_VARS - i).map(|j| (search.col[j] as u64) << j).sum();
        let least = (search.rows[i] as u64).saturating_sub(room) as u32;
        search.floor[i] = search.floor[i + 1] + least;
        search.ceil[i] = search.ceil[i + 1] + search.rows[i];
    }
    if search.floor[1] >= search.drops.end || search.ceil[1] < search.drops.start {
        return;
    }
    search.row(1, 0);
}

/// The state of [`milnor_sources`]: the matrix is filled row by row, each row from its last
/// column down, and column 0 takes what is left of the row.
struct MilnorSearch<'a> {
    /// $r_i$ at index $i$.
    rows: [u32; Q_VARS + 2],
    rows_n: usize,
    /// What is left of each column $j \geq 1$, which row 0 takes at the end.
    col: [u32; Q_VARS + 1],
    /// The union of the entries placed on each diagonal.
    diag: [u32; Q_VARS + 1],
    /// The least and most the rows from $i$ on can add to the drop.
    floor: [u32; Q_VARS + 2],
    ceil: [u32; Q_VARS + 2],
    drops: std::ops::Range<u32>,
    out: &'a mut Vec<(QMono, u32)>,
}

impl MilnorSearch<'_> {
    /// Starts row `i` with the drop so far, or ends the matrix with row 0.
    fn row(&mut self, i: usize, drop: u32) {
        if i > self.rows_n {
            let mut m = [0u16; Q_VARS];
            for n in 1..=Q_VARS {
                if self.col[n] & self.diag[n] != 0 {
                    return;
                }
                m[n - 1] = (self.col[n] | self.diag[n]) as u16;
            }
            self.out.push((m, drop));
            return;
        }
        self.place(i, Q_VARS - i, self.rows[i], drop);
    }

    /// Places the entries of row `i` from column `j` down, with `rem` of the row left.
    fn place(&mut self, i: usize, j: usize, rem: u32, drop: u32) {
        let mut j = j;
        while j >= 1 && (self.col[j] == 0 || rem >> j == 0) {
            j -= 1;
        }
        if j == 0 {
            let drop = drop + rem;
            if rem & self.diag[i] != 0
                || drop + self.floor[i + 1] >= self.drops.end
                || drop + self.ceil[i + 1] < self.drops.start
            {
                return;
            }
            self.diag[i] |= rem;
            self.row(i + 1, drop);
            self.diag[i] &= !rem;
            return;
        }
        // column 0 takes at least what the columns from `j` down cannot
        let room: u64 = (1..=j).map(|k| (self.col[k] as u64) << k).sum();
        if drop as u64 + (rem as u64).saturating_sub(room) + self.floor[i + 1] as u64
            >= self.drops.end as u64
        {
            return;
        }
        let n = i + j;
        let top = (rem >> j).min(self.col[j]);
        for v in 0..=top {
            if v & self.diag[n] != 0 {
                continue;
            }
            self.diag[n] |= v;
            self.col[j] -= v;
            self.place(i, j - 1, rem - (v << j), drop);
            self.col[j] += v;
            self.diag[n] &= !v;
        }
    }
}

/// $Q = \mathbb{F}_2[q_0, q_1, \dots]$ as an algebra over the Steenrod algebra, in halved degrees.
///
/// $\mathrm{Ext}_{E(\tau_0, \tau_1, \dots)}(\mathbb{F}_2, \mathbb{F}_2) = Q$ with $q_i$ dual to
/// $\tau_i$, and the coaction of $P_* = \mathbb{F}_2[\xi_1, \xi_2, \dots]$ (which is $A_*$ with
/// degrees doubled) on it is $q_n \mapsto \sum_i \xi_{n-i}^{2^i} \otimes q_i$. The left action of
/// $A$ this module holds is the contragredient one,
/// $P(R) \cdot m = \sum \langle P(R), \chi c \rangle m'$ over the terms $c \otimes m'$ of the
/// coaction on $m$. It lowers degree, never lengthens a monomial, and satisfies the Cartan formula.
pub struct QAlgebra {
    /// The $q_0$-free monomials of each degree, sorted by length and then exponents.
    by_degree: Vec<Vec<QMono>>,
    /// `factors[n]` lists the terms $(\xi^S, i)$ of $q_n \mapsto \sum \chi(\xi_{n-i}^{2^i})
    /// \otimes q_i$.
    factors: Vec<Vec<(PackedXi, usize)>>,
    /// The position of each monomial in its degree.
    index: FxHashMap<QMono, u32>,
    /// `shorter[d][l]` is the number of monomials of degree `d` shorter than `l`.
    shorter: Vec<Vec<u32>>,
    /// The coaction on each power of a generator asked for; see [`Self::power_coaction`].
    powers: DashMap<(usize, u16), Arc<Vec<(PackedXi, QMono)>>, FxBuild>,
    /// The memo of [`Self::coaction`].
    memo: DashMap<QMono, Arc<Coaction>, FxBuild>,
    /// The number of terms at which the memo is emptied; see [`Self::set_memo_limit`].
    memo_limit: usize,
    /// The terms put into the memo since it was last emptied.
    memo_count: std::sync::atomic::AtomicUsize,
}

/// The coaction on one monomial $m$: the terms $\xi^R \otimes m'$ with coefficient 1, with the
/// coefficients already conjugated, grouped by $R$.
pub struct Coaction {
    /// Each $R$ that occurs with the start of its range of `gammas`, sorted, and then a sentinel
    /// holding the length of `gammas`.
    index: Vec<(PackedXi, u32)>,
    /// Each $m'$ as its position among the monomials of its degree, and its length.
    gammas: Vec<(u32, u16)>,
}

impl Coaction {
    /// $P(R) \cdot m$, as the position of each monomial in its degree, and its length.
    pub fn get(&self, r: PackedXi) -> &[(u32, u16)] {
        let ops = &self.index[..self.index.len() - 1];
        match ops.binary_search_by_key(&r, |x| x.0) {
            Ok(i) => &self.gammas[self.index[i].1 as usize..self.index[i + 1].1 as usize],
            Err(_) => &[],
        }
    }

    /// The number of terms.
    pub fn len(&self) -> usize {
        self.gammas.len()
    }

    /// The number of distinct $R$.
    pub fn num_ops(&self) -> usize {
        self.index.len() - 1
    }

    /// Each $R$ that occurs with $P(R) \cdot m$, as in [`Self::get`].
    pub fn iter(&self) -> impl Iterator<Item = (PackedXi, &[(u32, u16)])> {
        self.index
            .windows(2)
            .map(|w| (w[0].0, &self.gammas[w[0].1 as usize..w[1].1 as usize]))
    }

    /// Whether there are no terms; there is always $1 \otimes m$.
    pub fn is_empty(&self) -> bool {
        self.gammas.is_empty()
    }
}

impl QAlgebra {
    /// The monomials of degree at most `max_degree` and length at most `max_len`.
    pub fn new(max_degree: i32, max_len: u32) -> Self {
        Self::quotient(max_degree, max_len, 0)
    }

    /// This algebra with $\chi(P(R))$ acting as $P(R)$ did: the coaction without the conjugate,
    /// $q_n \mapsto \sum_i \xi_{n-i}^{2^i} \otimes q_i$, under which the transpose of an
    /// operation is a Milnor product ([`milnor_sources`]).
    pub fn unconjugated(mut self) -> Self {
        for (m, f) in self.factors.iter_mut().enumerate() {
            // the quotient keeps the same $q_i$
            let mut kept: Vec<usize> = f.iter().map(|x| x.1).collect();
            kept.sort_unstable();
            kept.dedup();
            *f = kept
                .into_iter()
                .map(|i| {
                    let x = if m == i {
                        0
                    } else {
                        1u128 << ((m - i - 1) as u32 * XI_BITS)
                    };
                    (x << i, i)
                })
                .collect();
        }
        self.powers.clear();
        self.memo.clear();
        self
    }

    /// [`Self::new`] for the quotient $Q / (q_0, \dots, q_{n-1})$, for `n > 0`: the monomials
    /// in $q_n, q_{n+1}, \dots$, and the coaction with every term in the ideal dropped.
    ///
    /// The ideal is invariant, so this is again an algebra over the Steenrod algebra; it is
    /// the associated graded of $BP_*/I_n$. Since $q_0$ is killed nothing shortens a monomial:
    /// each length is its own module.
    pub fn quotient(max_degree: i32, max_len: u32, n: usize) -> Self {
        assert!(
            max_degree < q_degree(Q_VARS + 1) && max_degree < 1 << XI_BITS,
            "degree {max_degree} needs more than q_{Q_VARS}"
        );
        let mut by_degree = vec![Vec::new(); max_degree.max(0) as usize + 1];
        /// Chooses the exponent of `q_{i+1}`, then recurses downwards.
        #[allow(clippy::too_many_arguments)]
        fn rec(
            i: usize,
            remaining: u32,
            degree: i32,
            max_degree: i32,
            first: usize,
            current: &mut QMono,
            out: &mut Vec<Vec<QMono>>,
        ) {
            let d = q_degree(i + 1);
            let mut e = 0;
            // q_{i+1} is killed when it comes before q_first
            let most = if i + 1 < first { 0 } else { remaining };
            while e <= most && degree + e as i32 * d <= max_degree {
                current[i] = e as u16;
                if i == 0 {
                    out[(degree + e as i32 * d) as usize].push(*current);
                } else {
                    rec(
                        i - 1,
                        remaining - e,
                        degree + e as i32 * d,
                        max_degree,
                        first,
                        current,
                        out,
                    );
                }
                e += 1;
            }
            current[i] = 0;
        }
        rec(
            Q_VARS - 1,
            max_len,
            0,
            max_degree,
            n,
            &mut [0; Q_VARS],
            &mut by_degree,
        );
        for bucket in &mut by_degree {
            bucket.sort_by_key(|m| (mono_len(m), *m));
        }
        let chi = conjugates(Q_VARS);
        let factors = (0..=Q_VARS)
            .map(|m| {
                (0..=m)
                    .filter(|&i| n == 0 || i >= n)
                    .flat_map(|i| chi[m - i].iter().map(move |&x| (x << i, i)))
                    .collect()
            })
            .collect();
        let index = by_degree
            .iter()
            .flat_map(|b| b.iter().enumerate().map(|(i, &m)| (m, i as u32)))
            .collect();
        let shorter = by_degree
            .iter()
            .map(|b| {
                let top = b.last().map_or(0, mono_len);
                (0..=top + 1)
                    .map(|l| b.partition_point(|m| mono_len(m) < l) as u32)
                    .collect()
            })
            .collect();
        Self {
            by_degree,
            factors,
            index,
            shorter,
            powers: DashMap::default(),
            memo: DashMap::default(),
            memo_limit: usize::MAX,
            memo_count: Default::default(),
        }
    }

    /// Bounds the memo of [`Self::coaction`]: it is emptied when it passes `limit` terms, trading
    /// recomputation for memory.
    pub fn set_memo_limit(&mut self, limit: usize) {
        self.memo_limit = limit;
    }

    /// The position of `m` among the monomials of its degree.
    pub fn index(&self, m: &QMono) -> usize {
        self.index[m] as usize
    }

    /// The position of a monomial in its degree, if it is one of these.
    pub fn try_index(&self, m: &QMono) -> Option<u32> {
        self.index.get(m).copied()
    }

    /// The number of monomials of degree `d` of length less than `l`.
    pub fn shorter(&self, d: i32, l: u32) -> usize {
        let row = &self.shorter[d as usize];
        row[(l as usize).min(row.len() - 1)] as usize
    }

    /// The largest length of a monomial of degree `d`, if there is one.
    pub fn max_len(&self, d: i32) -> Option<u32> {
        self.monomials(d).last().map(mono_len)
    }

    /// The monomials of degree `d`, sorted by length; empty outside the range.
    pub fn monomials(&self, d: i32) -> &[QMono] {
        usize::try_from(d)
            .ok()
            .and_then(|d| self.by_degree.get(d))
            .map_or(&[], |b| b)
    }

    /// The length of the monomial at `idx` in degree `d`.
    pub fn len_at(&self, d: i32, idx: u32) -> u16 {
        mono_len(&self.by_degree[d as usize][idx as usize]) as u16
    }

    /// The coaction on $q_n^e$ as terms $(\xi^R, m')$: the product over the binary digits of
    /// `e` of Frobenius twists of the coaction on $q_n$. Kept, since few `(n, e)` occur.
    fn power_coaction(&self, n: usize, e: u16) -> Arc<Vec<(PackedXi, QMono)>> {
        if let Some(hit) = self.powers.get(&(n, e)) {
            return Arc::clone(&hit);
        }
        let mut acc: FxHashSet<(PackedXi, QMono)> = std::iter::once((0, [0; Q_VARS])).collect();
        for j in 0..16 {
            if e >> j & 1 == 0 {
                continue;
            }
            let mut next = FxHashSet::default();
            for &(r, m) in &acc {
                for &(s, i) in &self.factors[n + 1] {
                    let mut m = m;
                    if i > 0 {
                        m[i - 1] += 1 << j;
                    }
                    toggle(&mut next, (r + (s << j), m));
                }
            }
            acc = next;
        }
        let out = Arc::new(acc.into_iter().collect::<Vec<_>>());
        self.powers.insert((n, e), Arc::clone(&out));
        out
    }

    /// The terms $(\xi^R, m')$ of the coaction on `m` with `keep(R)`, computed from scratch and
    /// not kept: the product of the coactions on the powers of each generator, filtered as the
    /// last factor is multiplied in.
    ///
    /// Unlike [`Self::coaction`] this holds nothing between calls, which is what tabulating
    /// every monomial of a degree needs.
    pub fn coaction_filtered(
        &self,
        m: &QMono,
        keep: impl Fn(PackedXi) -> bool,
    ) -> Vec<(PackedXi, QMono)> {
        self.coaction_shallow(m, keep, u32::MAX)
    }

    /// [`Self::coaction_filtered`] with only the terms $\xi^R \otimes m'$ that drop at most
    /// `max_drop`, $|m| - |m'| \leq$ `max_drop`. The drop of a product of terms is the sum of
    /// theirs, so a partial product that drops too far is discarded as soon as it is formed.
    pub fn coaction_shallow(
        &self,
        m: &QMono,
        keep: impl Fn(PackedXi) -> bool,
        max_drop: u32,
    ) -> Vec<(PackedXi, QMono)> {
        // each factor with its terms that drop at most `max_drop`, and its length
        let mut factors: Vec<(Vec<(PackedXi, QMono)>, u32)> = m
            .iter()
            .enumerate()
            .filter(|x| *x.1 > 0)
            .map(|(n, &e)| {
                let terms = self.power_coaction(n, e);
                let terms = if max_drop == u32::MAX {
                    terms.to_vec()
                } else {
                    terms
                        .iter()
                        .filter(|t| e as u32 - mono_len(&t.1) <= max_drop)
                        .copied()
                        .collect()
                };
                (terms, e as u32)
            })
            .collect();
        factors.sort_by_key(|f| f.0.len());
        let Some((last, last_len)) = factors.pop() else {
            return if keep(0) { vec![(0, *m)] } else { Vec::new() };
        };
        let mut acc: Vec<(PackedXi, QMono)> = vec![(0, [0; Q_VARS])];
        let mut len = 0;
        for (f, f_len) in &factors {
            len += f_len;
            let mut next: FxHashSet<(PackedXi, QMono)> = FxHashSet::default();
            for &(r, x) in &acc {
                for &(s, y) in f.iter() {
                    let z = mono_mul(&x, &y);
                    if len - mono_len(&z) <= max_drop {
                        toggle(&mut next, (r + s, z));
                    }
                }
            }
            acc = next.into_iter().collect();
        }
        len += last_len;
        let mut out: FxHashSet<(PackedXi, QMono)> = FxHashSet::default();
        for &(r, x) in &acc {
            for &(s, y) in last.iter() {
                let z = mono_mul(&x, &y);
                if keep(r + s) && len - mono_len(&z) <= max_drop {
                    toggle(&mut out, (r + s, z));
                }
            }
        }
        out.into_iter().collect()
    }

    /// The whole coaction on `m`, from which [`Self::act`] reads $P(R) \cdot m$ for any $R$.
    ///
    /// Peels the largest binary chunk $q_n^{2^j}$ off $m$ and uses that the coaction is
    /// multiplicative, so the coaction on what is left is shared between monomials.
    pub fn coaction(&self, m: &QMono) -> Arc<Coaction> {
        if let Some(hit) = self.memo.get(m) {
            return Arc::clone(&hit);
        }
        let mut terms: Vec<(PackedXi, QMono)> = match m.iter().rposition(|&e| e > 0) {
            None => vec![(0, *m)],
            Some(n) => {
                let j = 15 - m[n].leading_zeros();
                let mut rest = *m;
                rest[n] -= 1 << j;
                let rest_degree = mono_degree(&rest);
                let rest = self.coaction(&rest);
                let mut set: FxHashSet<(PackedXi, QMono)> = FxHashSet::default();
                for (r, gammas) in rest.iter() {
                    let bucket = &self.by_degree[(rest_degree - xi_degree(r)) as usize];
                    for &(idx, _) in gammas {
                        for &(s, i) in &self.factors[n + 1] {
                            let mut gamma = bucket[idx as usize];
                            if i > 0 {
                                gamma[i - 1] += 1 << j;
                            }
                            toggle(&mut set, (r + (s << j), gamma));
                        }
                    }
                }
                set.into_iter().collect()
            }
        };
        terms.sort_unstable();
        let mut index = Vec::new();
        let mut lo = 0u32;
        for run in terms.chunk_by(|x, y| x.0 == y.0) {
            index.push((run[0].0, lo));
            lo += run.len() as u32;
        }
        index.push((PackedXi::MAX, lo));
        let out = Arc::new(Coaction {
            index,
            gammas: terms
                .into_iter()
                .map(|x| (self.index[&x.1], mono_len(&x.1) as u16))
                .collect(),
        });
        if self
            .memo_count
            .fetch_add(out.gammas.len(), std::sync::atomic::Ordering::Relaxed)
            > self.memo_limit
        {
            self.memo_count
                .store(0, std::sync::atomic::Ordering::Relaxed);
            self.memo.clear();
        }
        self.memo.insert(*m, Arc::clone(&out));
        out
    }

    /// $P(R) \cdot m$.
    pub fn act(&self, r: PackedXi, m: &QMono) -> QPoly {
        self.act_by(&self.coaction(m), r, m)
    }

    /// $P(R) \cdot m$, with `psi` the [`Self::coaction`] of `m`.
    pub fn act_by(&self, psi: &Coaction, r: PackedXi, m: &QMono) -> QPoly {
        let terms = psi.get(r);
        if terms.is_empty() {
            return Vec::new();
        }
        let bucket = &self.by_degree[(mono_degree(m) - xi_degree(r)) as usize];
        terms.iter().map(|&(idx, _)| bucket[idx as usize]).collect()
    }

    /// $P(R) \cdot f$.
    pub fn act_poly(&self, r: PackedXi, f: &[QMono]) -> QPoly {
        if r == 0 {
            return f.to_vec();
        }
        let mut out = FxHashSet::default();
        for m in f {
            poly_add(&mut out, self.act(r, m).iter().copied());
        }
        out.into_iter().collect()
    }

    /// Forgets the memo of [`Self::coaction`].
    pub fn clear_memo(&self) {
        self.memo.clear();
    }
}

/// A term $P(R) x_i$ of an element of a free module, for the generator $x_i$ of index `i` in
/// degree `t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Term {
    pub op: PackedXi,
    pub t: i32,
    pub i: u32,
}

/// Translates between Milnor basis elements and [`PackedXi`].
pub struct OpTable {
    algebra: Arc<MilnorAlgebra>,
    packed: DashMap<(i32, usize), PackedXi, FxBuild>,
    /// The inverse of `packed`, filled as asked.
    indices: DashMap<PackedXi, (i32, usize), FxBuild>,
}

impl OpTable {
    /// An empty table for `algebra`, which must be the Milnor basis at the prime 2.
    pub fn new(algebra: Arc<MilnorAlgebra>) -> Self {
        Self {
            algebra,
            packed: DashMap::default(),
            indices: DashMap::default(),
        }
    }

    /// The exponents of the basis element `idx` of degree `degree`.
    pub fn pack(&self, degree: i32, idx: usize) -> PackedXi {
        // nearly every call finds its answer, and many threads ask at once: read first
        if let Some(packed) = self.packed.get(&(degree, idx)) {
            return *packed;
        }
        *self.packed.entry((degree, idx)).or_insert_with(|| {
            pack(
                self.algebra
                    .basis_element_from_index(degree, idx)
                    .p_part
                    .iter(),
            )
        })
    }

    /// The index of $P(R)$ in its degree.
    pub fn index(&self, r: PackedXi) -> (i32, usize) {
        // as for `pack`: computing the basis takes locks even when it is there
        if let Some(hit) = self.indices.get(&r) {
            return *hit;
        }
        let degree = xi_degree(r);
        self.algebra.compute_basis(degree);
        let idx = self.algebra.basis_element_to_index(&MilnorBasisElement {
            q_part: 0,
            p_part: PPart::from_slice(&unpack(r)),
            degree,
        });
        self.indices.insert(r, (degree, idx));
        (degree, idx)
    }

    /// The terms of the element `v` of degree `degree` of the free module `module`.
    pub fn terms(
        &self,
        module: &algebra::module::FreeModule<MilnorAlgebra>,
        degree: i32,
        v: FpSlice,
    ) -> Vec<Term> {
        v.iter_nonzero()
            .map(|(idx, _)| {
                let og = module.index_to_op_gen(degree, idx);
                Term {
                    op: self.pack(og.operation_degree, og.operation_index),
                    t: og.generator_degree,
                    i: og.generator_index as u32,
                }
            })
            .collect()
    }
}

/// The part of a minimal resolution $P_\bullet \to \mathbb{F}_2$ over $A$ that the $C\tau$
/// computation reads: the generators and the differentials on them, through a range.
pub struct Backbone {
    /// `gens[a][t]` is the number of generators of $P_a$ in degree `t`.
    gens: Vec<Vec<usize>>,
    /// `d[a][t][l]` lists the terms of $d z_l$ for the generator $z_l$ of $P_a$ in degree `t`.
    d: Vec<Vec<Vec<Vec<Term>>>>,
}

impl Backbone {
    /// Reads $P_a$ for `a <= max_a` in degrees up to `max_t(a)` off `res`, which must hold them.
    pub fn new<CC>(res: &CC, ops: &OpTable, max_a: i32, max_t: impl Fn(i32) -> i32 + Sync) -> Self
    where
        CC: FreeChainComplex<Algebra = MilnorAlgebra> + Sync,
    {
        use maybe_rayon::prelude::*;
        let per_a: Vec<(Vec<usize>, Vec<Vec<Vec<Term>>>)> = (0..=max_a)
            .into_maybe_par_iter()
            .map(|a| {
                let mut gens = Vec::new();
                let mut d = Vec::new();
                for t in 0..=max_t(a) {
                    let b = Bidegree::s_t(a, t);
                    let n = if t >= a {
                        assert!(res.has_computed_bidegree(b), "the backbone lacks {b}");
                        res.number_of_gens_in_bidegree(b)
                    } else {
                        0
                    };
                    gens.push(n);
                    d.push(if a == 0 {
                        vec![Vec::new(); n]
                    } else {
                        let diff = res.differential(a);
                        let target = res.module(a - 1);
                        (0..n)
                            .map(|l| ops.terms(&target, t, diff.output(t, l).as_slice()))
                            .collect()
                    });
                }
                (gens, d)
            })
            .collect();
        let (gens, d) = per_a.into_iter().unzip();
        Self { gens, d }
    }

    /// The number of generators of $P_a$ in degree `t`, zero outside the range read.
    pub fn gens(&self, a: i32, t: i32) -> usize {
        if a < 0 || t < 0 {
            return 0;
        }
        self.gens
            .get(a as usize)
            .and_then(|g| g.get(t as usize))
            .map_or(0, |&n| n)
    }

    /// The terms of $d z_l$.
    pub fn d(&self, a: i32, t: i32, l: usize) -> &[Term] {
        &self.d[a as usize][t as usize][l]
    }

    /// The largest filtration read.
    pub fn max_a(&self) -> i32 {
        self.gens.len() as i32 - 1
    }
}

/// A finite complex smashed with $C\tau$, given by the cells of the classical complex it doubles.
///
/// The cochains are the $A$-linear maps $P_a \to Q \otimes DM$, where the dual $DM$ of the
/// classical cohomology $M$ has a basis of cells $y_c$ and $A$ acts diagonally.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cells {
    /// The halved degree of each cell.
    pub degrees: Vec<i32>,
    /// $(R, c, c')$ for each nonzero $P(R) \cdot y_c \ni y_{c'}$ with $R \neq 0$.
    pub actions: Vec<(PackedXi, usize, usize)>,
    /// Whether to kill $q_0$, which smashes with the mod 2 Moore spectrum.
    pub mod_q0: bool,
}

impl Cells {
    /// $C\tau$ itself.
    pub fn sphere() -> Self {
        Self {
            degrees: vec![0],
            actions: Vec::new(),
            mod_q0: false,
        }
    }

    /// $C\tau \wedge S/2$; the attaching map $2$ is detected by $h_0 = q_0$.
    pub fn moore() -> Self {
        Self {
            mod_q0: true,
            ..Self::sphere()
        }
    }

    /// $C\tau \wedge C(h_{j+1})$: the cofiber of the map detected by the motivic $h_{j+1}$, which
    /// is the classical $h_j$ in doubled degrees, so that the top cell is hit by $Sq^{2^j}$.
    pub fn hopf(j: u32) -> Self {
        Self {
            degrees: vec![0, 1 << j],
            actions: vec![(1 << j, 1, 0)],
            mod_q0: false,
        }
    }
}

/// The cochains of filtration `a` and weight `u` of a complex: a basis $x_i \mapsto m \otimes y_c$
/// sorted by the length of $m$, so that those of $Q_k$ are a prefix.
pub struct Space {
    pub a: i32,
    pub u: i32,
    /// The basis as (cell, degree of $x_i$, index of $x_i$, monomial).
    pub basis: Vec<(u8, i32, u32, QMono)>,
    index: FxHashMap<(u8, i32, u32, QMono), u32>,
    /// `prefix[k]` is the number of basis elements of length at most `k`.
    prefix: Vec<usize>,
}

impl Space {
    /// The cochains of `cells` on `bb` with monomials of length at most `max_len`.
    fn new(bb: &Backbone, q: &QAlgebra, cells: &Cells, max_len: u32, a: i32, u: i32) -> Self {
        let mut basis = Vec::new();
        for (c, &e) in cells.degrees.iter().enumerate() {
            for t in 0..=(u - e) {
                for i in 0..bb.gens(a, t) {
                    for m in q.monomials(u - e - t) {
                        if mono_len(m) <= max_len {
                            basis.push((c as u8, t, i as u32, *m));
                        }
                    }
                }
            }
        }
        basis.sort_by_key(|x| (mono_len(&x.3), *x));
        let index = basis
            .iter()
            .enumerate()
            .map(|(i, &x)| (x, i as u32))
            .collect();
        let prefix = (0..=max_len + 1)
            .map(|k| basis.partition_point(|x| mono_len(&x.3) <= k))
            .collect();
        Self {
            a,
            u,
            basis,
            index,
            prefix,
        }
    }

    /// The dimension, over every length held.
    pub fn dim(&self) -> usize {
        self.basis.len()
    }

    /// The number of basis elements of length at most `k`.
    pub fn prefix(&self, k: i32) -> usize {
        if k < 0 {
            0
        } else {
            self.prefix[(k as usize).min(self.prefix.len() - 1)]
        }
    }

    /// The position of a basis element.
    pub fn index(&self, c: usize, t: i32, i: u32, m: &QMono) -> Option<usize> {
        self.index.get(&(c as u8, t, i, *m)).map(|&x| x as usize)
    }
}

/// A tridegree of $\mathrm{Ext}$ over $A/\tau$ in the coordinates of the computation: Novikov
/// filtration `a`, weight `u` and polynomial degree `k`.
///
/// The motivic stem is $2u - a$, the Adams filtration $a + k$ and the weight $u$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Tri {
    pub a: i32,
    pub u: i32,
    pub k: i32,
}

impl Tri {
    /// From the coordinates of the computation.
    pub fn new(a: i32, u: i32, k: i32) -> Self {
        Self { a, u, k }
    }

    /// From motivic (stem, Adams filtration, weight).
    pub fn from_motivic(n: i32, s: i32, w: i32) -> Self {
        let a = 2 * w - n;
        Self { a, u: w, k: s - a }
    }

    /// The motivic stem.
    pub fn stem(&self) -> i32 {
        2 * self.u - self.a
    }

    /// The Adams filtration.
    pub fn filtration(&self) -> i32 {
        self.a + self.k
    }

    /// The motivic weight.
    pub fn weight(&self) -> i32 {
        self.u
    }
}

impl std::ops::Add for Tri {
    type Output = Self;

    /// The tridegree of a product.
    fn add(self, o: Self) -> Self {
        Self::new(self.a + o.a, self.u + o.u, self.k + o.k)
    }
}

/// $\mathrm{Ext}_{A/\tau}$ of a complex through a range, as the cohomology of the untwisted
/// cochains on a [`Backbone`].
///
/// $\mathrm{Ext}_{A/\tau}(\mathbb{F}_2, \mathbb{F}_2) = \mathrm{Ext}_A(\mathbb{F}_2, Q)$ in halved
/// degrees, and a cochain is an $A$-linear map $c\colon P_a \to Q \otimes DM$, determined by its
/// values on generators, with $(\delta c)(z) = \sum \theta \cdot c(x)$ over the terms $\theta x$
/// of $dz$.
pub struct CtauExt {
    pub cells: Cells,
    pub max_n: i32,
    pub max_s: i32,
    spaces: FxHashMap<(i32, i32), Space>,
    delta: FxHashMap<(i32, i32), Matrix>,
    coh: FxHashMap<Tri, Subquotient>,
}

/// The matrix of $c \mapsto (z \mapsto \sum \theta' \cdot c(x))$ over the terms $\theta x$ of
/// `terms(z)` and the splittings $\theta \mapsto \theta' \otimes \theta''$ with $\theta'' = P(S)$
/// for `S = shift`, from `src` to `tgt`; rows are indexed by `src`.
///
/// With `terms` the differential and no shift this is the coboundary; with the differential and
/// $S = (2^j)$ it is the cup product with $h_j$; with a chain map it is the action of the class
/// the chain map lifts.
pub fn pullback<'a>(
    q: &QAlgebra,
    bb: &Backbone,
    cells: &Cells,
    src: &Space,
    tgt: &Space,
    terms: impl Fn(i32, usize) -> &'a [Term],
    shift: PackedXi,
) -> Matrix {
    let mut matrix = Matrix::new(TWO, src.dim(), tgt.dim());
    // each cell's diagonal terms: the identity and the cell actions
    let cell_moves: Vec<Vec<(PackedXi, usize)>> = (0..cells.degrees.len())
        .map(|c| {
            std::iter::once((shift, c))
                .chain(
                    cells
                        .actions
                        .iter()
                        .filter(|x| x.1 == c)
                        .map(|x| (shift + x.0, x.2)),
                )
                .collect()
        })
        .collect();
    for t_l in 0..=tgt.u {
        for l in 0..bb.gens(tgt.a, t_l) {
            for term in terms(t_l, l) {
                for (c, moves) in cell_moves.iter().enumerate() {
                    let e = src.u - cells.degrees[c] - term.t;
                    for &(s, c2) in moves {
                        if !fits(s, term.op) {
                            continue;
                        }
                        let r = term.op - s;
                        for m in q.monomials(e) {
                            let Some(row) = src.index(c, term.t, term.i, m) else {
                                continue;
                            };
                            for gamma in q.act(r, m).iter() {
                                let col = tgt
                                    .index(c2, t_l, l as u32, gamma)
                                    .expect("the action stays in the basis");
                                matrix.row_mut(row).add_basis_element(col, 1);
                            }
                        }
                    }
                }
            }
        }
    }
    matrix
}

impl CtauExt {
    /// The largest weight at filtration `a` in the range.
    fn max_u(&self, a: i32) -> i32 {
        (self.max_n + a) / 2
    }

    /// The largest filtration a [`Backbone`] must be read through for a range, and the largest
    /// degree at each filtration.
    ///
    /// The cochains of filtration `a` are read at weights up to that of stem `max_n` in
    /// filtration `a + 1`, so the generators lie in stems up to about `max_n / 2`.
    pub fn backbone_range(max_n: i32, max_s: i32) -> (i32, impl Fn(i32) -> i32 + Sync) {
        (max_s + 1, move |a| {
            ((max_n + a + 1) / 2).min((max_n + max_s) / 2)
        })
    }

    /// Computes $\mathrm{Ext}$ of `cells` in stems `0..=max_n` and Adams filtrations
    /// `0..=max_s`.
    pub fn new(q: &QAlgebra, bb: &Backbone, cells: Cells, max_n: i32, max_s: i32) -> Self {
        use maybe_rayon::prelude::*;
        let mut this = Self {
            cells,
            max_n,
            max_s,
            spaces: FxHashMap::default(),
            delta: FxHashMap::default(),
            coh: FxHashMap::default(),
        };
        let max_len = max_s as u32;
        let mut keys = Vec::new();
        for a in 0..=max_s + 1 {
            // the weights filtration a + 1 reads, for the coboundaries into its cochains
            for u in 0..=this.max_u(a + 1).min(this.max_u(max_s)) {
                keys.push((a, u));
            }
        }
        let spaces: Vec<Space> = keys
            .clone()
            .into_maybe_par_iter()
            .map(|(a, u)| Space::new(bb, q, &this.cells, max_len, a, u))
            .collect();
        this.spaces = keys.iter().copied().zip(spaces).collect();
        let dkeys: Vec<(i32, i32)> = keys
            .iter()
            .copied()
            .filter(|&(a, u)| this.spaces.contains_key(&(a + 1, u)))
            .collect();
        let deltas: Vec<Matrix> = dkeys
            .clone()
            .into_maybe_par_iter()
            .map(|(a, u)| {
                pullback(
                    q,
                    bb,
                    &this.cells,
                    &this.spaces[&(a, u)],
                    &this.spaces[&(a + 1, u)],
                    |t, l| bb.d(a + 1, t, l),
                    0,
                )
            })
            .collect();
        this.delta = dkeys.iter().copied().zip(deltas).collect();
        let mut tris = Vec::new();
        for a in 0..=max_s {
            for u in 0..=this.max_u(a) {
                for k in 0..=max_s - a {
                    tris.push(Tri::new(a, u, k));
                }
            }
        }
        let coh: Vec<Subquotient> = tris
            .clone()
            .into_maybe_par_iter()
            .map(|x| this.compute_cohomology(x))
            .collect();
        this.coh = tris.into_iter().zip(coh).collect();
        this
    }

    /// The number of cochains over every filtration and weight held, and the number of nonzero
    /// entries of the coboundaries between them.
    pub fn coboundary_stats(&self) -> (usize, usize) {
        let cochains = self.spaces.values().map(Space::dim).sum();
        let entries = self
            .delta
            .values()
            .map(|d| {
                (0..d.rows())
                    .map(|r| d.row(r).iter_nonzero().count())
                    .sum::<usize>()
            })
            .sum();
        (cochains, entries)
    }

    /// The cochains of filtration `a` and weight `u`.
    pub fn space(&self, a: i32, u: i32) -> Option<&Space> {
        self.spaces.get(&(a, u))
    }

    /// The columns of the cochains at `x`: those of length at most `k`, or exactly `k` when
    /// $q_0$ is killed.
    fn window(&self, a: i32, u: i32, k: i32) -> (usize, usize) {
        let sp = &self.spaces[&(a, u)];
        let lo = if self.cells.mod_q0 {
            sp.prefix(k - 1)
        } else {
            0
        };
        (lo, sp.prefix(k))
    }

    /// The cohomology at `x` as a subquotient of the window of its cochains.
    fn compute_cohomology(&self, x: Tri) -> Subquotient {
        let (lo, hi) = self.window(x.a, x.u, x.k);
        let n = hi - lo;
        let kernel = if n > 0 {
            let d = &self.delta[&(x.a, x.u)];
            let (tlo, thi) = self.window(x.a + 1, x.u, x.k);
            let mut m = AugmentedMatrix::<2>::new(TWO, n, [thi - tlo, n]);
            let id = m.start[1];
            for r in 0..n {
                let mut row = m.row_mut(r);
                row.slice_mut(0, thi - tlo)
                    .assign(d.row(lo + r).restrict(tlo, thi));
                row.add_basis_element(id + r, 1);
            }
            m.row_reduce();
            m.compute_kernel()
        } else {
            Subspace::new(TWO, 0)
        };
        let image = match (x.a > 0).then(|| self.delta.get(&(x.a - 1, x.u))).flatten() {
            Some(d) if n > 0 => {
                let (slo, shi) = self.window(x.a - 1, x.u, x.k);
                let mut m = Matrix::new(TWO, shi - slo, n);
                for r in 0..shi - slo {
                    m.row_mut(r).assign(d.row(slo + r).restrict(lo, hi));
                }
                Subspace::from_matrix(m)
            }
            _ => Subspace::new(TWO, n),
        };
        Subquotient::from_parts(kernel, image)
    }

    /// The cohomology at `x`, if `x` is in the range.
    pub fn cohomology(&self, x: Tri) -> Option<&Subquotient> {
        self.coh.get(&x)
    }

    /// The dimension at `x`, zero outside the range.
    pub fn dimension(&self, x: Tri) -> usize {
        self.coh.get(&x).map_or(0, |h| h.dimension())
    }

    /// The tridegrees in the range with nonzero cohomology, sorted.
    pub fn nonzero(&self) -> Vec<Tri> {
        let mut v: Vec<Tri> = self
            .coh
            .iter()
            .filter(|(_, h)| h.dimension() > 0)
            .map(|(&x, _)| x)
            .collect();
        v.sort_by_key(|x| (x.stem(), x.filtration(), x.weight()));
        v
    }

    /// The cocycle representing basis class `idx` at `x`, over the whole [`Space`].
    pub fn representative(&self, x: Tri, idx: usize) -> FpVector {
        let (lo, hi) = self.window(x.a, x.u, x.k);
        let mut v = FpVector::new(TWO, self.spaces[&(x.a, x.u)].dim());
        let g = self.coh[&x].gens().nth(idx).expect("a basis class");
        v.slice_mut(lo, hi).assign(g);
        v
    }

    /// The class at `x` of a cochain over the whole [`Space`], which must be a cocycle of length
    /// at most `x.k`; `None` if `x` is outside the range.
    pub fn class(&self, x: Tri, v: &FpVector) -> Option<Vec<u32>> {
        let h = self.coh.get(&x)?;
        let (lo, hi) = self.window(x.a, x.u, x.k);
        assert!(
            v.slice(hi, v.len()).is_zero(),
            "a cochain at {x:?} is longer than k"
        );
        let mut w = FpVector::new(TWO, hi - lo);
        w.as_slice_mut().assign(v.slice(lo, hi));
        let coords = h.reduce(w.as_slice_mut());
        assert!(w.is_zero(), "a cochain at {x:?} is not a cocycle");
        Some(coords)
    }

    /// The matrix of a cochain map on cohomology, from `x` to `y`: row `i` is the image of basis
    /// class `i`. `None` if `y` is outside the range.
    pub fn induced(&self, x: Tri, y: Tri, map: &Matrix) -> Option<Vec<Vec<u32>>> {
        self.coh.get(&y)?;
        let tgt = &self.spaces[&(y.a, y.u)];
        Some(
            (0..self.dimension(x))
                .map(|i| {
                    let mut w = FpVector::new(TWO, tgt.dim());
                    map.apply(w.as_slice_mut(), 1, self.representative(x, i).as_slice());
                    self.class(y, &w).unwrap()
                })
                .collect(),
        )
    }

    /// Multiplication by $h_0 = q_0$ from `x`, into polynomial degree `x.k + 1`.
    pub fn h0(&self, x: Tri) -> Option<Vec<Vec<u32>>> {
        assert!(!self.cells.mod_q0);
        let y = x + Tri::new(0, 0, 1);
        self.coh.get(&y)?;
        Some(
            (0..self.dimension(x))
                .map(|i| self.class(y, &self.representative(x, i)).unwrap())
                .collect(),
        )
    }

    /// The cochain map of the cup product with a class of [`Tri`] `shift`, whose pullback is
    /// described as in [`pullback`], out of filtration `a` and weight `u`.
    pub fn operator<'a>(
        &self,
        q: &QAlgebra,
        bb: &Backbone,
        a: i32,
        u: i32,
        by: Tri,
        terms: impl Fn(i32, usize) -> &'a [Term],
        shift: PackedXi,
    ) -> Option<Matrix> {
        let src = self.spaces.get(&(a, u))?;
        let tgt = self.spaces.get(&(a + by.a, u + by.u))?;
        Some(pullback(q, bb, &self.cells, src, tgt, terms, shift))
    }

    /// Multiplication by the motivic $h_{j+1}$, the classical $h_j$, from `x`.
    ///
    /// $(h_j c)(z) = \sum P(R - (2^j)) \cdot c(x)$ over the terms $P(R) x$ of $dz$: the connecting
    /// map of $Q \otimes D(C h_j)$, by the Cartan formula.
    pub fn h(&self, q: &QAlgebra, bb: &Backbone, j: u32, x: Tri) -> Option<Vec<Vec<u32>>> {
        let by = Tri::new(1, 1 << j, 0);
        let m = self.operator(q, bb, x.a, x.u, by, |t, l| bb.d(x.a + 1, t, l), 1 << j)?;
        self.induced(x, x + by, &m)
    }
}

/// The map on cochains induced by including the bottom cell, $C\tau \to C\tau \wedge C$, from
/// `x`, and its target.
pub fn bottom_cell(s: &CtauExt, c: &CtauExt, x: Tri) -> Option<Vec<Vec<u32>>> {
    c.cohomology(x)?;
    let (src, tgt) = (s.space(x.a, x.u)?, c.space(x.a, x.u)?);
    Some(
        (0..s.dimension(x))
            .map(|i| {
                let v = s.representative(x, i);
                let mut w = FpVector::new(TWO, tgt.dim());
                for (pos, _) in v.iter_nonzero() {
                    let (_, t, g, m) = src.basis[pos];
                    // modulo q_0 the shorter monomials vanish
                    if c.cells.mod_q0 && (mono_len(&m) as i32) < x.k {
                        continue;
                    }
                    w.add_basis_element(tgt.index(0, t, g, &m).unwrap(), 1);
                }
                c.class(x, &w).unwrap()
            })
            .collect(),
    )
}

/// The map induced by collapsing onto the top cell, $C\tau \wedge C \to \Sigma C\tau$, from `x`,
/// with its target.
///
/// On a Hopf cofiber it reads the coordinates on the top cell. When $q_0$ is killed it is the
/// Bockstein: the coboundary in $C\tau$ of a cocycle modulo $q_0$, which is shorter by one.
pub fn top_cell(s: &CtauExt, c: &CtauExt, x: Tri) -> Option<(Tri, Vec<Vec<u32>>)> {
    let src = c.space(x.a, x.u)?;
    if c.cells.mod_q0 {
        let y = Tri::new(x.a + 1, x.u, x.k - 1);
        s.cohomology(y)?;
        let d = s.delta.get(&(x.a, x.u))?;
        let tgt = s.space(y.a, y.u)?;
        let rows = (0..c.dimension(x))
            .map(|i| {
                let mut w = FpVector::new(TWO, tgt.dim());
                d.apply(w.as_slice_mut(), 1, c.representative(x, i).as_slice());
                s.class(y, &w).unwrap()
            })
            .collect();
        return Some((y, rows));
    }
    let e = *c.cells.degrees.last().unwrap();
    let top = c.cells.degrees.len() - 1;
    let y = Tri::new(x.a, x.u - e, x.k);
    s.cohomology(y)?;
    let tgt = s.space(y.a, y.u)?;
    let rows = (0..c.dimension(x))
        .map(|i| {
            let v = c.representative(x, i);
            let mut w = FpVector::new(TWO, tgt.dim());
            for (pos, _) in v.iter_nonzero() {
                let (cell, t, g, m) = src.basis[pos];
                if cell as usize == top {
                    w.add_basis_element(tgt.index(0, t, g, &m).unwrap(), 1);
                }
            }
            s.class(y, &w).unwrap()
        })
        .collect();
    Some((y, rows))
}

/// A chain map $P_{\bullet + s} \to P_\bullet$ lifting a class of the classical
/// $\mathrm{Ext}^{s, t}$, as its values on generators.
pub struct ChainMapTerms {
    /// The classical filtration and internal degree of the class.
    pub s: i32,
    pub t: i32,
    /// `(a, t_l)` maps to the terms of the image of each generator of $P_a$ of degree `t_l`.
    pub values: FxHashMap<(i32, i32), Vec<Vec<Term>>>,
}

impl ChainMapTerms {
    /// Reads the saved lift of generator `idx` of the classical bidegree `b` out of `store`,
    /// for the generators of $P_a$ with `a <= max_a` in degrees up to `max_t(a)`.
    ///
    /// Nothing is lifted: a step the store lacks is left out, and [`Self::get`] reports it. The
    /// first step is the class itself, which has no saved step.
    pub fn read<CC>(
        res: &CC,
        ops: &OpTable,
        store: &crate::save::ZarrSaveStore,
        b: Bidegree,
        idx: usize,
        max_a: i32,
        max_t: impl Fn(i32) -> i32,
    ) -> anyhow::Result<Self>
    where
        CC: FreeChainComplex<Algebra = MilnorAlgebra>,
    {
        let mut values = FxHashMap::default();
        for a in b.s()..=max_a {
            let target = res.module(a - b.s());
            for t in a..=max_t(a) {
                let input = Bidegree::s_t(a, t);
                if !res.has_computed_bidegree(input) {
                    continue;
                }
                let gens = res.number_of_gens_in_bidegree(input);
                let out_t = t - b.t();
                let dim = if out_t < 0 {
                    0
                } else {
                    target.dimension(out_t)
                };
                let rows = if a == b.s() {
                    (0..gens)
                        .map(|l| {
                            if t == b.t() && l == idx {
                                vec![Term { op: 0, t: 0, i: 0 }]
                            } else {
                                Vec::new()
                            }
                        })
                        .collect()
                } else if gens == 0 || dim == 0 {
                    vec![Vec::new(); gens]
                } else if let Some(data) = store.read(crate::save::SaveKind::ChainMap, input)? {
                    let mut cursor = &data[..];
                    let mut rows = Vec::with_capacity(gens);
                    for _ in 0..gens {
                        let Ok(v) = FpVector::from_bytes(TWO, dim, &mut cursor) else {
                            break;
                        };
                        rows.push(ops.terms(&target, out_t, v.as_slice()));
                    }
                    if rows.len() < gens {
                        continue;
                    }
                    rows
                } else {
                    continue;
                };
                values.insert((a, t), rows);
            }
        }
        Ok(Self {
            s: b.s(),
            t: b.t(),
            values,
        })
    }

    /// The terms of the image of generator `l` of $P_a$ in degree `t`; `None` if that step is
    /// not held.
    pub fn get(&self, a: i32, t: i32, l: usize) -> Option<&[Term]> {
        self.values.get(&(a, t)).map(|v| &v[l][..])
    }
}

/// A cocycle on the bar resolution with values in $Q$, representing a class $\beta$ of
/// $\mathrm{Ext}_{A/\tau}$, for multiplying by $\beta$.
///
/// With $\Gamma\colon B_{a'}(A) \to Q$ such a cocycle, the product with the class of a cocycle
/// $c\colon P_a \to Q$ is represented by
/// $$ z \mapsto \sum \Gamma[\theta_{a'}' | \dots | \theta_1'] \cdot \theta_{a'}'' \cdots
/// \theta_1'' c(z_0) $$
/// over the chains of terms $\theta_j z_{j-1}$ of $d z_j$ from $z = z_{a'}$ down to a generator
/// $z_0$ of $P_a$, and the splittings of each $\theta_j$ with $\theta_j' \neq 1$: the lift of
/// $c$ to the bar resolution of $Q$ along the contracting homotopy $[\dots] \mapsto 1[\dots]$,
/// followed by $\Gamma \otimes 1$ and the multiplication of $Q$.
#[derive(Debug, Clone)]
pub struct BarCocycle {
    /// The tridegree of $\beta$.
    pub degree: Tri,
    /// The value on each bar word $[\theta_{a'} | \dots | \theta_1]$ on which it is nonzero.
    pub values: FxHashMap<Vec<PackedXi>, QPoly>,
    /// For each proper suffix of a word of `values`, the letters that extend it to the left.
    pub(crate) extensions: FxHashMap<Vec<PackedXi>, Vec<PackedXi>>,
}

/// Sections of the differentials of a resolution, computed as they are asked for.
pub struct Sections<'a, CC: FreeChainComplex<Algebra = MilnorAlgebra>> {
    res: &'a CC,
    ops: &'a OpTable,
    /// Whether [`Self::apply`] uses the resolution's own quasi-inverses rather than row
    /// reducing: for a Nassau resolution these are recomputed by its algorithm, which is far
    /// cheaper in high degrees, but cost a pass per call, so callers batch.
    native: bool,
    sections: DashMap<(i32, i32), Arc<QuasiInverse>>,
}

impl<'a, CC: FreeChainComplex<Algebra = MilnorAlgebra>> Sections<'a, CC> {
    /// The resolution whose generators these are sections on.
    pub fn resolution(&self) -> &'a CC {
        self.res
    }

    /// Whether these are the resolution's own quasi-inverses rather than row reductions.
    pub fn is_native(&self) -> bool {
        self.native
    }

    /// No sections yet of the differentials of `res`, whose operations `ops` packs.
    pub fn new(res: &'a CC, ops: &'a OpTable) -> Self {
        Self {
            res,
            ops,
            native: false,
            sections: DashMap::default(),
        }
    }

    /// Sections of the differentials of `res` by its own quasi-inverses.
    pub fn native(res: &'a CC, ops: &'a OpTable) -> Self {
        Self {
            native: true,
            ..Self::new(res, ops)
        }
    }

    /// A preimage under $d\colon P_j \to P_{j-1}$ of each of `inputs`, elements of degree `t`
    /// in its image.
    pub fn apply(&self, j: i32, t: i32, inputs: &[FpVector]) -> Vec<FpVector> {
        let module = self.res.module(j);
        module.compute_basis(t);
        let mut out = vec![FpVector::new(TWO, module.dimension(t)); inputs.len()];
        if self.native {
            assert!(
                self.res
                    .apply_quasi_inverse(&mut out, Bidegree::s_t(j, t), inputs),
                "no quasi-inverse at ({j}, {t})"
            );
        } else {
            let qi = self.section(j, t);
            for (o, i) in out.iter_mut().zip(inputs) {
                qi.apply(o.as_slice_mut(), 1, i.as_slice());
            }
        }
        out
    }

    /// A section of $d\colon P_j \to P_{j-1}$ in degree `t`, by row reduction.
    fn section(&self, j: i32, t: i32) -> Arc<QuasiInverse> {
        if let Some(hit) = self.sections.get(&(j, t)) {
            return Arc::clone(&hit);
        }
        let d = self.res.differential(j);
        let (src, tgt) = (self.res.module(j), self.res.module(j - 1));
        src.compute_basis(t);
        tgt.compute_basis(t);
        let (n, m) = (src.dimension(t), tgt.dimension(t));
        let mut matrix = AugmentedMatrix::<2>::new(TWO, n, [m, n]);
        let id = matrix.start[1];
        for r in 0..n {
            let mut row = matrix.row_mut(r);
            d.apply_to_basis_element(row.slice_mut(0, m), 1, t, r);
            row.add_basis_element(id + r, 1);
        }
        matrix.row_reduce();
        let qi = Arc::new(matrix.compute_quasi_inverse());
        self.sections.insert((j, t), Arc::clone(&qi));
        qi
    }
}

/// The comparison map from the bar resolution to a resolution in low degrees, for pulling a
/// cocycle back to the bar resolution.
pub struct BarComparison<'a, CC: FreeChainComplex<Algebra = MilnorAlgebra>> {
    sections: Sections<'a, CC>,
    /// $\psi_j$ on each bar word, as an element of $P_j$.
    psi: DashMap<Vec<PackedXi>, Arc<FpVector>>,
}

impl<'a, CC: FreeChainComplex<Algebra = MilnorAlgebra>> BarComparison<'a, CC> {
    /// An empty comparison on `res`; sections are computed as words ask for them.
    pub fn new(res: &'a CC, ops: &'a OpTable) -> Self {
        Self {
            sections: Sections::new(res, ops),
            psi: DashMap::default(),
        }
    }

    /// The comparison map $\psi\colon B_j(A) \to P_j$ on the word $1[\theta_j | \dots |
    /// \theta_1]$, by $\psi_j = \sigma_j \psi_{j-1} d$ with $\sigma_j$ the [`Self::section`].
    pub fn psi(&self, word: &[PackedXi]) -> Arc<FpVector> {
        if let Some(hit) = self.psi.get(word) {
            return Arc::clone(&hit);
        }
        let j = word.len() as i32;
        let t: i32 = word.iter().map(|&r| xi_degree(r)).sum();
        let module = self.sections.res.module(j);
        module.compute_basis(t);
        let out = if j == 0 {
            let mut v = FpVector::new(TWO, module.dimension(0));
            v.set_entry(0, 1);
            v
        } else {
            let algebra = self.sections.res.algebra();
            let below = self.sections.res.module(j - 1);
            below.compute_basis(t);
            let mut cycle = FpVector::new(TWO, below.dimension(t));
            // θ_j ψ[θ_{j-1} | ... | θ_1]
            let (deg, idx) = self.sections.ops.index(word[0]);
            let rest = self.psi(&word[1..]);
            below.act(cycle.as_slice_mut(), 1, deg, idx, t - deg, rest.as_slice());
            // ψ[... | θ_{i+1} θ_i | ...]
            for i in 0..word.len() - 1 {
                let (d1, i1) = self.sections.ops.index(word[i]);
                let (d2, i2) = self.sections.ops.index(word[i + 1]);
                let mut prod = FpVector::new(TWO, algebra.dimension(d1 + d2));
                algebra.multiply_basis_elements(prod.as_slice_mut(), 1, d1, i1, d2, i2);
                for (p, _) in prod.iter_nonzero() {
                    let mut w = word.to_vec();
                    w[i] = self.sections.ops.pack(d1 + d2, p);
                    w.remove(i + 1);
                    cycle.add(&self.psi(&w), 1u32);
                }
            }
            let mut v = FpVector::new(TWO, module.dimension(t));
            self.sections
                .section(j, t)
                .apply(v.as_slice_mut(), 1, cycle.as_slice());
            v
        };
        let out = Arc::new(out);
        self.psi.insert(word.to_vec(), Arc::clone(&out));
        out
    }

    /// The pullback to the bar resolution of the cocycle representing basis class `idx` of
    /// $C\tau$ at `x`.
    pub fn cocycle(&self, q: &QAlgebra, ext: &CtauExt, x: Tri, idx: usize) -> BarCocycle {
        let rep = ext.representative(x, idx);
        let space = ext.space(x.a, x.u).unwrap();
        // g(x_i) for each generator of P_a
        let mut g: FxHashMap<(i32, u32), QPoly> = FxHashMap::default();
        for (pos, _) in rep.iter_nonzero() {
            let (_, t, i, m) = space.basis[pos];
            g.entry((t, i)).or_default().push(m);
        }
        self.cocycle_of(q, x, &g)
    }

    /// The pullback to the bar resolution of the cocycle $P_a \to Q_k$ with the values `g` on
    /// generators, by degree and index, of weight `x.u`.
    pub fn cocycle_of(&self, q: &QAlgebra, x: Tri, g: &FxHashMap<(i32, u32), QPoly>) -> BarCocycle {
        let algebra = self.sections.res.algebra();
        algebra.compute_basis(x.u);
        let module = self.sections.res.module(x.a);
        // the letters by degree
        let letters: Vec<Vec<PackedXi>> = (0..=x.u)
            .map(|d| {
                (0..algebra.dimension(d))
                    .map(|i| self.sections.ops.pack(d, i))
                    .collect()
            })
            .collect();
        use maybe_rayon::prelude::*;
        // the words by their last letter, in parallel
        let firsts: Vec<(i32, PackedXi)> = if x.a == 0 {
            Vec::new()
        } else {
            (1..=x.u - (x.a - 1))
                .flat_map(|d| letters[d as usize].iter().map(move |&r| (d, r)))
                .collect()
        };
        let parts: Vec<FxHashMap<Vec<PackedXi>, QPoly>> = firsts
            .into_maybe_par_iter()
            .map(|(d, r)| {
                let mut values = FxHashMap::default();
                let mut word = vec![r];
                self.enumerate(q, &module, g, &letters, x, &mut word, d, &mut values);
                values
            })
            .collect();
        let mut values = FxHashMap::default();
        if x.a == 0 {
            let mut word = Vec::new();
            self.enumerate(q, &module, g, &letters, x, &mut word, 0, &mut values);
        }
        for part in parts {
            values.extend(part);
        }
        BarCocycle::from_values(x, values)
    }

    /// Extends `word` to the left by every letter and evaluates the cocycle `g` on the complete
    /// words.
    #[allow(clippy::too_many_arguments)]
    fn enumerate(
        &self,
        q: &QAlgebra,
        module: &algebra::module::FreeModule<MilnorAlgebra>,
        g: &FxHashMap<(i32, u32), QPoly>,
        letters: &[Vec<PackedXi>],
        x: Tri,
        word: &mut Vec<PackedXi>,
        degree: i32,
        values: &mut FxHashMap<Vec<PackedXi>, QPoly>,
    ) {
        if word.len() as i32 == x.a {
            // the value lies in Q_k in degree u - |word|
            if !q
                .monomials(x.u - degree)
                .iter()
                .any(|m| mono_len(m) as i32 <= x.k)
            {
                return;
            }
            let v = self.psi(word);
            let mut out = FxHashSet::default();
            for (pos, _) in v.iter_nonzero() {
                let og = module.index_to_op_gen(degree, pos);
                if let Some(f) = g.get(&(og.generator_degree, og.generator_index as u32)) {
                    let r = self
                        .sections
                        .ops
                        .pack(og.operation_degree, og.operation_index);
                    poly_add(&mut out, q.act_poly(r, f));
                }
            }
            if !out.is_empty() {
                values.insert(word.clone(), out.into_iter().collect());
            }
            return;
        }
        // every letter after this one takes at least one degree
        let after = x.a - word.len() as i32 - 1;
        for d in 1..=x.u - degree - after {
            for &r in &letters[d as usize] {
                word.insert(0, r);
                self.enumerate(q, module, g, letters, x, word, degree + d, values);
                word.remove(0);
            }
        }
    }
}

/// The $S$ with $S \le R$ termwise: the left factors of the coproduct $\Delta P(R) = \sum_{S + T
/// = R} P(S) \otimes P(T)$.
fn left_factors(r: PackedXi) -> Vec<PackedXi> {
    let mut out = vec![0];
    for (j, e) in unpack(r).into_iter().enumerate() {
        let base = out.len();
        for x in 1..=e {
            let step = (x as PackedXi) << (j as u32 * XI_BITS);
            for k in 0..base {
                out.push(out[k] + step);
            }
        }
    }
    out
}

/// A chain map $F\colon P_{a+\bullet} \to P_\bullet \otimes Q$ of $A$-modules lifting a cocycle
/// $P_a \to Q$ of weight `u`, with $A$ acting on the tensor product diagonally: for multiplying
/// by the class of the cocycle.
///
/// On underlying vector spaces the differential of $P_\bullet \otimes Q$ is $d \otimes 1$, so a
/// section $\sigma$ of $d$ lifts it: $F_j(z) = (\sigma \otimes 1) F_{j-1}(dz)$ on generators $z$.
/// A term $\theta y \otimes n$ has weight $|\theta y| - |n|$, and the action only raises the
/// degree $|\theta y|$ in $P$: so $F_j$ is lifted only in the degrees there that a product
/// reads in $F_j$ or in a component above it. Each $F_j$ is lifted when first asked for.
pub struct TwistedChainMap {
    /// The filtration and weight of the cocycle.
    a: i32,
    u: i32,
    /// The generators of $P_s$ lifted on are those of degree at most `max_t[s]`; the components
    /// lifted so far are complete on those of degree at most `covered[s]`, which is `max_t[s]`
    /// unless the map was read from bytes written over fewer generators.
    max_t: Vec<i32>,
    covered: Vec<i32>,
    /// The highest degree in $P_j$ kept in $F_j$, by `j`.
    max_p: Vec<i32>,
    /// Each $F_j$, once lifted.
    levels: Vec<std::sync::OnceLock<Level>>,
    /// The terms of each $F_j$ by the generator $y$ they are on, then by operation: each
    /// $\theta$ with the $(z, n)$ of the terms $\theta y \otimes n$ of $F_j(z)$, filled as
    /// products ask.
    by_generator: Vec<std::sync::OnceLock<ByGenerator>>,
}

/// Each thread's copies of what [`TwistedChainMap::lift`] reads from maps shared between threads,
/// whose locks the threads would otherwise contend for on every term: the products
/// $P(S) F_{j-1}(y)[n]$ of the lift `epoch`, and the operations by index and back, which hold
/// for every lift.
#[derive(Default)]
struct LiftCache {
    epoch: u64,
    acted: FxHashMap<((i32, u32), QMono, PackedXi), FpVector>,
    packed: FxHashMap<(i32, usize), PackedXi>,
    indices: FxHashMap<PackedXi, (i32, usize)>,
}

thread_local! {
    static LIFT_CACHE: std::cell::RefCell<LiftCache> = Default::default();
}

/// The number of lifts begun, which names each lift's products in a [`LiftCache`].
static LIFT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A component $F_j$ of a [`TwistedChainMap`]: for each generator $z$ of $P_{a+j}$, by degree
/// and index, each monomial $n$ of $F_j(z)$ with its coefficient in $P_j$, of degree
/// $|z| - u + |n|$.
type Level = FxHashMap<(i32, u32), Vec<(QMono, FpVector)>>;

/// The terms of a component of a [`TwistedChainMap`] by generator and operation: the pairs
/// (generator of the source, monomial) it has, once each, and by generator $y$ of the target and
/// operation $\theta$ the pairs whose value has the term $\theta y$, as indices into them.
///
/// A pair has many terms, so the indices are far smaller than the pairs they name.
struct ByGenerator {
    pairs: Vec<((i32, u32), QMono)>,
    terms: FxHashMap<(i32, u32), Vec<(PackedXi, Vec<u32>)>>,
}

impl TwistedChainMap {
    /// The lift of the cocycle with the values `g` on the generators of $P_a$, by degree and
    /// index, of weight `u`, for products that read $F_j$ in degrees up to `reads[j]` (none for
    /// a negative entry), on the generators of $P_s$ of degree at most `max_t[s]`: none of it
    /// lifted yet beyond $F_0$.
    pub fn new<CC: FreeChainComplex<Algebra = MilnorAlgebra>>(
        sections: &Sections<CC>,
        (a, u): (i32, i32),
        g: &FxHashMap<(i32, u32), QPoly>,
        max_t: &[i32],
        reads: &[i32],
    ) -> Self {
        let res = sections.res;
        let zero = res.module(0);
        zero.compute_basis(0);
        let first: Level = g
            .iter()
            .map(|(&key, f)| {
                let mut one = FpVector::new(TWO, zero.dimension(0));
                one.set_entry(0, 1);
                let terms = f.iter().map(|&n| (n, one.clone())).collect();
                (key, terms)
            })
            .collect();
        // a component is lifted from those below it, so keeps what any above it reads
        let count = (reads.iter().rposition(|&r| r >= 0).map_or(0, |j| j + 1))
            .min((max_t.len() as i32 - a).max(0) as usize)
            .max(1);
        let mut max_p = reads[..count.min(reads.len())].to_vec();
        max_p.resize(count, -1);
        for j in (0..count.saturating_sub(1)).rev() {
            max_p[j] = max_p[j].max(max_p[j + 1]);
        }
        let levels: Vec<std::sync::OnceLock<Level>> =
            (0..count).map(|_| Default::default()).collect();
        levels[0].set(first).unwrap();
        let by_generator = (0..count).map(|_| Default::default()).collect();
        Self {
            a,
            u,
            max_t: max_t.to_vec(),
            covered: max_t.to_vec(),
            max_p,
            levels,
            by_generator,
        }
    }

    /// $F_j$, lifted along with the components below it if they are not yet.
    ///
    /// The lift runs outside the cell, which a racing caller may fill first: the lift joins rayon
    /// tasks, and a thread waiting in such a join can steal a task that asks for this component,
    /// which would block on itself if the cell were held.
    fn level<CC: FreeChainComplex<Algebra = MilnorAlgebra>>(
        &self,
        j: usize,
        sections: &Sections<CC>,
        q: &QAlgebra,
    ) -> &Level {
        if let Some(hit) = self.levels[j].get() {
            return hit;
        }
        let prev = self.level(j - 1, sections, q);
        let _ = self.levels[j].set(self.lift(j as i32, prev, sections, q, -1));
        self.levels[j].get().unwrap()
    }

    /// Writes the components lifted to `buf`: the number lifted, the degrees kept `max_p`, then
    /// for each $F_j$ with $j \geq 1$ its terms by generator of $P_{a+j}$. $F_0$ is the cocycle,
    /// which a reader has.
    pub fn to_bytes(&self, buf: &mut Vec<u8>) -> std::io::Result<()> {
        let lifted = self.levels.iter().take_while(|l| l.get().is_some()).count();
        buf.extend((lifted as u32).to_le_bytes());
        for list in [&self.max_p, &self.covered] {
            buf.extend((list.len() as u32).to_le_bytes());
            for &p in list {
                buf.extend(p.to_le_bytes());
            }
        }
        for level in self.levels.iter().take(lifted).skip(1) {
            let mut gens: Vec<(&(i32, u32), &Vec<(QMono, FpVector)>)> =
                level.get().unwrap().iter().collect();
            gens.sort_unstable_by_key(|g| *g.0);
            buf.extend((gens.len() as u32).to_le_bytes());
            for (&(t, l), terms) in gens {
                buf.extend(t.to_le_bytes());
                buf.extend(l.to_le_bytes());
                buf.extend((terms.len() as u32).to_le_bytes());
                for (n, v) in terms {
                    for e in n {
                        buf.extend(e.to_le_bytes());
                    }
                    buf.extend((v.len() as u32).to_le_bytes());
                    v.to_bytes(buf)?;
                }
            }
        }
        Ok(())
    }

    /// The map [`Self::to_bytes`] wrote to `data`, of the cocycle with the values `g` on the
    /// generators of $P_a$ and of weight `u`, lifted on the generators of $P_s$ of degree at most
    /// `max_t[s]`; [`Self::extend`] completes it on the generators it was not written over.
    pub fn from_bytes<CC: FreeChainComplex<Algebra = MilnorAlgebra>>(
        sections: &Sections<CC>,
        (a, u): (i32, i32),
        g: &FxHashMap<(i32, u32), QPoly>,
        max_t: &[i32],
        data: &mut &[u8],
    ) -> std::io::Result<Self> {
        fn word(data: &mut &[u8]) -> std::io::Result<u32> {
            let mut w = [0; 4];
            std::io::Read::read_exact(data, &mut w)?;
            Ok(u32::from_le_bytes(w))
        }
        let lifted = word(data)? as usize;
        let len = word(data)? as usize;
        let max_p: Vec<i32> = (0..len)
            .map(|_| Ok(word(data)? as i32))
            .collect::<std::io::Result<_>>()?;
        let len = word(data)? as usize;
        let covered: Vec<i32> = (0..len)
            .map(|_| Ok(word(data)? as i32))
            .collect::<std::io::Result<_>>()?;
        let mut map = Self::new(sections, (a, u), g, max_t, &max_p);
        map.covered = covered;
        for j in 1..lifted {
            let mut level: Level = FxHashMap::default();
            for _ in 0..word(data)? {
                let t = word(data)? as i32;
                let l = word(data)?;
                let count = word(data)? as usize;
                let mut terms = Vec::with_capacity(count);
                for _ in 0..count {
                    let mut n: QMono = [0; Q_VARS];
                    for e in &mut n {
                        let mut b = [0; 2];
                        std::io::Read::read_exact(data, &mut b)?;
                        *e = u16::from_le_bytes(b);
                    }
                    let len = word(data)? as usize;
                    terms.push((n, FpVector::from_bytes(TWO, len, data)?));
                }
                level.insert((t, l), terms);
            }
            map.levels[j].set(level).unwrap();
        }
        Ok(map)
    }

    /// Lifts every component.
    pub fn lift_all<CC: FreeChainComplex<Algebra = MilnorAlgebra>>(
        &self,
        sections: &Sections<CC>,
        q: &QAlgebra,
    ) {
        self.level(self.levels.len() - 1, sections, q);
    }

    /// Lifts further, so that products read $F_j$ in degrees up to the larger of `reads[j]` and
    /// what they did: each component gains the terms of the degrees in $P_j$ it did not keep.
    ///
    /// A term $\theta y \otimes n$ of $F_j(z)$ has degree $|z| - u + |n|$ in $P_j$, so the terms
    /// gained are those of the monomials of the degrees added, and none kept changes.
    pub fn extend<CC: FreeChainComplex<Algebra = MilnorAlgebra>>(
        &mut self,
        sections: &Sections<CC>,
        q: &QAlgebra,
        reads: &[i32],
    ) {
        self.lift_all(sections, q);
        let old = self.max_p.clone();
        let mut wanted = old.clone();
        wanted.resize(wanted.len().max(reads.len()), -1);
        for (w, &r) in wanted.iter_mut().zip(reads) {
            *w = (*w).max(r);
        }
        let count = (wanted.iter().rposition(|&r| r >= 0).map_or(0, |j| j + 1))
            .min((self.max_t.len() as i32 - self.a).max(0) as usize)
            .max(old.len());
        wanted.truncate(count);
        for j in (0..count.saturating_sub(1)).rev() {
            wanted[j] = wanted[j].max(wanted[j + 1]);
        }
        if wanted == old && self.covered == self.max_t {
            return;
        }
        self.max_p = wanted;
        self.levels.resize_with(count, Default::default);
        self.by_generator = (0..count).map(|_| Default::default()).collect();
        for j in 1..count {
            let kept = old.get(j).copied().unwrap_or(-1);
            let s = (self.a + j as i32) as usize;
            let complete = |s: usize| self.covered(s as i32) == self.max_t[s];
            if self.max_p[j] == kept && complete(s) && complete(s - 1) {
                continue;
            }
            let prev = self.levels[j - 1]
                .get()
                .expect("the component below lifted");
            let gained = self.lift(j as i32, prev, sections, q, kept);
            let mut level = self.levels[j].take().unwrap_or_default();
            for (z, gains) in gained {
                let terms = level.entry(z).or_default();
                for (n, v) in gains {
                    match terms.iter_mut().find(|t| t.0 == n) {
                        Some(t) => t.1.add(&v, 1),
                        None => terms.push((n, v)),
                    }
                }
                terms.retain(|t| !t.1.is_zero());
            }
            self.levels[j].set(level).unwrap();
        }
        self.covered = self.max_t.clone();
    }

    /// The highest degree in $P_j$ kept in $F_j$, by `j`.
    pub fn max_p(&self) -> &[i32] {
        &self.max_p
    }

    /// The degree through which the components lifted are complete on the generators of $P_s$.
    fn covered(&self, s: i32) -> i32 {
        self.covered.get(s as usize).copied().unwrap_or(-1)
    }

    /// $F_j$ from `prev`, $F_{j-1}$, its terms of degree in $P_j$ above `kept`, and all those
    /// through generators beyond [`Self::covered`].
    fn lift<CC: FreeChainComplex<Algebra = MilnorAlgebra>>(
        &self,
        j: i32,
        prev: &Level,
        sections: &Sections<CC>,
        q: &QAlgebra,
        kept: i32,
    ) -> Level {
        use maybe_rayon::prelude::*;
        let (a, u, max_t) = (self.a, self.u, &self.max_t);
        let covered = |s: i32| self.covered(s);
        let max_p = self.max_p[j as usize];
        let res = sections.res;
        let s = a + j;
        let (source, below, module) = (res.module(s), res.module(s - 1), res.module(j - 1));
        let d = res.differential(s);
        // P(S) F_{j-1}(y)[n], which the differentials of many z ask for
        let acted: DashMap<((i32, u32), QMono, PackedXi), FpVector, FxBuild> = DashMap::default();
        // the coaction on each monomial of F_{j-1}, read without touching the shared memo
        let monomials: FxHashSet<QMono> = prev
            .values()
            .flat_map(|terms| terms.iter().map(|t| t.0))
            .collect();
        let psis: FxHashMap<QMono, Arc<Coaction>> = (monomials.into_iter())
            .map(|n| (n, q.coaction(&n)))
            .collect();
        let gens: Vec<(i32, u32)> = (s..=max_t[s as usize].min(u + max_p))
            .flat_map(|t| {
                let n = res.number_of_gens_in_bidegree(Bidegree::s_t(s, t)) as u32;
                (0..n).map(move |l| (t, l))
            })
            .collect();
        // F_{j-1}(dz) for each generator z, by monomial
        let epoch = LIFT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let cycles: Vec<((i32, u32), Vec<(QMono, FpVector)>)> = gens
            .into_maybe_par_iter()
            .filter_map(|(t, l)| {
                // taken out, so that a task stolen by a nested join finds none rather than a borrow
                let mut cache = LIFT_CACHE.with(|c| std::mem::take(&mut *c.borrow_mut()));
                if cache.epoch != epoch {
                    cache.epoch = epoch;
                    cache.acted.clear();
                }
                source.compute_basis(t);
                below.compute_basis(t);
                let dz = d.output(t, l as usize);
                // F_{j-1}(dz), by monomial
                let mut sum: FxHashMap<QMono, FpVector> = FxHashMap::default();
                for (idx, _) in dz.iter_nonzero() {
                    let og = below.index_to_op_gen(t, idx);
                    let y = (og.generator_degree, og.generator_index as u32);
                    let Some(terms) = prev.get(&y) else {
                        continue;
                    };
                    // whether the terms through y were lifted before, up to the degree kept
                    let old = t <= covered(s) && y.0 <= covered(s - 1);
                    let theta = *(cache.packed)
                        .entry((og.operation_degree, og.operation_index))
                        .or_insert_with(|| {
                            sections.ops.pack(og.operation_degree, og.operation_index)
                        });
                    // by degree, so that each term visits only those in its window
                    let mut lefts: Vec<(i32, PackedXi, usize)> = left_factors(theta)
                        .into_iter()
                        .map(|left| {
                            let (ld, li) = *(cache.indices)
                                .entry(left)
                                .or_insert_with(|| sections.ops.index(left));
                            (ld, left, li)
                        })
                        .collect();
                    lefts.sort_unstable_by_key(|l| l.0);
                    for (n, v) in terms {
                        let p = og.generator_degree - u + mono_degree(n);
                        let psi = &*psis[n];
                        // p + ld at most max_p, and above kept unless new
                        let lo = if old { kept - p } else { i32::MIN };
                        let from = lefts.partition_point(|l| l.0 <= lo);
                        let to = lefts.partition_point(|l| l.0 <= max_p - p);
                        for &(ld, left, li) in lefts.get(from..to).unwrap_or(&[]) {
                            let right = theta - left;
                            let images = if right == 0 {
                                vec![*n]
                            } else {
                                q.act_by(psi, right, n)
                            };
                            if images.is_empty() {
                                continue;
                            }
                            let mut add = |w: &FpVector| {
                                if w.is_zero() {
                                    return;
                                }
                                for &n2 in &images {
                                    sum.entry(n2)
                                        .or_insert_with(|| FpVector::new(TWO, w.len()))
                                        .add(w, 1);
                                }
                            };
                            let key = (y, *n, left);
                            if left == 0 {
                                add(v);
                            } else if let Some(hit) = cache.acted.get(&key) {
                                add(hit);
                            } else {
                                let w = match acted.get(&key) {
                                    Some(hit) => hit.clone(),
                                    None => {
                                        module.compute_basis(p + ld);
                                        let mut w = FpVector::new(TWO, module.dimension(p + ld));
                                        module.act(w.as_slice_mut(), 1, ld, li, p, v.as_slice());
                                        acted.insert(key, w.clone());
                                        w
                                    }
                                };
                                add(&w);
                                cache.acted.insert(key, w);
                            }
                        }
                    }
                }
                LIFT_CACHE.with(|c| *c.borrow_mut() = cache);
                let sums: Vec<(QMono, FpVector)> =
                    sum.into_iter().filter(|(_, w)| !w.is_zero()).collect();
                (!sums.is_empty()).then_some(((t, l), sums))
            })
            .collect();
        // the preimages, a batch per degree in P_j
        let mut by_degree: FxHashMap<i32, Vec<(usize, usize)>> = FxHashMap::default();
        for (g, ((t, _), sums)) in cycles.iter().enumerate() {
            for (k, (n, _)) in sums.iter().enumerate() {
                by_degree
                    .entry(t - u + mono_degree(n))
                    .or_default()
                    .push((g, k));
            }
        }
        let mut lifted: Vec<Vec<Option<FpVector>>> = cycles
            .iter()
            .map(|(_, sums)| vec![None; sums.len()])
            .collect();
        let batches: Vec<(Vec<(usize, usize)>, Vec<FpVector>)> = by_degree
            .into_iter()
            .collect::<Vec<_>>()
            .into_maybe_par_iter()
            .map(|(p, slots)| {
                let inputs: Vec<FpVector> = slots
                    .iter()
                    .map(|&(g, k)| cycles[g].1[k].1.clone())
                    .collect();
                let out = sections.apply(j, p, &inputs);
                (slots, out)
            })
            .collect();
        for (slots, out) in batches {
            for ((g, k), v) in slots.into_iter().zip(out) {
                lifted[g][k] = Some(v);
            }
        }
        let level: FxHashMap<(i32, u32), Vec<(QMono, FpVector)>> = cycles
            .into_iter()
            .zip(lifted)
            .map(|((z, sums), lifts)| {
                let terms = (sums.into_iter().zip(lifts))
                    .map(|((n, _), v)| (n, v.unwrap()))
                    .collect();
                (z, terms)
            })
            .collect();
        level
    }

    /// The bytes of the coefficients of the components lifted, and the number of terms in the
    /// indices by generator built.
    pub fn footprint(&self) -> (usize, usize) {
        let bytes = (self.levels.iter())
            .filter_map(|l| l.get())
            .flat_map(|l| l.values().flatten())
            .map(|(_, v)| v.len().div_ceil(8) + std::mem::size_of::<(QMono, FpVector)>())
            .sum();
        let terms = (self.by_generator.iter())
            .filter_map(|g| g.get())
            .flat_map(|g| g.terms.values().flatten())
            .map(|(_, zs)| zs.len())
            .sum();
        (bytes, terms)
    }

    /// The filtration and weight of the cocycle lifted.
    pub fn degree(&self) -> (i32, i32) {
        (self.a, self.u)
    }

    /// The product of the class of the cocycle `c` on $P_{a'}$, by its values on generators,
    /// with the class lifted: the cocycle $z \mapsto \sum (\theta \cdot c(y))\, n$ over the
    /// terms $\theta y \otimes n$ of $F_{a'}(z)$, by its values on the generators of
    /// $P_{a + a'}$.
    pub fn product<CC: FreeChainComplex<Algebra = MilnorAlgebra>>(
        &self,
        sections: &Sections<CC>,
        q: &QAlgebra,
        a2: i32,
        c: &FxHashMap<(i32, u32), QPoly>,
    ) -> FxHashMap<(i32, u32), QPoly> {
        if a2 < 0 || a2 as usize >= self.levels.len() {
            return FxHashMap::default();
        }
        let level = self.level(a2 as usize, sections, q);
        let by_generator = self.by_generator[a2 as usize].get_or_init(|| {
            let module = sections.res.module(a2);
            let mut grouped: FxHashMap<((i32, u32), PackedXi), Vec<u32>> = FxHashMap::default();
            let mut pairs = Vec::new();
            for (&z, values) in level {
                for (n, v) in values {
                    let pair = pairs.len() as u32;
                    pairs.push((z, *n));
                    let p = z.0 - self.u + mono_degree(n);
                    for (idx, _) in v.iter_nonzero() {
                        let og = module.index_to_op_gen(p, idx);
                        let y = (og.generator_degree, og.generator_index as u32);
                        let theta = sections.ops.pack(og.operation_degree, og.operation_index);
                        grouped.entry((y, theta)).or_default().push(pair);
                    }
                }
            }
            let mut terms: FxHashMap<(i32, u32), Vec<(PackedXi, Vec<u32>)>> = FxHashMap::default();
            for ((y, theta), zs) in grouped {
                terms.entry(y).or_default().push((theta, zs));
            }
            ByGenerator { pairs, terms }
        });
        let mut out: FxHashMap<(i32, u32), FxHashSet<QMono>> = FxHashMap::default();
        for (y, f) in c {
            for (theta, zs) in by_generator.terms.get(y).into_iter().flatten() {
                let image = q.act_poly(*theta, f);
                if image.is_empty() {
                    continue;
                }
                for &pair in zs {
                    let (z, n) = &by_generator.pairs[pair as usize];
                    poly_add(
                        out.entry(*z).or_default(),
                        image.iter().map(|m| mono_mul(m, n)),
                    );
                }
            }
        }
        out.into_iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(z, v)| (z, v.into_iter().collect()))
            .collect()
    }
}

impl BarCocycle {
    /// The cocycle of tridegree `degree` with the nonzero `values`.
    pub fn from_values(degree: Tri, values: FxHashMap<Vec<PackedXi>, QPoly>) -> Self {
        let mut extensions: FxHashMap<Vec<PackedXi>, Vec<PackedXi>> = FxHashMap::default();
        for w in values.keys() {
            for i in 0..w.len() {
                let e = extensions.entry(w[i + 1..].to_vec()).or_default();
                if !e.contains(&w[i]) {
                    e.push(w[i]);
                }
            }
        }
        Self {
            degree,
            values,
            extensions,
        }
    }

    /// Writes the cocycle as text: a line `a u k`, then a line per word, its letters in hex
    /// from the left, a colon, and the monomials of its value as exponents joined by `.`,
    /// separated by `;`. Words are sorted, so equal cocycles write equal files.
    pub fn write(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        let x = self.degree;
        writeln!(w, "{} {} {}", x.a, x.u, x.k)?;
        let mut words: Vec<(&Vec<PackedXi>, &QPoly)> = self.values.iter().collect();
        words.sort();
        for (word, value) in words {
            let letters: Vec<String> = word.iter().map(|r| format!("{r:x}")).collect();
            let mut monos: Vec<&QMono> = value.iter().collect();
            monos.sort();
            let monos: Vec<String> = monos
                .iter()
                .map(|m| {
                    m.iter()
                        .map(|e| e.to_string())
                        .collect::<Vec<_>>()
                        .join(".")
                })
                .collect();
            writeln!(w, "{}:{}", letters.join(" "), monos.join(";"))?;
        }
        Ok(())
    }

    /// Reads a cocycle written by [`Self::write`].
    pub fn read(text: &str) -> anyhow::Result<Self> {
        let mut lines = text.lines();
        let head: Vec<i32> = lines
            .next()
            .ok_or_else(|| anyhow::anyhow!("an empty cocycle file"))?
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        anyhow::ensure!(head.len() == 3, "the first line is not `a u k`");
        let mut values = FxHashMap::default();
        for line in lines.filter(|l| !l.is_empty()) {
            let (word, value) = line
                .split_once(':')
                .ok_or_else(|| anyhow::anyhow!("no colon in {line:?}"))?;
            let word: Vec<PackedXi> = word
                .split_whitespace()
                .map(|r| PackedXi::from_str_radix(r, 16))
                .collect::<Result<_, _>>()?;
            let mut poly = QPoly::new();
            for m in value.split(';') {
                let mut mono: QMono = [0; Q_VARS];
                for (slot, e) in mono.iter_mut().zip(m.split('.')) {
                    *slot = e.parse()?;
                }
                poly.push(mono);
            }
            values.insert(word, poly);
        }
        Ok(Self::from_values(
            Tri::new(head[0], head[1], head[2]),
            values,
        ))
    }

    /// The same cocycle on the bar words whose letters are $\chi(P(R))$ rather than $P(R)$:
    /// for the backbone in that basis, whose terms split by the coproduct as the Milnor basis
    /// does, $\chi$ being a map of coalgebras.
    pub fn to_chi(&self) -> Self {
        let max_degree = self
            .values
            .keys()
            .flatten()
            .map(|&r| xi_degree(r))
            .max()
            .unwrap_or(0);
        // the letters chi(P(R)) in whose expansion P(S) occurs, by S
        let mut occurs: FxHashMap<PackedXi, Vec<PackedXi>> = FxHashMap::default();
        for (r, expansion) in crate::algebraic_novikov::chi_table(max_degree) {
            for s in expansion {
                occurs.entry(s).or_default().push(r);
            }
        }
        let mut values: FxHashMap<Vec<PackedXi>, FxHashSet<QMono>> = FxHashMap::default();
        for (word, value) in &self.values {
            let mut words: Vec<Vec<PackedXi>> = vec![Vec::new()];
            for s in word {
                let rs = occurs.get(s).map_or(&[][..], Vec::as_slice);
                words = words
                    .iter()
                    .flat_map(|w| {
                        rs.iter().map(move |&r| {
                            let mut w = w.clone();
                            w.push(r);
                            w
                        })
                    })
                    .collect();
            }
            for w in words {
                let slot = values.entry(w).or_default();
                for m in value {
                    toggle(slot, *m);
                }
            }
        }
        let values = values
            .into_iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(w, v)| (w, v.into_iter().collect()))
            .collect();
        Self::from_values(self.degree, values)
    }
    /// The cocycle representing $\beta \cdot [c]$ for the cocycle `c` of $C\tau$ at filtration
    /// `a` and weight `u`, as a cochain at filtration `a + β.a` and weight `u + β.u`.
    pub fn cup(
        &self,
        q: &QAlgebra,
        bb: &Backbone,
        ext: &CtauExt,
        a: i32,
        u: i32,
        c: &FpVector,
    ) -> Option<FpVector> {
        let src = ext.space(a, u)?;
        let tgt = ext.space(a + self.degree.a, u + self.degree.u)?;
        let mut values: FxHashMap<(i32, u32), QPoly> = FxHashMap::default();
        for (pos, _) in c.iter_nonzero() {
            let (_, t, i, m) = src.basis[pos];
            values.entry((t, i)).or_default().push(m);
        }
        // lifts[j][(t, l)]: the lift of c on the generator z_l of P_{a+j}, by bar word
        type Lift = FxHashMap<Vec<PackedXi>, FxHashSet<QMono>>;
        let mut lifts: FxHashMap<(i32, u32), Lift> = values
            .into_iter()
            .map(|(key, f)| {
                let mut lift = Lift::default();
                lift.insert(Vec::new(), f.into_iter().collect());
                (key, lift)
            })
            .collect();
        for j in 1..=self.degree.a {
            let mut next: FxHashMap<(i32, u32), Lift> = FxHashMap::default();
            for t_l in 0..=tgt.u {
                for l in 0..bb.gens(a + j, t_l) {
                    let mut lift = Lift::default();
                    for term in bb.d(a + j, t_l, l) {
                        let Some(below) = lifts.get(&(term.t, term.i)) else {
                            continue;
                        };
                        for (w, f) in below {
                            let Some(letters) = self.extensions.get(w) else {
                                continue;
                            };
                            let f: QPoly = f.iter().copied().collect();
                            for &r in letters {
                                if !fits(r, term.op) {
                                    continue;
                                }
                                let mut w2 = Vec::with_capacity(w.len() + 1);
                                w2.push(r);
                                w2.extend_from_slice(w);
                                poly_add(lift.entry(w2).or_default(), q.act_poly(term.op - r, &f));
                            }
                        }
                    }
                    lift.retain(|_, f| !f.is_empty());
                    if !lift.is_empty() {
                        next.insert((t_l, l as u32), lift);
                    }
                }
            }
            lifts = next;
        }
        let mut out = FpVector::new(TWO, tgt.dim());
        for ((t_l, l), lift) in lifts {
            let mut value: FxHashSet<QMono> = FxHashSet::default();
            for (w, f) in lift {
                let Some(gamma) = self.values.get(&w) else {
                    continue;
                };
                for x in gamma {
                    for y in &f {
                        toggle(&mut value, mono_mul(x, y));
                    }
                }
            }
            for m in value {
                // a monomial too long for the range is in no class of the range
                if let Some(pos) = tgt.index(0, t_l, l, &m) {
                    out.add_basis_element(pos, 1);
                }
            }
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every exponent sequence of degree `d`.
    fn sequences(algebra: &MilnorAlgebra, d: i32) -> Vec<PackedXi> {
        (0..algebra.dimension(d))
            .map(|i| pack(algebra.basis_element_from_index(d, i).p_part.iter()))
            .collect()
    }

    /// [`milnor_sources`] inverts the action of $\chi(P(S))$, the sum of the $P(R)$ over the
    /// expansion of [`crate::algebraic_novikov::chi_table`], at every drop.
    #[test]
    fn milnor_sources_invert_the_coaction() {
        let max = 60;
        let q = QAlgebra::new(max, 12);
        let chi = crate::algebraic_novikov::chi_table(max);
        // forward[(R, m')] is the set of m with m' in P(R) m
        let mut forward: FxHashMap<(PackedXi, QMono), FxHashSet<QMono>> = FxHashMap::default();
        for d in 0..=max {
            for m in q.monomials(d) {
                for (r, g) in q.coaction_filtered(m, |_| true) {
                    forward.entry((r, g)).or_default().insert(*m);
                }
            }
        }
        let mut out = Vec::new();
        let mut checked = 0;
        for d in 0..=max {
            for g in q.monomials(d) {
                for (&s, rs) in &chi {
                    if d + xi_degree(s) > max {
                        continue;
                    }
                    // chi(P(S)) m' as the sum of the P(R) m' over R in chi[S]
                    let mut want: FxHashSet<QMono> = FxHashSet::default();
                    for &r in rs {
                        if let Some(ms) = forward.get(&(r, *g)) {
                            for &m in ms {
                                toggle(&mut want, m);
                            }
                        }
                    }
                    out.clear();
                    milnor_sources(s, g, 0..u32::MAX, &mut out);
                    let mut got: FxHashSet<QMono> = FxHashSet::default();
                    for &(m, drop) in &out {
                        assert_eq!(mono_len(&m), mono_len(g) + drop);
                        if mono_len(&m) <= 12 {
                            toggle(&mut got, m);
                        }
                    }
                    assert_eq!(want, got, "S = {:?}, m' = {g:?}", unpack(s));
                    checked += want.len();
                }
            }
        }
        assert!(checked > 100_000, "{checked}");
    }

    /// The unconjugated algebra has $\chi(P(R))$ acting as $P(R)$ did: its tables are those
    /// of the conjugated algebra summed over the expansion of $\chi(P(R))$.
    #[test]
    fn unconjugated_is_the_chi_basis() {
        let max = 40;
        let q = QAlgebra::new(max, 10);
        let p = QAlgebra::new(max, 10).unconjugated();
        let chi = crate::algebraic_novikov::chi_table(max);
        let mut out = Vec::new();
        for d in 0..=max {
            for m in q.monomials(d) {
                let fwd = q.coaction_filtered(m, |_| true);
                let mut want: FxHashSet<(PackedXi, QMono)> = FxHashSet::default();
                for (s, rs) in &chi {
                    for &r in rs {
                        for &(r2, g) in &fwd {
                            if r2 == r {
                                toggle(&mut want, (*s, g));
                            }
                        }
                    }
                }
                let got: FxHashSet<(PackedXi, QMono)> =
                    p.coaction_filtered(m, |_| true).into_iter().collect();
                assert_eq!(want, got, "{m:?}");
                // and the Milnor product inverts it
                for &(s, g) in &got {
                    out.clear();
                    milnor_sources(s, &g, 0..u32::MAX, &mut out);
                    let n = out.iter().filter(|x| x.0 == *m).count();
                    assert_eq!(n % 2, 1);
                }
            }
        }
    }

    /// $P(R)(P(S) m) = (P(R) P(S)) m$, with the product taken in the Milnor basis.
    #[test]
    fn q_is_a_module() {
        let max = 14;
        let algebra = Arc::new(MilnorAlgebra::new(TWO, false));
        algebra.compute_basis(max);
        let ops = OpTable::new(Arc::clone(&algebra));
        let q = QAlgebra::new(max, 4);
        for d in 0..=max {
            for m in q.monomials(d) {
                for d1 in 1..=d {
                    for d2 in 1..=d - d1 {
                        for (i1, &r) in sequences(&algebra, d1).iter().enumerate() {
                            for (i2, &s) in sequences(&algebra, d2).iter().enumerate() {
                                let mut lhs: FxHashSet<QMono> = FxHashSet::default();
                                poly_add(&mut lhs, q.act_poly(r, &q.act(s, m)));
                                let mut prod = FpVector::new(TWO, algebra.dimension(d1 + d2));
                                algebra.multiply_basis_elements(
                                    prod.as_slice_mut(),
                                    1,
                                    d1,
                                    i1,
                                    d2,
                                    i2,
                                );
                                let mut rhs: FxHashSet<QMono> = FxHashSet::default();
                                for (i, _) in prod.iter_nonzero() {
                                    poly_add(
                                        &mut rhs,
                                        q.act(ops.pack(d1 + d2, i), m).iter().copied(),
                                    );
                                }
                                assert_eq!(lhs, rhs, "P({r:x}) P({s:x}) on {m:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// $P(R)(m m') = \sum_{R' + R'' = R} P(R') m \cdot P(R'') m'$.
    #[test]
    fn q_satisfies_cartan() {
        let max = 12;
        let algebra = MilnorAlgebra::new(TWO, false);
        algebra.compute_basis(max);
        let q = QAlgebra::new(max, 4);
        let all: Vec<PackedXi> = (0..=max).flat_map(|d| sequences(&algebra, d)).collect();
        for d1 in 0..=max {
            for d2 in 0..=max - d1 {
                for m1 in q.monomials(d1).iter().filter(|m| mono_len(m) <= 2) {
                    for m2 in q.monomials(d2).iter().filter(|m| mono_len(m) <= 2) {
                        for &r in all.iter().filter(|&&r| xi_degree(r) <= d1 + d2) {
                            let lhs: FxHashSet<QMono> =
                                q.act(r, &mono_mul(m1, m2)).iter().copied().collect();
                            let mut rhs: FxHashSet<QMono> = FxHashSet::default();
                            for &r1 in all.iter().filter(|&&r1| fits(r1, r)) {
                                for x in q.act(r1, m1).iter() {
                                    for y in q.act(r - r1, m2).iter() {
                                        toggle(&mut rhs, mono_mul(x, y));
                                    }
                                }
                            }
                            assert_eq!(lhs, rhs, "P({r:x}) on {m1:?} {m2:?}");
                        }
                    }
                }
            }
        }
    }

    /// The action lowers the degree by that of the operation and never lengthens a monomial.
    #[test]
    fn q_action_degrees() {
        let max = 20;
        let algebra = MilnorAlgebra::new(TWO, false);
        algebra.compute_basis(max);
        let q = QAlgebra::new(max, 6);
        for d in 0..=max {
            for m in q.monomials(d) {
                for e in 1..=d {
                    for r in sequences(&algebra, e) {
                        for g in q.act(r, m).iter() {
                            assert_eq!(mono_degree(g), d - e);
                            assert!(mono_len(g) <= mono_len(m));
                        }
                    }
                }
            }
        }
    }
}
