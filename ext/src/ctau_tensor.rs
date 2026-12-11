//! The $C\tau$ Adams $E_2$ page as [`ExtModule`]s of the untwisted tensor resolution.

use std::sync::Arc;

use rustc_hash::FxBuildHasher;

use algebra::{Algebra, MilnorAlgebra, module::Module};
use fp::{prime::ValidPrime, vector::FpSliceMut};

use crate::{
    chain_complex::FreeChainComplex,
    ctau::{Coaction, OpTable, QAlgebra},
    ext_algebra::{
        CochainCup, ExtAlgebra, ExtDifferential, ExtModule,
        tensor_resolution::TensorResolutionDifferential,
    },
};

/// The dual $Q_k^*$ of the comodule $Q_k$, as a left module over the classical Steenrod algebra
/// in halved degrees.
///
/// $\mathrm{Ext}_{A_\mathbb{C}/\tau}^{a + k, 2u + k, u} = \mathrm{Ext}_{P_*}^{a, u}(\mathbb{F}_2,
/// Q_k) = \mathrm{Ext}_A^{a, u}(Q_k^*, \mathbb{F}_2)$ (`MOTIVIC_CTAU.md`, section 2), and the last
/// is what [`crate::ext_algebra::tensor_resolution::tensor_resolution_ext`] computes from a resolution of $\mathbb{F}_2$. The basis of
/// degree `d` is that of the $q_0$-free monomials of degree `d` and length at most `k`, in the
/// order of [`QAlgebra::monomials`], and $a \cdot m^* = \sum_{m'} [m \in \chi(a) m'] \, m'^*$:
/// the transpose of the action on $Q$ through the antipode, which makes it a left action.
pub struct QDual {
    algebra: Arc<MilnorAlgebra>,
    /// $Q$ with $\chi(P(R))$ acting as $P(R)$ (or, for [`Self::conjugate`], $Q$ itself).
    q: QAlgebra,
    ops: OpTable,
    k: u32,
    max_degree: i32,
    /// [`Self::transpose`], remembered.
    transposes: dashmap::DashMap<(i32, usize, i32), Arc<[Vec<u32>]>, FxBuildHasher>,
    /// [`Self::coactions`], remembered.
    coactions: dashmap::DashMap<i32, Arc<[Arc<Coaction>]>, FxBuildHasher>,
}

impl QDual {
    /// $Q_k^*$ through degree `max_degree`.
    pub fn new(algebra: Arc<MilnorAlgebra>, k: u32, max_degree: i32) -> Self {
        Self::with_q(
            algebra,
            k,
            max_degree,
            QAlgebra::new(max_degree, k).unconjugated(),
        )
    }

    /// $Q_k^*$ with $a$ acting as $\chi(a)$ acts on [`Self::new`]: the transpose of the action on
    /// $Q$ without the antipode. It is a right module, not a left one, and is what
    /// [`TensorResolutionDifferential::with_conjugate`] takes to skip computing the antipode.
    pub fn conjugate(algebra: Arc<MilnorAlgebra>, k: u32, max_degree: i32) -> Self {
        Self::with_q(algebra, k, max_degree, QAlgebra::new(max_degree, k))
    }

    /// $Q_k^*$ with the action transposed from `q`.
    fn with_q(algebra: Arc<MilnorAlgebra>, k: u32, max_degree: i32, q: QAlgebra) -> Self {
        algebra.compute_basis(max_degree);
        Self {
            ops: OpTable::new(Arc::clone(&algebra)),
            algebra,
            q,
            k,
            max_degree,
            transposes: Default::default(),
            coactions: Default::default(),
        }
    }

    /// For the operation `op_index` of degree `op_degree` and each basis element $m^*$ of degree
    /// `mod_degree`, the basis elements $m'^*$ of its image: those with $m$ in $\chi(a) m'$. One
    /// pass over the target degree serves every source.
    fn transpose(&self, op_degree: i32, op_index: usize, mod_degree: i32) -> Arc<[Vec<u32>]> {
        let key = (op_degree, op_index, mod_degree);
        if let Some(t) = self.transposes.get(&key) {
            return Arc::clone(&t);
        }
        let r = self.ops.pack(op_degree, op_index);
        let target = op_degree + mod_degree;
        let mut out = vec![Vec::new(); self.dimension(mod_degree)];
        for (j, psi) in self.coactions(target).iter().enumerate() {
            // the action never lengthens a monomial, so every image is in the basis
            for &(idx, _) in psi.get(r) {
                out[idx as usize].push(j as u32);
            }
        }
        let out: Arc<[Vec<u32>]> = out.into();
        self.transposes.insert(key, Arc::clone(&out));
        out
    }

    /// The coaction of each basis monomial of `degree`, in order: looked up once per degree, not
    /// once per operation.
    fn coactions(&self, degree: i32) -> Arc<[Arc<Coaction>]> {
        if let Some(c) = self.coactions.get(&degree) {
            return Arc::clone(&c);
        }
        let out: Arc<[Arc<Coaction>]> = self.q.monomials(degree)[..self.dimension(degree)]
            .iter()
            .map(|m| self.q.coaction(m))
            .collect();
        Arc::clone(self.coactions.entry(degree).or_insert(out).value())
    }

    /// The length bound `k`, which is the Chow degree of the classes this module computes.
    pub fn chow_degree(&self) -> u32 {
        self.k
    }
}

impl std::fmt::Display for QDual {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Q_{}^*", self.k)
    }
}

impl Module for QDual {
    type Algebra = MilnorAlgebra;

    fn algebra(&self) -> Arc<Self::Algebra> {
        Arc::clone(&self.algebra)
    }

    fn min_degree(&self) -> i32 {
        0
    }

    fn max_computed_degree(&self) -> i32 {
        self.max_degree
    }

    fn dimension(&self, degree: i32) -> usize {
        if degree < 0 || degree > self.max_degree {
            return 0;
        }
        self.q.shorter(degree, self.k + 1)
    }

    fn act_on_basis(
        &self,
        mut result: FpSliceMut,
        coeff: u32,
        op_degree: i32,
        op_index: usize,
        mod_degree: i32,
        mod_index: usize,
    ) {
        if coeff.is_multiple_of(2) {
            return;
        }
        let target = op_degree + mod_degree;
        assert!(
            target <= self.max_degree,
            "{self} is built through degree {}, not {target}",
            self.max_degree
        );
        if op_degree == 0 {
            result.add_basis_element(mod_index, 1);
            return;
        }
        // Read through the map's guard: cloning the `Arc` would contend on its count.
        let key = (op_degree, op_index, mod_degree);
        if let Some(t) = self.transposes.get(&key) {
            for &j in t[mod_index].iter() {
                result.add_basis_element(j as usize, 1);
            }
            return;
        }
        for &j in self.transpose(op_degree, op_index, mod_degree)[mod_index].iter() {
            result.add_basis_element(j as usize, 1);
        }
    }

    fn basis_element_to_string(&self, degree: i32, idx: usize) -> String {
        let m = self.q.monomials(degree)[idx];
        let mut s = String::new();
        for (i, &e) in m.iter().enumerate() {
            if e > 0 {
                s += &format!(
                    "q{i}{}",
                    if e > 1 {
                        format!("^{e}")
                    } else {
                        String::new()
                    }
                );
            }
        }
        format!("({})*", if s.is_empty() { "1".to_string() } else { s })
    }

    fn prime(&self) -> ValidPrime {
        self.algebra.prime()
    }
}

/// The $C\tau$ classes of Chow degree `k`, $\mathrm{Ext}_A(Q_k^*, \mathbb{F}_2)$, as an
/// [`ExtModule`] over the ring of the resolution behind `ring`: class `(s, t)` of it lies in
/// motivic (stem, filtration, weight) $(2t - s, s + k, t)$. With `save`, the coboundary is kept in
/// the resolution's save, if it has one, and read back from it.
pub fn ctau_ext<CC>(ring: Arc<ExtAlgebra<CC>>, k: u32, max_degree: i32, save: bool) -> ExtModule<CC>
where
    CC: FreeChainComplex<Algebra = MilnorAlgebra> + 'static,
{
    let algebra = ring.resolution().algebra();
    let module = Arc::new(QDual::new(Arc::clone(&algebra), k, max_degree));
    let conjugate = Arc::new(QDual::conjugate(algebra, k, max_degree));
    let mut engine = TensorResolutionDifferential::new(Arc::clone(ring.resolution()), module)
        .with_conjugate(conjugate);
    if !save {
        engine = engine.without_save();
    }
    let engine = Arc::new(engine);
    ExtModule::over_unit(ring)
        .with_differential(Arc::clone(&engine) as Arc<dyn ExtDifferential>)
        .with_cup(engine as Arc<dyn CochainCup<CC>>)
}

#[cfg(test)]
mod tests {
    use fp::{prime::TWO, vector::FpVector};
    use sseq::coordinates::Bidegree;

    use super::*;
    use crate::{
        chain_complex::ChainComplex,
        ctau::{Backbone, Cells, CtauExt, Tri},
        utils::construct_nassau,
    };

    /// $a (b m) = (a b) m$ on every basis element through `max`, in the Milnor product.
    fn axiom_failures(module: &QDual, max: i32) -> usize {
        let algebra = module.algebra();
        let mut failures = 0;
        for d in 0..=max {
            for i in 0..module.dimension(d) {
                for d1 in 1..=max - d {
                    for d2 in 1..=max - d - d1 {
                        for i1 in 0..algebra.dimension(d1) {
                            for i2 in 0..algebra.dimension(d2) {
                                let mut bm = FpVector::new(TWO, module.dimension(d + d2));
                                module.act_on_basis(bm.as_slice_mut(), 1, d2, i2, d, i);
                                let mut lhs = FpVector::new(TWO, module.dimension(d + d1 + d2));
                                for (j, _) in bm.iter_nonzero() {
                                    module.act_on_basis(lhs.as_slice_mut(), 1, d1, i1, d + d2, j);
                                }
                                let mut ab = FpVector::new(TWO, algebra.dimension(d1 + d2));
                                algebra.multiply_basis_elements(
                                    ab.as_slice_mut(),
                                    1,
                                    d1,
                                    i1,
                                    d2,
                                    i2,
                                );
                                let mut rhs = FpVector::new(TWO, module.dimension(d + d1 + d2));
                                for (j, _) in ab.iter_nonzero() {
                                    module.act_on_basis(rhs.as_slice_mut(), 1, d1 + d2, j, d, i);
                                }
                                failures += usize::from(lhs != rhs);
                            }
                        }
                    }
                }
            }
        }
        failures
    }

    /// The transpose through the antipode is a left module, and without it is not.
    #[test]
    fn q_dual_is_a_left_module() {
        let max = 12;
        let algebra = Arc::new(MilnorAlgebra::new(TWO, false));
        for k in 1..=3 {
            assert_eq!(
                axiom_failures(&QDual::new(Arc::clone(&algebra), k, max), max),
                0,
                "Q_{k}^*"
            );
        }
        assert!(axiom_failures(&QDual::conjugate(Arc::clone(&algebra), 2, max), max) > 0);
    }

    /// The tensor resolution of $Q_k^*$ over a resolution of $\mathbb{F}_2$ has the ranks of
    /// [`CtauExt`] in every tridegree of the range.
    #[test]
    fn matches_ctau_ext() {
        let (max_n, max_s) = (24, 6);
        let res = Arc::new(construct_nassau("S_2", None).unwrap());
        let (max_a, max_t) = CtauExt::backbone_range(max_n, max_s);
        let top_stem = (0..=max_a).map(|a| max_t(a) - a).max().unwrap();
        res.compute_through_stem(Bidegree::n_s(top_stem + 1, max_a + 1));
        let ops = OpTable::new(res.algebra());
        let bb = Backbone::new(&*res, &ops, max_a, &max_t);
        let q = QAlgebra::new((max_n + max_s) / 2, max_s as u32);
        let reference = CtauExt::new(&q, &bb, Cells::sphere(), max_n, max_s);

        let ring = Arc::new(ExtAlgebra::new(Arc::clone(&res)));
        let mut compared = 0;
        for k in 0..=max_s {
            let max_u = (max_n + max_s) / 2;
            let ext = ctau_ext(Arc::clone(&ring), k as u32, max_u, false);
            for a in 0..=max_s - k {
                for u in 0..=(max_n + a) / 2 {
                    let want = reference.dimension(Tri::new(a, u, k));
                    let got = ext.cohomology_dimension(Bidegree::s_t(a, u));
                    assert_eq!(got, Some(want), "(a, u, k) = ({a}, {u}, {k})");
                    compared += usize::from(want > 0);
                }
            }
        }
        assert!(compared > 50, "only {compared} nonzero tridegrees compared");
        eprintln!("matches_ctau_ext: {compared} nonzero tridegrees");
    }

    /// The coboundary through the conjugate module is the one through the antipode.
    #[test]
    fn conjugate_matches_antipode() {
        let (max_n, max_s) = (30, 6);
        let res = Arc::new(construct_nassau("S_2", None).unwrap());
        res.compute_through_stem(Bidegree::n_s(max_n + max_s, max_s + 1));
        let algebra = res.algebra();
        let max_u = (max_n + max_s) / 2;
        let mut compared = 0;
        for k in 1..=3 {
            let module = Arc::new(QDual::new(Arc::clone(&algebra), k, max_u));
            let plain = TensorResolutionDifferential::new(Arc::clone(&res), Arc::clone(&module))
                .without_save();
            let fast = TensorResolutionDifferential::new(Arc::clone(&res), module)
                .without_save()
                .with_conjugate(Arc::new(QDual::conjugate(Arc::clone(&algebra), k, max_u)));
            for s in 0..max_s {
                for t in s..=max_u {
                    let b = Bidegree::s_t(s, t);
                    let want = plain.matrix(b);
                    assert_eq!(fast.matrix(b), want, "k = {k}, (s, t) = ({s}, {t})");
                    compared += usize::from(want.is_some_and(|m| !m.is_zero()));
                }
            }
        }
        assert!(compared > 20, "only {compared} nonzero matrices compared");
    }

    /// Summed over weight, the classes of every Chow degree are the generators of a native
    /// resolution of $C\tau$ over $A_\mathbb{C}/\tau$, in each motivic (stem, filtration).
    #[test]
    fn matches_native_ctau_resolution() {
        let (max_n, max_s) = (20, 6);
        let res = Arc::new(construct_nassau("S_2", None).unwrap());
        res.compute_through_stem(Bidegree::n_s(max_n + 2 * max_s, max_s + 1));
        let native = construct_nassau("Ctau", None).unwrap();
        native.compute_through_stem(Bidegree::n_s(max_n, max_s));

        let ring = Arc::new(ExtAlgebra::new(Arc::clone(&res)));
        let max_u = max_n + max_s;
        let exts: Vec<_> = (0..=max_s)
            .map(|k| ctau_ext(Arc::clone(&ring), k as u32, max_u, false))
            .collect();
        let mut nonzero = 0;
        for n in 0..=max_n {
            for s in 0..=max_s {
                // (stem, filtration, weight) = (2u - a, a + k, u)
                let mut sum = 0;
                for k in 0..=s {
                    let a = s - k;
                    if (n + a) % 2 == 0 {
                        let u = (n + a) / 2;
                        sum += exts[k as usize]
                            .cohomology_dimension(Bidegree::s_t(a, u))
                            .expect("computed");
                    }
                }
                let want = native.number_of_gens_in_bidegree(Bidegree::n_s(n, s));
                assert_eq!(sum, want, "motivic (n, s) = ({n}, {s})");
                nonzero += usize::from(want > 0);
            }
        }
        eprintln!("matches_native_ctau_resolution: {nonzero} nonzero (n, s)");
        assert!(nonzero > 40);
    }
}
