//! This module implements [Nassau's algorithm](https://arxiv.org/abs/1910.04063).
//!
//! The main export is the [`Resolution`] object, which is a resolution of the sphere at the prime 2
//! using Nassau's algorithm. It aims to provide an API similar to
//! [`resolution::Resolution`](crate::resolution::Resolution). From an API point of view, the main
//! difference between the two is that our `Resolution` is a chain complex over [`MilnorAlgebra`]
//! over [`SteenrodAlgebra`](algebra::SteenrodAlgebra).
//!
//! To make use of this resolution in the example scripts, enable the `nassau` feature. This will
//! cause [`utils::query_module`](crate::utils::query_module) to return the `Resolution` from this
//! module instead of [`resolution`](crate::resolution). There is no formal polymorphism involved;
//! the feature changes the return type of the function. While this is an incorrect use of features,
//! we find that this the easiest way to make all scripts support both types of resolutions.

use std::{
    fmt::Display,
    collections::VecDeque,
    sync::{Arc, LazyLock, Mutex, mpsc},
};

use algebra::{
    Algebra, combinatorics,
    milnor_algebra::{MilnorAlgebra, PPart, PPartEntry},
    module::{
        FreeModule, GeneratorData, Module, ZeroModule,
        homomorphism::{FreeModuleHomomorphism, FullModuleHomomorphism, ModuleHomomorphism},
    },
};
use anyhow::anyhow;
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use fp::{
    matrix::{AugmentedMatrix, Matrix},
    prime::{Prime, TWO, ValidPrime},
    vector::{FpSlice, FpSliceMut, FpVector},
};
use itertools::{Either, Itertools};
use once::OnceBiVec;
use sseq::coordinates::{Bidegree, BidegreeGenerator};

use crate::{
    chain_complex::{AugmentedChainComplex, ChainComplex, FiniteChainComplex, FreeChainComplex},
    save::{NassauCommand, NassauQiWriter, SaveDirectory, SaveKind},
    utils::parallel::ParallelGuard,
};

/// See [`resolution::SenderData`](../resolution/struct.SenderData.html). This differs by not having the `new` field.
struct SenderData {
    b: Bidegree,
    retry: bool,
    sender: mpsc::Sender<Self>,
}

impl SenderData {
    pub(crate) fn send(b: Bidegree, sender: mpsc::Sender<Self>) {
        sender
            .send(Self {
                b,
                retry: false,
                sender: sender.clone(),
            })
            .unwrap()
    }

    pub(crate) fn send_retry(b: Bidegree, sender: mpsc::Sender<Self>) {
        tracing::info!(%b, "retrying");
        sender
            .send(Self {
                b,
                retry: true,
                sender: sender.clone(),
            })
            .unwrap()
    }
}

const MAX_NEW_GENS: usize = 10;

/// A Milnor subalgebra to be used in [Nassau's algorithm](https://arxiv.org/abs/1910.04063). This
/// is equipped with an ordering of the signature as in Lemma 2.4 of the paper.
///
/// To simplify implementation, we pick the ordering so that the (reverse) lexicographic ordering
/// in Lemma 2.4 is just the (reverse) lexicographic ordering of the P parts. This corresponds to
/// the ordering of $\mathcal{P}$ where $P^s_t < P^{s'}_t$ if $s < s'$).
#[derive(Clone)]
pub(crate) struct MilnorSubalgebra {
    /// The $e_i$ for which entry $i$ of a signature is a residue mod $2^{e_i}$.
    pub(crate) profile: Vec<u8>,
}

impl MilnorSubalgebra {
    /// This should be used when you want an entry of the profile to be infinity
    #[allow(dead_code)]
    const INFINITY: u8 = (std::mem::size_of::<PPartEntry>() * 4 - 1) as u8;

    fn new(profile: Vec<u8>) -> Self {
        Self { profile }
    }

    /// The algebra with trivial profile, corresponding to the trivial algebra.
    fn zero_algebra() -> Self {
        Self { profile: vec![] }
    }

    /// The test "does this element have this signature" compiled into a `(mask, value)` pair to
    /// match against the packed p-part.
    ///
    /// The per-entry test is `ppart[i] & ((1 << profile[i]) - 1) == signature[i]`. Because each
    /// entry occupies a fixed field of the packed word, the low `profile[i]` bits of entry `i` are
    /// a fixed bit range of that word, so the whole conjunction is a single `&` and `==`. Entries
    /// past the end of the p-part read as zero, which the packing already gives us for free.
    ///
    /// Returns `None` when an entry is too large to be one, since then no element matches.
    fn packed_signature(&self, signature: &[PPartEntry]) -> Option<(u64, u64)> {
        let mut mask = 0;
        let mut value = 0;
        for (i, (&profile, &entry)) in self.profile.iter().zip(signature).enumerate() {
            // An entry wider than its field would shift into the next one, so it cannot simply be
            // packed and compared.
            if entry > PPart::max_entry(i) {
                return None;
            }
            // A profile wider than the field constrains the whole field.
            let width = std::cmp::min(profile as u32, PPart::width(i));
            mask |= ((1u64 << width) - 1) << PPart::shift(i);
            value |= (entry as u64) << PPart::shift(i);
        }
        Some((mask, value))
    }

    fn zero_signature(&self) -> Vec<PPartEntry> {
        vec![0; self.profile.len()]
    }

    /// Give a list of basis elements in degree `degree` that has signature `signature`.
    ///
    /// Only basis elements coming from generators of degree strictly less than `max_gen_degree`
    /// are considered; `None` imposes no restriction. Because generators are laid out in
    /// increasing degree, a restricted result is a prefix of the unrestricted one; see
    /// [`Resolution::step_resolution_with_subalgebra`] for why we restrict.
    ///
    /// This requires passing the algebra for borrow checker reasons.
    fn signature_mask<'a>(
        &'a self,
        algebra: &'a MilnorAlgebra,
        module: &'a FreeModule<MilnorAlgebra>,
        degree: i32,
        signature: &'a [PPartEntry],
        max_gen_degree: Option<i32>,
    ) -> impl Iterator<Item = usize> + 'a {
        // Every element is tested against the same signature, so compile it once.
        let Some((mask, value)) = self.packed_signature(signature) else {
            return Either::Right(std::iter::empty());
        };

        let matching = module
            .iter_gen_offsets([degree])
            .take_while(move |gen_data| max_gen_degree.is_none_or(|bound| gen_data.gen_deg < bound))
            .flat_map(move |gen_data| {
                let GeneratorData {
                    gen_deg,
                    start: [offset],
                    ..
                } = gen_data;
                algebra
                    .ppart_table(degree - gen_deg)
                    .iter()
                    .enumerate()
                    .filter_map(move |(n, op)| (op.bits() & mask == value).then_some(offset + n))
            });

        Either::Left(matching)
    }

    /// Get the matrix of a free module homomorphism when restricted to the subquotient given by
    /// the signature.
    ///
    /// Only generators of the target of degree strictly less than `target_max_gen_degree` are used
    /// (see [`Self::signature_mask`]).
    fn signature_matrix(
        &self,
        hom: &FreeModuleHomomorphism<FreeModule<MilnorAlgebra>>,
        degree: i32,
        signature: &[PPartEntry],
        target_max_gen_degree: i32,
    ) -> Matrix {
        let p = hom.prime();
        let source = hom.source();
        let target = hom.target();
        let algebra = target.algebra();
        let target_degree = degree - hom.degree_shift();

        let target_mask: Vec<usize> = self
            .signature_mask(
                &algebra,
                &target,
                target_degree,
                signature,
                Some(target_max_gen_degree),
            )
            .collect();

        let source_mask: Vec<usize> = self
            .signature_mask(&algebra, &source, degree, signature, None)
            .collect();

        let mut scratch = FpVector::new(
            p,
            target.dimension_from_gens_below(target_degree, target_max_gen_degree),
        );
        let mut result = Matrix::new(p, source_mask.len(), target_mask.len());

        for (mut row, &masked_index) in std::iter::zip(result.iter_mut(), &source_mask) {
            scratch.set_to_zero();
            hom.apply_to_basis_element_restricted(scratch.as_slice_mut(), 1, degree, masked_index);

            row.add_masked(scratch.as_slice(), 1, &target_mask);
        }
        result
    }

    /// Iterate through all signatures of this algebra that contain elements of degree at most
    /// `degree` (inclusive). This skips the initial zero signature.
    fn iter_signatures(&self, degree: i32) -> impl Iterator<Item = Vec<PPartEntry>> + '_ {
        SignatureIterator::new(self, degree)
    }

    fn top_degree(&self) -> i32 {
        self.profile
            .iter()
            .map(|&entry| (1 << entry) - 1)
            .enumerate()
            .map(|(idx, entry)| ((1 << (idx + 1)) - 1) * entry)
            .sum()
    }

    /// The largest subalgebra of the sequence of [`SubalgebraIterator`] whose cohomology vanishes
    /// at `b` and in the degrees below it that its signatures reach.
    pub(crate) fn optimal_for(b: Bidegree) -> Self {
        let b_is_in_vanishing_region = |subalgebra: &Self| {
            let coeff = (1 << subalgebra.profile.len()) - 1;
            b.t() >= coeff * (b.s() + 1) + subalgebra.top_degree()
        };
        SubalgebraIterator::new()
            .take_while(b_is_in_vanishing_region)
            .last()
            .unwrap_or(Self::zero_algebra())
    }
}

impl Display for MilnorSubalgebra {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::result::Result<(), std::fmt::Error> {
        if self.profile.is_empty() {
            write!(out, "F_2")
        } else if self.profile.len() as u8 == self.profile[0] {
            write!(out, "A({})", self.profile.len() - 1)
        } else {
            write!(out, "B({})", self.profile.iter().join(","))
        }
    }
}

/// An iterator that iterates through a sequence of [`MilnorSubalgebra`] of increasing size. This
/// is used by [`MilnorSubalgebra::optimal_for`] to find the largest subalgebra in this sequence
/// that is applicable to a bidegree.
struct SubalgebraIterator {
    current: MilnorSubalgebra,
}

impl SubalgebraIterator {
    fn new() -> Self {
        Self {
            current: MilnorSubalgebra::new(vec![]),
        }
    }
}

impl Iterator for SubalgebraIterator {
    type Item = MilnorSubalgebra;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current.profile.is_empty()
            || self.current.profile[0] == self.current.profile.len() as u8
        {
            // We are at F_2 or at A(n) where n = self.current.profile.len() - 1.
            self.current.profile.push(1);
            Some(self.current.clone())
        } else {
            // We find the first entry that can be incremented and increment it
            if let Some((_, entry)) = self
                .current
                .profile
                .iter_mut()
                .rev()
                .enumerate()
                .find(|(idx, entry)| **entry == *idx as u8)
            {
                *entry += 1;
            }
            Some(self.current.clone())
        }
    }
}

/// See [`MilnorSubalgebra::iter_signatures`].
struct SignatureIterator<'a> {
    subalgebra: &'a MilnorSubalgebra,
    current: Vec<PPartEntry>,
    signature_degree: i32,
    degree: i32,
}

impl<'a> SignatureIterator<'a> {
    fn new(subalgebra: &'a MilnorSubalgebra, degree: i32) -> Self {
        Self {
            current: vec![0; subalgebra.profile.len()],
            degree,
            subalgebra,
            signature_degree: 0,
        }
    }
}

impl Iterator for SignatureIterator<'_> {
    type Item = Vec<PPartEntry>;

    fn next(&mut self) -> Option<Self::Item> {
        let xi_degrees = combinatorics::xi_degrees(TWO);
        let len = self.current.len();
        for (i, current) in self.current.iter_mut().enumerate() {
            *current += 1;
            self.signature_degree += xi_degrees[i];

            if self.signature_degree > self.degree || *current == 1 << self.subalgebra.profile[i] {
                self.signature_degree -= xi_degrees[i] * *current as i32;
                *current = 0;
                if i + 1 == len {
                    return None;
                }
            } else {
                return Some(self.current.clone());
            }
        }
        // This only happens when the profile is trivial
        assert!(self.current.is_empty());
        None
    }
}

/// Whether to persist quasi-inverses to the save store during resolution. Disabled by
/// `EXT_NASSAU_NO_SAVE_QI`, in which case only the differentials are written — they are orders of
/// magnitude smaller — and every downstream lift recomputes its quasi-inverse on demand.
static SAVE_QI: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("EXT_NASSAU_NO_SAVE_QI").is_none());

/// Force `apply_quasi_inverse` to recompute rather than read a saved quasi-inverse, even when one
/// exists in the store. Used to measure the recompute cost in isolation.
static RECOMPUTE_QI: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("EXT_NASSAU_RECOMPUTE_QI").is_some());

/// Destination of the commands of a quasi-inverse: the zarr [`NassauQiWriter`] during resolution,
/// or an in-memory queue when [`RecomputeReader`] regenerates a quasi-inverse on demand.
trait QiSink {
    fn write_signature(&mut self, signature: &[u16]) -> anyhow::Result<()>;
    fn write_pivot(&mut self, col: u64, lift: FpSlice, image: FpSlice) -> anyhow::Result<()>;
}

impl QiSink for NassauQiWriter {
    fn write_signature(&mut self, signature: &[u16]) -> anyhow::Result<()> {
        Self::write_signature(self, signature)
    }

    fn write_pivot(&mut self, col: u64, lift: FpSlice, image: FpSlice) -> anyhow::Result<()> {
        Self::write_pivot(self, col, lift, image)
    }
}

impl<W: QiSink + ?Sized> QiSink for &mut W {
    fn write_signature(&mut self, signature: &[u16]) -> anyhow::Result<()> {
        (**self).write_signature(signature)
    }

    fn write_pivot(&mut self, col: u64, lift: FpSlice, image: FpSlice) -> anyhow::Result<()> {
        (**self).write_pivot(col, lift, image)
    }
}

/// The in-memory sink yields exactly the [`NassauCommand`]s that [`NassauQiReader`] would parse
/// back from the store, so the apply loop consumes both through the same code path.
///
/// [`NassauQiReader`]: crate::save::NassauQiReader
impl QiSink for VecDeque<NassauCommand> {
    fn write_signature(&mut self, signature: &[u16]) -> anyhow::Result<()> {
        self.push_back(NassauCommand::Signature(signature.to_vec()));
        Ok(())
    }

    fn write_pivot(&mut self, col: u64, lift: FpSlice, image: FpSlice) -> anyhow::Result<()> {
        let mut lift_bytes = Vec::new();
        lift.to_owned().to_bytes(&mut lift_bytes)?;
        let mut image_bytes = Vec::new();
        image.to_owned().to_bytes(&mut image_bytes)?;
        self.push_back(NassauCommand::Pivot {
            col,
            lift_bytes,
            image_bytes,
        });
        Ok(())
    }
}

/// A resolution of `S_2` using Nassau's algorithm.
///
/// This aims to have an API similar to that of
/// [`resolution::Resolution`](crate::resolution::Resolution). From an API point of view, the main
/// difference between the two is that this is a chain complex over [`MilnorAlgebra`] over
/// [`SteenrodAlgebra`](algebra::SteenrodAlgebra).
pub struct Resolution<M: ZeroModule<Algebra = MilnorAlgebra>> {
    lock: Mutex<()>,
    name: String,
    max_degree: i32,
    modules: OnceBiVec<Arc<FreeModule<MilnorAlgebra>>>,
    zero_module: Arc<FreeModule<MilnorAlgebra>>,
    differentials: OnceBiVec<Arc<FreeModuleHomomorphism<FreeModule<MilnorAlgebra>>>>,
    target: Arc<FiniteChainComplex<M>>,
    chain_maps: OnceBiVec<Arc<FreeModuleHomomorphism<M>>>,
    save_dir: SaveDirectory,
    /// How many times the quasi-inverse at each bidegree was recomputed, for tests.
    #[cfg(test)]
    pub(crate) qi_recomputes: dashmap::DashMap<Bidegree, usize>,
}

impl<M: ZeroModule<Algebra = MilnorAlgebra>> Resolution<M> {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn set_name(&mut self, name: String) {
        // Record the label in the save store (if any) so the on-disk `zarr.json` is
        // self-describing. Best-effort and purely informational — the module spec written by
        // `bind_module_spec` is what actually guards loading.
        if !name.is_empty()
            && let Some(store) = self.save_dir.store()
            && let Err(e) = store.set_complex_name(&name)
        {
            tracing::warn!("Failed to record complex name in save store: {e}");
        }
        self.name = name;
    }

    pub fn new(module: Arc<M>) -> Self {
        Self::new_with_save(module, None).unwrap()
    }

    pub fn new_with_save(
        module: Arc<M>,
        save_dir: impl TryInto<SaveDirectory, Error: Into<anyhow::Error>>,
    ) -> anyhow::Result<Self> {
        let save_dir = save_dir.try_into().map_err(Into::into)?;
        let max_degree = module
            .max_degree()
            .ok_or_else(|| anyhow!("Nassau's algorithm requires bounded module"))?;
        let target = Arc::new(FiniteChainComplex::ccdz(module));
        if let Some(store) = save_dir.store() {
            let algebra = target.algebra();
            store.bind_to_algebra(algebra.magic(), algebra.prime().as_u32(), algebra.prefix())?;
        }

        Ok(Self {
            lock: Mutex::new(()),
            zero_module: Arc::new(FreeModule::new(target.algebra(), "F_{-1}".to_string(), 0)),
            name: String::new(),
            modules: OnceBiVec::new(0),
            differentials: OnceBiVec::new(0),
            chain_maps: OnceBiVec::new(0),
            target,
            max_degree,
            save_dir,
            #[cfg(test)]
            qi_recomputes: dashmap::DashMap::new(),
        })
    }

    fn add_generators(&self, b: Bidegree, num_new_gens: usize) {
        let gen_names = (0..num_new_gens)
            .map(|idx| format!("x_{:#}", BidegreeGenerator::new(b, idx)))
            .collect();
        self.module(b.s())
            .add_generators(b.t(), num_new_gens, Some(gen_names));
    }

    /// This function prepares the Resolution object to perform computations up to the
    /// specified s degree. It does *not* perform any computations by itself. It simply lengthens
    /// the `OnceVec`s `modules`, `chain_maps`, etc. to the right length.
    fn extend_through_degree(&self, max_s: i32) {
        let min_degree = self.min_degree();

        self.modules.extend(max_s, |i| {
            Arc::new(FreeModule::new(
                Arc::clone(&self.algebra()),
                format!("F{i}"),
                min_degree,
            ))
        });

        self.differentials.extend(0, |_| {
            Arc::new(FreeModuleHomomorphism::new(
                Arc::clone(&self.modules[0]),
                Arc::clone(&self.zero_module),
                0,
            ))
        });

        self.differentials.extend(max_s, |i| {
            Arc::new(FreeModuleHomomorphism::new(
                Arc::clone(&self.modules[i]),
                Arc::clone(&self.modules[i - 1]),
                0,
            ))
        });

        self.chain_maps.extend(max_s, |i| {
            Arc::new(FreeModuleHomomorphism::new(
                Arc::clone(&self.modules[i]),
                self.target.module(i),
                0,
            ))
        });
    }

    #[tracing::instrument(skip_all)]
    fn write_qi<W: QiSink>(
        w: &mut Option<W>,
        scratch: &mut FpVector,
        signature: &[PPartEntry],
        next_mask: &[usize],
        full_matrix: &Matrix,
        masked_matrix: &AugmentedMatrix<2>,
    ) -> anyhow::Result<()> {
        let w = match w {
            Some(w) => w,
            None => return Ok(()),
        };

        let pivots = &masked_matrix.pivots()[0..masked_matrix.end[0]];
        if !pivots.iter().any(|&x| x >= 0) {
            return Ok(());
        }

        // Emit a signature command if non-zero.
        if signature.iter().any(|&x| x > 0) {
            let sig_u16: Vec<u16> = signature.iter().map(|&x| x as u16).collect();
            w.write_signature(&sig_u16)?;
        }

        // Emit one pivot command per non-trivial pivot row.
        for (col, &row) in pivots.iter().enumerate() {
            if row < 0 {
                continue;
            }
            let preimage = masked_matrix.row_segment(row as usize, 1, 1);
            scratch.set_scratch_vector_size(preimage.len());
            scratch.as_slice_mut().assign(preimage);
            // The lift slice we want to write is `scratch.as_slice()` here;
            // we have to capture it before reusing `scratch` for the image.
            let lift_vec = scratch.clone();

            scratch.set_scratch_vector_size(full_matrix.columns());
            for (i, _) in preimage.iter_nonzero() {
                scratch.as_slice_mut().add(full_matrix.row(i), 1);
            }
            w.write_pivot(
                next_mask[col] as u64,
                lift_vec.as_slice(),
                scratch.as_slice(),
            )?;
        }

        Ok(())
    }

    fn write_differential(
        &self,
        b: Bidegree,
        num_new_gens: usize,
        target_dim: usize,
    ) -> anyhow::Result<()> {
        if let Some(store) = self.save_dir.store() {
            let mut buf = Vec::new();
            buf.write_u64::<LittleEndian>(num_new_gens as u64)?;
            buf.write_u64::<LittleEndian>(target_dim as u64)?;

            for n in 0..num_new_gens {
                self.differential(b.s())
                    .output(b.t(), n)
                    .to_bytes(&mut buf)?;
            }
            store.write(SaveKind::NassauDifferential, b, &buf)?;
        }
        Ok(())
    }

    #[tracing::instrument(skip(self), fields(%b, %subalgebra, num_new_gens, density))]
    fn step_resolution_with_subalgebra(
        &self,
        b: Bidegree,
        subalgebra: MilnorSubalgebra,
    ) -> anyhow::Result<()> {
        let end = || {
            tracing::Span::current().record("num_new_gens", self.number_of_gens_in_bidegree(b));
            tracing::Span::current().record(
                "density",
                self.differentials[b.s()].differential_density(b.t()) * 100.0,
            );
        };

        let p = self.prime();
        let mut scratch = FpVector::new(p, 0);

        let target = &*self.modules[b.s() - 1];
        let algebra = target.algebra();

        // We compute this bidegree treating the target `C_{b.s() - 1}` as if it had no generators
        // of degree `>= b.t()`, and `C_{b.s() - 2}` as if it had none of degree `>= b.t() - 1`.
        // By minimality this loses no information (the differentials we care about land in the
        // radical, hence in strictly lower-degree generators), and it makes the computation depend
        // only on data that is frozen once `(b.s() - 1, b.t() - 1)` and `(b.s(), b.t() - 1)` have
        // been committed. This is what lets [`Self::compute_through_stem`] compute `(b.s(), b.t())`
        // concurrently with `(b.s() - 1, b.t())`, which is adding those degree-`b.t()` generators.
        let target_bound = b.t();
        let next_bound = b.t() - 1;

        let zero_sig = subalgebra.zero_signature();
        let target_dim = target.dimension_from_gens_below(b.t(), target_bound);
        let target_mask: Vec<usize> = subalgebra
            .signature_mask(&algebra, target, b.t(), &zero_sig, Some(target_bound))
            .collect();
        let target_masked_dim = target_mask.len();

        let next = &self.modules[b.s() - 2];
        next.compute_basis(b.t());
        let next_dim = next.dimension_from_gens_below(b.t(), next_bound);

        // Skip writing the quasi-inverse when `EXT_NASSAU_NO_SAVE_QI` is set; `apply_quasi_inverse`
        // recomputes it on demand from the differential (see `RecomputeReader`).
        let mut f = if *SAVE_QI && let Some(store) = self.save_dir.store() {
            let qi_b = b - Bidegree::s_t(1, 0);
            Some(store.nassau_qi_writer(
                qi_b,
                next_dim as u64,
                target_masked_dim as u64,
                &subalgebra.profile,
            )?)
        } else {
            None
        };

        let guard = tracing::info_span!("step", signature = ?zero_sig).entered();
        let next_mask: Vec<usize> = subalgebra
            .signature_mask(&algebra, next, b.t(), &zero_sig, Some(next_bound))
            .collect();
        let next_masked_dim = next_mask.len();

        let full_matrix = {
            let _guard = ParallelGuard::new();
            self.differentials[b.s() - 1].get_partial_matrix_restricted(
                b.t(),
                &target_mask,
                next_dim,
            )
        };
        let mut masked_matrix =
            AugmentedMatrix::new(p, target_masked_dim, [next_masked_dim, target_masked_dim]);

        masked_matrix
            .segment(0, 0)
            .add_masked(&full_matrix, &next_mask);
        masked_matrix.segment(1, 1).add_identity();
        masked_matrix.row_reduce();
        let kernel = masked_matrix.compute_kernel();

        Self::write_qi(
            &mut f,
            &mut scratch,
            &zero_sig,
            &next_mask,
            &full_matrix,
            &masked_matrix,
        )?;

        // The quasi-inverse is always computed on the restricted (degree `< b.t()`) target basis,
        // so from the point of view of a later `apply_quasi_inverse` it was computed with
        // "incomplete information": the differentials on the degree-`b.t()` generators of the
        // target were not available. We flag this unconditionally so the lift is corrected using
        // those differentials once they are known.
        if let Some(f) = &mut f {
            f.write_fix()?;
        }

        // Compute image
        let mut n =
            subalgebra.signature_matrix(&self.differentials[b.s()], b.t(), &zero_sig, target_bound);
        n.row_reduce();
        let next_row = n.rows();

        let num_new_gens = n.extend_image(0, n.columns(), &kernel, 0).len();

        if b.t() < b.s() {
            assert_eq!(num_new_gens, 0, "Adding generators at {b}");
        }

        self.add_generators(b, num_new_gens);

        let mut xs = vec![FpVector::new(p, target_dim); num_new_gens];
        let mut dxs = vec![FpVector::new(p, next_dim); num_new_gens];

        for ((x, x_masked), dx) in xs
            .iter_mut()
            .zip_eq(n.iter().skip(next_row))
            .zip_eq(&mut dxs)
        {
            x.as_slice_mut().add_unmasked(x_masked, 1, &target_mask);
            for (i, _) in x_masked.iter_nonzero() {
                dx.as_slice_mut().add(full_matrix.row(i), 1);
            }
        }

        // Now add correction terms
        let mut target_mask: Vec<usize> = Vec::new();
        let mut next_mask: Vec<usize> = Vec::new();

        drop(guard);

        for signature in subalgebra.iter_signatures(b.t()) {
            let _guard = tracing::info_span!("step", ?signature).entered();
            target_mask.clear();
            next_mask.clear();
            target_mask.extend(subalgebra.signature_mask(
                &algebra,
                target,
                b.t(),
                &signature,
                Some(target_bound),
            ));
            next_mask.extend(subalgebra.signature_mask(
                &algebra,
                next,
                b.t(),
                &signature,
                Some(next_bound),
            ));

            let full_matrix = {
                let _guard = ParallelGuard::new();
                self.differentials[b.s() - 1].get_partial_matrix_restricted(
                    b.t(),
                    &target_mask,
                    next_dim,
                )
            };

            let mut masked_matrix =
                AugmentedMatrix::new(p, target_mask.len(), [next_mask.len(), target_mask.len()]);
            masked_matrix
                .segment(0, 0)
                .add_masked(&full_matrix, &next_mask);
            masked_matrix.segment(1, 1).add_identity();
            masked_matrix.row_reduce();

            let qi = masked_matrix.compute_quasi_inverse();
            let pivots = qi.pivots().unwrap();
            let preimage = qi.preimage();

            for (x, dx) in xs.iter_mut().zip(&mut dxs) {
                scratch.set_scratch_vector_size(target_mask.len());
                let mut row = 0;
                for (i, &v) in next_mask.iter().enumerate() {
                    if pivots[i] < 0 {
                        continue;
                    }
                    if dx.entry(v) != 0 {
                        scratch.as_slice_mut().add(preimage.row(row), 1);
                    }
                    row += 1;
                }
                for (i, _) in scratch.iter_nonzero() {
                    x.add_basis_element(target_mask[i], 1);
                    dx.as_slice_mut().add(full_matrix.row(i), 1);
                }
            }
            Self::write_qi(
                &mut f,
                &mut scratch,
                &signature,
                &next_mask,
                &full_matrix,
                &masked_matrix,
            )?;
        }
        for dx in &dxs {
            assert!(dx.is_zero(), "dx non-zero at {b}");
        }
        self.differential(b.s()).add_generators_from_rows(b.t(), xs);

        end();

        if let Some(w) = f {
            w.finish()?;
        }

        self.write_differential(b, num_new_gens, target_dim)?;
        Ok(())
    }

    /// Step resolution for s = 0
    #[tracing::instrument(skip(self))]
    fn step0(&self, t: i32) {
        self.zero_module.extend_by_zero(t);

        let source_module = &self.modules[0];
        let target_module = self.target.module(0);

        let chain_map = &self.chain_maps[0];
        let d = &self.differentials[0];

        let source_dim = source_module.dimension(t);
        let target_dim = target_module.dimension(t);

        source_module.compute_basis(t);
        target_module.compute_basis(t);

        if target_dim == 0 {
            source_module.extend_by_zero(t);
            chain_map.extend_by_zero(t);
        } else {
            let mut matrix = AugmentedMatrix::<2>::new_with_capacity(
                self.prime(),
                source_dim,
                &[target_dim, source_dim],
                source_dim + target_dim,
                0,
            );
            {
                let _guard = ParallelGuard::new();
                chain_map.get_matrix(matrix.segment(0, 0), t);
            }
            matrix.segment(1, 1).add_identity();

            matrix.row_reduce();

            let num_new_gens = matrix.extend_to_surjection(0, target_dim, 0).len();

            self.add_generators(Bidegree::s_t(0, t), num_new_gens);

            chain_map.add_generators_from_matrix_rows(
                t,
                matrix
                    .segment(0, 0)
                    .row_slice(source_dim, source_dim + num_new_gens),
            );
        }
        // NOT computing the chain map's auxiliary data here. It is never read: the only consumer
        // of a chain map's kernel/image/quasi-inverse in this crate is `resolution.rs`, which
        // belongs to the other `Resolution` type, and `ResolutionHomomorphism` calls
        // `compute_auxiliary_data_through_degree` itself before using it
        // (resolution_homomorphism.rs:619). Nassau's own flow only ever calls `get_matrix`,
        // `add_generators_from_matrix_rows` and `extend_by_zero` on chain maps.
        //
        // It was not cheap. `auxiliary_data` builds `[A | I]`, and past the target module's top cell
        // -- every degree above 0 for the sphere -- there is no `A`, so `compute_kernel` produces a
        // source_dim x source_dim matrix and `Subspace::from_matrix` row-reduces it, even though it
        // is the identity. In the stem-400 run that was `gpu_row_reduce{rows=198084 cols=198084}`
        // and larger, ~5 GiB apiece: 622 `step0` spans totalling 76,501 seconds of span time in
        // fifteen minutes, on a resolution that never looks at the answer.
        //
        // Skipping it only defers work for the consumers that do want it; `kernels`/`images`/
        // `quasi_inverses` are memoised `OnceBiVec`s, so a later
        // `compute_auxiliary_data_through_degree` fills them on demand exactly as before.

        d.set_kernel(t, None);
        d.set_image(t, None);
        d.set_quasi_inverse(t, None);
        d.extend_by_zero(t);
    }

    /// Step resolution for s = 1
    #[tracing::instrument(skip(self))]
    fn step1(&self, t: i32) -> anyhow::Result<()> {
        let p = self.prime();

        let source_module = &self.modules[1];
        let target_module = &self.modules[0];
        let cc_module = self.target.module(0);

        let source_dim = source_module.dimension(t);
        let target_dim = target_module.dimension(t);

        let mut matrix =
            AugmentedMatrix::<2>::new(p, target_dim, [cc_module.dimension(t), target_dim]);
        {
            let _guard = ParallelGuard::new();
            self.chain_maps[0].get_matrix(matrix.segment(0, 0), t);
        }
        matrix.segment(1, 1).add_identity();
        matrix.row_reduce();
        let desired_image = matrix.compute_kernel();

        let mut matrix = AugmentedMatrix::<2>::new_with_capacity(
            p,
            source_dim,
            &[target_dim, source_dim],
            source_dim + MAX_NEW_GENS,
            0,
        );
        {
            let _guard = ParallelGuard::new();
            self.differentials[1].get_matrix(matrix.segment(0, 0), t);
        }
        matrix.segment(1, 1).add_identity();
        matrix.row_reduce();

        let num_new_gens = matrix.extend_image(0, target_dim, &desired_image, 0).len();

        self.add_generators(Bidegree::s_t(1, t), num_new_gens);

        self.differentials[1].add_generators_from_matrix_rows(
            t,
            matrix
                .segment(0, 0)
                .row_slice(source_dim, source_dim + num_new_gens),
        );

        self.write_differential(Bidegree::s_t(1, t), num_new_gens, target_dim)?;
        Ok(())
    }

    fn step_resolution_with_result(&self, b: Bidegree) -> anyhow::Result<()> {
        let p = self.prime();
        let set_data = || {
            let d = &self.differentials[b.s()];
            let c = &self.chain_maps[b.s()];

            d.set_kernel(b.t(), None);
            d.set_image(b.t(), None);
            d.set_quasi_inverse(b.t(), None);

            c.set_kernel(b.t(), None);
            c.set_image(b.t(), None);
            c.set_quasi_inverse(b.t(), None);
        };
        self.modules[b.s()].compute_basis(b.t());
        if b.s() > 0 {
            self.modules[b.s() - 1].compute_basis(b.t());
        }

        if b.s() == 0 {
            self.step0(b.t());
            return Ok(());
        }

        if let Some(store) = self.save_dir.store()
            && let Some(data) = store.read(SaveKind::NassauDifferential, b)?
        {
            tracing::info!(%b, "Loading differential");

            let mut f = std::io::Cursor::new(data);
            let num_new_gens = f.read_u64::<LittleEndian>()? as usize;
            // This need not be equal to `target_res_dimension`. If we saved a big resolution
            // and now only want to load up to a small stem, then `target_res_dimension` will
            // be smaller. If we have previously saved a small resolution up to a stem and now
            // want to resolve further, it will be bigger.
            let saved_target_res_dimension = f.read_u64::<LittleEndian>()? as usize;

            self.add_generators(b, num_new_gens);

            let mut d_targets = Vec::with_capacity(num_new_gens);

            for _ in 0..num_new_gens {
                d_targets.push(FpVector::from_bytes(p, saved_target_res_dimension, &mut f)?);
            }

            self.differentials[b.s()].add_generators_from_rows(b.t(), d_targets);

            set_data();

            return Ok(());
        }

        if b.s() == 1 {
            self.step1(b.t())?;
            set_data();
            return Ok(());
        }

        self.step_resolution_with_subalgebra(
            b,
            MilnorSubalgebra::optimal_for(b - Bidegree::s_t(0, self.max_degree)),
        )?;
        self.chain_maps[b.s()].extend_by_zero(b.t());

        set_data();
        Ok(())
    }

    fn step_resolution(&self, b: Bidegree) {
        self.step_resolution_with_result(b)
            .unwrap_or_else(|e| panic!("Error computing bidegree {b}: {e}"));
    }

    /// This function resolves up till a fixed stem instead of a fixed t.
    #[tracing::instrument(skip(self), fields(self = self.name, %max))]
    pub fn compute_through_stem(&self, max: Bidegree) {
        let _lock = self.lock.lock();

        self.extend_through_degree(max.s());
        self.algebra().compute_basis(max.t());

        let min_degree = self.min_degree();
        let max_s = max.s();
        let max_n = max.n();

        let in_region = |s: i32, t: i32| -> bool {
            (0..=max_s).contains(&s) && t >= min_degree && t - s <= max_n
        };

        // `(s, t)` may be computed once its same-row predecessor `(s, t - 1)` and its diagonal
        // predecessor are committed. For `s >= 2` the diagonal predecessor is `(s - 1, t - 1)` (the
        // relaxed graph); for `s == 1` it is `(0, t)`; `s == 0` has none. `progress[s]` is the
        // largest committed `t` in row `s`, so it doubles as a "predecessor committed" test.
        let ready = |s: i32, t: i32, progress: &[i32]| -> bool {
            in_region(s, t)
                && progress[s as usize] >= t - 1
                && match s {
                    0 => true,
                    // Row 1's diagonal predecessor is (0, t). At the stem edge (t = max_n + 1) that
                    // bidegree lies outside the computed region, so we treat it as satisfied.
                    1 => t > max_n || progress[0] >= t,
                    _ => progress[(s - 1) as usize] >= t - 1,
                }
        };

        let tracing_span = tracing::Span::current();
        maybe_rayon::in_place_scope(|scope| {
            let _tracing_guard = tracing_span.enter();

            let mut progress: Vec<i32> = vec![min_degree - 1; max_s as usize + 1];

            let (sender, receiver) = mpsc::channel();

            let spawn_bidegree = |b: Bidegree, sender: mpsc::Sender<SenderData>| {
                if self.has_computed_bidegree(b) {
                    SenderData::send(b, sender);
                } else {
                    let tracing_span = tracing_span.clone();
                    scope.spawn(move |_| {
                        let _tracing_guard = tracing_span.enter();
                        if crate::utils::parallel::is_in_parallel() {
                            SenderData::send_retry(b, sender);
                            return;
                        }
                        self.step_resolution(b);
                        SenderData::send(b, sender);
                    });
                }
            };

            // Seed the base of every row. A bidegree `(s, min_degree)` has no in-region
            // predecessors, so it is not spawned by the wavefront — except `(1, min_degree)`, whose
            // diagonal predecessor `(0, min_degree)` is in region, so we let it be spawned instead.
            for s in 0..=max_s {
                if s != 1 {
                    spawn_bidegree(Bidegree::s_t(s, min_degree), sender.clone());
                }
            }
            drop(sender);

            while let Ok(SenderData { b, retry, sender }) = receiver.recv() {
                if retry {
                    spawn_bidegree(b, sender);
                    continue;
                }
                assert!(progress[b.s() as usize] == b.t() - 1);
                progress[b.s() as usize] = b.t();

                // Completing `b` can only make ready its same-row successor `(s, t + 1)` and one
                // diagonal successor. `ready` requires *both* predecessors, so of the two
                // completions that could spawn a given bidegree, only the later one does.
                let same_row = b + Bidegree::s_t(0, 1);
                let diagonal = if b.s() == 0 {
                    Bidegree::s_t(1, b.t())
                } else {
                    b + Bidegree::s_t(1, 1)
                };

                for cand in [same_row, diagonal] {
                    if ready(cand.s(), cand.t(), &progress) {
                        spawn_bidegree(cand, sender.clone());
                    }
                }
            }
        });
    }
}

impl<M: ZeroModule<Algebra = MilnorAlgebra>> ChainComplex for Resolution<M> {
    type Algebra = MilnorAlgebra;
    type Homomorphism = FreeModuleHomomorphism<FreeModule<Self::Algebra>>;
    type Module = FreeModule<Self::Algebra>;

    fn prime(&self) -> ValidPrime {
        TWO
    }

    fn algebra(&self) -> Arc<Self::Algebra> {
        self.zero_module.algebra()
    }

    fn module(&self, s: i32) -> Arc<Self::Module> {
        Arc::clone(&self.modules[s])
    }

    fn zero_module(&self) -> Arc<Self::Module> {
        Arc::clone(&self.zero_module)
    }

    fn min_degree(&self) -> i32 {
        0
    }

    fn has_computed_bidegree(&self, b: Bidegree) -> bool {
        self.differentials.len() > b.s() && self.differential(b.s()).next_degree() > b.t()
    }

    fn differential(&self, s: i32) -> Arc<Self::Homomorphism> {
        Arc::clone(&self.differentials[s])
    }

    #[tracing::instrument(skip(self), fields(self = self.name, %max))]
    fn compute_through_bidegree(&self, max: Bidegree) {
        let _lock = self.lock.lock();

        self.extend_through_degree(max.s());
        self.algebra().compute_basis(max.t());

        for t in 0..=max.t() {
            for s in 0..=max.s() {
                let b = Bidegree::s_t(s, t);
                if self.has_computed_bidegree(b) {
                    continue;
                }
                self.step_resolution(b);
            }
        }
    }

    fn next_homological_degree(&self) -> i32 {
        self.modules.len()
    }

    fn save_dir(&self) -> &SaveDirectory {
        &self.save_dir
    }

    fn apply_quasi_inverse<T, S>(&self, results: &mut [T], b: Bidegree, inputs: &[S]) -> bool
    where
        for<'a> &'a mut T: Into<FpSliceMut<'a>>,
        for<'a> &'a S: Into<FpSlice<'a>>,
    {
        let t0 = std::time::Instant::now();
        qi_stats::CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        qi_stats::INPUTS.fetch_add(inputs.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let r = self
            .apply_quasi_inverse_fallible(results, b, inputs)
            .unwrap_or_else(|e| panic!("apply_quasi_inverse failed at {b}: {e:#}"));
        qi_stats::add(&qi_stats::APPLY_NS, t0.elapsed());
        r
    }
}

impl<M: ZeroModule<Algebra = MilnorAlgebra>> Resolution<M> {
    /// The fallible core of [`ChainComplex::apply_quasi_inverse`].
    ///
    /// Returns `Ok(false)` when the store should hold this quasi-inverse but does not, `Ok(true)`
    /// when the qi was successfully applied, and propagates `anyhow::Error` from the structured
    /// zarr reader or `FpVector::update_from_bytes`.
    fn apply_quasi_inverse_fallible<T, S>(
        &self,
        results: &mut [T],
        b: Bidegree,
        inputs: &[S],
    ) -> anyhow::Result<bool>
    where
        for<'a> &'a mut T: Into<FpSliceMut<'a>>,
        for<'a> &'a S: Into<FpSlice<'a>>,
    {
        // Read the saved quasi-inverse unless recomputation is forced or nothing was persisted.
        // `RecomputeReader` regenerates the exact same command stream from `differentials[b.s]`,
        // so the loop below is unchanged either way.
        let force_recompute = *RECOMPUTE_QI || !*SAVE_QI;
        let store = self.save_dir.store();
        let saved = if force_recompute {
            None
        } else if let Some(store) = store {
            store.nassau_qi_reader(b)?
        } else {
            None
        };
        type Commands<'r> = Box<dyn Iterator<Item = anyhow::Result<NassauCommand>> + 'r>;
        let (target_dim, zero_mask_dim, subalgebra, commands): (_, _, _, Commands<'_>) = match saved
        {
            Some(reader) => (
                reader.target_dim() as usize,
                reader.zero_mask_dim() as usize,
                MilnorSubalgebra::new(reader.subalgebra_profile().to_vec()),
                Box::new(reader),
            ),
            // A store that should hold this quasi-inverse but doesn't is an incomplete store, not
            // an invitation to spend the resolution cost again silently: report failure as before
            // recompute-on-demand existed. Nassau writes qi(s, t) while computing (s + 1, t), so
            // an absent qi is legitimate exactly when that step was never taken — at the top of
            // the computed region, where lifting into (s, t) is still well-defined.
            None if !force_recompute
                && store.is_some()
                && self.has_computed_bidegree(b + Bidegree::s_t(1, 0)) =>
            {
                return Ok(false);
            }
            None => {
                qi_stats::RECOMPUTES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let reader = RecomputeReader::new(self, b);
                (
                    reader.target_dim,
                    reader.zero_mask_dim,
                    reader.subalgebra.clone(),
                    Box::new(reader),
                )
            }
        };

        let p = self.prime();

        let source = &self.modules[b.s()];
        let target = &self.modules[b.s() - 1];
        let algebra = target.algebra();

        let mut inputs: Vec<FpVector> = inputs.iter().map(|x| x.into().to_owned()).collect();
        let mut mask: Vec<usize> = Vec::with_capacity(zero_mask_dim + 8);
        mask.extend(subalgebra.signature_mask(
            &algebra,
            source,
            b.t(),
            &subalgebra.zero_signature(),
            None,
        ));

        let mut scratch0 = FpVector::new(p, zero_mask_dim);
        let mut scratch1 = FpVector::new(p, target_dim);

        // If the quasi-inverse was computed using incomplete information, we need to figure
        // out what the differentials in this bidegree hit and use them to lift. these
        // variables are trivial if there is no such problem.
        //
        // target_zero_mask is the signature mask of the target under the zero signature.
        //
        // dx_matrix is an AugmentedMatrix::<3>.
        //
        // Each row of this matrix is of the form [r; dx; x], where x is an element of the
        // source of signature zero, expressed in the masked basis, and dx is the value of
        // the differential on x. Then r is the entries of dx that have zero signature,
        // which we include so that the rref of the matix is nice. In practice, we keep r
        // empty until the very end, and then populate it manually.
        //
        // At the beginning the x's will be the new generators in this bidegree. As we read
        // in the quasi-inverses for the zero signature, we keep on reducing this so that dx
        // is zero in the pivot columns of the quasi-inverse. We can then use (the rref of)
        // this matrix to lift remaining elements with zero signature.
        let (mut target_zero_mask, mut dx_matrix) = if zero_mask_dim != mask.len() {
            let num_new_gens = source.number_of_gens_in_degree(b.t());
            assert_eq!(mask.len(), zero_mask_dim + num_new_gens);

            let target_zero_mask: Vec<usize> = subalgebra
                .signature_mask(&algebra, target, b.t(), &subalgebra.zero_signature(), None)
                .collect();
            let mut matrix = AugmentedMatrix::<3>::new(
                p,
                num_new_gens,
                [target_zero_mask.len(), target.dimension(b.t()), mask.len()],
            );

            for i in 0..num_new_gens {
                let dx = self.differentials[b.s()].output(b.t(), i);
                matrix
                    .row_segment_mut(i, 1, 1)
                    .slice_mut(0, dx.len())
                    .add(dx.as_slice(), 1);
                matrix
                    .row_segment_mut(i, 2, 2)
                    .add_basis_element(zero_mask_dim + i, 1);
            }

            (target_zero_mask, matrix)
        } else {
            (Vec::new(), AugmentedMatrix::<3>::new(p, 0, [0, 0, 0]))
        };

        for cmd in commands {
            match cmd? {
                NassauCommand::Signature(sig_u16) => {
                    let signature: Vec<PPartEntry> =
                        sig_u16.iter().map(|&x| x as PPartEntry).collect();
                    mask.clear();
                    mask.extend(subalgebra.signature_mask(&algebra, source, b.t(), &signature, None));
                    scratch0.set_scratch_vector_size(mask.len());
                }
                NassauCommand::Fix => {
                    // We need to fix the differential problem
                    //
                    // First manually add_masked the second segment to the first, which we
                    // use for row reduction. We do this manually for borrow checker reasons.
                    for (j, &k) in target_zero_mask.iter().enumerate() {
                        for i in 0..dx_matrix.rows() {
                            if dx_matrix.row_segment(i, 1, 1).entry(k) != 0 {
                                dx_matrix.row_segment_mut(i, 0, 0).add_basis_element(j, 1);
                            }
                        }
                    }
                    dx_matrix.row_reduce();

                    // Now reduce by these elements
                    for i in 0..dx_matrix.rows() {
                        let masked_col = dx_matrix.row(i).first_nonzero().unwrap().0;
                        assert_eq!(dx_matrix.pivots()[masked_col], i as isize);
                        let col = target_zero_mask[masked_col];

                        for (input, output) in inputs.iter_mut().zip(results.iter_mut()) {
                            let entry = input.entry(col);
                            if entry != 0 {
                                output.into().add_unmasked(
                                    dx_matrix.row_segment(i, 2, 2),
                                    1,
                                    &mask,
                                );
                                input.as_slice_mut().add(dx_matrix.row_segment(i, 1, 1), 1);
                            }
                        }
                    }

                    // Drop these objects to save a bit of memory
                    target_zero_mask = Vec::new();
                    dx_matrix = AugmentedMatrix::<3>::new(p, 0, [0, 0, 0]);
                }
                NassauCommand::Pivot {
                    col,
                    lift_bytes,
                    image_bytes,
                } => {
                    let col = col as usize;
                    scratch0.update_from_bytes(&mut &lift_bytes[..])?;
                    scratch1.update_from_bytes(&mut &image_bytes[..])?;
                    for (input, output) in inputs.iter_mut().zip(results.iter_mut()) {
                        let entry = input.entry(col);
                        if entry != 0 {
                            output.into().add_unmasked(scratch0.as_slice(), 1, &mask);
                            // If we resume a resolve_through_stem, input may be longer
                            // than scratch1.
                            input
                                .slice_mut(0, scratch1.len())
                                .add(scratch1.as_slice(), 1);
                        }
                    }

                    // Row reduce the differentials
                    if !target_zero_mask.is_empty() {
                        for i in 0..dx_matrix.rows() {
                            if dx_matrix.row_segment(i, 1, 1).entry(col) != 0 {
                                dx_matrix
                                    .row_segment_mut(i, 2, 2)
                                    .slice_mut(0, zero_mask_dim)
                                    .add(scratch0.as_slice(), 1);
                                dx_matrix
                                    .row_segment_mut(i, 1, 1)
                                    .slice_mut(0, target_dim)
                                    .add(scratch1.as_slice(), 1);
                            }
                        }
                    }
                }
            }
        }

        for dx in inputs {
            assert!(
                dx.is_zero(),
                "remainder non-zero at {b}\nAlgebra: {subalgebra}\ndx: {}",
                target.element_to_string(b.t(), dx.as_slice())
            );
        }
        Ok(true)
    }
}

/// Process-wide timing of the quasi-inverse path, thread-summed (measurement only): calls to
/// `apply_quasi_inverse`, how many of them recomputed, and inside the recompute the time to build
/// the masked block of `d_s` (`get_partial_matrix`: the Milnor multiplications), to row reduce it,
/// and to serialize its commands; `apply_ns` is the whole `apply_quasi_inverse` call, recompute
/// included.
pub mod qi_stats {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub(super) static CALLS: AtomicU64 = AtomicU64::new(0);
    pub(super) static RECOMPUTES: AtomicU64 = AtomicU64::new(0);
    pub(super) static INPUTS: AtomicU64 = AtomicU64::new(0);
    pub(super) static SIGNATURES: AtomicU64 = AtomicU64::new(0);
    pub(super) static MATRIX_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static RREF_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static SERIALIZE_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static APPLY_NS: AtomicU64 = AtomicU64::new(0);

    pub(super) fn add(a: &AtomicU64, d: std::time::Duration) {
        a.fetch_add(d.as_nanos() as u64, Ordering::Relaxed);
    }

    /// Snapshot as a JSON object.
    pub fn snapshot() -> serde_json::Value {
        let n = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let secs = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e9;
        serde_json::json!({
            "calls": n(&CALLS), "recomputes": n(&RECOMPUTES), "inputs": n(&INPUTS),
            "signatures": n(&SIGNATURES), "matrix_s": secs(&MATRIX_NS), "rref_s": secs(&RREF_NS),
            "serialize_s": secs(&SERIALIZE_NS), "apply_total_s": secs(&APPLY_NS),
        })
    }
}

/// A streaming iterator that regenerates the quasi-inverse of `d_{b.s}` at bidegree `b` on the
/// fly, as exactly the [`NassauCommand`]s that [`Resolution::write_qi`] wrote to the store.
///
/// This lets [`ChainComplex::apply_quasi_inverse`] consume a recomputed quasi-inverse through the
/// same code path as a saved one — the apply loop is unchanged; only the source of commands
/// differs. The quasi-inverse is re-derived from `differentials[b.s]` alone (plus the module bases
/// and the deterministically-chosen subalgebra), never the rest of the resolution.
///
/// It advances one signature at a time, holding only that signature's matrices plus the commands
/// they serialize to, so its peak memory is on the order of what resolving this bidegree
/// originally required — never the whole quasi-inverse, which can reach hundreds of GB at record
/// stems.
///
/// Because the resolution is fully computed by the time a lift is requested, the recomputed
/// quasi-inverse always uses complete information, so it never emits a [`NassauCommand::Fix`].
struct RecomputeReader<'a, M: ZeroModule<Algebra = MilnorAlgebra>> {
    res: &'a Resolution<M>,
    b: Bidegree,
    subalgebra: MilnorSubalgebra,
    algebra: Arc<MilnorAlgebra>,
    /// Header: target dimension of the qi (dimension of `F_{s-1}` at `t`).
    target_dim: usize,
    /// Header: dimension of the zero-signature masked source.
    zero_mask_dim: usize,
    signatures: std::vec::IntoIter<Vec<PPartEntry>>,
    scratch: FpVector,
    pending: VecDeque<NassauCommand>,
}

impl<'a, M: ZeroModule<Algebra = MilnorAlgebra>> RecomputeReader<'a, M> {
    /// Set up the regeneration of the quasi-inverse of `d_{b.s}` at `b`, emitting nothing yet.
    fn new(res: &'a Resolution<M>, b: Bidegree) -> Self {
        #[cfg(test)]
        {
            *res.qi_recomputes.entry(b).or_default() += 1;
        }
        let s = b.s();
        let t = b.t();
        // The subalgebra is chosen deterministically, as in `step_resolution_with_result` for the
        // step that computed `(s + 1, t)` (the step that wrote this qi).
        let subalgebra = MilnorSubalgebra::optimal_for(
            Bidegree::s_t(s + 1, t) - Bidegree::s_t(0, res.max_degree),
        );
        // `src` is the source of `d_s` (= F_s), `tgt` its target (= F_{s-1}).
        let src = &res.modules[s];
        let tgt = &res.modules[s - 1];
        src.compute_basis(t);
        tgt.compute_basis(t);
        let algebra = tgt.algebra();

        let target_dim = tgt.dimension(t);
        let zero_mask_dim = subalgebra
            .signature_mask(&algebra, src, t, &subalgebra.zero_signature(), None)
            .count();

        // Zero signature first, then the rest — matching the write order.
        let signatures: Vec<Vec<PPartEntry>> = std::iter::once(subalgebra.zero_signature())
            .chain(subalgebra.iter_signatures(t))
            .collect();

        Self {
            res,
            b,
            subalgebra,
            algebra,
            target_dim,
            zero_mask_dim,
            signatures: signatures.into_iter(),
            scratch: FpVector::new(res.prime(), 0),
            pending: VecDeque::new(),
        }
    }

    /// Row-reduce `d_s` restricted to `signature` and queue the resulting commands, exactly as
    /// `write_qi` did during resolution. Queues nothing if the block has no pivots.
    fn write_signature(&mut self, signature: &[PPartEntry]) -> anyhow::Result<()> {
        let (s, t) = (self.b.s(), self.b.t());
        let p = self.res.prime();

        let src_mask: Vec<usize> = self
            .subalgebra
            .signature_mask(&self.algebra, &self.res.modules[s], t, signature, None)
            .collect();
        let tgt_mask: Vec<usize> = self
            .subalgebra
            .signature_mask(&self.algebra, &self.res.modules[s - 1], t, signature, None)
            .collect();

        let t0 = std::time::Instant::now();
        let full_matrix = {
            let _guard = ParallelGuard::new();
            self.res.differentials[s].get_partial_matrix(t, &src_mask)
        };
        let t1 = std::time::Instant::now();
        let mut masked_matrix =
            AugmentedMatrix::new(p, src_mask.len(), [tgt_mask.len(), src_mask.len()]);
        masked_matrix
            .segment(0, 0)
            .add_masked(&full_matrix, &tgt_mask);
        masked_matrix.segment(1, 1).add_identity();
        masked_matrix.row_reduce();
        let t2 = std::time::Instant::now();

        let r = Resolution::<M>::write_qi(
            &mut Some(&mut self.pending),
            &mut self.scratch,
            signature,
            &tgt_mask,
            &full_matrix,
            &masked_matrix,
        );
        qi_stats::SIGNATURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        qi_stats::add(&qi_stats::MATRIX_NS, t1 - t0);
        qi_stats::add(&qi_stats::RREF_NS, t2 - t1);
        qi_stats::add(&qi_stats::SERIALIZE_NS, t2.elapsed());
        r
    }
}

impl<M: ZeroModule<Algebra = MilnorAlgebra>> Iterator for RecomputeReader<'_, M> {
    type Item = anyhow::Result<NassauCommand>;

    /// Hand out the next command of the quasi-inverse, regenerating the next signature's block
    /// whenever the queue runs dry. Returns `None` once every signature has been processed.
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(cmd) = self.pending.pop_front() {
                return Some(Ok(cmd));
            }
            let signature = self.signatures.next()?;
            if let Err(e) = self.write_signature(&signature) {
                return Some(Err(e));
            }
        }
    }
}

impl<M: ZeroModule<Algebra = MilnorAlgebra>> AugmentedChainComplex for Resolution<M> {
    type ChainMap = FreeModuleHomomorphism<M>;
    type TargetComplex = FiniteChainComplex<M, FullModuleHomomorphism<M, M>>;

    fn target(&self) -> Arc<Self::TargetComplex> {
        Arc::clone(&self.target)
    }

    fn chain_map(&self, s: i32) -> Arc<Self::ChainMap> {
        Arc::clone(&self.chain_maps[s])
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;

    use super::*;

    #[test]
    fn test_restart_stem() {
        let res = crate::utils::construct_nassau("S_2", None).unwrap();
        res.compute_through_stem(Bidegree::n_s(14, 8));
        res.compute_through_bidegree(Bidegree::s_t(5, 19));

        expect![[r#"
            ·                             
            ·                     ·       
            ·                   · ·     · 
            ·                 ·   ·     · 
            ·             ·   ·         · · 
            ·     ·       · · ·         · ·   
            ·   · ·     · · ·           · · ·   
            · ·   ·       ·               ·       
            ·                                       
        "#]]
        .assert_eq(&res.graded_dimension_string());
    }

    /// An entry too wide for its field would shift into the next one, so it must not be packed
    /// and compared. Nothing has such a signature, so the mask is unsatisfiable.
    #[test]
    fn test_packed_signature_rejects_oversized_entry() {
        let subalgebra = MilnorSubalgebra::new(vec![1, 1]);

        assert!(subalgebra.packed_signature(&[0, 0]).is_some());
        assert!(
            subalgebra
                .packed_signature(&[PPart::max_entry(0), 0])
                .is_some()
        );
        assert!(
            subalgebra
                .packed_signature(&[PPart::max_entry(0) + 1, 0])
                .is_none()
        );
    }

    /// Cross-check the secondary (d2) computation on a *save-backed* Nassau resolution computed
    /// with the relaxed [`Resolution::compute_through_stem`] against the standard resolution. This
    /// exercises the quasi-inverse save files, which under the relaxed schedule are always written
    /// using the "incomplete information" (`Magic::Fix`) path, since a bidegree is computed while
    /// ignoring the same-degree generators of its target.
    #[test]
    fn test_stem_concurrent_secondary() {
        use std::sync::Arc;

        use algebra::pair_algebra::PairAlgebra;

        use crate::{
            chain_complex::FreeChainComplex, resolution::secondary::SecondaryResolution,
            secondary::SecondaryLift, utils::construct_standard,
        };

        /// Render every non-trivial d2 in `lift` as one line, for comparison across resolutions.
        fn d2_chart<CC>(lift: &SecondaryResolution<CC>) -> String
        where
            CC: FreeChainComplex,
            CC::Algebra: PairAlgebra,
        {
            let underlying = lift.underlying();
            let mut out = String::new();
            // Mirror the guarded iteration in `SecondaryResolution::e3_page`.
            for b in underlying.iter_stem() {
                if b.t() > 0 && underlying.has_computed_bidegree(b + Bidegree::n_s(-1, 2)) {
                    let matrix = lift.homotopy(b.s() + 2).homotopies.hom_k(b.t());
                    if matrix.iter().any(|row| !row.is_empty()) {
                        out.push_str(&format!("d2 {b}: {matrix:?}\n"));
                    }
                }
            }
            out
        }

        let max = Bidegree::n_s(20, 7);

        let dir = tempfile::TempDir::new().unwrap();
        let nassau = crate::utils::construct_nassau("S_2", Some(dir.path().to_owned())).unwrap();
        nassau.compute_through_stem(max);
        let nassau_lift = SecondaryResolution::new(Arc::new(nassau));
        nassau_lift.extend_all();

        let standard = construct_standard::<false, _, _>("S_2", None).unwrap();
        standard.compute_through_stem(max);
        let standard_lift = SecondaryResolution::new(Arc::new(standard));
        standard_lift.extend_all();

        let nassau_chart = d2_chart(&nassau_lift);
        // Both charts are built by the same guarded iteration, so an empty pair would compare
        // equal without having compared any d2 at all.
        assert!(
            !nassau_chart.is_empty(),
            "no d2 differentials were compared"
        );

        assert_eq!(
            nassau_chart,
            d2_chart(&standard_lift),
            "secondary d2 chart differs between Nassau (save-backed, relaxed schedule) and \
             standard"
        );
    }

    #[test]
    fn test_signature_iterator() {
        let subalgebra = MilnorSubalgebra::new(vec![2, 1]);
        assert_eq!(
            subalgebra.iter_signatures(6).collect::<Vec<_>>(),
            vec![
                vec![1, 0],
                vec![2, 0],
                vec![3, 0],
                vec![0, 1],
                vec![1, 1],
                vec![2, 1],
                vec![3, 1],
            ]
        );

        assert_eq!(
            subalgebra.iter_signatures(5).collect::<Vec<_>>(),
            vec![
                vec![1, 0],
                vec![2, 0],
                vec![3, 0],
                vec![0, 1],
                vec![1, 1],
                vec![2, 1],
            ]
        );
        assert_eq!(
            subalgebra.iter_signatures(4).collect::<Vec<_>>(),
            vec![vec![1, 0], vec![2, 0], vec![3, 0], vec![0, 1], vec![1, 1],]
        );
        assert_eq!(
            subalgebra.iter_signatures(3).collect::<Vec<_>>(),
            vec![vec![1, 0], vec![2, 0], vec![3, 0], vec![0, 1],]
        );
        assert_eq!(
            subalgebra.iter_signatures(2).collect::<Vec<_>>(),
            vec![vec![1, 0], vec![2, 0],]
        );
        assert_eq!(
            subalgebra.iter_signatures(1).collect::<Vec<_>>(),
            vec![vec![1, 0],]
        );
        assert_eq!(
            subalgebra.iter_signatures(0).collect::<Vec<_>>(),
            Vec::<Vec<PPartEntry>>::new()
        );
    }

    #[test]
    fn test_signature_iterator_large() {
        let subalgebra = MilnorSubalgebra::new(vec![
            0,
            MilnorSubalgebra::INFINITY,
            MilnorSubalgebra::INFINITY,
            MilnorSubalgebra::INFINITY,
        ]);
        assert_eq!(
            subalgebra.iter_signatures(7).collect::<Vec<_>>(),
            vec![vec![0, 1, 0, 0], vec![0, 2, 0, 0], vec![0, 0, 1, 0],]
        );
    }

    #[test]
    fn test_subalgebra_fmt() {
        let f2 = MilnorSubalgebra::zero_algebra();
        let a2 = MilnorSubalgebra::new(vec![3, 2, 1]);
        let b3321 = MilnorSubalgebra::new(vec![3, 3, 2, 1]);

        assert_eq!(f2.to_string(), "F_2");
        assert_eq!(a2.to_string(), "A(2)");
        assert_eq!(b3321.to_string(), "B(3,3,2,1)");
    }
}
