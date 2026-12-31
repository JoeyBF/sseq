//! Cochains with a given coboundary.

use fp::{
    matrix::{AugmentedMatrix, Matrix, Subspace},
    prime::TWO,
    vector::FpVector,
};

/// The entries of a coboundary: a basis cochain and what it hits, with repeats cancelling.
pub(super) type Entries = Vec<(usize, usize)>;

/// A cochain with the coboundary asked for, if there is one, and all the cocycles.
pub(super) struct Solution {
    pub(super) cochain: Option<FpVector>,
    pub(super) cocycles: Subspace,
    /// What is left of the coboundary asked for: zero on the pivots of the image, so a normal
    /// form modulo it, linear in what was asked for.
    pub(super) residual: FpVector,
}

/// Solves $\delta c = w$ for $w$ the sum of the basis elements in `want`, where $\delta$ is `entries`
/// from a space of dimension `source` to one of dimension `target`.
pub(super) fn solve(
    (source, target): (usize, usize),
    entries: &Entries,
    want: impl IntoIterator<Item = usize>,
) -> Solution {
    let mut m = AugmentedMatrix::<2>::new(TWO, source, [target, source]);
    for &(i, j) in entries {
        m.row_segment_mut(i, 0, 0).add_basis_element(j, 1);
    }
    let coboundary: Vec<FpVector> = (0..source)
        .map(|i| m.row_segment(i, 0, 0).to_owned())
        .collect();
    m.segment(1, 1).add_identity();
    m.row_reduce();
    let mut left = FpVector::new(TWO, target);
    for j in want {
        left.add_basis_element(j, 1);
    }
    let mut cochain = FpVector::new(TWO, source);
    let inverse = m.compute_quasi_inverse();
    inverse.apply(cochain.as_slice_mut(), 1, left.as_slice());
    // Applied to what is not in the image, a quasi-inverse gives something all the same.
    for (i, _) in cochain.iter_nonzero() {
        left.add(&coboundary[i], 1);
    }
    Solution {
        cochain: left.is_zero().then_some(cochain),
        cocycles: m.compute_kernel(),
        residual: left,
    }
}

/// Representatives of a basis of the span of `cocycles` modulo the image of a coboundary, given as
/// in [`solve`].
pub(super) fn classes(
    cocycles: impl IntoIterator<Item = FpVector>,
    (source, target): (usize, usize),
    entries: &Entries,
) -> Vec<FpVector> {
    let mut image = Matrix::new(TWO, source, target);
    for &(i, j) in entries {
        image.row_mut(i).add_basis_element(j, 1);
    }
    let image = Subspace::from_matrix(image);
    let mut rest: Vec<FpVector> = cocycles.into_iter().collect();
    for z in &mut rest {
        image.reduce(z.as_slice_mut());
    }
    let mut rest = Matrix::from_rows(TWO, rest, target);
    let rank = rest.row_reduce();
    rest.iter().take(rank).map(|z| z.to_owned()).collect()
}
