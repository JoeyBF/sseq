use super::{FqSlice, FqVector, FqVectorBase, Repr};
use crate::{
    field::{Field, element::FieldElement},
    limb::Limb,
};

// Public methods

impl<'a, F: Field> FqSlice<'a, F> {
    pub fn first_nonzero(&self) -> Option<(usize, FieldElement<F>)> {
        self.iter_nonzero().next()
    }

    #[must_use]
    pub fn restrict(self, start: usize, end: usize) -> Self {
        assert!(start <= end && end <= self.len());

        FqSlice::_new(
            self.fq(),
            self.into_limbs(),
            self.start() + start,
            self.start() + end,
        )
    }

    /// Converts a slice to an owned FqVector, starting at entry 0.
    ///
    /// Lanes of a group are independent, so moving the entries down to lane 0 is a funnel shift
    /// of each plane limb by the start's lane offset `r`: output plane `j` of group `g` is the
    /// top `64 - r` lanes of the source's group `g` and the bottom `r` of group `g + 1`. A start
    /// on a group boundary is a plain copy. Either way the last group's lanes past the end are
    /// cleared.
    #[must_use]
    pub fn to_owned(self) -> FqVector<F> {
        let fq = self.fq();
        let mut new = FqVector::new(fq, self.len());
        let n = new.limbs().len();
        if n == 0 {
            return new;
        }
        let (epg, k) = (fq.entries_per_group(), fq.limbs_per_group());
        let r = self.start() % epg;
        let from = self.start() / epg * k;
        let dst = new.limbs_mut();
        if r == 0 {
            dst.copy_from_slice(&self.limbs()[from..from + n]);
        } else {
            let src = &self.limbs()[from..];
            for (i, d) in dst.iter_mut().enumerate() {
                let next = src.get(i + k).copied().unwrap_or(0);
                *d = (src[i] >> r) | (next << (epg - r));
            }
        }
        let tail = self.len() % epg;
        if tail != 0 {
            for limb in &mut dst[n - k..] {
                *limb &= ((1 as Limb) << tail) - 1;
            }
        }
        new
    }
}

impl<'a, R: Repr, F: Field> From<&'a FqVectorBase<R, F>> for FqSlice<'a, F> {
    fn from(v: &'a FqVectorBase<R, F>) -> Self {
        v.as_slice()
    }
}
