//! The equations that lifts solve.

/// A factor of a term of an [`Equation`].
pub enum Factor<'l, L: ?Sized> {
    /// The lift the equation is for.
    This,
    /// One known without it.
    Other(&'l L),
}

impl<'l, L: ?Sized> Factor<'l, L> {
    /// The lift this stands for in the equation for `this`.
    pub(super) fn of<'s>(&self, this: &'s L) -> &'s L
    where
        'l: 's,
    {
        match self {
            Self::This => this,
            Self::Other(lift) => lift,
        }
    }

    /// Whether this is the lift the equation is for.
    pub(super) fn is_this(&self) -> bool {
        matches!(self, Self::This)
    }
}

/// An equation $\sum L R = 0$ for a lift $X$, as pairs $(L, R)$ with $L$ applied first.
///
/// The same three are solved over $A_\mathbb{C}$, by [`MotivicLift`](super::MotivicLift), and over its
/// quotient by the $Q_i$, by [`DoubledLift`](super::tensored::doubled::DoubledLift).
pub struct Equation<'l, L: ?Sized>(Vec<(Factor<'l, L>, Factor<'l, L>)>);

impl<'l, L: ?Sized> Equation<'l, L> {
    /// $D D = 0$, for the differential of a resolution.
    pub fn differential() -> Self {
        Self(vec![(Factor::This, Factor::This)])
    }

    /// $\Phi D' + D \Phi = 0$, for a map from a resolution with differential `source` to one with
    /// `target`.
    pub fn map(source: &'l L, target: &'l L) -> Self {
        Self(vec![
            (Factor::This, Factor::Other(target)),
            (Factor::Other(source), Factor::This),
        ])
    }

    /// $H D' + D H + \Phi \Psi = 0$, for a homotopy to zero from `first` followed by `second`.
    pub fn null_homotopy(source: &'l L, target: &'l L, first: &'l L, second: &'l L) -> Self {
        let mut out = Self::map(source, target);
        out.0.push((Factor::Other(first), Factor::Other(second)));
        out
    }

    /// The pairs $(L, R)$.
    pub(super) fn terms(&self) -> impl Iterator<Item = &(Factor<'l, L>, Factor<'l, L>)> {
        self.0.iter()
    }

    /// The differential of the resolution that `this` maps from.
    pub(super) fn source_differential<'s>(&self, this: &'s L) -> &'s L
    where
        'l: 's,
    {
        let mut terms = self.terms();
        let (l, _) = terms.find(|x| x.1.is_this()).expect("in every equation");
        l.of(this)
    }

    /// The differential of the resolution that `this` maps to.
    pub(super) fn target_differential<'s>(&self, this: &'s L) -> &'s L
    where
        'l: 's,
    {
        let mut terms = self.terms();
        let (_, r) = terms.find(|x| x.0.is_this()).expect("in every equation");
        r.of(this)
    }
}

/// For lifts that are series in $\tau$, the $i$ for which $L_i$ and $R_{p-i}$ are known before
/// $X_p$ is where the target has filtration zero.
pub(super) fn known_before<L: ?Sized>(
    p: u32,
    (l, r): &(Factor<'_, L>, Factor<'_, L>),
) -> std::ops::Range<u32> {
    u32::from(r.is_this())..if l.is_this() { p } else { p + 1 }
}
