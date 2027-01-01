//! Maps of the resolution on cells with every $Q_i$ set to zero, solved over the classical algebra.

use std::sync::Arc;

use fp::vector::FpVector;
use maybe_rayon::prelude::*;
use rustc_hash::FxHashMap;

use super::{
    doubled::{Context, DoubledLift, Elt, Sum, Values, collect},
    start::{NoSolution, Reduction},
    theta::Thetas,
};
use crate::{
    algebraic_novikov::{QMono, qmono_len},
    koszul_lift::gen_degree,
    motivic::{cochain, equation::Equation},
    tau_lift::{Backbone, Gen},
};

/// The map $\Phi = \sum \tau^p \Phi_p$ from $\Gamma \otimes P_\bullet$ to itself that a cocycle
/// on cells $x \otimes \gamma_K$ gives.
///
/// Let $m$ be the largest $|K|$, and $x$ be in $P_s$ for those with it. Then $\Phi$ is a differential
/// operator of order $m$ on $\Gamma$, and
/// $$\Phi_p \colon \Gamma_l \otimes P_a \to \Gamma_{l + 2p - m} \otimes P_{a - 2p - s}.$$
/// For $m = 0$, a classical cocycle, it is linear over $\Gamma$. For $h_0$, on
/// $1 \otimes \gamma_0$, it is the derivation $\partial_0$ and terms linear over $\Gamma$.
pub struct CellMap<'a, B> {
    thetas: &'a Thetas<'a, B>,
    cocycle: Vec<Gen>,
    /// $m$.
    order: u32,
    /// The filtration $s$ and the degree of the cocycle.
    shift: (i32, i32),
    values: Values,
    /// The largest $p$ wanted.
    max_p: u32,
}

impl<'a, B: Backbone + Sync> CellMap<'a, B> {
    /// The map for the sum of the duals of the cells in `cocycle`, all in one bidegree, on
    /// $\Gamma \otimes P_a$ for $a$ through `max_s`.
    pub fn new(thetas: &'a Thetas<'a, B>, cocycle: Vec<Gen>, max_s: i32) -> Self {
        let top = cocycle.iter().max_by_key(|g| qmono_len(&g.2));
        let top = top.expect("a nonzero cocycle");
        let max_p = (max_s - top.0).max(0) as u32 / 2;
        Self {
            thetas,
            order: qmono_len(&top.2),
            shift: (top.0, gen_degree(top)),
            cocycle,
            values: Values::default(),
            max_p,
        }
    }

    /// The methods of a [`DoubledLift`].
    pub fn lift(&self) -> &(dyn DoubledLift<B> + '_) {
        self
    }

    /// Solves for the starting values, on cells of degree at most `max_t`. Everything keeps the degree,
    /// so that this is all that the values up to there need.
    ///
    /// Each $\Phi_p$ is found given those before, and is determined only up to a cocycle. For $m \leq 1$
    /// every choice has been seen to extend and to give the same products (`choices_agree`). For
    /// $m \geq 2$ some do not extend and some give other products, those of a map over the quotient that
    /// is not one of comodules over $\Gamma \otimes P$, and nothing here tells them apart.
    ///
    /// # Errors
    ///
    /// If there is no solution.
    pub fn prepare(&self, max_t: i32) -> Result<(), NoSolution> {
        self.prepare_with(max_t, |_, _| false).map(|_| ())
    }

    /// [`Self::prepare`] with the starting values of $\Phi_p$ on the cells of $P_{2p+s}$ through
    /// stem `max_n`, as [`Thetas`] solves its own: what a map read on the cells of stem at most
    /// `max_n` needs.
    ///
    /// # Errors
    ///
    /// If there is no solution.
    pub fn prepare_through_stem(&self, max_n: i32) -> Result<(), NoSolution> {
        self.prepare_through_stem_with(max_n, |_, _| false)
            .1
            .map_or(Ok(()), Err)
    }

    /// [`Self::prepare`] through the degree a map read on cells of degree at most `top` needs:
    /// $\Phi_p$ raises the degree by $2p$, and the obstruction to each $\Phi_p$ reads the earlier
    /// ones in the degrees it is solved in, so every power is solved through that of the last.
    ///
    /// # Errors
    ///
    /// If there is no solution.
    pub fn prepare_through_degree(&self, top: i32) -> Result<(), NoSolution> {
        self.prepare(top + 2 * self.max_p as i32)
    }

    /// [`Self::prepare_through_stem`], adding to $\Phi_p$ the class $i$ if `choose(p, i)`: how
    /// many classes there are for each $p$ solved, and the failure if one has no solution.
    pub fn prepare_through_stem_with(
        &self,
        max_n: i32,
        choose: impl Fn(u32, usize) -> bool,
    ) -> (Vec<(u32, usize)>, Option<NoSolution>) {
        let mut counts = Vec::new();
        for p in u32::from(self.order == 0)..=self.max_p {
            match self
                .lift()
                .find_start(p, self.through(p, max_n), |i| choose(p, i))
            {
                Ok(found) => counts.push((p, found.classes)),
                Err(e) => return (counts, Some(e)),
            }
        }
        (counts, None)
    }

    /// The degree through which $\Phi_p$ is solved for to be read through stem `max_n`, as
    /// [`Thetas`] solves its own.
    fn through(&self, p: u32, max_n: i32) -> i32 {
        2 * ((max_n + self.shift.0 + 2 * p as i32 + 1) / 2)
    }

    /// The first power solved for: zero for a map of order one, where $\Phi_0$ is not the given
    /// unit alone.
    fn first_power(&self) -> u32 {
        u32::from(self.order == 0)
    }

    /// Solves for the default $\Phi_p$ through stem `max_n` again.
    fn solve_power(&self, p: u32, max_n: i32) -> Result<(), NoSolution> {
        self.values.forget(p);
        self.lift()
            .find_start(p, self.through(p, max_n), |_| false)?;
        Ok(())
    }

    /// What is left of the obstruction to $\Phi_p$ modulo coboundaries.
    fn residual(&self, p: u32, reduction: &Reduction) -> FpVector {
        self.values.forget(p);
        self.lift().residual(p, reduction)
    }

    /// [`Self::prepare`], adding to $\Phi_p$ the class $i$ if `choose(p, i)`. Returns how many there
    /// are for each $p$.
    fn prepare_with(
        &self,
        max_t: i32,
        choose: impl Fn(u32, usize) -> bool,
    ) -> Result<Vec<(u32, usize)>, NoSolution> {
        (u32::from(self.order == 0)..=self.max_p)
            .map(|p| {
                let found = self.lift().find_start(p, max_t, |i| choose(p, i))?;
                Ok((p, found.classes))
            })
            .collect()
    }
}

/// How [`choose_thetas`] went at one power.
#[derive(Debug)]
pub struct Chosen {
    pub p: u32,
    /// The number of classes $\theta_p$ can be changed by.
    pub classes: usize,
    /// Those added to the default.
    pub toggled: Vec<usize>,
    /// The maps solved for at this power, and those with no $\Phi_p$ for the $\theta_p$ chosen.
    pub solved: usize,
    pub failed: Vec<usize>,
    /// The maps obstructed and left out of the constraints, the system having no solution with them.
    pub dropped: Vec<usize>,
}

/// Chooses each $\theta_p$, $p$ at most `max_p`, so that the maps extend through stem `max_n`, and
/// solves for those maps through it; a map left with no solution is dropped from the
/// constraints above. Not to be called from several threads at once, nor once anything has read
/// a $\theta_p$ with $p \leq$ `max_p`.
///
/// Given every value below $p$, the obstruction to $\Phi_p$ is affine in $\theta_p$, as $\theta_p$
/// enters the part at $\tau^p$ of $D \Phi = \Phi D$ only through $\theta_p \Phi_0$ and
/// $\Phi_0 \theta_p$. So the classes added to the default solve a linear system, the reductions of
/// the obstructions modulo coboundaries being linear. The constraints are the maps the default
/// obstructs, then those the solution so far obstructs, until it obstructs no other; they are
/// taken in order, each kept if the system stays solvable with it, and the solution is the one the
/// quasi-inverse gives, so that the choice is determined by the order of the maps alone.
pub fn choose_thetas<B: Backbone + Sync>(
    thetas: &Thetas<'_, B>,
    maps: &[CellMap<'_, B>],
    max_p: u32,
    max_n: i32,
) -> Vec<Chosen> {
    let mut alive: Vec<bool> = maps
        .into_maybe_par_iter()
        .map(|m| m.first_power() > 0 || m.solve_power(0, max_n).is_ok())
        .collect();
    let mut out = Vec::new();
    for p in 1..=max_p {
        let found = thetas.prepare_power(p, |_| false);
        let classes = found
            .unwrap_or_else(|_| panic!("theta_{p} has no solution"))
            .classes;
        let active: Vec<usize> = (0..maps.len())
            .filter(|&i| alive[i] && maps[i].max_p >= p)
            .collect();
        let reductions: Vec<Reduction> = (active.as_slice().into_maybe_par_iter())
            .map(|&i| maps[i].lift().reduction(p, maps[i].through(p, max_n)))
            .collect();
        let residual = |j: usize| maps[active[j]].residual(p, &reductions[j]);
        let base: Vec<FpVector> = (0..active.len())
            .into_maybe_par_iter()
            .map(residual)
            .collect();
        // The maps constrained, those obstructed by the default or by a choice tried, and the
        // change in their residuals by each class.
        // THETA_FREEDOM=1: every map a constraint, and the dimension of the solutions reported;
        // THETA_SHIFT=<seed> moves the solution by the kernel vectors the bits of the seed pick.
        let freedom = std::env::var("THETA_FREEDOM").is_ok();
        let shift: u64 = std::env::var("THETA_SHIFT").map_or(0, |v| v.parse().expect("a seed"));
        let mut constrained: Vec<usize> = (0..active.len())
            .filter(|&j| freedom || !base[j].is_zero())
            .collect();
        let mut changes: FxHashMap<usize, Vec<FpVector>> = FxHashMap::default();
        let mut toggled = Vec::new();
        let mut dropped = Vec::new();
        while classes > 0 && !constrained.is_empty() {
            let new: Vec<usize> = (constrained.iter().copied())
                .filter(|j| !changes.contains_key(j))
                .collect();
            for k in (0..classes).filter(|_| !new.is_empty()) {
                thetas
                    .prepare_power(p, |i| i == k)
                    .expect("a class keeps a solution");
                let rs: Vec<FpVector> = new
                    .as_slice()
                    .into_maybe_par_iter()
                    .map(|&j| residual(j))
                    .collect();
                for (&j, mut r) in new.iter().zip(rs) {
                    r.add(&base[j], 1);
                    changes.entry(j).or_default().push(r);
                }
            }
            let solve_full = |kept: &[usize]| -> cochain::Solution {
                let mut entries = Vec::new();
                let mut want = Vec::new();
                let mut offset = 0;
                for &j in kept {
                    for (k, change) in changes[&j].iter().enumerate() {
                        entries.extend(change.iter_nonzero().map(|(c, _)| (k, offset + c)));
                    }
                    want.extend(base[j].iter_nonzero().map(|(c, _)| offset + c));
                    offset += base[j].len();
                }
                cochain::solve((classes, offset), &entries, want)
            };
            let solve = |kept: &[usize]| solve_full(kept).cochain;
            let mut kept: Vec<usize> = Vec::new();
            dropped.clear();
            for &j in &constrained {
                kept.push(j);
                if solve(&kept).is_none() {
                    kept.pop();
                    dropped.push(active[j]);
                }
            }
            let mut c = solve(&kept).expect("the constraints kept are solvable");
            if freedom {
                let kernel = solve_full(&kept).cocycles;
                eprintln!(
                    "  p {p}: {classes} classes, solutions of dimension {}",
                    kernel.dimension()
                );
                for (i, z) in kernel.basis().enumerate() {
                    if (shift >> ((i + 7 * p as usize) % 64)) & 1 == 1 {
                        c.add(&z.to_owned(), 1);
                    }
                }
            }
            toggled = c.iter_nonzero().map(|(k, _)| k).collect();
            thetas
                .prepare_power(p, |i| toggled.contains(&i))
                .expect("the classes chosen keep a solution");
            let broken: Vec<usize> = (0..active.len())
                .into_maybe_par_iter()
                .filter(|j| !constrained.contains(j))
                .filter(|&j| !residual(j).is_zero())
                .collect();
            if broken.is_empty() {
                break;
            }
            constrained.extend(broken);
            constrained.sort_unstable();
        }
        thetas
            .prepare_power(p, |i| toggled.contains(&i))
            .expect("the classes chosen keep a solution");
        let failed: Vec<usize> = (active.as_slice().into_maybe_par_iter())
            .copied()
            .filter(|&i| maps[i].solve_power(p, max_n).is_err())
            .collect();
        for &i in &failed {
            alive[i] = false;
        }
        out.push(Chosen {
            p,
            classes,
            toggled,
            solved: active.len(),
            failed,
            dropped,
        });
    }
    out
}

impl<B: Backbone + Sync> DoubledLift<B> for CellMap<'_, B> {
    fn context(&self) -> &Context<'_, B> {
        self.thetas.context()
    }

    fn values(&self) -> &Values {
        &self.values
    }

    fn shift(&self) -> (i32, i32) {
        self.shift
    }

    fn order(&self) -> u32 {
        self.order
    }

    fn equation(&self) -> Equation<'_, dyn DoubledLift<B> + '_> {
        let theta = self.thetas.lift();
        Equation::map(theta, theta)
    }

    /// The unit on the cells of the cocycle, the only ones taken to $\Gamma_0 \otimes P_0$.
    fn given(&self, p: u32, g: Gen) -> Option<Arc<Elt>> {
        let known = g.0 == self.shift.0 + 2 * p as i32 && self.lift().length(p, &g) == 0;
        known.then(|| {
            let mut out = Sum::default();
            if self.cocycle.contains(&g) {
                (self.context()).add(&mut out, (0, (0, 0), QMono::default()), 0);
            }
            Arc::new(collect(out))
        })
    }
}

#[cfg(test)]
mod tests {
    use algebra::{MilnorAlgebra, MotivicMilnorAlgebra};
    use fp::prime::TWO;
    use sseq::coordinates::Bidegree;

    use super::*;
    use crate::{
        koszul_lift::D1Source,
        motivic::{
            Class, ClassMap, Cocycle, Cohomology, Differential, MotivicLift,
            tensored::{
                QuickMap, Shortcut, Tensored,
                theta::tests::{SmallResolution, resolve},
            },
        },
        tau_lift::Resolved,
    };

    /// For classes on cells with $|K| \leq 1$, the products are those found over all of
    /// $A_\mathbb{C}$, whichever solutions are chosen for the starting values.
    #[test]
    fn choices_agree() {
        const MARGIN: i32 = 12;
        let (max_n, max_s) = (18, 9);
        let max = Bidegree::s_t(max_s + 1, max_n + max_s + 1);
        let engine = MotivicMilnorAlgebra::new();
        let range = Tensored::<Resolved<'_, SmallResolution>>::classical_range(max, MARGIN);
        let classical = resolve(MilnorAlgebra::new(TWO, false), range.s(), range.t());
        let bb = Resolved(&classical);
        let source = D1Source::new(&bb, max.s(), 2 * range.t());
        let cells = Tensored::new(&engine, &source, &bb, max).with_thetas(&bb, MARGIN);
        let d = Differential::new(&cells);
        let ext = Cohomology::new(&d);
        // By the order of the class.
        let (mut choices, mut nonzero) = ([0; 2], [0; 2]);
        let classes = || ext.classes.values().flatten();
        for x in classes().filter(|x| x.order != Some(0) && x.b.n() <= max_n && x.b.s() > 0) {
            let cocycle: Vec<Gen> = x.cocycle.iter().map(|&g| cells.cell(g)).collect();
            let order = cocycle.iter().map(|g| qmono_len(&g.2)).max().unwrap() as usize;
            if order > 1 {
                continue;
            }
            let ys: Vec<&Class> = classes()
                .filter(|y| {
                    let b = x.b + y.b;
                    b.n() <= max_n && b.s() <= max_s && b.t() <= max.t()
                })
                .collect();
            let general = ClassMap::new(&d, &d, x.clone()).without_shortcut();
            let expected: Vec<_> = (ys.iter())
                .map(|y| ext.classify(&general.product(y)))
                .collect();
            nonzero[order] += expected.iter().filter(|v| !v.is_empty()).count();
            let weight = cocycle.iter().map(crate::koszul_lift::gen_weight).min();
            let tau = (weight.unwrap() - x.weight) as u32;
            let check = |choice: Option<(u32, usize)>| {
                let map = CellMap::new(cells.thetas.as_ref().unwrap(), cocycle.clone(), max.s());
                let free = map.prepare_with(max.t(), |p, i| choice == Some((p, i)));
                let free = free.unwrap_or_else(|e| panic!("{x:?}, {choice:?}: {e:?}"));
                let resolution = &cells;
                let map = QuickMap {
                    resolution,
                    map,
                    tau,
                };
                for (y, expected) in ys.iter().zip(&expected) {
                    let b = x.b + y.b;
                    let product = Cocycle {
                        b,
                        weight: x.weight + y.weight,
                        gens: <dyn MotivicLift>::pull_back(
                            |g| map.constants(g),
                            &cells,
                            b,
                            &y.cocycle,
                        ),
                    };
                    assert_eq!(&ext.classify(&product), expected, "{x:?} {y:?} {choice:?}");
                }
                free
            };
            for (p, n) in check(None) {
                for i in 0..n {
                    check(Some((p, i)));
                    choices[order] += 1;
                }
            }
        }
        assert!(
            choices.iter().chain(&nonzero).all(|&n| n > 10),
            "vacuous: {choices:?} {nonzero:?}"
        );
    }
}
