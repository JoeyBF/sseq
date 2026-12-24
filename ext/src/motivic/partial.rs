//! Complexes of free $\mathbb{F}_2[\tau]$-modules with a differential known to finite powers of $\tau$.

use std::{
    fs::{File, read_to_string},
    io::{BufWriter, Write},
    path::Path,
};

use anyhow::Context as _;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::motivic_sphere::{TauClass, TauExt};

/// The homological degree in `caps.csv` of a power that holds for every one of a motivic degree.
const ALL_H: i32 = i32::MIN;

/// A complex of free $\mathbb{F}_2[\tau]$-modules on graded cells, with the differential of each cell
/// known modulo a power of $\tau$ of its own.
pub struct PartialComplex {
    /// The weight of each cell.
    pub weight: Vec<i32>,
    /// The homological degree of each cell.
    pub hdeg: Vec<i32>,
    /// The motivic degree of each cell.
    pub deg: Vec<i32>,
    /// The differential of each cell, as `(y, e)` for $\tau^e y$.
    pub columns: Vec<Vec<(u32, u32)>>,
    /// The power of $\tau$ through which the differential of each cell is known.
    pub known: Vec<u32>,
    /// The power through which every differential is known.
    first: u32,
}

impl PartialComplex {
    /// Cells of the given weights, homological degrees and motivic degrees, whose differentials
    /// are to be known through $\tau^{\mathtt{first}}$.
    pub fn new(weight: Vec<i32>, hdeg: Vec<i32>, deg: Vec<i32>, first: u32) -> Self {
        let n = weight.len();
        Self {
            weight,
            hdeg,
            deg,
            columns: vec![Vec::new(); n],
            known: vec![first; n],
            first,
        }
    }

    /// The number of cells.
    pub fn len(&self) -> usize {
        self.weight.len()
    }

    /// Whether there are no cells.
    pub fn is_empty(&self) -> bool {
        self.weight.is_empty()
    }

    /// Whether `other` has the same cells.
    pub fn same_cells(&self, other: &Self) -> bool {
        self.weight == other.weight && self.hdeg == other.hdeg && self.deg == other.deg
    }

    /// The terms of the differential, as `(y, x, e)` for $\tau^e y$ in that of `x`.
    pub fn terms(&self) -> impl Iterator<Item = (u32, u32, u32)> + '_ {
        (self.columns.iter().zip(0..)).flat_map(|(c, x)| c.iter().map(move |&(y, e)| (y, x, e)))
    }

    /// The power through which every differential out of each `(h, t)` with cells is known.
    pub fn known_by_degree(&self) -> FxHashMap<(i32, i32), u32> {
        let mut least: FxHashMap<(i32, i32), u32> = FxHashMap::default();
        for x in 0..self.len() {
            let l = (least.entry((self.hdeg[x], self.deg[x]))).or_insert(u32::MAX);
            *l = (*l).min(self.known[x]);
        }
        least
    }

    /// Writes `cells.csv` (weight, homological and motivic degree), `delta.csv` (the
    /// [`Self::terms`]), `caps.csv` (`h,t,power`, where [`Self::known_by_degree`] is above the
    /// first power) and `cell_caps.csv` (`cell,power`, where that of a cell is above both).
    pub fn save(&self, dir: &Path) -> anyhow::Result<()> {
        let file = |name| File::create(dir.join(name)).map(BufWriter::new);
        let least = self.known_by_degree();
        let mut f = file("caps.csv")?;
        for ((h, t), c) in least.iter().filter(|x| *x.1 > self.first) {
            writeln!(f, "{h},{t},{c}")?;
        }
        f.flush()?;
        let mut f = file("cell_caps.csv")?;
        for (x, c) in self.known.iter().enumerate() {
            if *c > least[&(self.hdeg[x], self.deg[x])].max(self.first) {
                writeln!(f, "{x},{c}")?;
            }
        }
        f.flush()?;
        let mut f = file("cells.csv")?;
        for x in 0..self.len() {
            writeln!(f, "{},{},{}", self.weight[x], self.hdeg[x], self.deg[x])?;
        }
        f.flush()?;
        let mut f = file("delta.csv")?;
        for (y, x, e) in self.terms() {
            writeln!(f, "{y},{x},{e}")?;
        }
        f.flush()?;
        Ok(())
    }

    /// Reads what [`Self::save`] wrote for a complex known through $\tau^{\mathtt{first}}$. The files
    /// of powers may be missing.
    pub fn load(dir: &Path, first: u32) -> anyhow::Result<Self> {
        fn rows(dir: &Path, name: &str) -> anyhow::Result<Vec<Vec<i32>>> {
            let text = read_to_string(dir.join(name)).with_context(|| name.to_string())?;
            (text.lines())
                .map(|l| {
                    let row = l.split(',').map(str::parse).collect::<Result<_, _>>();
                    row.with_context(|| format!("{name}: {l}"))
                })
                .collect()
        }
        let optional = |name: &str| match dir.join(name).exists() {
            true => rows(dir, name),
            false => Ok(Vec::new()),
        };
        let cells = rows(dir, "cells.csv")?;
        let part = |i: usize| cells.iter().map(|r| r[i]).collect::<Vec<i32>>();
        let mut out = Self::new(part(0), part(1), part(2), first);
        for r in rows(dir, "delta.csv")? {
            out.columns[r[1] as usize].push((r[0] as u32, r[2] as u32));
        }
        let mut caps: FxHashMap<(i32, i32), u32> = FxHashMap::default();
        for r in optional("caps.csv")? {
            match r[..] {
                [h, t, c] => caps.insert((h, t), c as u32),
                [t, c] => caps.insert((ALL_H, t), c as u32),
                _ => anyhow::bail!("caps.csv: {r:?}"),
            };
        }
        for x in 0..out.len() {
            let (h, t) = (out.hdeg[x], out.deg[x]);
            if let Some(&c) = caps.get(&(h, t)).or_else(|| caps.get(&(ALL_H, t))) {
                out.known[x] = c;
            }
        }
        for r in optional("cell_caps.csv")? {
            let known = &mut out.known[r[0] as usize];
            *known = (*known).max(r[1] as u32);
        }
        Ok(out)
    }

    /// The homology in homological degrees at most `max_h`, with each order as far as it is known.
    pub fn homology(&self, max_h: i32) -> TauExt {
        TauExt::from_complex_truncated(
            self.weight.clone(),
            self.hdeg.clone(),
            self.deg.clone(),
            self.terms(),
            max_h,
            &|x| self.known[x as usize],
        )
    }

    /// Raises [`Self::known`] where it can decide the order of a class at one of the stems and
    /// homological degrees `excess`, and returns the cells raised, whose [`Self::columns`] are to
    /// be computed again. None are, if every power that can matter is known.
    ///
    /// Such a class supports a differential or is hit by one beyond the powers known. Both ends are
    /// classes of $(h - 1, t)$ or $(h, t)$ whose cocycles are known to be cocycles only to a power.
    /// Of those next to an excess, the ones known to the least power get one power more, since a
    /// high power costs most and an excess may be settled before it is reached. The cells
    /// raised are all of [`TauClass::touched`], as the power a cocycle is known to is the least of
    /// theirs. A cell of weight $w_c$ enters a class of weight $w$ with $\tau^{w_c - w}$, so it needs
    /// that much less, and none past the powers it can have.
    pub fn refine(&mut self, homology: &TauExt, excess: &[(i32, i32)]) -> Vec<usize> {
        let undecided = |c: &&TauClass| c.order.is_none() && c.known_out != u32::MAX;
        let mut open: FxHashMap<(i32, i32), Vec<&TauClass>> = FxHashMap::default();
        for c in homology.classes.iter().filter(undecided) {
            open.entry((c.h, c.t)).or_default().push(c);
        }
        let mut raised: FxHashSet<usize> = FxHashSet::default();
        for &(n, h) in excess {
            let t = n + h;
            let near = || {
                [h - 1, h]
                    .into_iter()
                    .filter_map(|h| open.get(&(h, t)))
                    .flatten()
            };
            let Some(least) = near().map(|c| c.known_out).min() else {
                continue;
            };
            for c in near().filter(|c| c.known_out == least) {
                for &x in &c.touched {
                    let x = x as usize;
                    let reach = ((self.deg[x] - 2 * self.weight[x]).max(0) / 2) as u32;
                    let need = (least + 1)
                        .saturating_sub((self.weight[x] - c.w) as u32)
                        .min(reach);
                    if need > self.known[x] {
                        self.known[x] = need;
                        raised.insert(x);
                    }
                }
            }
        }
        let mut raised: Vec<usize> = raised.into_iter().collect();
        raised.sort_unstable();
        raised
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cell of weight 0 and two that its differential can hit, with $\tau^2$ and $\tau^3$, known
    /// through $\tau$ to hit neither.
    fn example() -> PartialComplex {
        PartialComplex::new(vec![0, 2, 3], vec![0, 1, 1], vec![6; 3], 1)
    }

    /// Refining asks for the next power that has a target, and an order is found once its power is.
    #[test]
    fn refinement() {
        let mut c = example();
        for power in 2..=3 {
            let homology = c.homology(1);
            assert!(homology.classes.iter().all(|c| c.order.is_none()));
            assert_eq!(c.refine(&homology, &[(5, 1)]), [0]);
            assert_eq!(c.known[0], power);
        }
        c.columns[0].push((2, 3));
        let mut orders: Vec<_> = (c.homology(1).classes.iter())
            .map(|c| (c.w, c.order))
            .collect();
        orders.sort_unstable();
        assert_eq!(orders, [(2, None), (3, Some(3))]);
        assert!(c.refine(&c.homology(1), &[(5, 1)]).is_empty());
    }

    /// What is saved is read back.
    #[test]
    fn round_trip() -> anyhow::Result<()> {
        let dir = tempfile::TempDir::new()?;
        let mut c = example();
        c.columns[0].push((2, 3));
        c.known[0] = 3;
        c.save(dir.path())?;
        let read = PartialComplex::load(dir.path(), 1)?;
        assert!(read.same_cells(&c));
        assert_eq!((read.columns, read.known), (c.columns, c.known));
        Ok(())
    }
}
