/// A column echelon form over $\mathbb{F}_2$ of sparse columns, each stored as its sorted row
/// indices.
///
/// The pivot of a column is its largest row index, and no two columns share a pivot. A column is
/// reduced only at its leading entry: entries below the pivot are left as they fall, which keeps
/// columns short. The caller chooses the elimination order through the numbering of the rows and
/// the order of insertion, and both mean something:
///
/// * a row numbered later is preferred as a pivot;
/// * a column is only ever reduced by columns inserted before it.
///
/// With rows and columns numbered by a filtration that the matrix respects, this is the matrix
/// reduction of persistent homology: the pivot of a reduced column is where the cycle it holds
/// first appears, and its position in the insertion order is where that cycle becomes a boundary.
pub struct SparseEchelon {
    /// The column whose pivot is each row, or [`NO_COLUMN`].
    pivot_column: Vec<u32>,
    columns: Vec<Box<[u32]>>,
    entries: usize,
}

/// Marks a row that is not a pivot.
const NO_COLUMN: u32 = u32::MAX;

/// The scratch space of [`SparseEchelon::reduce`]: a dense accumulator, and the range of its
/// words that may be nonzero.
///
/// Adding a sparse column to it costs one word per entry, and the largest entry is found by
/// scanning down from the last one, which never moves up during a reduction. A heap of the
/// entries would cost a comparison chain per entry instead; `ext/MOTIVIC_CTAU.md` has the
/// measurement.
///
/// One workspace serves any number of reductions on echelon forms of at most its number of rows,
/// and leaves no state between them.
pub struct SparseWorkspace {
    bits: Vec<u64>,
    /// Every word from `high` on is zero.
    high: usize,
    /// Every word before `low` is zero.
    low: usize,
    /// The entries of the echelon columns added since [`Self::take_additions`].
    additions: usize,
}

impl SparseWorkspace {
    /// A workspace for echelon forms of at most `rows` rows.
    pub fn new(rows: usize) -> Self {
        Self {
            bits: vec![0; rows.div_ceil(64)],
            high: 0,
            low: usize::MAX,
            additions: 0,
        }
    }

    /// The number of entries of the echelon columns added by reductions since the last call: the
    /// work elimination did, as opposed to the size of what it was given.
    pub fn take_additions(&mut self) -> usize {
        std::mem::take(&mut self.additions)
    }

    /// Grows to hold `rows` rows.
    pub fn reserve(&mut self, rows: usize) {
        if self.bits.len() < rows.div_ceil(64) {
            self.bits.resize(rows.div_ceil(64), 0);
        }
    }

    /// Adds the basis vector of `row`.
    #[inline]
    fn toggle(&mut self, row: u32) {
        let word = row as usize / 64;
        self.bits[word] ^= 1 << (row % 64);
        self.high = self.high.max(word + 1);
        self.low = self.low.min(word);
    }

    /// The largest row set, if any, lowering `high` to just above it.
    fn largest(&mut self) -> Option<u32> {
        while self.high > 0 && self.high > self.low && self.bits[self.high - 1] == 0 {
            self.high -= 1;
        }
        if self.high == 0 || self.high <= self.low {
            return None;
        }
        let word = self.bits[self.high - 1];
        Some(((self.high - 1) * 64 + 63 - word.leading_zeros() as usize) as u32)
    }

    /// Removes every row set and returns them, sorted.
    fn drain(&mut self) -> Vec<u32> {
        let mut rest = Vec::new();
        if self.low < self.high {
            for w in self.low..self.high {
                let mut word = std::mem::take(&mut self.bits[w]);
                while word != 0 {
                    rest.push((w * 64) as u32 + word.trailing_zeros());
                    word &= word - 1;
                }
            }
        }
        self.high = 0;
        self.low = usize::MAX;
        rest
    }
}

impl SparseEchelon {
    /// An empty echelon form on `rows` rows.
    pub fn new(rows: usize) -> Self {
        assert!(rows < NO_COLUMN as usize);
        Self {
            pivot_column: vec![NO_COLUMN; rows],
            columns: Vec::new(),
            entries: 0,
        }
    }

    /// The number of rows.
    pub fn rows(&self) -> usize {
        self.pivot_column.len()
    }

    /// The number of columns, which is the rank.
    pub fn len(&self) -> usize {
        self.columns.len()
    }

    /// Whether there are no columns.
    pub fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }

    /// The number of stored entries over every column.
    pub fn entries(&self) -> usize {
        self.entries
    }

    /// The column with pivot `row`, if any.
    pub fn pivot_column(&self, row: usize) -> Option<usize> {
        let c = self.pivot_column[row];
        (c != NO_COLUMN).then_some(c as usize)
    }

    /// The sorted row indices of column `id`; its pivot is the last.
    pub fn column(&self, id: usize) -> &[u32] {
        &self.columns[id]
    }

    /// Reduces the vector with the given entries (in any order; a repeated row cancels) and
    /// returns what is left, sorted. `used`, if given, receives the columns that were added.
    ///
    /// The result is empty exactly when the vector is in the span of the columns. Otherwise its
    /// last entry is not a pivot, and [`Self::insert`] accepts it.
    pub fn reduce(
        &self,
        ws: &mut SparseWorkspace,
        entries: impl IntoIterator<Item = u32>,
        mut used: Option<&mut Vec<u32>>,
    ) -> Vec<u32> {
        ws.reserve(self.rows());
        for row in entries {
            ws.toggle(row);
        }
        while let Some(row) = ws.largest() {
            let c = self.pivot_column[row as usize];
            if c == NO_COLUMN {
                break;
            }
            if let Some(used) = used.as_deref_mut() {
                used.push(c);
            }
            ws.additions += self.columns[c as usize].len();
            for &r in self.columns[c as usize].iter() {
                ws.toggle(r);
            }
        }
        ws.drain()
    }

    /// The functional on the first `rows` rows that is `value(c)` on each column `c` with its
    /// pivot among them and zero on the rows that are not pivots, by row.
    pub fn solve_transposed(&self, rows: usize, value: impl Fn(usize) -> bool) -> Vec<bool> {
        let mut out = vec![false; rows];
        // The other rows of a column come before its pivot, so they are known when it is reached.
        for (row, &c) in self.pivot_column[..rows].iter().enumerate() {
            if c == NO_COLUMN {
                continue;
            }
            let (_, rest) = self.columns[c as usize].split_last().unwrap();
            let sum = rest.iter().filter(|&&r| out[r as usize]).count();
            out[row] = value(c as usize) ^ (sum % 2 == 1);
        }
        out
    }

    /// Appends a reduced, nonempty column and returns its id.
    ///
    /// # Panics
    ///
    /// If its largest entry is already a pivot.
    pub fn insert(&mut self, column: Vec<u32>) -> usize {
        let pivot = *column.last().expect("a nonzero column") as usize;
        assert_eq!(
            self.pivot_column[pivot], NO_COLUMN,
            "row {pivot} is a pivot"
        );
        let id = self.columns.len();
        self.pivot_column[pivot] = id as u32;
        self.entries += column.len();
        self.columns.push(column.into_boxed_slice());
        id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{matrix::Matrix, prime::TWO};

    /// A deterministic stream of pseudorandom words.
    fn stream(mut x: u64) -> impl FnMut() -> u64 {
        move || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    /// The functional found takes the values asked for and vanishes off the pivots.
    #[test]
    fn transposed_solution_has_its_values() {
        let mut next = stream(11);
        let mut echelon = SparseEchelon::new(200);
        let mut ws = SparseWorkspace::new(200);
        for _ in 0..150 {
            let column = (0..5).map(|_| (next() % 200) as u32);
            let rest = echelon.reduce(&mut ws, column, None);
            if !rest.is_empty() {
                echelon.insert(rest);
            }
        }
        let values: Vec<bool> = (0..echelon.len()).map(|_| next() % 2 == 1).collect();
        for rows in [0, 77, 200] {
            let f = echelon.solve_transposed(rows, |c| values[c]);
            for row in 0..rows {
                match echelon.pivot_column(row) {
                    None => assert!(!f[row]),
                    Some(c) => {
                        let on = echelon.column(c).iter().filter(|&&r| f[r as usize]);
                        assert_eq!(on.count() % 2 == 1, values[c]);
                    }
                }
            }
        }
    }

    /// The rank agrees with dense row reduction, and every column reduces to zero afterwards.
    #[test]
    fn rank_matches_dense() {
        let mut next = stream(7);
        for (rows, cols, weight) in [(40, 60, 3), (200, 150, 4), (300, 300, 2), (64, 64, 20)] {
            let columns: Vec<Vec<u32>> = (0..cols)
                .map(|_| (0..weight).map(|_| (next() % rows as u64) as u32).collect())
                .collect();
            let mut dense = Matrix::new(TWO, cols, rows);
            for (c, column) in columns.iter().enumerate() {
                for &r in column {
                    dense.row_mut(c).add_basis_element(r as usize, 1);
                }
            }
            dense.row_reduce();
            let rank = dense.pivots().iter().filter(|&&p| p >= 0).count();

            let mut echelon = SparseEchelon::new(rows);
            let mut ws = SparseWorkspace::new(rows);
            for column in &columns {
                let rest = echelon.reduce(&mut ws, column.iter().copied(), None);
                if !rest.is_empty() {
                    echelon.insert(rest);
                }
            }
            assert_eq!(echelon.len(), rank);
            for column in &columns {
                let mut used = Vec::new();
                let rest = echelon.reduce(&mut ws, column.iter().copied(), Some(&mut used));
                assert!(rest.is_empty());
                // the columns used add up to the vector
                let mut sum = std::collections::BTreeSet::new();
                for &c in &used {
                    for &r in echelon.column(c as usize) {
                        if !sum.remove(&r) {
                            sum.insert(r);
                        }
                    }
                }
                let mut expected = std::collections::BTreeSet::new();
                for &r in column {
                    if !expected.remove(&r) {
                        expected.insert(r);
                    }
                }
                assert_eq!(sum, expected);
            }
        }
    }
}
