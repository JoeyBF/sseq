//! Experiment: the anti-diagonal batched multiply restructured the CubeCL way.
//!
//! Same walk as `cube_backend` (and `cuda/multiply.cu`), organised as types instead of index
//! arithmetic:
//!
//! - the kernel takes four launch structs ([`Tables`], [`Items`], [`Products`], [`Output`])
//!   instead of seventeen positional arguments;
//! - [`Walk`] owns one thread's walk state in shared memory, and its methods are the state
//!   machine: [`Walk::start`] an item, [`Walk::step`] it;
//! - [`WarpQueue`] packs the terms a warp finds this trip into shared memory with a plane prefix
//!   sum, and hands them out 32 at a time;
//! - whether the output goes through a column map is a compile-time flag of [`Output`], so the
//!   unmasked kernel has no column-map code at all.

use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

use anyhow::{Context, bail};
use cubecl::prelude::*;

use super::{
    MilnorAlgebra, PPart,
    batch::{BatchOutput, BatchProduct, num_limbs},
    cube_backend::{device, field, seqno, width_for_degree},
};
use crate::algebra::Algebra;

const MAX_LEN: usize = PPart::MAX_LEN;
const THREADS: usize = 96;

pub static KERNEL_NS: AtomicU64 = AtomicU64::new(0);
pub static LAUNCHES: AtomicU64 = AtomicU64::new(0);

/// Upload `data`. By default the vector is handed over as `Bytes` (no host copy before cubecl's
/// own pinned staging copy); `CUBE_UPLOAD=slice` uses `create_from_slice`, which copies the data
/// twice on the host first.
macro_rules! upload_fn {
    ($name:ident, $t:ty) => {
        fn $name(c: &Client, data: Vec<$t>) -> cubecl::server::Handle {
            if std::env::var("CUBE_UPLOAD").is_ok_and(|v| v == "slice") {
                c.create_from_slice(<$t>::as_bytes(&data))
            } else {
                c.create(cubecl::bytes::Bytes::from_elems(data))
            }
        }
    };
}
upload_fn!(upload, u32);
upload_fn!(upload64, u64);

/// With `PHASES=1`, wait for the device and return the time since `t`, else zero.
fn phase(c: &Client, t: &mut Instant) -> f64 {
    if std::env::var_os("PHASES").is_none() {
        return 0.0;
    }
    cubecl::future::block_on(c.sync()).expect("sync");
    let e = t.elapsed().as_secs_f64();
    *t = Instant::now();
    e
}

/// The Milnor basis and the seqno tables.
#[derive(CubeType, CubeLaunch)]
pub struct Tables {
    /// Every basis element, as its packed p-part.
    pp: Box<[u64]>,
    /// `SeqnoTables::g`, row width `width`, and the degrees of the xi_i.
    g: Box<[u32]>,
    xi: Box<[u32]>,
    width: u32,
}

/// One item per (product, term) pair, handed out by `counter`.
#[derive(CubeType, CubeLaunch)]
pub struct Items {
    /// The term's index into [`Tables::pp`].
    term: Box<[u32]>,
    /// The item's product.
    product: Box<[u32]>,
    counter: Box<[Atomic<u32>]>,
    len: u32,
}

#[derive(CubeType, CubeLaunch)]
pub struct Products {
    /// R, packed.
    r: Box<[u64]>,
    /// The first limb of the product's row, and its column offset.
    row_base: Box<[u32]>,
    out_offset: Box<[u32]>,
}

#[derive(CubeType, CubeLaunch)]
pub struct Output {
    limbs: Box<[Atomic<u32>]>,
    /// From target columns to output columns, `u32::MAX` dropping one. Read only if `masked`.
    col_map: Box<[u32]>,
    col_map_len: u32,
    num_limbs: u32,
    len: u32,
    #[cube(comptime)]
    masked: bool,
}

/// A term found by the walk, and where it goes.
#[derive(CubeType, Clone, Copy)]
pub struct Term {
    t: u64,
    row_base: u32,
    out_offset: u32,
}

#[cube]
impl Output {
    /// XOR the term into its row: `output_bit` in `batch.rs`.
    fn emit(&self, tables: &Tables, term: Term) {
        let mut bit = term.out_offset + seqno(&tables.g, &tables.xi, term.t, tables.width);
        let mut keep = true;
        if comptime![self.masked] {
            if bit >= self.col_map_len {
                keep = false;
            } else {
                let mapped = self.col_map[bit as usize];
                keep = mapped != 0xffff_ffffu32;
                bit = mapped;
            }
        }
        let limb = bit / 32;
        let word = term.row_base + limb;
        if keep && limb < self.num_limbs && word < self.len {
            self.limbs[word as usize].fetch_xor(1u32 << (bit % 32));
        }
    }
}

/// A queue of terms per warp, in shared memory, for a warp of `plane` lanes (a compile-time
/// constant): it holds up to `plane - 1` terms left over plus one per lane, and is drained
/// `plane` at a time. Every method is called by the whole warp.
#[derive(CubeType)]
pub struct WarpQueue {
    t: Shared<[u64]>,
    row_base: Shared<[u32]>,
    out_offset: Shared<[u32]>,
    /// This warp's first slot.
    base: usize,
    /// Terms queued; the same in every lane.
    len: u32,
    #[cube(comptime)]
    plane: usize,
    /// Slots from a ballot and popcounts, else from a plane prefix sum.
    #[cube(comptime)]
    ballot: bool,
}

#[cube]
impl WarpQueue {
    fn new(#[comptime] nt: usize, #[comptime] plane: usize, #[comptime] ballot: bool) -> WarpQueue {
        let cap = comptime![2 * plane];
        WarpQueue {
            t: Shared::<[u64]>::new_slice(comptime![nt / plane * 2 * plane]),
            row_base: Shared::<[u32]>::new_slice(comptime![nt / plane * 2 * plane]),
            out_offset: Shared::<[u32]>::new_slice(comptime![nt / plane * 2 * plane]),
            base: (UNIT_POS as usize / plane) * cap,
            len: 0u32,
            plane,
            ballot,
        }
    }

    /// Queue `term` from the lanes where `found`: each takes the slot after those of the lanes
    /// below it.
    fn push(&mut self, found: bool, term: Term) {
        let mut below = 0u32;
        let mut count = 0u32;
        if comptime![self.ballot] {
            // One vote: each lane's slot is the number of finding lanes below it, counted over
            // the 32-lane words of the ballot that the plane covers.
            let lane = UNIT_POS_PLANE;
            let votes = plane_ballot(found);
            #[unroll]
            for w in 0..comptime![self.plane.div_ceil(32)] {
                let mask = votes.extract(w);
                count += mask.count_ones();
                let lo = comptime![(w * 32) as u32];
                if lane >= lo + 32 {
                    below += mask.count_ones();
                } else if lane > lo {
                    below += (mask & ((1u32 << (lane - lo)) - 1)).count_ones();
                }
            }
        } else {
            let flag = select(found, 1u32, 0u32);
            below = plane_exclusive_sum(flag);
            count = plane_sum(flag);
        }
        let slot = self.base + (self.len + below) as usize;
        if found {
            self.t[slot] = term.t;
            self.row_base[slot] = term.row_base;
            self.out_offset[slot] = term.out_offset;
        }
        self.len += count;
        sync_plane();
    }

    fn get(&self, slot: usize) -> Term {
        Term {
            t: self.t[slot],
            row_base: self.row_base[slot],
            out_offset: self.out_offset[slot],
        }
    }

    /// If a full plane of terms is queued, emit one per lane and move the rest down.
    fn drain_full(&mut self, out: &Output, tables: &Tables) {
        let plane = comptime![self.plane as u32];
        if self.len >= plane {
            let lane = UNIT_POS_PLANE as usize;
            out.emit(tables, self.get(self.base + lane));
            let rest = self.len - plane;
            let moves = (lane as u32) < rest;
            // Read every lane's survivor before any lane overwrites a slot.
            let from = self.base + comptime![self.plane] + lane;
            let mut t = 0u64;
            let mut row_base = 0u32;
            let mut out_offset = 0u32;
            if moves {
                t = self.t[from];
                row_base = self.row_base[from];
                out_offset = self.out_offset[from];
            }
            sync_plane();
            if moves {
                let slot = self.base + lane;
                self.t[slot] = t;
                self.row_base[slot] = row_base;
                self.out_offset[slot] = out_offset;
            }
            self.len = rest;
            sync_plane();
        }
    }

    /// Emit whatever is left.
    fn drain_rest(&self, out: &Output, tables: &Tables) {
        let lane = UNIT_POS_PLANE;
        if lane < self.len {
            out.emit(tables, self.get(self.base + lane as usize));
        }
    }
}

/// What one step of the walk produced: a completed term, or nothing.
#[derive(CubeType, Clone, Copy)]
pub struct Found {
    found: bool,
    t: u64,
}

/// One thread's anti-diagonal walk over the matrices of `P(R) P(S)`.
///
/// Interior cells x_ij (i, j >= 1) are filled one anti-diagonal d = i + j at a time, from
/// `max_diag` down to 2, rows ascending within a diagonal. On reaching diagonal d the slacks
/// x_d0 = rl(d) and x_0d = sl(d) are known: the diagonal starts from their OR, and each cell only
/// takes values disjoint from the bits used so far on its diagonal.
///
/// Shared memory holds, with stride `nt` so a warp's lanes hit consecutive halfwords, per
/// interior cell its value and the bits used on its diagonal before it, and what is left of R's
/// rows and S's columns.
#[derive(CubeType)]
pub struct Walk {
    state: Shared<[u16]>,
    shift: Shared<[u32]>,
    mask: Shared<[u32]>,
    /// This thread's first halfword.
    base: usize,
    #[cube(comptime)]
    n: usize,
    #[cube(comptime)]
    nt: usize,
    /// Whether an item is in progress, and whether it is backtracking (else entering a cell).
    live: bool,
    back: bool,
    rows: i32,
    cols: i32,
    max_diag: i32,
    /// The current cell (i, d - i).
    d: i32,
    i: i32,
    /// Bits used on the current diagonal before the current cell.
    tally: u32,
    /// The term being built, one diagonal at a time.
    t: u64,
}

#[cube]
impl Walk {
    fn new(#[comptime] n: usize, #[comptime] nt: usize) -> Walk {
        let mut shift = Shared::<[u32]>::new_slice(MAX_LEN);
        let mut mask = Shared::<[u32]>::new_slice(MAX_LEN);
        if UNIT_POS == 0 {
            #[unroll]
            for k in 0..MAX_LEN {
                shift[k] = comptime![PPart::shift(k)];
                mask[k] = comptime![PPart::max_entry(k)];
            }
        }
        sync_cube();
        Walk {
            state: Shared::<[u16]>::new_slice(comptime![(n * (n - 1) + 2 * (n + 1)) * nt]),
            shift,
            mask,
            base: UNIT_POS as usize,
            n,
            nt,
            live: false,
            back: false,
            rows: 0i32,
            cols: 0i32,
            max_diag: 0i32,
            d: 0i32,
            i: 0i32,
            tally: 0u32,
            t: 0u64,
        }
    }

    // Where each piece of state lives: cells, then their tallies, then rl(0..=n), sl(0..=n).
    fn cell(&self, d: i32, i: i32) -> usize {
        ((d - 2) * (d - 1) / 2 + i - 1) as usize
    }
    fn val_at(&self, c: usize) -> usize {
        self.base + c * self.nt
    }
    fn bef_at(&self, c: usize) -> usize {
        self.base + (comptime![self.n * (self.n - 1) / 2] + c) * self.nt
    }
    fn rl_at(&self, k: usize) -> usize {
        self.base + (comptime![self.n * (self.n - 1)] + k) * self.nt
    }
    fn sl_at(&self, k: usize) -> usize {
        self.base + (comptime![self.n * (self.n - 1) + self.n + 1] + k) * self.nt
    }
    fn rl(&self, k: i32) -> u32 {
        self.state[self.rl_at(k as usize)] as u32
    }
    fn sl(&self, k: i32) -> u32 {
        self.state[self.sl_at(k as usize)] as u32
    }

    /// First and last interior row on diagonal `d`.
    fn lo(&self, d: i32) -> i32 {
        let x = d - self.cols;
        select(x > 1, x, 1)
    }
    fn hi(&self, d: i32) -> i32 {
        let x = d - 1;
        select(x < self.rows, x, self.rows)
    }

    /// Begin the item `P(R) P(S)`. A product with a single term (R or S is 1, or only the first
    /// diagonal) is found at once; any other starts the walk.
    fn start(&mut self, r: u64, s: u64) -> Found {
        self.rows = 0;
        self.cols = 0;
        let mut degree = 0u32;
        #[unroll]
        for k in 0..self.n {
            let rv = field(r, k);
            let sv = field(s, k);
            let ri = self.rl_at(comptime![k + 1]);
            let si = self.sl_at(comptime![k + 1]);
            self.state[ri] = rv as u16;
            self.state[si] = sv as u16;
            if rv != 0 {
                self.rows = comptime![(k + 1) as i32];
            }
            if sv != 0 {
                self.cols = comptime![(k + 1) as i32];
            }
            degree += (rv + sv) * comptime![(2u32 << k) - 1];
        }
        let mut found = false;
        let mut t = 0u64;
        if self.rows == 0 || self.cols == 0 {
            found = true;
            t = select(self.rows == 0, s, r);
        } else {
            let mut md = self.rows + self.cols;
            if md > comptime![self.n as i32] {
                md = comptime![self.n as i32];
            }
            while md > 1 && (1u32 << (md as u32)) - 1 > degree {
                md -= 1;
            }
            self.max_diag = md;
            let a = self.rl(md);
            let b = self.sl(md);
            if (a & b) == 0 {
                if md == 1 {
                    found = true;
                    t = (a | b) as u64;
                } else {
                    self.d = md;
                    self.i = self.lo(md);
                    self.tally = a | b;
                    self.t = 0u64;
                    self.back = false;
                    self.live = true;
                }
            }
        }
        Found { found, t }
    }

    /// One step: enter the current cell, or try its next value, then advance or backtrack.
    fn step(&mut self) -> Found {
        let mut found = false;
        let mut found_t = 0u64;
        // Copies, not bindings: in cubecl 0.11 `let d = self.d` through `&mut self` binds the field
        // itself (the macro copies only `mut` bindings and owned mutable variables), so the
        // `self.d = ...` below would change `d` too. The arithmetic forces a new value.
        let d = self.d + 0;
        let i = self.i + 0;
        let j = (d - i) as u32;
        let c = self.cell(d, i);
        let vi = self.val_at(c);
        let bi = self.bef_at(c);
        let ri = self.rl_at(i as usize);
        let si = self.sl_at(j as usize);
        let mut used = 0u32;
        let mut advance = false;
        if !self.back {
            // Enter with value 0, which never overlaps.
            self.state[bi] = self.tally as u16;
            self.state[vi] = 0u16;
            used = self.tally;
            advance = true;
        } else {
            // The next value disjoint from the bits before this cell, if it still fits what is
            // left of row i and column j; else give the cell up and step back.
            let v = self.state[vi] as u32;
            let before = self.state[bi] as u32;
            let next = ((v | before) + 1) & !before;
            let inc = next - v;
            let rli = self.state[ri] as u32;
            let slj = self.state[si] as u32;
            if (inc << j) <= rli && inc <= slj {
                self.state[ri] = (rli - (inc << j)) as u16;
                self.state[si] = (slj - inc) as u16;
                self.state[vi] = next as u16;
                used = before | next;
                advance = true;
                self.back = false;
            } else {
                self.state[ri] = (rli + (v << j)) as u16;
                self.state[si] = (slj + v) as u16;
                if i > self.lo(d) {
                    self.i = i - 1;
                } else if d < self.max_diag {
                    self.d = d + 1;
                    self.i = self.hi(d + 1);
                } else {
                    self.live = false;
                }
            }
        }
        if advance {
            if i < self.hi(d) {
                self.i = i + 1;
                self.tally = used;
            } else {
                // Diagonal d is complete: it is T_d, and the slacks of d - 1 are known.
                let sh = self.shift[(d - 1) as usize] as u64;
                let mk = self.mask[(d - 1) as usize] as u64;
                self.t = (self.t & !(mk << sh)) | ((used as u64) << sh);
                let a = self.rl(d - 1);
                let b = self.sl(d - 1);
                if (a & b) != 0 {
                    self.back = true;
                } else if d == 2 {
                    found = true;
                    found_t = self.t | (a | b) as u64;
                    self.back = true;
                } else {
                    self.d = d - 1;
                    self.i = self.lo(d - 1);
                    self.tally = a | b;
                }
            }
        }
        Found { found, t: found_t }
    }
}

/// One launch: items are handed out by `items.counter`, each thread walks one at a time. On a
/// device with warps of `plane > 1` lanes the warp queues its terms and emits them together; with
/// `plane == 1` (the CPU backend, or a device whose warp width is not fixed) each thread emits
/// its own terms and no plane operation is compiled at all.
#[cube(launch_unchecked)]
fn multiply_antidiag(
    tables: &Tables,
    items: &Items,
    products: &Products,
    out: &Output,
    #[comptime] n: usize,
    #[comptime] nt: usize,
    #[comptime] plane: usize,
    #[comptime] ballot: bool,
) {
    let mut walk = Walk::new(n, nt);
    let mut queue = WarpQueue::new(nt, comptime![plane.max(1)], ballot);
    let mut item = items.counter[0].fetch_add(1u32);
    let mut row_base = 0u32;
    let mut out_offset = 0u32;
    loop {
        let has_work = walk.live || item < items.len;
        if comptime![plane > 1] {
            if !plane_any(has_work) {
                break;
            }
        } else if !has_work {
            break;
        }
        let mut found = false;
        let mut t = 0u64;
        if walk.live {
            let f = walk.step();
            found = f.found;
            t = f.t;
        } else if has_work {
            let p = items.product[item as usize] as usize;
            row_base = products.row_base[p];
            out_offset = products.out_offset[p];
            let s = tables.pp[items.term[item as usize] as usize];
            item = items.counter[0].fetch_add(1u32);
            let f = walk.start(products.r[p], s);
            found = f.found;
            t = f.t;
        }
        let term = Term {
            t,
            row_base,
            out_offset,
        };
        if comptime![plane > 1] {
            queue.push(found, term);
            queue.drain_full(out, tables);
        } else if found {
            out.emit(tables, term);
        }
    }
    if comptime![plane > 1] {
        queue.drain_rest(out, tables);
    }
}

/// [`super::batch::multiply_batch`] on the restructured kernel: one row block, one launch per
/// width.
pub fn multiply_batch(
    algebra: &MilnorAlgebra,
    num_cols: usize,
    col_map: Option<&[u32]>,
    num_rows: usize,
    products: &[BatchProduct],
) -> anyhow::Result<BatchOutput> {
    let dev = device();
    let c = &dev.client;
    let nl = num_limbs(num_cols);
    let len = num_rows * nl;
    if len >= u32::MAX as usize {
        bail!("output of {len} limbs is past this experiment's single block");
    }
    let live: Vec<bool> = products
        .iter()
        .map(|p| algebra.dimension(p.r_degree + p.s_degree) > 0 && !p.term_indices.is_empty())
        .collect();
    let max_degree = products
        .iter()
        .zip(&live)
        .filter(|(_, l)| **l)
        .map(|(p, _)| p.r_degree + p.s_degree)
        .max()
        .unwrap_or(0);
    let t = dev.tables(algebra, max_degree)?;

    let (mut t_build, mut t_upload, mut t_kernel) = (0.0, 0.0, 0.0);
    let mut tp = Instant::now();
    let out = upload(c, vec![0u32; len.max(1)]);
    let map = upload(c, col_map.map_or(vec![0], <[u32]>::to_vec));
    t_upload += phase(c, &mut tp);
    let map_len = col_map.map_or(1, <[u32]>::len);

    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); MAX_LEN + 1];
    for (i, p) in products.iter().enumerate().filter(|(i, _)| live[*i]) {
        groups[width_for_degree(p.r_degree + p.s_degree)].push(i);
    }
    let mut last: Option<((i32, usize), u64)> = None;
    let mut r_bits_of = |p: &BatchProduct| {
        let key = (p.r_degree, p.r_idx);
        let bits = match last {
            Some((k, b)) if k == key => b,
            _ => algebra.basis_element_from_index(key.0, key.1).p_part.bits(),
        };
        last = Some((key, bits));
        bits
    };

    let mut first_launch: Option<Instant> = None;
    for (n, group) in groups.iter().enumerate() {
        if group.is_empty() {
            continue;
        }
        let mut term = Vec::new();
        let mut product = Vec::new();
        let mut r = Vec::new();
        let mut row_base = Vec::new();
        let mut out_offset = Vec::new();
        for &i in group {
            let p = &products[i];
            let local = r.len() as u32;
            let base = t.basis_start[p.s_degree as usize];
            term.extend(p.term_indices.iter().map(|&x| base + x as u32));
            product.extend(std::iter::repeat_n(local, p.term_indices.len()));
            r.push(r_bits_of(p));
            row_base.push((p.row * nl) as u32);
            out_offset.push(u32::try_from(p.out_offset).context("column offset")?);
        }
        let num_items = term.len();
        let num_products = r.len();
        t_build += phase(c, &mut tp);
        let h_term = upload(c, term);
        let h_product = upload(c, product);
        let h_counter = upload(c, vec![0u32]);
        let h_r = upload64(c, r);
        let h_row_base = upload(c, row_base);
        let h_out_offset = upload(c, out_offset);
        t_upload += phase(c, &mut tp);
        let arg = |h: cubecl::server::Handle, len: usize| unsafe { BufferArg::from_raw_parts(h, len) };
        let tables = TablesLaunch::new(
            arg(t.pp.clone(), t.pp_len),
            arg(t.g.clone(), t.g_len),
            arg(t.xi.clone(), MAX_LEN),
            t.width,
        );
        let items = ItemsLaunch::new(
            arg(h_term, num_items),
            arg(h_product, num_items),
            arg(h_counter, 1),
            num_items as u32,
        );
        let prods = ProductsLaunch::new(
            arg(h_r, num_products),
            arg(h_row_base, num_products),
            arg(h_out_offset, num_products),
        );
        let output = OutputLaunch::new(
            arg(out.clone(), len.max(1)),
            arg(map.clone(), map_len),
            col_map.map_or(0, |m| m.len() as u32),
            nl as u32,
            len as u32,
            col_map.is_some(),
        );
        // Whole warps per block; on a device without fixed warps, as many units as a cube allows.
        let plane = dev.plane;
        // `CUBE_THREADS` overrides the block size, e.g. for a device with less shared memory.
        let threads = std::env::var("CUBE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(THREADS);
        let nt = if plane > 1 {
            threads.next_multiple_of(plane)
        } else {
            threads.min(dev.max_units_per_cube as usize)
        };
        let grid = std::env::var("CUBE_GRID_PER_SM").ok().and_then(|v| v.parse::<u32>().ok())
            .map_or(dev.grid, |g| g * dev.grid / 21)
            .min((num_items as u32).div_ceil(nt as u32));
        let per_launch = std::env::var_os("PER_LAUNCH").is_some();
        if per_launch && std::env::var_os("PER_LAUNCH_NO_PRESYNC").is_none() {
            cubecl::future::block_on(c.sync()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        }
        let t_launch = Instant::now();
        first_launch.get_or_insert_with(Instant::now);
        // SAFETY: every array is as long as the kernel indexes it, as in `cuda/multiply.cu`.
        unsafe {
            multiply_antidiag::launch_unchecked(
                c,
                CubeCount::Static(grid, 1, 1),
                CubeDim::new_1d(nt as u32),
                tables,
                items,
                prods,
                output,
                n,
                nt,
                plane,
                std::env::var("CUBE_QUEUE").map_or(true, |v| v != "scan"),
            );
        }
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
        t_kernel += phase(c, &mut tp);
        if per_launch {
            cubecl::future::block_on(c.sync()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
            eprintln!("[per_launch] cube width {n} items {num_items} grid {grid} {:.4}s", t_launch.elapsed().as_secs_f64());
        }
    }
    if let Some(start) = first_launch {
        cubecl::future::block_on(c.sync()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        KERNEL_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let bytes = c.read_one(out).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let limbs: Vec<u32> = u32::from_bytes(&bytes)[..len].to_vec();
    if std::env::var_os("PHASES").is_some() {
        eprintln!(
            "[phases] cube build {t_build:.3}s upload {t_upload:.3}s kernel {t_kernel:.3}s readback {:.3}s",
            tp.elapsed().as_secs_f64()
        );
    }
    Ok(BatchOutput::from_blocks(vec![Box::new(limbs)], nl))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::milnor_algebra::batch::cpu_multiply_batch;

    /// Random batches against the CPU, plain and through a column map.
    #[test]
    fn matches_the_cpu_on_random_batches() {
        let algebra = MilnorAlgebra::new(fp::prime::TWO, false);
        let top = 140;
        algebra.compute_basis(top);
        algebra.compute_seqno_tables(top);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut rand = |m: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % m as u64) as usize
        };
        for trial in 0..6 {
            let total = 40 + 20 * trial as i32;
            let num_cols = algebra.dimension(total);
            let num_rows = 50;
            let mut products = Vec::new();
            for row in 0..num_rows {
                for _ in 0..3 {
                    let r_degree = 1 + rand((total - 1) as usize) as i32;
                    let s_degree = total - r_degree;
                    let rd = algebra.dimension(r_degree);
                    let sd = algebra.dimension(s_degree);
                    if rd == 0 || sd == 0 {
                        continue;
                    }
                    let terms: Arc<[usize]> = (0..1 + rand(sd)).map(|_| rand(sd)).collect();
                    products.push(BatchProduct {
                        r_degree,
                        r_idx: rand(rd),
                        s_degree,
                        term_indices: terms,
                        row,
                        out_offset: 0,
                    });
                }
            }
            // Every third column, the rest dropped.
            let kept = num_cols.div_ceil(3);
            let map: Vec<u32> = (0..num_cols)
                .map(|j| if j % 3 == 0 { (j / 3) as u32 } else { u32::MAX })
                .collect();
            for (cols, map) in [(num_cols, None), (kept, Some(&map[..]))] {
                let cpu = cpu_multiply_batch(&algebra, cols, map, num_rows, &products);
                let dev = multiply_batch(&algebra, cols, map, num_rows, &products).unwrap();
                let a: Vec<&[u32]> = cpu.iter_rows().collect();
                let b: Vec<&[u32]> = dev.iter_rows().collect();
                assert_eq!(a, b, "degree {total}, masked {}", map.is_some());
            }
        }
        assert!(LAUNCHES.load(Ordering::Relaxed) > 0);
    }

    /// Single products of small degree, one at a time: the first that disagrees with the CPU.
    #[test]
    fn first_wrong_single_product() {
        let algebra = MilnorAlgebra::new(fp::prime::TWO, false);
        algebra.compute_basis(40);
        algebra.compute_seqno_tables(40);
        for total in 2..=40 {
            let cols = algebra.dimension(total);
            for r_degree in 1..total {
                let s_degree = total - r_degree;
                for r_idx in 0..algebra.dimension(r_degree) {
                    for s_idx in 0..algebra.dimension(s_degree) {
                        let products = [BatchProduct {
                            r_degree,
                            r_idx,
                            s_degree,
                            term_indices: Arc::from(vec![s_idx]),
                            row: 0,
                            out_offset: 0,
                        }];
                        let cpu = cpu_multiply_batch(&algebra, cols, None, 1, &products);
                        let dev = multiply_batch(&algebra, cols, None, 1, &products).unwrap();
                        let a: Vec<&[u32]> = cpu.iter_rows().collect();
                        let b: Vec<&[u32]> = dev.iter_rows().collect();
                        if a != b {
                            let r = algebra.basis_element_from_index(r_degree, r_idx);
                            let s = algebra.basis_element_from_index(s_degree, s_idx);
                            panic!("{r:?} * {s:?}: cpu {a:?} device {b:?}");
                        }
                    }
                }
            }
        }
    }

}
