//! Experiment: the anti-diagonal batched multiply of `cuda/multiply.cu`, written in CubeCL.
//!
//! The kernel is a line-for-line port of the CUDA walk (same state layout in shared memory, same
//! persistent item counter, same per-warp queue of accepted terms), except that the queue count
//! is a warp-uniform register maintained with plane sums instead of a shared atomic. The host
//! side is the minimum needed to replay batches: one row block, one chunk of arrays per width.

use std::{
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use anyhow::{Context, bail};
use cubecl::__private::Runtime;
use cubecl::prelude::*;

use super::{
    MilnorAlgebra, PPart,
    batch::{BatchOutput, BatchProduct, num_limbs},
};
use crate::algebra::Algebra;

const MAX_LEN: usize = PPart::MAX_LEN;
const QCAP: usize = 64;
const THREADS: usize = 96;
const MIN_WIDTH: usize = 6;

/// Nanoseconds spent between the first launch of a batch and the device finishing it.
pub static KERNEL_NS: AtomicU64 = AtomicU64::new(0);
pub static LAUNCHES: AtomicU64 = AtomicU64::new(0);

#[cube]
pub(super) fn field(t: u64, #[comptime] k: usize) -> u32 {
    ((t >> comptime![PPart::shift(k) as u64]) & comptime![PPart::max_entry(k) as u64]) as u32
}

#[cube]
pub(super) fn seqno(g: &[u32], xi: &[u32], t: u64, width: u32) -> u32 {
    let mut cur_d = 0u32;
    #[unroll]
    for h in 0..MAX_LEN {
        cur_d += field(t, h) * xi[h];
    }
    let mut rank = 0u32;
    #[unroll]
    for k in 1..MAX_LEN {
        let h = comptime![MAX_LEN - k];
        let r = field(t, h);
        if r != 0 {
            let below = cur_d - r * xi[h];
            rank += g[(cur_d * width) as usize + h] - g[(below * width) as usize + h];
            cur_d = below;
        }
    }
    rank
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn emit(
    g: &[u32],
    xi: &[u32],
    out: &mut [Atomic<u32>],
    col_map: &[u32],
    col_map_len: u32,
    use_col_map: u32,
    t: u64,
    out_offset: u32,
    row_base: u32,
    width: u32,
    num_limbs: u32,
    out_len: u32,
) {
    let mut bit = out_offset + seqno(g, xi, t, width);
    let mut ok = true;
    if use_col_map != 0 {
        if bit >= col_map_len {
            ok = false;
        } else {
            let m = col_map[bit as usize];
            if m == 0xffff_ffffu32 {
                ok = false;
            } else {
                bit = m;
            }
        }
    }
    if ok {
        let limb = bit / 32;
        if limb < num_limbs {
            let word = row_base + limb;
            if word < out_len {
                out[word as usize].fetch_xor(1u32 << (bit % 32));
            }
        }
    }
}

#[cube]
fn lo(d: i32, cols: i32) -> i32 {
    let x = d - cols;
    select(x > 1, x, 1)
}

#[cube]
fn hi(d: i32, rows: i32) -> i32 {
    let x = d - 1;
    select(x < rows, x, rows)
}

#[cube(launch_unchecked)]
pub(super) fn zero(out: &mut [u32], len: u32) {
    let i = ABSOLUTE_POS as u32;
    if i < len {
        out[i as usize] = 0;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn multiply_antidiag(
    pp: &[u64],
    term_gei: &[u32],
    term_prod: &[u32],
    prod_r: &[u64],
    prod_row_base: &[u32],
    prod_out_offset: &[u32],
    g: &[u32],
    xi: &[u32],
    out: &mut [Atomic<u32>],
    col_map: &[u32],
    counter: &mut [Atomic<u32>],
    col_map_len: u32,
    use_col_map: u32,
    num_items: u32,
    width: u32,
    num_limbs: u32,
    out_len: u32,
    #[comptime] n: usize,
    #[comptime] nt: usize,
) {
    let cells = comptime![n * (n - 1) / 2];
    let rl0 = comptime![2 * cells];
    let sl0 = comptime![2 * cells + n + 1];
    let mut state = Shared::<[u16]>::new_slice(comptime![(n * (n - 1) + 2 * (n + 1)) * nt]);
    let mut q_t = Shared::<[u64]>::new_slice(comptime![nt / 32 * QCAP]);
    let mut q_rb = Shared::<[u32]>::new_slice(comptime![nt / 32 * QCAP]);
    let mut q_oo = Shared::<[u32]>::new_slice(comptime![nt / 32 * QCAP]);
    let mut tab_sh = Shared::<[u32]>::new_slice(MAX_LEN);
    let mut tab_mk = Shared::<[u32]>::new_slice(MAX_LEN);
    if UNIT_POS == 0 {
        #[unroll]
        for k in 0..MAX_LEN {
            tab_sh[k] = comptime![PPart::shift(k)];
            tab_mk[k] = comptime![PPart::max_entry(k)];
        }
    }
    sync_cube();

    let base = UNIT_POS as usize;
    let lane = UNIT_POS_PLANE;
    let qb = (UNIT_POS / 32) as usize * QCAP;
    let mut cnt = 0u32;

    let mut item = counter[0].fetch_add(1u32);
    let mut live = false;
    let mut back = false;
    let mut d = 0i32;
    let mut i = 0i32;
    let mut max_diag = 0i32;
    let mut rows = 0i32;
    let mut cols = 0i32;
    let mut tally = 0u32;
    let mut t_bits = 0u64;
    let mut row_base = 0u32;
    let mut out_offset = 0u32;

    loop {
        let have = live || item < num_items;
        if !plane_any(have) {
            break;
        }
        let mut queued = false;
        let mut qv = 0u64;
        if !live {
            if have {
                // ---- INIT
                let p = term_prod[item as usize] as usize;
                let rbits = prod_r[p];
                let sbits = pp[term_gei[item as usize] as usize];
                row_base = prod_row_base[p];
                out_offset = prod_out_offset[p];
                item = counter[0].fetch_add(1u32);
                rows = 0;
                cols = 0;
                let mut degree = 0u32;
                #[unroll]
                for k in 0..n {
                    let rv = field(rbits, k);
                    let sv = field(sbits, k);
                    state[base + comptime![(2 * cells + k + 1) * nt]] = rv as u16;
                    state[base + comptime![(2 * cells + n + 1 + k + 1) * nt]] = sv as u16;
                    if rv != 0 {
                        rows = comptime![(k + 1) as i32];
                    }
                    if sv != 0 {
                        cols = comptime![(k + 1) as i32];
                    }
                    degree += (rv + sv) * comptime![(2u32 << k) - 1];
                }
                if rows == 0 || cols == 0 {
                    queued = true;
                    qv = select(rows == 0, sbits, rbits);
                } else {
                    let mut md = rows + cols;
                    if md > comptime![n as i32] {
                        md = comptime![n as i32];
                    }
                    while md > 1 && (1u32 << (md as u32)) - 1 > degree {
                        md -= 1;
                    }
                    max_diag = md;
                    let a = state[base + (rl0 + md as usize) * nt] as u32;
                    let b = state[base + (sl0 + md as usize) * nt] as u32;
                    if (a & b) == 0 {
                        if md == 1 {
                            queued = true;
                            qv = (a | b) as u64;
                        } else {
                            d = md;
                            i = lo(d, cols);
                            tally = a | b;
                            t_bits = 0;
                            back = false;
                            live = true;
                        }
                    }
                }
            }
        } else {
            // ---- STEP
            let j = d - i;
            let c = ((d - 2) * (d - 1) / 2 + i - 1) as usize;
            let vi = base + c * nt;
            let bi = base + (cells + c) * nt;
            let ri = base + (rl0 + i as usize) * nt;
            let si = base + (sl0 + j as usize) * nt;
            let mut adv = false;
            let mut used = 0u32;
            if !back {
                // ENTER: value 0 never overlaps.
                state[bi] = tally as u16;
                state[vi] = 0u16;
                used = tally;
                adv = true;
            } else {
                // BACKTRACK
                let v = state[vi] as u32;
                let mask = state[bi] as u32;
                let next = ((v | mask) + 1) & !mask;
                let inc = next - v;
                let rli = state[ri] as u32;
                let slj = state[si] as u32;
                if (inc << (j as u32)) <= rli && inc <= slj {
                    state[ri] = (rli - (inc << (j as u32))) as u16;
                    state[si] = (slj - inc) as u16;
                    state[vi] = next as u16;
                    used = mask | next;
                    adv = true;
                    back = false;
                } else {
                    state[ri] = (rli + (v << (j as u32))) as u16;
                    state[si] = (slj + v) as u16;
                    if i > lo(d, cols) {
                        i -= 1;
                    } else if d < max_diag {
                        d += 1;
                        i = hi(d, rows);
                    } else {
                        live = false;
                    }
                }
            }
            if adv {
                if i < hi(d, rows) {
                    i += 1;
                    tally = used;
                } else {
                    // Diagonal d is complete: T_d = used, and the slacks of d - 1 are known.
                    let sh = tab_sh[(d - 1) as usize] as u64;
                    let mk = tab_mk[(d - 1) as usize] as u64;
                    t_bits = (t_bits & !(mk << sh)) | ((used as u64) << sh);
                    let a = state[base + (rl0 + (d - 1) as usize) * nt] as u32;
                    let b = state[base + (sl0 + (d - 1) as usize) * nt] as u32;
                    if (a & b) == 0 {
                        if d == 2 {
                            queued = true;
                            qv = t_bits | (a | b) as u64;
                            back = true;
                        } else {
                            d -= 1;
                            i = lo(d, cols);
                            tally = a | b;
                        }
                    } else {
                        back = true;
                    }
                }
            }
        }

        // Queue this trip's terms (at most one per lane), then drain 32 if there are that many.
        let flag = select(queued, 1u32, 0u32);
        let pos = cnt + plane_exclusive_sum(flag);
        if queued {
            q_t[qb + pos as usize] = qv;
            q_rb[qb + pos as usize] = row_base;
            q_oo[qb + pos as usize] = out_offset;
        }
        cnt += plane_sum(flag);
        sync_plane();
        if cnt >= 32 {
            let s = qb + lane as usize;
            emit(
                g,
                xi,
                out,
                col_map,
                col_map_len,
                use_col_map,
                q_t[s],
                q_oo[s],
                q_rb[s],
                width,
                num_limbs,
                out_len,
            );
            let rest = cnt - 32;
            let mv = lane < rest;
            let mut tt = 0u64;
            let mut rb = 0u32;
            let mut oo = 0u32;
            if mv {
                tt = q_t[s + 32];
                rb = q_rb[s + 32];
                oo = q_oo[s + 32];
            }
            sync_plane();
            if mv {
                q_t[s] = tt;
                q_rb[s] = rb;
                q_oo[s] = oo;
            }
            cnt = rest;
            sync_plane();
        }
    }
    sync_plane();
    if lane < cnt {
        let s = qb + lane as usize;
        emit(
            g,
            xi,
            out,
            col_map,
            col_map_len,
            use_col_map,
            q_t[s],
            q_oo[s],
            q_rb[s],
            width,
            num_limbs,
            out_len,
        );
    }
}

pub(super) fn width_for_degree(degree: i32) -> usize {
    let mut n = 0;
    while n < MAX_LEN && (1i64 << (n + 1)) - 1 <= i64::from(degree) {
        n += 1;
    }
    n.max(MIN_WIDTH)
}

pub(super) struct Tables {
    pub(super) degree: i32,
    pub(super) basis_start: Vec<u32>,
    pub(super) pp: cubecl::server::Handle,
    pub(super) pp_len: usize,
    pub(super) g: cubecl::server::Handle,
    pub(super) g_len: usize,
    pub(super) xi: cubecl::server::Handle,
    pub(super) width: u32,
}

pub(super) struct Device {
    pub(super) client: Client,
    pub(super) grid: u32,
    /// The warp width every plane has, or 1 if it is not fixed (or there are no planes).
    pub(super) plane: usize,
    pub(super) max_units_per_cube: u32,
    pub(super) tables: Mutex<Option<Arc<Tables>>>,
}

/// The runtime `CUBE_RUNTIME` names (`cuda`, `vulkan`, `wgpu`, `metal`, `cpu`), or else the first
/// of those compiled in. A wgpu runtime takes its adapter from `CUBECL_WGPU_DEFAULT_DEVICE` (e.g.
/// `IntegratedGpu(0)`), else the best one available.
fn open_client() -> Client {
    let want = std::env::var("CUBE_RUNTIME").ok();
    let wants = |name: &str| want.as_deref().is_none_or(|w| w == name);
    #[cfg(feature = "cubecl-cuda")]
    if wants("cuda") {
        eprintln!("[cube] runtime cuda");
        return cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0));
    }
    #[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-vulkan", feature = "cubecl-metal"))]
    if wants("vulkan") || wants("wgpu") || wants("metal") {
        let device = cubecl::wgpu::WgpuDevice::default();
        let client = cubecl::wgpu::WgpuRuntime::<cubecl::wgpu::AutoCompiler>::client(&device);
        eprintln!("[cube] runtime wgpu: {:?}", client.properties().hardware);
        return client;
    }
    #[cfg(feature = "cubecl-cpu")]
    if wants("cpu") {
        eprintln!("[cube] runtime cpu");
        return cubecl::cpu::CpuRuntime::client(&Default::default());
    }
    panic!("CUBE_RUNTIME={want:?} is not compiled in (features cubecl-cuda/-vulkan/-wgpu/-metal/-cpu)");
}

pub(super) fn device() -> &'static Device {
    static DEVICE: OnceLock<Device> = OnceLock::new();
    DEVICE.get_or_init(|| {
        let client = open_client();
        let sms = client
            .properties()
            .hardware
            .num_streaming_multiprocessors
            .unwrap_or(132);
        let per_sm = std::env::var("CUBE_PER_SM")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2048 / THREADS as u32);
        let hw = &client.properties().hardware;
        let plane = if hw.plane_size_min == hw.plane_size_max {
            hw.plane_size_min as usize
        } else {
            1
        };
        let max_units_per_cube = hw.max_units_per_cube;
        Device {
            grid: sms * per_sm,
            plane,
            max_units_per_cube,
            client,
            tables: Mutex::new(None),
        }
    })
}

impl Device {
    pub(super) fn tables(&self, algebra: &MilnorAlgebra, max_degree: i32) -> anyhow::Result<Arc<Tables>> {
        let mut cur = self.tables.lock().unwrap();
        if let Some(t) = &*cur
            && t.degree >= max_degree
        {
            return Ok(t.clone());
        }
        let seqno = algebra.seqno_tables();
        let degree = seqno.max_degree();
        if degree < max_degree {
            bail!("seqno tables reach {degree}, need {max_degree}");
        }
        let mut basis_start = Vec::new();
        let mut pp = Vec::new();
        for d in 0..=degree {
            basis_start.push(pp.len() as u32);
            pp.extend(algebra.ppart_table(d).iter().map(|p| p.bits()));
        }
        let g: Vec<u32> = seqno
            .g()
            .iter()
            .map(|&v| u32::try_from(v))
            .collect::<Result<_, _>>()?;
        let mut xi: Vec<u32> = seqno.xi().iter().map(|&x| x as u32).collect();
        xi.resize(xi.len().max(MAX_LEN), 0);
        let c = &self.client;
        let t = Arc::new(Tables {
            degree,
            basis_start,
            pp: c.create_from_slice(u64::as_bytes(&pp)),
            pp_len: pp.len(),
            g: c.create_from_slice(u32::as_bytes(&g)),
            g_len: g.len(),
            xi: c.create_from_slice(u32::as_bytes(&xi)),
            width: seqno.width() as u32,
        });
        *cur = Some(t.clone());
        Ok(t)
    }
}

/// [`super::batch::multiply_batch`] on the CubeCL kernel: one row block, one launch per width.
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

    let out = c.empty(len.max(1) * 4);
    unsafe {
        zero::launch_unchecked(
            c,
            CubeCount::Static((len.max(1) as u32).div_ceil(256), 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(out.clone(), len.max(1)),
            len as u32,
        );
    }
    let map = c.create_from_slice(u32::as_bytes(col_map.unwrap_or(&[0])));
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
        let mut term_gei = Vec::new();
        let mut term_prod = Vec::new();
        let mut prod_r = Vec::new();
        let mut prod_row_base = Vec::new();
        let mut prod_out_offset = Vec::new();
        for &i in group {
            let p = &products[i];
            let local = prod_r.len() as u32;
            let base = t.basis_start[p.s_degree as usize];
            term_gei.extend(p.term_indices.iter().map(|&x| base + x as u32));
            term_prod.extend(std::iter::repeat_n(local, p.term_indices.len()));
            prod_r.push(r_bits_of(p));
            prod_row_base.push((p.row * nl) as u32);
            prod_out_offset.push(u32::try_from(p.out_offset).context("column offset")?);
        }
        let num_items = term_gei.len();
        let h_gei = c.create_from_slice(u32::as_bytes(&term_gei));
        let h_prod = c.create_from_slice(u32::as_bytes(&term_prod));
        let h_r = c.create_from_slice(u64::as_bytes(&prod_r));
        let h_rb = c.create_from_slice(u32::as_bytes(&prod_row_base));
        let h_oo = c.create_from_slice(u32::as_bytes(&prod_out_offset));
        let counter = c.create_from_slice(u32::as_bytes(&[0u32]));
        let grid = dev.grid.min((num_items as u32).div_ceil(THREADS as u32));
        first_launch.get_or_insert_with(Instant::now);
        // SAFETY: every array is as long as the kernel indexes it, as in `cuda/multiply.cu`.
        unsafe {
            multiply_antidiag::launch_unchecked(
                c,
                CubeCount::Static(grid, 1, 1),
                CubeDim::new_1d(THREADS as u32),
                BufferArg::from_raw_parts(t.pp.clone(), t.pp_len),
                BufferArg::from_raw_parts(h_gei, num_items),
                BufferArg::from_raw_parts(h_prod, num_items),
                BufferArg::from_raw_parts(h_r, prod_r.len()),
                BufferArg::from_raw_parts(h_rb, prod_r.len()),
                BufferArg::from_raw_parts(h_oo, prod_r.len()),
                BufferArg::from_raw_parts(t.g.clone(), t.g_len),
                BufferArg::from_raw_parts(t.xi.clone(), MAX_LEN),
                BufferArg::from_raw_parts(out.clone(), len.max(1)),
                BufferArg::from_raw_parts(map.clone(), map_len),
                BufferArg::from_raw_parts(counter, 1),
                col_map.map_or(0, |m| m.len() as u32),
                u32::from(col_map.is_some()),
                num_items as u32,
                t.width,
                nl as u32,
                len as u32,
                n,
                THREADS,
            );
        }
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
    }
    if let Some(start) = first_launch {
        cubecl::future::block_on(c.sync()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        KERNEL_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let bytes = c.read_one(out).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let limbs: Vec<u32> = u32::from_bytes(&bytes)[..len].to_vec();
    Ok(BatchOutput::from_blocks(vec![Box::new(limbs)], nl))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::milnor_algebra::batch::cpu_multiply_batch;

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
            let cpu = cpu_multiply_batch(&algebra, num_cols, None, num_rows, &products);
            let dev = multiply_batch(&algebra, num_cols, None, num_rows, &products).unwrap();
            let a: Vec<&[u32]> = cpu.iter_rows().collect();
            let b: Vec<&[u32]> = dev.iter_rows().collect();
            assert_eq!(a, b, "degree {total}");
        }
        assert!(LAUNCHES.load(Ordering::Relaxed) > 0);
    }
}
