//! Replay batches captured by the production lineage (`NASSAU_CAPTURE_PRODUCTS`) through
//! `multiply_batch`, timing whole calls and printing the production digest (FNV-1a over the
//! row-major u32 limbs, plus the population count). Not part of the PR.
//!
//! replay_bench <batch>... ; REPS (default 5).

use std::{io::Read, sync::Arc, time::Instant};

use algebra::{
    Algebra, MilnorAlgebra,
    milnor_algebra::batch::{BatchOutput, BatchProduct, gpu_failures, gpu_launches, multiply_batch},
};
use fp::prime::TWO;

type Batch = (usize, usize, Option<Vec<u32>>, Vec<BatchProduct>);

fn load(path: &str) -> Batch {
    let mut r = std::io::BufReader::with_capacity(1 << 22, std::fs::File::open(path).unwrap());
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).unwrap();
    let rd = |r: &mut std::io::BufReader<std::fs::File>| {
        let mut b = [0u8; 8];
        r.read_exact(&mut b).unwrap();
        u64::from_le_bytes(b)
    };
    let rows = rd(&mut r) as usize;
    let cols = rd(&mut r) as usize;
    let has_map = rd(&mut r) == 1;
    let map_len = rd(&mut r) as usize;
    let map = has_map.then(|| {
        let mut bytes = vec![0u8; map_len * 4];
        r.read_exact(&mut bytes).unwrap();
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    });
    let n = rd(&mut r) as usize;
    let mut products = Vec::with_capacity(n);
    let mut bytes = Vec::new();
    for _ in 0..n {
        let r_degree = rd(&mut r) as i64 as i32;
        let s_degree = rd(&mut r) as i64 as i32;
        let r_idx = rd(&mut r) as usize;
        let row = rd(&mut r) as usize;
        let out_offset = rd(&mut r) as usize;
        let nt = rd(&mut r) as usize;
        bytes.resize(nt * 4, 0);
        r.read_exact(&mut bytes).unwrap();
        let term_indices: Arc<[usize]> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize)
            .collect();
        products.push(BatchProduct {
            r_degree,
            r_idx,
            s_degree,
            term_indices,
            row,
            out_offset,
        });
    }
    (rows, cols, map, products)
}

fn digest(out: &BatchOutput) -> (u64, u64) {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut ones = 0;
    for row in out.iter_rows() {
        for &limb in row {
            h ^= u64::from(limb);
            h = h.wrapping_mul(0x0100_0000_01b3);
            ones += u64::from(limb.count_ones());
        }
    }
    (h, ones)
}

fn backend() -> String {
    std::env::var("BACKEND").unwrap_or_else(|_| "cuda".into())
}

fn kernel_ns() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    match backend().as_str() {
        #[cfg(feature = "cubecl")]
        "cube" => algebra::milnor_algebra::cube_backend::KERNEL_NS.load(Relaxed),
        #[cfg(feature = "cubecl")]
        "cube2" => algebra::milnor_algebra::cube_walk::KERNEL_NS.load(Relaxed),
        #[cfg(feature = "gpu")]
        _ => algebra::milnor_algebra::cuda::KERNEL_NS.load(Relaxed),
        #[cfg(not(feature = "gpu"))]
        _ => 0,
    }
}

fn run(
    algebra: &MilnorAlgebra,
    cols: usize,
    map: Option<&[u32]>,
    rows: usize,
    products: &[BatchProduct],
) -> BatchOutput {
    match backend().as_str() {
        #[cfg(feature = "cubecl")]
        "cube" => algebra::milnor_algebra::cube_backend::multiply_batch(algebra, cols, map, rows, products).unwrap(),
        #[cfg(feature = "cubecl")]
        "cube2" => algebra::milnor_algebra::cube_walk::multiply_batch(algebra, cols, map, rows, products).unwrap(),
        "cpu" => algebra::milnor_algebra::batch::cpu_multiply_batch(algebra, cols, map, rows, products),
        _ => multiply_batch(algebra, cols, map, rows, products),
    }
}

fn main() {
    println!("backend {}", backend());
    let reps: usize = std::env::var("REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    for path in std::env::args().skip(1) {
        let (rows, cols, map, products) = load(&path);
        let max_degree = products
            .iter()
            .map(|p| p.r_degree + p.s_degree)
            .max()
            .unwrap();
        let algebra = MilnorAlgebra::new(TWO, false);
        algebra.compute_basis(max_degree);
        algebra.compute_seqno_tables(max_degree);
        let terms: usize = products.iter().map(|p| p.term_indices.len()).sum();
        println!(
            "== {path}: {} products, {terms} terms, {rows} x {cols}",
            products.len()
        );
        let mut times = Vec::new();
        for rep in 0..=reps {
            let launches = gpu_launches();
            let k0 = kernel_ns();
            let t = Instant::now();
            let out = run(&algebra, cols, map.as_deref(), rows, &products);
            let wall = t.elapsed().as_secs_f64();
            let d = digest(&out);
            let kernel = (kernel_ns() - k0) as f64 / 1e9;
            println!(
                "   {} kernel {kernel:.3}s wall {wall:.3}s digest {:016x} ones {} launches {} failures {}",
                if rep == 0 { "cold" } else { "warm" },
                d.0,
                d.1,
                gpu_launches() - launches,
                gpu_failures()
            );
            if backend() != "cpu" && kernel == 0.0 {
                panic!("the {} backend ran nothing on the GPU", backend());
            }
            if rep > 0 {
                times.push(wall);
            }
        }
        times.sort_by(f64::total_cmp);
        println!("   median warm wall {:.3}s", times[times.len() / 2]);
    }
}
