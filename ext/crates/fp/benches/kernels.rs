//! Bit-sliced kernels through the public API, across plane counts k = ceil(log2 p).

use std::hint::black_box;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use fp::{
    matrix::Matrix,
    prime::{Prime, ValidPrime},
    vector::FpVector,
};
use rand::{Rng, SeedableRng, rngs::StdRng};

/// The primes measured: p = 7 is the smallest on the generic path (3 and 5 have their own
/// circuits); the rest span k = 4, 5, 9, 16 and 31.
const PRIMES: [u32; 6] = [7, 11, 31, 257, 65521, 2147483647];

/// A vector of `len` uniformly random entries, from a fixed seed.
fn random_vector(p: ValidPrime, len: usize, rng: &mut StdRng) -> FpVector {
    let v: Vec<u32> = (0..len).map(|_| rng.random_range(0..p.as_u32())).collect();
    FpVector::from_slice(p, &v)
}

/// Whole-vector and offset adds, and scaling, at lengths of one, sixteen and 256 groups.
fn vector_ops(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(0);
    for p in PRIMES {
        let p = ValidPrime::new(p);
        let mut group = c.benchmark_group(format!("vec_{p}"));
        for len in [64, 1024, 16384] {
            let src = random_vector(p, len, &mut rng);
            let mut dst = random_vector(p, len, &mut rng);
            for coeff in [1, 2] {
                group.bench_function(format!("add_c{coeff}/{len}"), |b| {
                    b.iter(|| dst.add(black_box(&src), coeff))
                });
            }
            group.bench_function(format!("add_offset/{len}"), |b| {
                b.iter(|| {
                    dst.slice_mut(5, len - 3)
                        .add(black_box(src.slice(5, len - 3)), 2)
                })
            });
            group.bench_function(format!("scale/{len}"), |b| {
                b.iter(|| dst.scale(black_box(2)))
            });
        }
        group.finish();
    }
}

/// Copying a slice into an owned vector, from a group-aligned start and from an offset one.
fn copies(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(2);
    for p in [2, 3, 5, 7, 65521] {
        let p = ValidPrime::new(p);
        let mut group = c.benchmark_group(format!("copy_{p}"));
        for len in [64, 1024, 16384] {
            let src = random_vector(p, len + 64, &mut rng);
            group.bench_function(format!("to_owned_aligned/{len}"), |b| {
                b.iter(|| black_box(src.slice(64, 64 + len)).to_owned())
            });
            group.bench_function(format!("to_owned_offset/{len}"), |b| {
                b.iter(|| black_box(src.slice(5, 5 + len)).to_owned())
            });
        }
        group.finish();
    }
}

/// Row reduction of a random square matrix.
fn row_reduce(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(1);
    for p in PRIMES {
        let p = ValidPrime::new(p);
        let mut group = c.benchmark_group(format!("rref_{p}"));
        for dim in [20, 100, 420] {
            let rows: Vec<Vec<u32>> = (0..dim)
                .map(|_| (0..dim).map(|_| rng.random_range(0..p.as_u32())).collect())
                .collect();
            group.bench_function(format!("{dim}"), |b| {
                b.iter_batched_ref(
                    || Matrix::from_vec(p, &rows),
                    |m| m.row_reduce(),
                    BatchSize::SmallInput,
                )
            });
        }
        group.finish();
    }
}

criterion_group!(kernels, vector_ops, copies, row_reduce);
criterion_main!(kernels);
