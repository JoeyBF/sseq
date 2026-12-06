# The C-motivic Adams E2 page of the sphere from the classical resolution

Design and results for `examples/motivic_hpl.rs`, the all-orders lift `koszul_lift::Orders`, the
transports `KoszulLift::transport_prepared` and `Orders::transported`, and
`motivic_sphere::TauExt::from_complex_truncated`. Everything is 2-primary and C-motivic. It reads
the saved minimal resolution of the classical sphere and computes no new resolution. Timings were
measured on `mdt25` (12 cores, 251 GB).

## 1. Summary

* `motivic_hpl` computes `Ext_{A_C}(F_2[τ], F_2[τ])` as an `F_2[τ]`-module: every generator by
  `(n, s, w)`, with its τ-torsion order, or none if it is τ-free. All orders are computed. None
  is inferred from classical Ext. Classical ranks are used for one thing only: to decide where
  a higher power of τ must be computed (section 4).
* The method is the τ-Bockstein (motivic Cartan–Eilenberg) spectral sequence, done in one step
  by homological perturbation.
  * E_1 is `Ext_{A_C/τ} = Ext_A(F_2, Q)`, the Cτ page of `MOTIVIC_CTAU.md`. Its towers come from
    `ctau_scale`.
  * The cochain differential is `δ = Σ τ^e δ_e`. It is transferred to E_1 by the perturbation
    lemma, and the result is reduced as a complex of free `F_2[τ]`-modules.
* Validation:
  * Stem 100: identical, generator by generator and order by order, to an independent
    all-orders computation on the full Koszul box (13,071 generators: 2,027 τ-free; orders
    1–4: 10,724 / 249 / 70 / 1). The same holds at stems 30, 50 and 70.
  * Stem 120: two different truncation schedules agree (27,191 generators).

## 2. The pieces

### The lifted resolution and δ

`K̃` has cells `x ⊗ γ_K`, with `x` a generator of the classical resolution and `γ_K` a divided
power monomial in the `v_i`. The differential is `D = D_0 + D_1 + D_2 + ...`:
* `D_0` is the Koszul part (the `Q_i`);
* `D_1` is the classical differential, untwisted;
* `D_m` for `m ≥ 2` is given by the recursion `D_m = h(Σ_{i<m} D_i D_{m-i} + Σ_j Q_j D_m(g_j))`,
  where `h` is the Koszul contraction.

`Orders` computes `D_m` on demand, modulo a power of τ. Every product in `A_C` is a classical
Milnor product: `Q(E)P(T)` is `Sq(2T + E)`, with τ-power `(|E_z| − |E_a| − |E_b|)/2`.

Two transports remove almost all of the work on cells with `K ≠ 0`. Both were checked against
the recursion and agree on every cell compared.

* **Full transport.** `D_m(x ⊗ γ_K)` is obtained from `D_m(x ⊗ 1)`. Each term
  `τ^e Q(E)P(R)(x' ⊗ γ_L)` gives `τ^e Q(E)P(R_1)(x' ⊗ γ_L γ_{K'})`, for every split
  `R = R_1 + R_2` and every `γ_{K'}` in `χ(P(R_2)) γ_K`. This is how `D_1` is built, from the
  coproduct of `P(R)`.
  * Check: 66,286 cells with `K ≠ 0` at stems 30, 60 and 80, `m ≤ 9`, none differing.
  * `Orders::with_transport`.
* **Constant transport.** The cochain differential `δ_e` on every cell comes from the Q-free
  terms of `D(x ⊗ 1)` the same way, with `R_1 = 0`.
  * Check: all cells at stems 30 and 45; 863,233 pairs at stem 60; up to τ^6.
  * `KoszulLift::transport_prepared`.

### The transfer

Each `δ_e` maps the Cτ space `(a, u)` at level `k` to `(a + 2e + 1, u + e)` at level `k − 2e`.
The level is the Chow degree, and `δ_0` is the Cτ differential.

The strong deformation retraction onto E_1 has three maps:
* `i`: the tower generators;
* `p`: reduction by the incoming coboundaries;
* `h`: the source combination of the coboundary columns dead at the level, applied after the
  part outside the cocycles is removed using the outgoing columns.

The side conditions hold, so the transferred differential `D = Σ τ^e D_e` squares to zero. It is
computed by `u_0 = i x`, `w_e = Σ_{f≤e} δ_f u_{e−f}`, `D_e x = p w_e`, `u_e = h w_e`.

### Persistence

Every `δ_e` preserves the motivic degree `t = 2u + k`. `TauExt::from_complex_truncated`
therefore reduces each `(h, t)` on its own:
* cells are sorted by weight, and a class's order is the gap in weight;
* each `t` is reduced over `F_2[τ]/τ^{P(t)+1}`: after every column addition, entries more than
  `P(t)` above the source weight are dropped.

With `D` exact modulo `τ^{P(t)+1}`, the orders up to `P(t)` are those of the true module: an
invariant factor `τ^j` with `j ≤ P` depends only on `D` modulo `τ^{P+1}`. A class of higher
order is reported as τ-free.

Reducing over `F_2[τ]` without the truncation is wrong. A truncated `D` has `D² ≠ 0` above
`τ^P`, and at stem 120 with `P = 5` that produced a spurious class of order 8, plus a τ-free
count *below* the classical one.

## 3. Which power of τ

`d_{2e+1}` lowers the Chow degree by `2e`, so a class at level `k` needs `e ≤ k/2`. Computing
every power that could be nonzero makes the result exact with no reference to anything
classical. That is the only mode available beyond the stem-400 classical data. It is also the
expensive one: the lift's cost grows steeply with the power. At stem 100 the lift alone takes:

| power of τ | cells touched | time (1 thread) |
|-----------:|--------------:|----------------:|
| 1 | 1,120 | 1.2 s |
| 2 | 6,893 | 8.8 s |
| 3 | 19,697 | 24 s |
| 4 | 39,420 | 76 s |

## 4. The refinement, and the classical count

Inverting τ gives classical Ext. So in each `(n, s)`, the classes that are τ-free or of order
above the power computed are at least as many as the classical rank, and exactly as many once
no differential beyond that power is missing.

`motivic_hpl` with `RANKS=<rank.csv>`:
1. Transfers every E_1 element to τ^1.
2. Raises the power by one in each motivic degree `t = n + s` that has an excess, transferring
   only those elements again (the tables of `δ_e` already made remain exact).
3. Stops when no `(n, s)` has an excess.

A shortfall is reported as an error. So is an excess in a `t` where every power has already
been computed.

The orders themselves are always computed, never inferred. The count only says where computing
stops, and it can only stop too late, never too early.

At stem 100, starting from τ^1:

| round | power of τ | bidegrees with an excess | motivic degrees raised |
|------:|-----------:|-------------------------:|-----------------------:|
| 1 | τ^1 | 452 | 71 |
| 2 | τ^2 | 134 | 38 |
| 3 | τ^3 | 2: (92, 16) and (93, 15) | 1 |
| 4 | τ^4 | 0 | — |

The one class of order 4 is at (92, 16) and (93, 15).

## 5. Results

| stem | τ-free | order 1 | 2 | 3 | 4 | 5 | time |
|-----:|-------:|--------:|--:|--:|--:|--:|-----:|
| 100 | 2,027 | 10,724 | 249 | 70 | 1 | 0 | 48 s (4 threads) |
| 120 | 3,297 | 23,178 | 555 | 159 | 2 | 0 | 1,234 s (1 thread, before the parallel transfer) |
| 140 | 5,484 | 45,661 | 1,075 | 322 | 4 | 2 | 1,167 s, 38 GB (12 threads) |
| 160 | 8,304 | 83,265 | 1,915 | 582 | 12 | 2 | 16,221 s, 86 GB (12 threads, before the last four optimizations) |

Each run, restricted to smaller stems, reproduces the smaller runs.

The classes of order 5 come from two `d_11`, at (125, 21)/(126, 20) and (128, 21)/(129, 20).

At stem 140, the bidegrees with an excess by round were 1,587 (τ^1), then 11 (τ^3), then 4
(τ^4), then none (τ^5). Only 2 of the 131 motivic degrees raised at the first step needed τ^5.

## 6. Running it

```
CARGO_TARGET_DIR=... cargo build --release --no-default-features \
    --features concurrent,logging,nassau --example motivic_hpl
RANKS=<save>/rank.csv RAYON_NUM_THREADS=12 RUST_LOG=warn \
    target/release/examples/motivic_hpl <save copy> <max stem> 1 <out dir>
```

This writes `generators.csv` (`n,s,w,order`, with `order` empty for τ-free). Beside it, it writes
the transferred complex (`cells.csv`, `delta.csv`, `caps.csv`). `HPL_COMPLEX=<out dir>` redoes
the persistence from that complex.
