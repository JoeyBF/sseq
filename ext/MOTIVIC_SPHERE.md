# The C-motivic Adams E2 page of the sphere from the classical resolution

Design and results for the module `motivic` (`src/motivic`), the program `examples/motivic_hpl.rs`
that computes the page with it, the independent `d_3` of `examples/motivic_d3_ctau.rs`, and the
spectral-sequence check `examples/motivic_sseq.rs`. Everything is 2-primary and C-motivic. It reads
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
  * Leibniz: the differentials satisfy `d_r(h_j x) = h_j d_r(x)` for `j ≤ 4` on every page they
    are known on, checked in an `Sseq` against the Cτ products of `ctau_scale` (section 5).
  * `d_3` from `motivic_d3_ctau`, an independent method, equals the transferred `δ_1` entry by
    entry (section 4).

## 2. The pieces

### The lifted resolution and δ

`K̃` has cells `x ⊗ γ_K`, with `x` a generator of the classical resolution and `γ_K` a divided
power monomial in the `v_i`. The differential is `D = D_0 + D_1 + D_2 + ...`:
* `D_0` is the Koszul part (the `Q_i`);
* `D_1` is the classical differential, untwisted;
* `D_m` for `m ≥ 2` can be given by the recursion `D_m = h(Σ_{i<m} D_i D_{m-i} + Σ_j Q_j D_m(g_j))`,
  where `h` is the Koszul contraction.

Every product in `A_C` is a classical Milnor product: `Q(E)P(T)` is `Sq(2T + E)`, with τ-power
`(|E_z| − |E_a| − |E_b|)/2`. The page does not use the recursion, whose terms grow too fast (the
table below). `KoszulLift` has it on a whole box, as a reference for low stems.

Two transports remove the work on cells with `K ≠ 0`. Both agree with the recursion on every cell
compared.

* **Full transport.** `D_m(x ⊗ γ_K)` is obtained from `D_m(x ⊗ 1)`. Each term
  `τ^e Q(E)P(R)(x' ⊗ γ_L)` gives `τ^e Q(E)P(R_1)(x' ⊗ γ_L γ_{K'})`, for every split
  `R = R_1 + R_2` and every `γ_{K'}` in `χ(P(R_2)) γ_K`. This is how `D_1` is built, from the
  coproduct of `P(R)`.
  * Check: 66,286 cells with `K ≠ 0` at stems 30, 60 and 80, `m ≤ 9`, none differing.
* **Constant transport.** The cochain differential `δ_e` on every cell comes from the Q-free
  terms of `D(x ⊗ 1)` the same way, with `R_1 = 0`.
  * Check: all cells at stems 30 and 45; 863,233 pairs at stem 60; up to τ^6.
  * `D1Source::transport`.

### The lift without the `Q_i`

The transfer reads only the Q-free terms of `D`. Those at `τ^p` all come from `D_{2p+1}`; call
them `θ_p`. In `A_C/(Q_0, Q_1, …)`, the doubled classical algebra with τ adjoined, `D² = 0` reads

    d θ_p + θ_p d = Σ_{0<i<p} θ_i θ_{p-i},      θ_p : P_a → Γ_{2p} ⊗ P_{a-2p-1}.

`Thetas` (`motivic/tensored/theta.rs`) solves this over the classical resolution, one monomial `γ_L` at a
time.

The solver (`motivic/tensored/doubled.rs`) also does maps, in `CellMap`. Both are internal to the
resolution on cells (section "Any resolution").

* **The equation on `P_{2p+1}`.** Modulo boundaries `Γ ⊗ P_0` is `Γ`, where `θ_j(P(R)(γ_L ⊗ x'))` is
  `P(R)(γ_L θ_j(x'))`, so it is solved without lifting `θ_{p-i}` to any cell.
* **Starting values.** On `P_{2p+1}` the equation leaves a class in `H^{2p+1}(P; Γ_{2p})` free.
  * For `p = 1` it is one-dimensional and `θ_1` is the nonzero class.
  * For `p ≥ 2` the free classes sit near the top of the range solved through and vanish below it:
    solved through stem 220, none is left for `θ_2` through stem 171 or `θ_3` through stem 123
    (`motivic_theta_choices`).
  * The right classes are those for which `Θ` is the part without a `Q_i` of a lift to all of `A_C`.
    `θ_1 = 0` is not: it fails in stem 3. Neither is every `θ_2`: solved through stem 35, one of the
    free classes is in stem 23 and must be there. Solving further decides it, 6 stems being
    enough for that one.
  * The transfer has not been seen to depend on them. Solving 60 stems further
    (`HPL_THETA_MARGIN`) gives the same generators and differential at stems 120 and 140, as does 40
    further at 160.
* **Check.** The generators equal those of the recursion at stems 120, 140, 160, 200 and 220, and
  the pages through stems 240 and 260 agree with the one before on the stems they share.
* **Preimages.** Each classical preimage is found one signature of Nassau's algorithm at a time
  (`divide`). On signature `S` in degree `d` the differential is, modulo later signatures,
  the signature-zero block of degree `d − |S|`, so only those are inverted: 0.02 GB of inverses at
  stem 220, against 3.6 GB for dense ones, and 9 s of reductions against 1,255 s. The generators do
  not depend on which preimages are taken; `delta.csv` does.
* **Products.** The same `P(R) P(S)` recur about 200 times at stem 160 and 800 at stem 200, so each
  is computed once (`Products`). About half are zero and the rest have few terms, so the table lists
  the terms: 0.3 GB at stem 220, against 4.1 GB for bit rows. Past `MAX_TABLE` the rest are computed
  as they are needed.
* **Order.** All the chains take each step together, and the values a step reads are computed before
  it, by power of `τ` and then by filtration (`fill`). Threads that meet the same missing
  value otherwise each compute it: with 10 threads at stem 220 that added about 30% to the products.
* **`δ_1`.** Step 1 of the transfer comes from `θ_1`. It gives the same differential, entry for
  entry, as `motivic_d3_ctau` at stems 120 and 160.

Against the recursion, computed only where asked for:

| stem | CPU, recursion | CPU, `Thetas` | memory, recursion | memory, `Thetas` |
|---|---|---|---|---|
| 120 | 89 s | 12 s | 2.9 GB | 0.3 GB |
| 140 | 663 s | 36 s | 12.9 GB | 0.7 GB |
| 160 | 5,036 s | 82 s | 40.7 GB | 1.7 GB |
| 220 | 8.55M s | 2,470 s | 727 GB | 27 GB |

### Any resolution

The module `motivic` does the same for any free resolution over `A_C/τ`. A `MotivicResolution` gives
its generators, their weights, the differential mod τ, and preimages under it. A `MotivicLift` is a map
over `A_C` that solves an equation `Σ L R = 0`, a power of τ at a time:

* `Differential`, by `D D = 0`;
* `ClassMap`, the map a class gives, by `Φ D' + D Φ = 0`;
* `NullHomotopy`, of two of those with product zero, by `H D' + D H + Φ Ψ = 0`. Two give a Massey
  product.

The equations are in `equation.rs`, as sums of products of the lift being solved for and of others.
A `DoubledLift` is the same with coefficients in the quotient of `A_C` by the `Q_i` (below), and
solves the same equations. `cochain.rs` finds a cochain with a given coboundary, for both.

`Cohomology` reads `Ext` off the constant terms of a `Differential` by persistence. A resolution may
have a `Shortcut` to the constant terms, which is all that and the products need.

There are two resolutions. `Minimal` is one from a resolution engine. `Tensored` is that on the cells
`x ⊗ γ_K`, whose preimages come from dense reductions, for low stems. Its `with_thetas` adds the
shortcuts: `Thetas` for the differential and `CellMap` for the map of a class on cells `x ⊗ γ_K` with
`|K| ≤ 1`. The others go the general way.

* **Classical data.** `Retract` is `τ = 1`, where a resolution over `A_C` is one over `A`, with its
  equivalence to a classical one. `Retract::extend` takes a `ResolutionHomomorphism` to the
  `ClassMap` that is the same at `τ = 1` and is divisible by no more powers of τ, unique up to
  τ-torsion. This is not the relation `Tensored` has to its classical resolution, which is doubled:
  there `τ = 1` gives `Sq⁰`.
* **Completing `Θ`.** The general lifts need all of `D`, with `Θ` as its part without a `Q_i`. On cells
  over `P_{2p}` its other terms can change by `τ^p d γ_M`. No equation there sees that, but it adds a
  coboundary to an obstruction on `P_{2p+1}`. `Tensored::with_thetas` solves for it. It first
  matters in stem 27. It also checks that every `θ_p` it uses is determined, having been solved for
  far enough past the range.
* **Checks.** All three give the page through stem 14, the same ranks of multiplication by `h_0`, …,
  `h_4` in every tridegree through stem 18, `⟨h_0, h_1, h_0⟩ = τ h_1²` and `⟨h_1, h_0, h_1⟩ = h_0 h_2`.
  `Θ` completes, with its constant terms, on all cells of filtration at most 8 in degree at most 32.
  Products of extended classical classes are the classical ones at `τ = 1` through stem 15.

### What is solved over the quotient

Let `E ⊂ A_C` be the exterior algebra on the `Q_i`, `M = F_2[τ]` and `B = A_C // E`, the doubled
classical algebra with τ adjoined.

* **The object.** `G = B ⊗^L_A M` has homology `Tor^E(M, M) = Γ[τ]`, and `Ext_{A_C}(M, M) = Ext_B(G, M)`
  by change of rings. `(Γ ⊗ P, Θ)` is a free resolution of `G` over `B`: `Θ` is `B ⊗_A D`, and has no
  `Q_i` because `B` has none. The equation for the `θ_p` is `Θ² = 0`.
* **Maps.** A class `x` acts on `G` by `B ⊗_A Φ`, so its map too has a form without the `Q_i`: a cycle
  for `[Θ, −]`. If `x` is on cells `x' ⊗ γ_K` with `|K| ≤ m`, it is a differential operator of order `m`
  on `Γ`, fixed by its values on the `γ_L` with `|L| ≤ m`:

      Φ_p : Γ_l ⊗ P_a → Γ_{l + 2p − m} ⊗ P_{a − 2p − s}.

  For `m = 0`, a classical class, it is linear over `Γ`. For `h_0`, on `1 ⊗ γ_0`, it is
  `∂_0 + Σ τ^p Φ_p` with `Φ_p` linear over `Γ`: `Q_0` is primitive, so `∂_0` commutes with the action,
  and `[∂_0, θ_p] = ∂_0 θ_p` is what the `Φ_p` make up for.
* **What is lost.** Not every endomorphism of `G` over `B` is `B ⊗_A` of something. Those that are
  respect the coaction of `G` on itself. So a solution of `[Θ, Φ] = 0` with the right cocycle need not
  be the map of the class, and a choice of `Φ_p` need not extend to `Φ_{p+1}`.
* **When it matters.** Each `Φ_p` is chosen up to a class in the cohomology of `Hom(P, Γ)`; changing it by
  a coboundary changes nothing. Products are linear in `Φ`, so it is enough to change it by one class
  of a basis at a time (`DoubledLift::choices`). Compared exactly with the maps solved over `A_C`:

  | order `m` | range (stem, filtration) | choices | no extension | wrong product |
  |---|---|---|---|---|
  | 0, 1 | 18, 9 | 34 | 0 | 0 |
  | 0, 1 | 24, 12 | 64 | 0 | 0 |
  | 2, 3 | 18, 9 | 43 | 9 | 1 |

  The wrong product is `h_0^3` on the class in stem 17, filtration 4, weight 10. For the class in stem
  15, filtration 4, weight 8, of order 3, the first choice of `Φ_1` does not extend and others do. So
  the shortcut stops at `m = 1`. That it is right there is observed, not proved. For `m ≥ 2` the
  coaction has to be part of the equation.
* **Not by a coproduct.** With `Δ : G → G ⊗ G` the map of every class would be `(x ⊗ 1)Δ`. At `τ = 0` a lazy
  `Δ` is easy to compute, and is 8 times the size of the maps it contains at stem 10, 12 times at 20
  and 30, and 30 times at 40. Past `τ = 0` it does not help: `Δ` is itself fixed only up to classes that
  say how the `Q_i` multiply, which `B` does not see.

### The transfer

Each `δ_e` maps the Cτ space `(a, u)` at level `k` to `(a + 2e + 1, u + e)` at level `k − 2e`.
The level is the Chow degree, and `δ_0` is the Cτ differential.

The strong deformation retraction onto E_1 has three maps:
* `i`: the tower generators;
* `p`: reduction by the incoming coboundaries;
* `h`: the source combination of the coboundary columns dead at the level, applied after the
  part outside the cocycles is removed using the outgoing columns.

The side conditions hold, so the transferred differential `Σ τ^e δ^E_e` squares to zero. It is
`u_0 = i x`, `w_e = Σ_{f≤e} δ_f u_{e−f}`, `δ^E_e x = p w_e`, `u_e = h w_e`.

`Transfer` (`motivic/transfer.rs`) computes the transpose. The coefficient of `δ^E_e x` on a tower is
`⟨C_0, i x⟩`, for a chain `C_0` that the transposed series makes of the functional of the tower. So
`D` is needed only on the cells of the chains. The transpose `hᵀ` is applied one chain at a time: two
upward passes through the echelon columns, each solving for the functional with given values on
them, and one `δ_0ᵀ` between.

### Persistence

Every `δ_e` preserves the motivic degree `t = 2u + k` and raises `h` by one.
The transferred complex, with the power of τ each column is known to, is a `PartialComplex`
(`motivic/partial.rs`). Its `homology`, by `TauExt::from_complex_truncated`, reduces each `(h, t)` on
its own:
* cells are sorted by weight, and a class's order is the gap in weight;
* the differential out of `(h, t)` is known modulo `τ^{P(h,t)+1}`, and the reduction of `(h, t)`
  drops, after every column addition, the entries more than `P(h, t)` above the source weight.

With `D` out of `(h, t)` exact modulo `τ^{P+1}`, the orders up to `P` of the classes it hits in
`(h + 1, t)` are those of the true module: an invariant factor `τ^j` with `j ≤ P` depends only
on `D` modulo `τ^{P+1}`. A class of higher order is reported as τ-free, and a cochain whose
differential starts above `τ^P` is taken for a cocycle.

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
1. Transfers every E_1 element to τ^1, or takes `δ_1` from `motivic_d3_ctau` (below).
2. For each `(n, s)` with an excess, raises by one the power out of `(s − 1, t)` and `(s, t)`,
   `t = n + s`, and transfers only the elements there again. An excess is a class of `(s, t)` that supports a differential, or is hit by
   one, beyond the power computed, so only those two reductions need more.
3. Stops when no `(n, s)` has an excess.

Step 2 is `PartialComplex::refine`.

The transferred complex is saved after every round; `HPL_RESUME=<dir>` starts the rounds from a
saved complex instead of from step 1.

`motivic_d3_ctau` computes `d_3` independently, by the `Θ_2` Yoneda product on cocycles, and
with `DELTA_OUT=<file>` writes it in the tower basis: tower `i` of `(a, u)` at level `k` to tower
`j` of `(a + 3, u + 1)` at level `k − 2`. It pairs `d_3` with the dual functionals of the target
towers, which are dual to the towers only up to a unitriangular change of basis (a functional
can see a lower-born tower's `h_0`-multiple), so each level's values are turned into tower
coordinates by the inverse of the functionals' matrix on the tower generators.
`motivic_hpl` with `HPL_D3=<file>` takes `δ_1` from it in place of step 1. The `d_3` run must go
one stem further than the HPL, for the sources whose `d_3` lands in the last stem. At stem 100
the two `δ_1` agree in all 11,478 entries, and the rounds from it give the all-orders table
exactly.

A shortfall is reported as an error. So is an excess in a `t` where every power has already
been computed.

The orders themselves are always computed, never inferred. The count only says where computing
stops, and it can only stop too late, never too early.

At stem 100, starting from τ^1:

| round | power of τ | bidegrees with an excess | `(h, t)` raised | elements transferred |
|------:|-----------:|-------------------------:|----------------:|---------------------:|
| 1 | τ^1 | 452 | 591 | 5,027 |
| 2 | τ^2 | 134 | 198 | 1,759 |
| 3 | τ^3 | 2: (92, 16) and (93, 15) | 3 | 13 |
| 4 | τ^4 | 0 | — | — |

Raising whole motivic degrees instead transfers about two to three times as many elements: at
stem 160 the first raise is 150,860 elements by `t` against 76,228 by `(h, t)`; at stem 180 the
raise to τ^3 is 226,926 against 77,887.

The one class of order 4 is at (92, 16) and (93, 15).

## 5. Results

| stem | τ-free | order 1 | 2 | 3 | 4 | 5 | time |
|-----:|-------:|--------:|--:|--:|--:|--:|-----:|
| 100 | 2,027 | 10,724 | 249 | 70 | 1 | 0 | 48 s (4 threads) |
| 120 | 3,297 | 23,178 | 555 | 159 | 2 | 0 | 1,234 s (1 thread, before the parallel transfer) |
| 140 | 5,484 | 45,661 | 1,075 | 322 | 4 | 2 | 1,167 s, 38 GB (12 threads) |
| 160 | 8,304 | 83,265 | 1,915 | 582 | 12 | 2 | 16,221 s, 86 GB (12 threads, before the last four optimizations) |
| 180 | 11,889 | 143,157 | 3,156 | 971 | 28 | 2 | 8,735 s for `δ_1` (since replaced by `motivic_d3_ctau`), a τ^2 round, then 18,959 s and 183 GB resumed per `(h, t)` (12 threads) |
| 200 | 16,821 | 235,884 | 4,969 | 1,539 | 58 | 6 | 13,733 s, 432k CPU s, 686 GB (40 threads, `δ_1` from `motivic_d3_ctau`, raises on the chain side) |
| 220 | 23,065 | 375,733 | 7,570 | 2,356 | 133 | 21 | 228,458 s, 8.55M CPU s, 727 GB (40 threads); also 8 of order 6 |

Each run, restricted to smaller stems, reproduces the smaller runs. The τ-free column counts the classes `free` or `>P` with `count=matches`: in each run only 5 are free by computation alone.

At stem 180 the rounds resumed from τ^2 raised 77,887 elements to τ^3 (14,242 s), then 1,549 to τ^4 (4,343 s), then 87 to τ^5 (348 s). Leibniz: 377,491 products checked, none failing; `D^2 = 0` in all 6,036 components whose powers are all computed.

The classes of order 5 come from two `d_11`, at (125, 21)/(126, 20) and (128, 21)/(129, 20).

At stem 200 (slurm job 43629507) there is also one class of order 6, at (199, 35) in weight 107,
from a `d_13` out of (200, 34). The rounds raised 17,844 elements to τ^3, then 6,480, then 729
to τ^5, then 82, then 15 to τ^6; resident memory after each was 132, 216, 373, 603 and 703 GB,
growing with the memoised `D_m` (0.09, 0.36, 1.07, 1.81 and 2.57 million), so the rounds
that raised fewest elements grew it most. On stems ≤ 180 it is the stem-180 page class for class, apart
from the `h_0`-tower of stem 0 above filtration 181. Archived as
`/rs/rs_grp_csht/resolutions/ctau_e2/motivic_e2_n200.tar.zst`.

At stem 220 (slurm job 43644421) the rounds cost 0.19M, 0.56M, 1.74M, 2.16M and 3.93M CPU s: the
last two, which raised 459 and 104 elements, are 71% of the total. On stems ≤ 200 it is the stem-200
page class for class apart from the `h_0`-tower, and on `n + s ≤ 231` it agrees with K. Voelkel's
table, computed by Nassau's algorithm over `A_C` (spheres.konradvoelkel.com/ext/large), in every
bidegree both contain. Archived as `motivic_e2_n220.tar.zst` beside the stem-200 page, with `δ_1`
through stem 281 in `d3_n281.tar.zst`.

At stem 140, the bidegrees with an excess by round were 1,587 (τ^1), then 11 (τ^3), then 4
(τ^4), then none (τ^5). Only 2 of the 131 motivic degrees raised at the first step needed τ^5.

## 6. The spectral sequence, and Leibniz

`motivic_sseq <complex dir> <max h> 1 <out csv>` puts the τ-Bockstein spectral sequence of a
saved complex in an `Sseq` graded by `(h, t, w)`, `d_r` raising `h` by one and `w` by `r`. Each
pair of the reduction is a `d_r` on the leading parts of its source and coboundary, and each
cycle a `d_r = 0` for every `r` up to the power computed. A class hit by `d_r` has order `r`.
The orders it reads off the pages are those of `motivic_hpl`: 94,080 generators at stem 160, in
5 s.

With `PRODUCTS=<dir>` of `Ctau_towers.csv` and `Ctau_h.csv` from `ctau_scale` (the same tower
basis), it checks `d_r(h_j x) = h_j d_r(x)` for `j ≤ 4` on page `r` wherever both sides are
known, and reports how much of each page is not an `h_j`-multiple. At stem 160: 222,939 products
checked, none failing; not `h_j`-multiples:

| page | dim E_r | not `h_j`-multiples |
|-----:|--------:|--------------------:|
| 1 | 182,481 | 7,359 (4.0%) |
| 2 | 14,117 | 5,338 |
| 3 | 8,514 | 4,371 |
| 4 | 1,308 | 797 |
| 5 | 178 | 74 |

## 7. Chow degree zero

Pulling back along `A_C → B` (section 2, "What is solved over the quotient") is a ring map from the
classical `Ext`, doubled, with τ adjoined, to `Ext_{A_C}`. The class `(n, s)` goes to stem `2n + s`,
filtration `s`, weight `n + s`, so its image is in `n + s = 2w`. At `τ = 1` it is `Sq⁰`. So:
* the generators with `n + s = 2w` are the classical `Ext`;
* the classical products are the products there;
* a classical class goes to τ-power torsion exactly when `Sq⁰` kills it.

All three hold in the page, compared with data that does not come from it:

| | through stem | compared | differ |
|---|---|---|---|
| number of generators in each bidegree, with the classical ranks | 280 | 4,233 classes | 0 |
| τ-torsion, as a subspace, with the kernel of `Sq⁰` | 200 | 1,340 bidegrees | 0 |
| products in `Ext(Cτ)` with classical `h_0`, …, `h_4`, `c_0`, `Ph_1`, `Ph_2` | 160 | 6,164 products | 0 |
| `{x : τ^e x = 0}`, times the classical generators, in itself | 280 | 226,950 products | 0 |

`examples/classical_sq0.rs` computes `Sq⁰` as a chain map to the doubled resolution, from the save
and with no motivic input. The second row has 70 bidegrees where the kernel is neither zero nor
everything. A cell of the page is a sum of generators of the resolution, not always one, so the
comparisons change basis.

The order of torsion is finer than `Sq⁰`. In Chow degree zero, through stem 280:

| order | 1 | 2 | 3 | 4 | 5 | 6 | 8 | free |
|---|---|---|---|---|---|---|---|---|
| classes | 2,607 | 528 | 140 | 44 | 10 | 9 | 1 | 894 |
| first classical `(n, s)` | (0, 4) | (17, 8) | (17, 9) | (38, 16) | (85, 16) | (98, 18) | (118, 20) | (0, 0) |

The one class of order 8 on the whole page is the image of a classical one, in stem 256.

## 8. Running it

```
CARGO_TARGET_DIR=... cargo build --release --no-default-features \
    --features concurrent,logging,nassau --example motivic_hpl
RANKS=<save>/rank.csv RAYON_NUM_THREADS=12 RUST_LOG=warn \
    target/release/examples/motivic_hpl <save copy> <max stem> 1 <out dir>
```

This writes `generators.csv` (`n,s,w,order,count`, with `order` `free` for τ-free and `>P` where only
that is known). Beside it, it writes the transferred complex (`cells.csv`, `delta.csv`, `caps.csv`,
`cell_caps.csv`). The other settings are the fields of `Options` in the program.

With `d_3` from `motivic_d3_ctau`, for stem `N`:

```
D3_TWISTED=1 DELTA_OUT=d3.csv target/release/examples/motivic_d3_ctau <save copy> <N + 1> ranks.csv
HPL_D3=d3.csv RANKS=... target/release/examples/motivic_hpl <save copy> <N> 1 <out dir>
```

## 9. τ = 1, and the τ-free products

Inverting τ identifies `A_C` with the classical Steenrod algebra, so setting τ = 1 gives a ring
map `T: Ext_{A_C} → Ext_A`. It is computed from its definition, not solved for.
`Ktilde::from_classical` (in `src/motivic_products.rs`) builds the equivalence `χ_0` over the
identity, from the saved classical minimal resolution to the box complex `K̃` at τ = 1. A class
`c` then goes to `c ∘ χ_0` (`Ktilde::classical_images`). `T` kills exactly the τ-torsion classes and
is injective on the τ-free ones. `motivic_ring` writes the images of its generators in the
basis of its product table (`classical.csv`), and every product it computes is checked to be
sent to the classical product.

The image of the τ-free classes of weight at least `w` is a subspace `F_w` of classical Ext, and
these form the weight filtration. It does not depend on the motivic basis. Since `T` is an
injective ring map on the τ-free part, that part is the classical ring with this filtration.
Write each product of basis elements, of weights `w_1` and `w_2`, in a basis adapted to `F`. A
term of weight `ω` carries `τ^{ω - w_1 - w_2}`, and the powers are never negative.
`examples/tau_free_ring.rs` writes this table from a classical ring export and the images. Its
basis is seeded: products of earlier generators by `h_0`, `h_1`, `h_2`, …, and then by the other
bidegrees, come first. In that basis a product mixing powers of τ is left only where it lands in a
tridegree in which products of exactly one weight meet a higher step of `F`. That is a relation
no basis can split. Given `UNKNOWN=<csv>` of bidegrees whose `F` is not known, it leaves them out,
lists the products landing there separately, and uses the echelon basis of each bidegree's own
filtration.

The lift of the box is held on disk, not in memory. Its terms are spread evenly over the levels
`a + |K|` (none holds more than 1.4% at stem 80), and `χ_0` at level `s` reads only levels `s - 1`
and `s`. `formula_lift` with `SAVE_LIFT` writes the lift a range of generators at a time
(`LiftWriter`), with an index of where each generator starts and of the constant terms of `D`
(`<lift>.index`). `motivic_to_classical` with `LOAD_LIFT` reads it through `PagedLift`, two
levels at a time, into `Ktilde::paged`. Reading `D` on a level not held panics.

```
NOREF=1 ONCE=1 SAVE_LIFT=lift.bin target/release/examples/formula_lift <save copy> <N>
LOAD_LIFT=lift.bin target/release/examples/motivic_to_classical <save copy> <N> images.csv
target/release/examples/tau_free_ring <classical ring dir> images.csv <N> <out dir>
```

`NOREF=1 ONCE=1 TAU_ONE=images.csv formula_lift <save copy> <N>` writes the same images with no
lift on disk. One pass over the cells keeps the terms of `D` between generators of one degree,
which are all Ext needs, and `Ktilde` then asks the formula for each level as `χ_0` reaches it
(the `Levels` it pages through). Each cell is computed twice, so it costs about twice the
producer's time.

| stem | lift | `χ_0` and images | τ-free generators | products | mixing powers of τ |
|-----:|-----:|-----------------:|------------------:|---------:|-------------------:|
| 80 | 85 s, 3.6 GB (8 threads) | 82 s, 1.8 GB (8 threads); fused, 190 s and 4.5 GB in all | | | 35 |
| 110 | 2,730 s, 146 GB, 48.7 billion terms, 342 GB on disk (40 threads) | 8,818 s, 25 GB (40 threads; 5,505 s of it reading the lift before the index) | 2,598 | 30,711 | 307, in 89 tridegrees |
| 120 | 7,403 s, 131 GB, 126.5 billion terms, 887 GB on disk (40 threads) | 5,684 s, 53 GB (40 threads) | 3,296 | 43,827 | 696, in 155 tridegrees |

The stem-110 images are those of a run with the lift held in memory (683 GB), and the tables at
stems 100 and 110 agree on their 20,922 common products. The images through `motivic_ring`'s
own basis at stems 90 and 100 satisfy `T(xy) = T(x) T(y)` on all 217,182 and 374,069 products,
torsion included.

## 10. Twisted chain maps: the ring from D on the classical generators

Write each generator of `K̃` as `z ⊗ γ_K` with `z` a generator with `K = 0`. The lifted
differential is linear over the divided powers: `D(z ⊗ γ_K)` is its Koszul part plus
`D(z ⊗ 1) · γ_K`, where `γ` acts on the right by
`(Q^E P(R) c) · γ = Σ_{S ≤ R} Q^E P(S) (c · χ(P(R − S)) γ)`. So `D` on the generators with
`K = 0` determines all of `D`. Those are under 0.2% of the generators and 0.1% of the terms at
stem 60. `GammaLinear` (in `src/motivic_twisted.rs`) gives `D` on any generator from them, and
the constant terms of `D` by transport, which are all `TauExt` reads.

A chain map `Φ` lowering the level by `s` is written
`Φ(z ⊗ γ_K) = Σ_{N ≤ K} Ψ_N(z) · γ_{K − N}`, with `Ψ(z) = Σ_N Ψ_N(z) q^N` for each `z` with
`K = 0`. Then `Φ` is a chain map exactly when, on every such `z`,

    D Ψ(z) = Σ b ◇ Ψ̃_L(y),

summed over the terms `b (y ⊗ γ_L)` of `D z`. Here
`Ψ̃_L(y) = Σ_{N_1 ≤ N, L} binom(N, N_1) q^{N − N_1} Ψ_N(y) · γ_{L − N_1}`, and `A_C` acts
diagonally: `Q^E P(R) ◇ (w q^M) = Σ_{S ≤ R} Q^E P(S) w ⊗ χ(P(R − S))^* q^M`. Modulo τ every
term of `D z` has `L = 0`, and the values lie on the generators with `K = 0`. That is the Cτ
`TwistedChainMap` of `P ⊗ Q`. Over `F_2[τ]` some values need generators with `K ≠ 0`; the `h_0`
map already does at the `h_1^2` generator. Every such term carries a positive power of τ.

`Twisted::lift` solves this one generator `z` at a time, level by level. With
`Solve::Homotopy` each coefficient of `q` is the contracting homotopy `s = σ(1 − σD)` of
`Ktilde::homotopy` applied to the terms of `D z` of positive degree, as `Ktilde::chain_map` lifts:
the constant terms `τ^e g'` of `D` keep the degree and raise the stem, and they drop out since
`s² = 0`. A twisted map on a generator then reads only generators of no larger stem, so every
object is defined up to a stem. `D Φ = Φ D` holds on every generator below the top stem of the box
at stems 20 and 40 (1,420,739 generators at 40), and fails only on that top stem, where `D` leaves
the box. `Twisted::product` reads a product off the terms of `Ψ` with no `Q`. `Ktilde::lazy` asks
`GammaLinear` for `D` on a generator only when a solve reaches it.

```
NOREF=1 TWISTED=table.txt formula_lift <save copy> <N>
```

computes `D` by the formula on the generators with `K = 0` alone, `Ext` from the transported
constant terms, the algebra generators and their products by every class (`generator_rows`).
The generators are a basis of `I/I²`, for `I` the ideal of τ and the classes of positive
filtration: a class is a generator unless its term with no τ is in the span of those of the
products in its tridegree. Every product into stem `n` is a sum of products by generators of
smaller stem or by `h_0`, so they are found a stem at a time, and each is lifted once found. The
`h_j` are lifted first, and for any other generator a product by a class equal to `h_j c` is
`h_j` times that by `c`, so its lift reaches only the filtrations of the classes it reads. Every
other product follows by associativity; where both factors are generators the product is computed
both ways, and the two agree. It writes lines `y x class:power,…` in the classes of that `TauExt`
(`table.txt.classes`), and the generators (`table.txt.generators`). `TWISTED_CHECK=<k>`
recomputes the products of every `k`-th generator by box chain maps on the whole formula lift.
`examples/twisted_products.rs` compares twisted maps with the box chain maps on the recursive
lift, and can check `D Φ = Φ D` on every generator.

| stem | generators | products | time (10 threads) | memory |
|-----:|-----------:|---------:|------------------:|-------:|
| 40 | 46 | 5,545, all equal to box chain maps on the formula lift | 0.9 s | |
| 60 | 107 | 29,024 | 25.5 s | 2.1 GB |
| 80 | 212 | 111,058, the 3,383 pairs of generators equal both ways | 1,053 s | 15.3 GB |

The generators found begin `h_0, h_1, h_2, h_3, c_0, Ph_1, Ph_2, d_0, h_4, Pc_0, e_0, P^2h_1, f_0,
c_1, P^2h_2, τg`. `D` is computed on 1,659 of 107,073, 9,926 of 677,760 and 40,628 of 2,851,460
generators. Against box chain maps at stem 40, the twisted maps of 20 classes hold 60,863 terms
where the box maps hold 7.2 million.
