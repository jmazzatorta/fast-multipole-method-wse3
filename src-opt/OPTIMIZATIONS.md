# The optimizations of `src-opt/`

`src-opt/` is the plain version of [`../src/`](../src/README.md) plus the nine optimizations below, applied in this
order. Each section says what the optimization does, why it helps, what it measured and what it costs. Read `src/`
first: every optimization here is a change to a function that exists there.

**How the numbers were measured.** 128³ cells, 8 cells per PE along z (262 144 PEs), up to 12 bodies per cell, 16.8 M
bodies, expansion order P = 4, one launch per force evaluation. Time is the device span in millions of cycles (Mcycles,
0.75 GHz); every number is the measured span of that step on hardware (repeats within a few hundred cycles). Force
error: median and maximum relative error against a direct sum on 400 sampled targets. Memory: bytes free on the
largest PE program (48 KiB per PE), from the linked binary. Each step was measured on top of the previous ones.

| step | time (Mcycles) | free bytes | force error median / max |
|---|---|---|---|
| plain version (`src/`) | 39.09 | 5 738 | 3.27e-4 / 5.04e-3 |
| + unrolled M2L apply | 33.99 | 3 814 | same |
| + narrow copies of the operator, buffer sharing, packed tables, degree-5 level-2 locals | 30.92 | 1 452 | 1.38e-4 / 2.05e-3 |
| + idle columns share the coarse M2L | 26.88 | 608 | 1.39e-4 / 2.05e-3 |
| + the level of boxes ZP tall compacted | 26.25 | 612 | same |
| + M2L in box units, half-precision operands (optimized version) | **21.90** | **236** | 1.58e-4 / 2.00e-3 |

The optimized version takes 21.90 Mcycles = 29.2 ms, 44% less than the plain one; on 4 000 targets its force error
is median 1.64e-4, max 4.69e-3. The price is memory (236 B left at 128³, against 5 738) and readability: several
optimizations are specific to P = 4 (at P = 5 the M2L apply falls back to the plain loop).

## 1. Unrolled M2L apply

**What.** `kernels.m2l_apply` applies the M2L operator W to one source multipole: for each pair (n, k) of the source a
run of multiply-adds over a rectangle of W. In the plain version this is a loop whose DSD offsets are computed at run
time. Here, at P = 4, the loop is written out by a generator (`m2l_unroll.py`, between the `GENERATED` markers of
`kernels.csl`): 90 `@fmacs` on constant DSDs, the source index and the signs fixed at compile time.

**Why it is faster.** No loop control and no DSD updates at run time; the arithmetic is the same.

**Measured.** 39.09 → 33.99 Mcycles (−13.1%); forces identical bit for bit (the same operations in the same order).

**Cost.** 1 924 B of code. The block must be regenerated when the M2L layout changes:
`python3 m2l_unroll.py --check` fails if the generated block, or the code it mirrors, has changed. P = 4 only.

## 2. Narrow copies of the translation operator

**What.** After computing W for a translation vector, `m2l_prepare` also writes five copies of it, one per source
degree n, each only as wide as the terms of that degree use (25 floats instead of 41 per row block).

**Why it is faster.** Each multiply-add of the unrolled apply runs over the narrow copy: fewer floats per operation.
The copies are made once per W, and W is shared by every pair with the same translation vector (the plain version's
idea), so the copy cost is small against the apply.

**Measured.** At 32³: −13.7% over step 1. At 128³ it is part of the 33.99 → 30.92 step (the leaf M2L pass alone
10.28 → 8.25 Mcycles). Forces identical bit for bit.

**Cost.** 2 794 B (1 840 B of copies, padding of the master W, code). P = 4 only.

## 3. Buffer sharing by lifetime

**What.** Buffers whose lifetimes do not overlap share memory: the forces live inside the narrow W copies (free from
the P2P pass on, when the copies are no longer needed), and the P2M scratch lives inside the translation-vector buffer.

**Why.** Memory only: it gave back the room the copies of step 2 took.

**Measured.** +1 548 B free; no measurable time cost; forces identical bit for bit.

**Cost.** The forces buffer holds valid forces only after the last L2L pass (the P2P pass zeroes it): the host saves
the forces of a run only if that pass completed. The buffer is declared as 16-bit halves (step 9), so the host reads
the forces as 16-bit halves and reassembles the f32 words.

## 4. Packed translation tables

**What.** The M2M and L2L tables hold, per entry, a source index, a vector index and four sign bits. The plain version
stores them in three arrays (u16, u16, u32); here one u16 per entry holds all three (6 + 6 + 4 bits), decoded in
`kernels.translate`.

**Measured.** +1 256 B free; no measurable time cost; forces identical bit for bit.

**Cost.** Indices must fit 6 bits: P ≤ 6, checked by `appliance_compile.py`.

## 5. Degree-5 local expansion at level 2

**What.** At the coarsest M2L level (level 2) the local expansions also get their degree-(P + 1) terms, computed by a
second, small M2L apply (`m2l_apply_hi`) from a W one degree wider, and carried by the L2L from level 2 to level 3
through an 85-entry table. Every other level stays at order P.

**Why.** The truncation error of the far field is dominated by the coarsest interactions, whose boxes are the largest:
one more degree there removes most of it, at a fraction of the cost of raising P everywhere.

**Measured.** Force error median 3.27e-4 → 1.38e-4 (−58%), max 5.04e-3 → 2.05e-3 (−59%); the level-2 M2L pass costs
+0.53 Mcycles.

**Cost.** 2 372 B. P = 4 only; ZP ≤ C / 2 (a move of level-2 expansions must fit one transfer). The reference
(`fmm_ref.py`, `e2=True`) computes the same terms.

## 6. Idle columns share the coarse M2L

**What.** At a coarse swept level (level ≥ 3, at least two boxes per PE, boxes at least two columns wide: levels 6
and 5 at 128³) only the holder column of each box has work, while the other columns of the box wait. Here the holder
broadcasts its multipoles to the 2 × 2 corner columns of its square, all four run the sweep, each takes the pairs
whose (target z parity, |dz| parity) is its own, and a reduce adds the four partial local expansions back into the
holder.

**Why it is faster.** The slowest PE of those levels does about a third of the pairs; the parity rule keeps the sharing
of W of the plain version (every helper still uses a W for all its pairs with the same vector).

**Measured.** 30.92 → 26.88 Mcycles (−13.1%): level 6 4.62 → 1.85, level 5 3.08 → 1.62 Mcycles. Forces within f32
rounding (the reduce adds in another order; max relative difference 2.3e-6).

**Cost.** 844 B. The host predicts the broadcast, the reduce and the pairs of every helper (`zmp_tables.m2_level`,
`m2_shifts`, `appliance_run.expected_work`).

## 7. Compacting the level of boxes ZP tall

**What.** The plain version compacts the M2L levels whose boxes are taller than a PE's chunk (gather onto a compact
grid, sweep at pitch one column, scatter back). Here the level whose boxes are exactly ZP cells tall (level 4 at 128³
ZP 8) is compacted too: `sweep_lmin = H − log2 ZP + 1`. Its boxes then walk one column per hop instead of 8.

**Measured.** 26.88 → 26.25 Mcycles (−2.3%): level 4 3.77 → 3.10 Mcycles; forces identical bit for bit. It is the
default where that level exists, except at ZP 4, where the plain rule is 0.5% faster at 128³ (same forces).

**Cost.** 4 B. The host default (`zmp_tables.default_sweep_lmin`) and the device assertion accept both rules.

## 8. M2L in box units

**What.** W is computed from the integer box offsets instead of physical lengths; the source multipole is scaled by
1 / (box side^n · 2^k) per pair and the local expansions are rescaled at the end of the pass (2^k: a power-of-2 mass
scale per level).

**Why.** By itself it is a small saving; it is what makes step 9 possible: in these units every W and source value
has a range half precision can hold.

**Measured.** −0.33 Mcycles (on step 6, without step 7); forces identical bit for bit; −496 B.

## 9. Half-precision operands in the M2L apply

**What.** The narrow W copies and the source scalars are stored in fp16 (`@fs2h`), and the apply multiplies fp16
operands into f32 accumulators (`@fmachs`).

**Why it is faster.** The multiply-adds of the apply, the inner loop of the whole FMM, run on half-width operands.

**Measured.** −3.93 Mcycles on step 6 (26.55 → 22.62); with step 7: 21.90 Mcycles. Force error median 1.39e-4 →
1.58e-4 (+13.7%), potential median 1.1e-6 → 5.2e-5. The fp16 copies take 920 B, inside the storage shared with
the forces (+124 B free over step 8).

**Cost.** P = 4 only. The leaf checks of the host (`appliance_run.compare_leaf`) accept 5e-4 of the column maximum
instead of 1e-5 (measured: at most 1.6e-4 per PE), still half the 1e-3 a lost or corrupted contribution would show;
`fmm_ref.py` does not emulate fp16.

## At P = 5

The P = 5 builds keep the plain M2L loop (steps 1, 2, 5, 8 and 9 are P = 4 only) and gain steps 3, 4, 6 and 7:
128³ P = 5 runs in 50.30 Mcycles with 866 B free, force error median 6.42e-5.
