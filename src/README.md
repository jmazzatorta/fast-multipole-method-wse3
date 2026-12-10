# `src/`: the plain version, a developer guide

`src/` is the readable version of the device code: every FMM pass as a sweep or a masked shift, the M2L operator
computed once per translation vector and shared by every pair that uses it. `src-opt/` is the same program with the
optimizations of [`../src-opt/OPTIMIZATIONS.md`](../src-opt/OPTIMIZATIONS.md). The host files at the repository
root serve both (`appliance_compile.py --variant plain` builds this directory). Start here to change the algorithm.

## Files

| file | content |
|---|---|
| `layout.csl` | the PE rectangle, parameters, symbol exports; `param variant` must be 0 |
| `pe.csl` | the per-PE program (≈ 2 100 lines; its header lists the sections and the name prefixes) |
| `kernels.csl` | the math: solid harmonics, `translate` (M2M / L2L tables), `m2l_prepare` / `m2l_zflip` / `m2l_apply`, L2P |
| `constants.csl` | sizes derived from the compile parameters, pass kinds, lane task IDs |
| `geometry.csl` | box sizes and translation vectors |
| `xport.csl`, `lane.csl` | four static neighbour lanes, raw transfers (identical in `src-opt/`) |
| `barrier.csl` | device barrier for `--one-launch` (identical in `src-opt/`) |

## Map of `pe.csl`

| section | what it holds |
|---|---|
| OPERATOR TABLES … RESULTS | the per-PE data (below, with byte counts) |
| M2L MATH | `m2l_pair` (is the pair in the interaction list? skip empty boxes; translate), `m2l_w` (the W cache) |
| PASSES | the pass list, `pass_stats`, `pass_prepare` / `pass_begin` / `pass_complete` |
| LANES | `on_rx` / `on_tx`: every lane completion moves the running program on |
| SWEEP | M2L levels ≥ `sweep_lmin` and P2P: z stage, walk, consume (`sw_*`, `sz_*`, `sc_*`, `p_*`) |
| SHIFT | M2M, L2L and the gather / scatter of the coarse M2L levels (`sf_*`) |
| P2M, M2M / L2L | leaf multipoles; z-local translations and the level buffers (`level_nodes`, `level_zbase`, `level_held`) |
| P2P | `p2p_accumulate`, `p2p_from_cell`: one source cell against the targets |
| CYCLE COUNTER | `tsc_log`: per PE and step, launch / first event / completion |
| ENTRY POINTS | `run_p2m`, `run_pass`, `run_l2p`, `run_all` (one launch, barrier), `init_position` |

## The sweep in pictures

**Walk of one piece (M2L, merged walk).** A piece (≤ 4 boxes of one chunk) visits 36 stops of the 7 × 7 window. Row
order 0, +1, +2, −1, −2, −3 (silent), +3 (merged); every non-silent row position walks its column in the same order.
A target box needs the source at −3 only if its coordinate is even and at +3 only if it is odd, so the two are one
stop where each PE takes the piece from the side its parity selects (`sw_selx`, `sw_sely`):

```
dy\dx  -3   -2   -1    0   +1   +2   +3
 -3     .    .    .    .    .    .    .      '.' silent (the -3 branch passes, no stop)
 -2     .    s    s    s    s    s    M      's' stop, 'M' merged stop (+3 or -3 by parity)
 -1     .    s    s    s    s    s    M
  0     .    s    s    S    s    s    M      'S' stop (0, 0): the column itself
 +1     .    s    s    s    s    s    M
 +2     .    s    s    s    s    s    M
 +3     .    M    M    M    M    M    M      6 x 6 = 36 stops, 42 edges per piece
```

**z stage (ZP cells per PE, NK = C / ZP chunks per column).** Before the walk each chunk collects from its z
neighbours the boxes its targets need, into ghost slots that then walk with it. With n ≥ 2 boxes of the level per
PE:

```
chunk k+1  [ zb+n .. ]           one up hop:   top 2 boxes of chunk k-1 -> slots 0, 1 of chunk k
chunk k    [ zb .. zb+n-1 ]      one down hop: lowest 2 boxes of chunk k+1 -> slots 2, 3 of chunk k
chunk k-1  [ .. zb-1 ]           pieces: own boxes in runs of 4, then the ghosts zb-2 zb-1 zb+n zb+n+1
```

With n = 1 a box makes up to 3 hops each way (an even z 3 up and 2 down, an odd z the reverse), stored in ghost
slots 0 .. 3 and `sw_ghost5`. P2P uses the same machinery on the 3 × 3 window with one ghost cell each way.

## Per-PE memory at 128³ (MB 12, ZP 8, P 4)

Measured: 43 414 B used, **5 738 B free** of 48 KiB (2.10 `cslc` link, largest program). Data buffers from the
declarations:

| buffer | bytes | lifetime |
|---|---|---|
| `bodies_col` (8 cells × (count + 12 bodies × 4 words)) | 1 568 | the whole run |
| `forces_col` | 1 536 | zeroed in P2M; P2P, L2P; read by the host at the end |
| lane slots ×4 + `sw_rw`, `sw_vn` (120 words each) | 2 880 | every pass |
| M2M / L2L tables (indices u16, signs u32, offsets) | 1 640 | loaded once |
| `m_leaf`, `l_leaf` | 960 each | P2M → M2L7; M2L7 → L2P |
| `m_coarse`, `l_coarse` (levels 2 .. 6, 9 nodes) | 1 080 each | M2M → M2L; M2L → L2L |
| `m2l_wr`, `m2l_wi` (W, 13 × 9 floats each) | 468 each | M2L; also P2P scratch |
| `m2l_lr`, `m2l_li` | 164 each | M2L; also P2P scratch |
| `tsc_log` (19 steps × 9 words) | 684 | the whole run |
| `pass_stats_all` (17 passes × 8 words) | 544 | the whole run |
| `contrib_buf`, `v_buf`, `sw_ghost5` | 120 each | P2M; z-local M2M / L2L; sweep |

The rest is code (`.text`) and the task table (1 024 B). A time loop would need velocities (12 B per body slot) and a
migration margin, about 1.5 KB at this size (estimate): there is room for it here, not in `src-opt/` (236 B free).

## Device ↔ host twins

Every device decision the host predicts has a host twin; a change on one side needs the other and its offline mirror.

| device (`pe.csl`) | host | offline check (environment, outside the repository) |
|---|---|---|
| pass list: `PASS_*`, `pass_kind`, `pass_data_level` | `fmm_passes.py` | all of them |
| `init_position` (fabric → x, y, chunk), `sf_chunk` | `pe_map.py` | `pe_map.py` self-test |
| SWEEP: `sw_origin_ok`, `sw_neighbour_ok`, `sw_z_valid`, the walk | `zmp_tables.sweep_*`, `sweep_expected` | sweep mirror, P2P mirror |
| SHIFT: `sf_pred`, `sf_origin_ok`, `sf_neighbour_ok` | `zmp_tables.shift_*`, `coarse_shifts`, `shift_expected` | shift mirror |
| `pass_stats[ST_WORK]` | `appliance_run.expected_work` | `g2_model`, `t_verify_z` |
| the math (`kernels.csl`, `m2m_z_local`, `l2l_z_local`) | `fmm_ref.py`, `fmm_tables.py` | `appliance_run` leaf checks |

## Extension points

| future work | where it plugs in |
|---|---|
| periodic boundaries | the decode (`init_position`, `pe_map.py`); the device predicates of the table above and their host twins; a folded map makes some hops 2 PEs long, and `lane.csl` reaches neighbours only |
| periodic far field | a new pass kind after M2L2: the pass list lives in `fmm_passes._build_passes`, `pe.csl` (`PASS_*`, `pass_kind`, `pass_data_level`), `zmp_tables.*_expected` and `appliance_run.expected_work`; the TSC step count follows NPASS |
| time loop, body migration | `bodies_col` layout (count, then x y z q per body); kick / drift after L2P; migration as a sweep over the 3 × 3 window (the P2P sweep is the template); MB with a margin |
| load balancing, variable cells per PE | the z split (`level_nodes`, `level_zbase`, `level_held`, the snake); every predicate above assumes one block of PEs per column |
| other short-range physics | `p2p_accumulate`; the charge is body word 4; the far field stays 1/r (`kernels.evaluate_l2p`) |

## Assumptions: one force evaluation per load of the bodies

1. P2P uses the M2L scratch (`m2l_wr` … `m2l_li`), and `m2l_apply` relies on the zero slots of W (l < |m|), which only
   the `@zeros` load sets: a second evaluation without a reload gives wrong M2L results.
2. `tsc_first` is never reset: marker 1 of every step is lost from the second evaluation on.
3. The `fmm_done` step IDs are absolute and never cleared: a loop needs IDs that keep increasing.
4. The forces are zeroed only in `p2m_step`: fine while P2M starts every evaluation.

A time loop must fix these first.

## Decision IDs in the comments

| ID | meaning |
|---|---|
| D17 | the earlier message transport (credits, relays), removed; in the history only |
| D20 | M2L consumed one pair per run of `consume_task` |
| D21 | skip the M2L of empty source boxes and of empty leaf targets |
| D22 | M2L as a sweep of the 7 × 7 window |
| D30 | P2P as a sweep of the 3 × 3 window |
| D31 | merged walk: the ±3 stops of a row and of a column as one |
| D32 | full sweep: M2M / L2L as masked shifts, coarse M2L levels compacted (gather, sweep, scatter) |
| A | W computed once per (stop, dz), reused by every pair with that vector; W(−dz) by a sign flip (`m2l_zflip`) |

## Checking a change

The offline mirrors and models of this code live in the development environment, not in this repository; with the
repository as first argument and `--variant plain`: the sweep and shift mirrors, `g2_model`, `t_verify_z`. On the
device, a run passes on its `OVERALL: PASS` line: the counters of every PE and pass against `zmp_tables`, the leaf
local expansions against `fmm_ref`, the forces against a direct sum.
