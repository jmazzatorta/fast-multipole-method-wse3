# fast-multipole-method-wse3

A **2.5D Fast Multipole Method** (FMM) for the gravitational N-body problem on the **Cerebras WSE-3**, written in
CSL. The domain is a cube of C³ leaf cells; every plane column (x, y) of C cells along z is cut into chunks of ZP
cells, one chunk per processing element (PE), so the 3D octree lives on the 2D fabric. Every FMM operator (P2M,
M2M, M2L, L2L, L2P, P2P) runs on the device, in Cartesian solid harmonics of order P (4 or 5).

The device code comes in two versions that share the host code:

| version | directory | what it is | 128³, 16.8 M bodies | force error median / max |
|---|---|---|---|---|
| plain | [`src/`](src/README.md) | the readable version: every pass a sweep or a masked shift, the M2L operator computed once per translation vector | 39.09 Mcycles = 52.1 ms | 3.27e-4 / 5.04e-3 |
| optimized | [`src-opt/`](src-opt/OPTIMIZATIONS.md) | the plain version + unrolled M2L apply, narrow copies of the operator, buffer sharing, packed tables, degree-5 level-2 locals, idle columns sharing the coarse M2L, half-precision M2L operands | **21.90 Mcycles = 29.2 ms** | 1.58e-4 / 2.00e-3 |

(P = 4, 262 144 PEs, error against a direct sum on 400 sampled targets; on 4 000 targets the optimized version has
median 1.64e-4, max 4.69e-3.) Read `src/` first, with its guide [`src/README.md`](src/README.md); `src-opt/` is for
speed, and [`src-opt/OPTIMIZATIONS.md`](src-opt/OPTIMIZATIONS.md) explains each optimization with its measured gain
and cost. The plain version leaves 5 738 B free per PE at 128³ (the optimized one 236 B): it is the base for new work.

This is the FMM half of a bachelor's thesis (Sapienza University of Rome, 2026) that compares it with a direct O(N²)
solver on the same machine ([nbody-n2-wse3](https://github.com/jmazzatorta/nbody-n2-wse3)) and with GPU and CPU codes.

> **Target environment.** The scripts target the **appliance (Wafer-Scale Cluster) version of the Cerebras SDK** as
> deployed on the **Argonne Leadership Computing Facility (ALCF) Cerebras CS-3 cluster**: they drive the Python
> appliance client (`cerebras.sdk.client`, `SdkCompiler` / `SdkRuntime`), not the containerised `cslc` / `cs_python`
> flow.

---

## Performance

At 128³ cells with 16.8 M bodies (8 per cell on average, P = 4, 262 144 PEs) the device time of one force evaluation
is 29.2 ms with the optimized version and 52.1 ms with the plain one (0.75 GHz). Earlier versions of the same
algorithm: 320 ms (`fmm-thesis-v1`, message transport) and 59.6 ms (`fmm-v2`, all sweeps and shifts).

---

## How it works

### Mapping

`pe_map.py` places the columns on the fabric in blocks: a block of `2^lbw × 2^lbh` PEs holds the C / ZP chunks of one
column, walked as a snake so that consecutive chunks (z neighbours) are fabric neighbours. The rectangle is
`(C · 2^lbw) × (C · 2^lbh)` PEs: with ZP = C (`--zp` default) one PE per column, the C × C mesh. `layout.csl` decodes
each PE's (x, y, chunk) from its fabric position, so one compile serves every PE.

### Passes

The host launches the steps in order (or once, with `--one-launch`, and a device barrier chains them):

```
P2M -> M2M (H-2 passes, down to level 2) -> M2L (levels H .. 2) -> L2L (H-2 passes) -> P2P -> L2P
```

with H = log2 C: 3H - 4 passes between P2M and L2P (the list is in `fmm_passes.py`). Each PE writes the id of a finished step into `fmm_done`, and the
next step starts when every PE has finished: the barrier between passes.

### Transport

No message carries a header and no PE routes for another one: every transfer moves one buffer one PE on a static
neighbour route (`lane.csl`, four directions, `xport.csl`), and both ends know it from their own position.

- **M2L as a sweep:** the expansions of a level walk the 7 × 7 interaction window in a fixed order of stops, every PE
  in lockstep; at each stop a PE applies the translations it owns. The ±3 branches of a row and of a column run
  together ("merged walk"), and the levels coarser than a chunk are first gathered onto a compact grid.
- **P2P as a sweep** of the 3 × 3 neighbourhood, carrying the bodies of a cell instead of an expansion.
- **M2M and L2L as masked shifts:** a reduction towards the parent's owner and a broadcast back.

Every PE runs the same operation sequence and both ends of a link see the same transfers in the same order, which
is what keeps it free of deadlock without credits.

### Checks

`appliance_run.py` checks every run against the host's model of it: per PE and per pass, the stops, sends, receives
and work items counted on the device against `zmp_tables.py`; the leaf local expansions against the NumPy FMM of
`fmm_ref.py`; the forces against a direct N-body sum on sampled targets (`--check-sample`). A run passes on its
`OVERALL: PASS` line.

---

## Repository layout

```
README.md, LICENSE
appliance_compile.py   compile on the appliance -> compiled/<label>/ (--variant plain|opt selects src/ or src-opt/)
appliance_run.py       bodies in, run, checks -> runs/<label>_runNN/ (the variant comes from the build)
fmm_passes.py          pass list, P2P cells per piece
zmp_tables.py          the sweep and shift programs and the expected counts per PE
pe_map.py              (x, y, z) <-> fabric PE
fmm_tables.py          operator tables, parametric in P
fmm_ref.py             NumPy reference: the FMM step by step and the direct sum
src/                   plain device code + README.md (developer guide)
src-opt/               optimized device code + OPTIMIZATIONS.md, m2l_unroll.py (generator of its unrolled M2L apply)
```

Both device directories hold the same eight files:

| file | role |
|---|---|
| `layout.csl` | layout: the PE rectangle, each PE's (x, y, chunk) from the block snake, memcpy |
| `pe.csl` | per-PE program: the passes (sweeps, shifts, z-local work), counters, `fmm_done`, cycle counter |
| `constants.csl` | sizes and IDs: P, buffer sizes, ZP, lane task IDs |
| `geometry.csl` | box geometry per level |
| `kernels.csl` | the FMM math: solid harmonics, translations, L2P |
| `xport.csl`, `lane.csl` | raw transfers on the four neighbour lanes |
| `barrier.csl` | device barrier between steps (`--one-launch`) |

`geometry.csl`, `xport.csl`, `lane.csl` and `barrier.csl` are identical in the two directories; a fix to one goes to
both.

---

## Running

Requirements: access to a Cerebras Wafer-Scale Cluster with the SDK appliance client (ALCF CS-3 here), its Python venv
activated, NumPy.

### Compile

```bash
# positional: C (cells per side), MB (max bodies per leaf cell)
python3 appliance_compile.py 32 16 --variant plain --zp 8 --block-lbw 1 --label PL_K32   # 32^3, 64 x 64 PEs
python3 appliance_compile.py 128 12 --variant plain --zp 8 --block-lbw 2 --label PL_K128 # 128^3, 512 x 512 PEs
python3 appliance_compile.py 128 12 --variant opt --zp 8 --block-lbw 2 --label OP_K128
python3 appliance_compile.py 128 12 --variant plain --P 5 --zp 8 --block-lbw 2 --label PL_K128P5
```

Options: `--variant` (required) `plain` or `opt`, `--P` expansion order (4 default, 5 fits up to 128³ MB12), `--zp`
leaf cells per PE along z (a power of two dividing C; default C), `--block-lbw` log2 of the block width,
`--sweep-lmin` the lowest M2L level swept at its own pitch (default: the version's rule), `--offsets X,Y` fabric
offsets (default 4,1). Output in `compiled/<label>/`.

### Run

```bash
python3 appliance_run.py --label PL_K32 --nbodies 131072 --seed 0              # random bodies, full checks
python3 appliance_run.py --label OP_K128 --bodies bodies.npy --cell-size 0.0078125 \
        --one-launch --no-leaf-check                                          # timing run
```

`--bodies` is an `(N, 4)` `.npy` of `x, y, z, q`, in internal units `[0, 512)` or, with `--cell-size`, in physical
units `[0, C · cell size)`; a cell may hold at most MB bodies. Each run writes `runs/<label>_runNN/` with
`device_data.npz` (forces, per-PE counters, per-step cycle counters) and `forces_phys.npy`. The per-step cycle
counters are printed as a table (`dur max` = the slowest PE).

`--defer-checks` saves the device data and stops; `--verify-only RUN_DIR` runs the checks later, without the device.
The run reads the version from the build and stores it in `device_data.npz`; the checks follow it (for example the
optimized version's half-precision M2L is checked with a wider leaf tolerance).

---

## Environment notes

- `SdkRuntime(artifact, simulator=False)`; the cluster resolves the CS-3. `--simulator` runs the same artifact on the
  SDK fabric simulator (small C only).
- Host ↔ device transfers are split into bands of PE rows below 2 GiB (gRPC limit), `--memcpy-max-kib`.
- Milliseconds use a 0.75 GHz clock, measured on the ALCF CS-3 systems from host times against device cycle counts.

---

## License

MIT, see [LICENSE](LICENSE).
