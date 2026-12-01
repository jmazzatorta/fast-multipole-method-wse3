# fast-multipole-method-wse3

A **2.5D Fast Multipole Method** (FMM) for the gravitational N-body problem on the **Cerebras WSE-3**, written in
CSL. The domain is a cube of C³ leaf cells; every plane column (x, y) of C cells along z is cut into chunks of ZP
cells, one chunk per processing element (PE), so the 3D octree lives on the 2D fabric. Every FMM operator (P2M,
M2M, M2L, L2L, L2P, P2P) runs on the device, in Cartesian solid harmonics of order P (4 or 5).

This is the FMM half of a bachelor's thesis (Sapienza University of Rome, 2026) that compares it with a direct O(N²)
solver on the same machine ([nbody-n2-wse3](https://github.com/jmazzatorta/nbody-n2-wse3)) and with GPU and CPU codes.

> **Target environment.** The scripts target the **appliance (Wafer-Scale Cluster) version of the Cerebras SDK** as
> deployed on the **Argonne Leadership Computing Facility (ALCF) Cerebras CS-3 cluster**: they drive the Python
> appliance client (`cerebras.sdk.client`, `SdkCompiler` / `SdkRuntime`), not the containerised `cslc` / `cs_python`
> flow.

---

## Versions

| tag | code | what it is |
|---|---|---|
| `fmm-thesis-v1` | `1316509` | the code of the thesis; every FMM number in the thesis comes from it |
| `fmm-thesis-v1-profile` | `c51ae90` | the same code with time counters (`--profile`), the thesis profile figures |
| `fmm-v2` | `62cbf12` (`main`) | the code after the thesis: the transport rewritten as static lockstep transfers (below) |

At 128³ cells with 16.8 M bodies (8 per cell, P = 4, 262 144 PEs) the device time of one force evaluation is
240 Mcycles (320 ms at 0.75 GHz) with `fmm-thesis-v1` and **44.7 Mcycles (60 ms)** with `fmm-v2`, at the same
accuracy (median relative force error about 3.3e-4 against a direct sum on sampled targets). With `fmm-v2` the time
repeats from run to run; with the thesis code the P2P pass varied by about 50% (223–330 ms over five runs).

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

### Transport (`fmm-v2`)

No message carries a header and no PE routes for another one: every transfer moves one buffer one PE on a static
neighbour route (`lane.csl`, four directions, `xport.csl`), and both ends know it from their own position.

- **M2L as a sweep:** the expansions of a level walk the 7 × 7 interaction window in a fixed order of stops, every PE
  in lockstep; at each stop a PE applies the translations it owns. The ±3 branches of a row and of a column run
  together ("merged walk"), and the levels coarser than a chunk are first gathered onto a compact grid.
- **P2P as a sweep** of the 3 × 3 neighbourhood, carrying the bodies of a cell instead of an expansion.
- **M2M and L2L as masked shifts:** a reduction towards the parent's owner and a broadcast back.

Every PE runs the same operation sequence and both ends of a link see the same transfers in the same order, which
is what keeps it free of deadlock without credits. The thesis code (`fmm-thesis-v1`) used a message transport with
credits and relays for M2M, L2L, P2P and the coarse M2L levels, and a sweep for the fine M2L levels only.

### Checks

`appliance_run.py` checks every run against the host's model of it: per PE and per pass, the stops, sends, receives
and work items counted on the device against `zmp_tables.py`; the leaf local expansions against the NumPy FMM of
`fmm_ref.py`; the forces against a direct N-body sum on sampled targets (`--check-sample`). A run passes on its
`OVERALL: PASS` line.

---

## Repository layout

| file | role |
|---|---|
| `layout.csl` | layout: the PE rectangle, each PE's (x, y, chunk) from the block snake, memcpy |
| `pe.csl` | per-PE program: the passes (sweeps, shifts, z-local work), counters, `fmm_done`, cycle counter |
| `constants.csl` | sizes and IDs: P, buffer sizes, ZP, lane task IDs |
| `geometry.csl` | box geometry per level |
| `kernels.csl` | the FMM operators (solid harmonics, translations, P2P, L2P) |
| `xport.csl`, `lane.csl` | raw transfers on the four neighbour lanes |
| `barrier.csl` | device barrier between steps (`--one-launch`) |
| `appliance_compile.py` | compile on the appliance → `compiled/<label>/` |
| `appliance_run.py` | bodies in, run, checks, `runs/<label>_runNN/` |
| `fmm_passes.py` | pass list, P2P cells per piece |
| `zmp_tables.py` | the sweep and shift programs and the expected counts per PE |
| `pe_map.py` | (x, y, z) ↔ fabric PE |
| `fmm_tables.py` | operator tables, parametric in P |
| `fmm_ref.py` | NumPy reference: the FMM step by step and the direct sum |

---

## Running

Requirements: access to a Cerebras Wafer-Scale Cluster with the SDK appliance client (ALCF CS-3 here), its Python venv
activated, NumPy.

### Compile

```bash
# positional: C (cells per side), MB (max bodies per leaf cell)
python3 appliance_compile.py 32 16 --zp 8 --block-lbw 1 --label K32          # 32^3, 64 x 64 PEs
python3 appliance_compile.py 128 12 --zp 8 --block-lbw 2 --label K128        # 128^3, 512 x 512 PEs
python3 appliance_compile.py 128 12 --P 5 --zp 8 --block-lbw 2 --label K128P5
```

Options: `--P` expansion order (4 default, 5 fits up to 128³ MB12), `--zp` leaf cells per PE along z (a power of two
dividing C; default C), `--block-lbw` log2 of the block width, `--offsets X,Y` fabric offsets (default 4,1),
`--profile` (time counters, see the `fmm-thesis-v1-profile` tag). Output in `compiled/<label>/`.

### Run

```bash
python3 appliance_run.py --label K32 --nbodies 131072 --seed 0                 # random bodies, full checks
python3 appliance_run.py --label K128 --bodies bodies.npy --cell-size 0.0078125 \
        --one-launch --no-leaf-check                                          # timing run
```

`--bodies` is an `(N, 4)` `.npy` of `x, y, z, q`, in internal units `[0, 512)` or, with `--cell-size`, in physical
units `[0, C · cell size)`; a cell may hold at most MB bodies. Each run writes `runs/<label>_runNN/` with
`device_data.npz` (forces, per-PE counters, per-step cycle counters) and `forces_phys.npy`. The per-step cycle
counters are printed as a table (`dur max` = the slowest PE).

`--defer-checks` saves the device data and stops; `--verify-only RUN_DIR` runs the checks later, without the device.

---

## Environment notes

- `SdkRuntime(artifact, simulator=False)`; the cluster resolves the CS-3. `--simulator` runs the same artifact on the
  SDK fabric simulator (small C only).
- Host ↔ device transfers are split into bands of PE rows below 2 GiB (gRPC limit), `--memcpy-max-kib`.
- Milliseconds use a 0.75 GHz clock, measured on the ALCF CS-3 systems from host times against device cycle counts.

---

## License

MIT, see [LICENSE](LICENSE).
