#!/usr/bin/env python3
"""Host side of the pass programs: geometry of the z-split mapping, and the per-PE
counters every pass must leave on the device (pe.csl SWEEP and SHIFT, D32).

Each plane column (x, y) of C leaf cells along z is cut into NK = C / ZP chunks
of ZP cells; chunk k of column (x, y) is one PE, placed on the fabric by
pe_map.PeMap (block of NK PEs per column, snake order).

Box ownership. A level-l box (bx, by, bz) has height e = 2**(H - l) cells; it
belongs to the plane column of its representative (bx << (H-l), by << (H-l))
and to the chunk of its lowest cell, k = (bz * e) // ZP:
  e <= ZP : a chunk holds ZP / e consecutive boxes of every level-l column;
  e >  ZP : only every (e / ZP)-th chunk holds one box (the z-rep).

Every pass is a lockstep program on the static lanes, the same on every PE, with no
message table (the D17 tables this module generated before are in the history of fmm/):
  M2L levels >= sweep_lmin and P2P: sweeps (sweep_walk, sweep_expected);
  M2L levels below it (boxes taller than ZP, or ZP tall with D43): compacted, gather + sweep + scatter
      (coarse_shifts; counted in sweep_expected);
  M2 levels (m2_level, D40, opt only): broadcast + sweep on the 2 x 2 helper columns + reduce
      (m2_shifts; counted in sweep_expected);
  M2M and L2L: masked shifts (shift_phases, shift_expected).

The two device versions (VARIANTS: plain = src/, opt = src-opt/) share all of this except
the M2 levels and the sweep_lmin rule (D43 / D44), which exist in opt only: configure()
takes the variant and every opt-only feature tests VARIANT, never the order P.

    python3 zmp_tables.py --variant=plain|opt [MB] [C] [P] [ZP]     the expected counters per pass, totals
"""
import sys

import numpy as np

import fmm_passes as S
from pe_map import PeMap


VARIANTS = ("plain", "opt")     # index = layout.csl param `variant`
VARIANT = None
ZP = 0
MAP = None
PES = []                # every PE, fabric (fx, fy), row-major
SWEEP_LMIN = 0          # M2L levels >= this are swept at their own pitch, the others compacted


def default_sweep_lmin(h, lzp, variant):
    """plain: max(2, H - log2 ZP) (D32), boxes taller than ZP compacted. opt: D43 where the level of boxes
    ZP tall exists (>= 2) and ZP is 2 or 8+ (measured on ZP 8 and 2); else D32. ZP 4 keeps D32 (D44:
    128^3 ZP4 lmin 5 is 0.5% faster than D43's 6, same forces)."""
    if variant == "opt" and h - lzp >= 2 and lzp >= 1 and lzp != 2:
        return h - lzp + 1
    return max(2, h - lzp)


def device_sweep_lmins(h, lzp, variant):
    """The sweep_lmin values the device of `variant` accepts (pe.csl comptime): D32's max(2, H - log2 ZP);
    opt also H - log2 ZP + 1 when that is > 2 (D43)."""
    d32 = max(2, h - lzp)
    return (d32, h - lzp + 1) if variant == "opt" and h - lzp + 1 > 2 else (d32,)


def configure(c, p, zp, lbw=None, sweep_lmin=None, *, variant):
    """Mesh side c, order p, zp leaf cells per PE (power of two, zp | c);
    lbw: log2 of the block width (pe_map.block_shape; default square-ish);
    sweep_lmin: lowest M2L level swept at its own pitch; the levels below are compacted
    (default: default_sweep_lmin of the variant);
    variant: the device version, plain (src/) or opt (src-opt/)."""
    global VARIANT, ZP, MAP, PES, SWEEP_LMIN
    assert variant in VARIANTS, variant
    VARIANT = variant
    S.configure(c, p)
    assert zp & (zp - 1) == 0 and 1 <= zp <= c
    ZP = zp
    MAP = PeMap(c, c, c, zp, lbw)
    PES = [(fx, fy) for fy in range(MAP.height) for fx in range(MAP.width)]
    SWEEP_LMIN = default_sweep_lmin(S.TREE_H, MAP.lzp, variant) if sweep_lmin is None else sweep_lmin
    # Every chunk of a holder column holds boxes on a swept level (pe.csl comptime).
    assert 2 <= SWEEP_LMIN <= S.TREE_H + 1 and SWEEP_LMIN + MAP.lzp >= S.TREE_H, \
        f"sweep_lmin {SWEEP_LMIN}: a swept level needs at least 1 box per PE"


def swept(pi):
    """An M2L level >= sweep_lmin, or P2P: a sweep at the level's own pitch."""
    return S.is_sweep(pi, SWEEP_LMIN)


def shifted(pi):
    """M2M and L2L move by masked shifts (pe.csl SHIFT, D32)."""
    return S.is_shift(pi)


def compact_level(lv):
    """An M2L level below sweep_lmin: boxes taller than ZP (D32), or exactly ZP tall (D43)."""
    return lv < SWEEP_LMIN


def compacted(pi):
    """A coarse M2L level (compact_level): gather, compact sweep, scatter (D32)."""
    name, lv = S.PASSES[pi]
    return name.startswith("M2L") and compact_level(lv)


def m2_level(lv):
    """src-opt/pe.csl m2_level (D40, opt only): a swept M2L level with at least 2 boxes per chunk, boxes
    at least 2 columns wide, level 3 or above: the 2 x 2 corner columns of each holder's square share it."""
    return VARIANT == "opt" and 3 <= lv < S.TREE_H and lv >= SWEEP_LMIN and S.TREE_H - lv < MAP.lzp


def m2_helper(tz, dz):
    """pe.csl sw_consume on an M2 level: the helper id taking pair (target z, dz)."""
    return ((tz & 1) << 1) | (abs(dz) & 1)


def height(level):
    return 1 << (S.TREE_H - level)


def chunk_of(level, bz):
    """Chunk holding level-`level` box bz (chunk of its lowest cell)."""
    return (bz * height(level)) // ZP


def pe_of(col, k):
    """Fabric coordinates of chunk k of plane column col."""
    fx, fy, _ = MAP.cell_to_pe(col[0], col[1], k * ZP)
    return fx, fy


def owned(level, k):
    """Level boxes held by chunk k (sorted)."""
    nb = 1 << level
    return [bz for bz in range(nb) if chunk_of(level, bz) == k]


# ---------------------------------------------------------------------------
# Sweeps (swept M2L levels and P2P): the program of a pass, common to all PEs, and its
# counters. pc: cells per P2P piece (fmm_passes.p2p_cells) for the P2P sweep, None for M2L.
# ---------------------------------------------------------------------------
STEP = ((1, 0), (-1, 0), (0, -1), (0, 1))     # E, W, N, S (fabric y grows south)


def sweep_geometry(lv, pc=None):
    """(pieces, pitch x, pitch y) of the swept level lv (P2P: own pieces + 2 ghosts)."""
    if pc is not None:
        return -(-ZP // pc) + (0 if MAP.nk == 1 else 2), MAP.bw, MAP.bh
    if compact_level(lv):                # compact level: one box per PE, pitch 1
        return 3, MAP.bw, MAP.bh
    n = max(1, ZP >> (S.TREE_H - lv))
    s = S.stride(lv)
    ghosts = 0 if MAP.nk == 1 else 1 if n >= 2 else 2
    return ((n + 3) >> 2) + ghosts, s * MAP.bw, s * MAP.bh


def sweep_walk(lv, rp=2):
    """The ops of one walk (pe.csl sw_next_stop order), the same for every piece. rp: plain
    window radius, 2 for M2L (then the merged +-3 pair, D31), 1 for P2P (no pair).
    ("s", dx, dy) a stop; ("h", d, tx, ty, xs) a hop in direction d with the moving buffer
    at displacement (tx, ty) before it. In the merged column, xs is True and the PE's
    sel_x * pitch adds to tx; dx or dy None at a merged stop: sel (sweep_sel). The silent
    -3 positions have hops and no stop."""
    _, px, py = sweep_geometry(lv)
    pair = rp == 2
    ops = []

    def edge(d, x0, y0, xs=False):
        p = py if d >= 2 else px
        for h in range(p):
            ops.append(("h", d, x0 + STEP[d][0] * h, y0 + STEP[d][1] * h, xs))

    def column(dx):
        xs = dx is None
        x0 = 0 if xs else dx * px
        ops.append(("s", dx, 0))
        for sg, d in ((-1, 2), (1, 3)):
            for a in range(1, rp + 1):
                edge(d, x0, sg * (a - 1) * py, xs)
                ops.append(("s", dx, sg * a))
        if pair:
            edge(2, x0, -rp * py, xs)
            edge(3, x0, rp * py, xs)
            ops.append(("s", dx, None))

    column(0)
    for sg, d in ((1, 0), (-1, 1)):
        for a in range(1, rp + 1):
            edge(d, sg * (a - 1) * px, 0)
            column(sg * a)
    if pair:
        edge(1, -rp * px, 0)
        edge(0, rp * px, 0)
        column(None)
    return ops


def sweep_sel(fx, fy, lv):
    """Per PE: the displacement in boxes taken at a merged stop, x and y (pe.csl sw_selx,
    sw_sely): 3 for an odd box coordinate, -3 for an even one (a compact level: the column)."""
    sh = 0 if compact_level(lv) else S.TREE_H - lv
    bx, by = (fx >> MAP.lbw) >> sh, (fy >> MAP.lbh) >> sh
    return np.where(bx & 1, 3, -3), np.where(by & 1, 3, -3)


def sweep_origin_ok(ox, oy, lv):
    """Per PE (arrays or scalars) of origin (ox, oy) a holder: pe.csl sw_origin_ok
    at level lv (a compact level: the origin on the compact grid)."""
    if compact_level(lv):
        nb = 1 << lv
        ox_, oy_ = np.clip(ox, 0, MAP.width - 1), np.clip(oy, 0, MAP.height - 1)
        return (ox >= 0) & (ox < MAP.width) & (oy >= 0) & (oy < MAP.height) \
            & ((ox_ >> MAP.lbw) < nb) & ((oy_ >> MAP.lbh) < nb) & (_chunk(ox_, oy_) < nb)
    m = S.stride(lv) - 1
    lim = 2 if m2_level(lv) else 1         # an M2 level: the 2 x 2 helper columns hold copies
    return (ox >= 0) & (ox < MAP.width) & (oy >= 0) & (oy < MAP.height) \
        & (((ox >> MAP.lbw) & m) < lim) & (((oy >> MAP.lbh) & m) < lim)


def sweep_hop_parts(fx, fy, op, lv):
    """Arrays fx, fy of PEs, a hop op at level lv: (does it send, does it receive),
    per PE."""
    _, d, tx, ty, xs = op
    if xs:
        tx = tx + sweep_sel(fx, fy, lv)[0] * sweep_geometry(lv)[1]
    ex, ey = STEP[d]
    nx, ny = fx + ex, fy + ey
    do_tx = sweep_origin_ok(fx - tx, fy - ty, lv) & (nx >= 0) & (nx < MAP.width) \
        & (ny >= 0) & (ny < MAP.height)
    return do_tx, sweep_origin_ok(fx - tx - ex, fy - ty - ey, lv)


def sweep_z_ops(lv, pc=None):
    """The z stage of swept level lv: ("z", up, j, one, nk) hop j of a direction; one: n = 1;
    nk: the chunks taking part (a compact level: nb). P2P: one hop up (before the ghost
    piece lo) and one down (before hi), each the M2L n >= 2 hop."""
    if MAP.nk == 1:
        return []
    if pc is not None:
        return [("z", True, 1, False, MAP.nk), ("z", False, 1, False, MAP.nk)]
    one = (ZP >> (S.TREE_H - lv)) <= 1
    nk = 1 << lv if compact_level(lv) else MAP.nk
    return [("z", up, j, one, nk) for up in (True, False) for j in (range(1, 4) if one else (1,))]


def _snake_dir(a, b):
    """Direction of travel from chunk a to the adjacent chunk b."""
    (ax, ay), (bx, by) = MAP.k_to_kxy(a), MAP.k_to_kxy(b)
    return 0 if bx > ax else 1 if bx < ax else 2 if by < ay else 3


def sweep_z_parts(fx, fy, op):
    """Arrays fx, fy of PEs, a z hop: (does it send, does it receive, direction of
    the send, direction of travel of the receive), per PE (pe.csl sw_start_z). A
    direction is meaningful only where that part exists."""
    _, up, j, one, nk = op
    kx, ky = fx & (MAP.bw - 1), fy & (MAP.bh - 1)
    k = (ky << MAP.lbw) | np.where(ky & 1, (MAP.bw - 1) - kx, kx)
    sg = 1 if up else -1

    def moves(ko):
        ok = (ko >= 0) & (ko < nk)
        return ok & (j <= np.where(((ko & 1) == 0) == up, 3, 2)) if one else ok

    do_tx = moves(k - sg * (j - 1)) & (k + sg >= 0) & (k + sg < nk)
    do_rx = moves(k - sg * j) & (k < nk)
    out_dir = np.array([_snake_dir(c, c + sg) if 0 <= c + sg < MAP.nk else 0 for c in range(MAP.nk)])
    in_dir = np.array([_snake_dir(c - sg, c) if 0 <= c - sg < MAP.nk else 0 for c in range(MAP.nk)])
    return do_tx, do_rx, out_dir[k], in_dir[k]


def sweep_program(lv, pc=None):
    """Every op of a pass in order, for one PE's replay (tools/hang_report.py)."""
    if pc is None:
        return sweep_z_ops(lv) + sweep_walk(lv) * sweep_geometry(lv)[0]
    walk = sweep_walk(lv, 1)
    ops = walk * -(-ZP // pc)
    for z in sweep_z_ops(lv, pc):
        ops += [z] + walk
    return ops


def sweep_op_parts(fx, fy, op, lv):
    """Arrays fx, fy of PEs, an op of sweep_program: a stop (has data, False); a hop
    sweep_hop_parts; a z hop sweep_z_parts without the direction."""
    if op[0] == "z":
        return sweep_z_parts(fx, fy, op)[:2]
    if op[0] == "s":
        return sweep_stop_ok(fx, fy, op, lv), np.zeros_like(fx, dtype=bool)
    return sweep_hop_parts(fx, fy, op, lv)


def sweep_stop_ok(fx, fy, op, lv):
    """Arrays fx, fy of PEs, a stop op: the piece there has a holder origin (a stop with
    data, pass_stats[0])."""
    _, px, py = sweep_geometry(lv)
    sx, sy = sweep_sel(fx, fy, lv)
    dx = sx if op[1] is None else op[1]
    dy = sy if op[2] is None else op[2]
    return sweep_origin_ok(fx - dx * px, fy - dy * py, lv)


def sweep_expected(pi, max_bodies_pe=None):
    """(H, W, 4) expected pass_stats[0..3] of swept pass pi: stops with data,
    horizontal sends, vertical sends, receives. [4] is appliance_run.expected_work.
    max_bodies_pe: needed for the P2P sweep (cells per piece)."""
    name, lv = S.PASSES[pi]
    pc = S.p2p_cells(max_bodies_pe) if name == "P2P" else None
    fy, fx = np.mgrid[0:MAP.height, 0:MAP.width]
    exp = np.zeros((MAP.height, MAP.width, 4), dtype=np.int64)
    pieces = sweep_geometry(lv, pc)[0]
    for op in sweep_walk(lv, 2 if pc is None else 1):
        if op[0] == "s":
            exp[:, :, 0] += sweep_stop_ok(fx, fy, op, lv)
        else:
            do_tx, do_rx = sweep_hop_parts(fx, fy, op, lv)
            exp[:, :, 1 if op[1] < 2 else 2] += do_tx
            exp[:, :, 3] += do_rx
    exp *= pieces
    for op in sweep_z_ops(lv, pc):
        do_tx, do_rx, d, _ = sweep_z_parts(fx, fy, op)
        exp[:, :, 1] += do_tx & (d < 2)
        exp[:, :, 2] += do_tx & (d >= 2)
        exp[:, :, 3] += do_rx
    if pc is None and compact_level(lv):
        # a compact level: the gather and the scatter around the sweep ([0]: shifts ended)
        for sc in (False, True):
            exp += _shift_counts(fx, fy, coarse_shifts(pi, sc))[:, :, :4]
    if pc is None and m2_level(lv):
        # an M2 level: the broadcast and the reduce around the sweep
        n = ZP >> (S.TREE_H - lv)
        for red in (False, True):
            exp += _shift_counts(fx, fy, m2_shifts(pi, red), [min(4, n - f) for f in range(0, n, 4)])[:, :, :4]
    return exp


# ---------------------------------------------------------------------------
# Shift passes (M2M, L2L; pe.csl SHIFT, D32): phases of masked shifts, and their counters.
# ---------------------------------------------------------------------------
def _chunk(fx, fy):
    kx, ky = fx & (MAP.bw - 1), fy & (MAP.bh - 1)
    return (ky << MAP.lbw) | np.where(ky & 1, (MAP.bw - 1) - kx, kx)


def _held(lv, k):
    return ((k << MAP.lzp) & (height(lv) - 1)) == 0


def shift_phases(pi):
    """[(direction 0..3 or "up" / "dn", hops, predicate(ox, oy, ok) on arrays)] of shift pass pi
    (pe.csl sf_phase_kind, sf_pred): M2M z?, x, y (reduce, add); L2L y, x, z? (broadcast, copy)."""
    name, lv = S.PASSES[pi]
    s = height(lv + 1)
    mc = max(1, s // ZP)
    z = 2 * s > ZP
    m1, m2 = s - 1, 2 * s - 1
    if name.startswith("M2M"):
        ph = [("dn", mc, lambda x, y, k: ((x & m1) == 0) & ((y & m1) == 0) & ((k & (2 * mc - 1)) == mc))] if z else []
        ph.append((1, s * MAP.bw, lambda x, y, k: _held(lv, k) & ((x & m2) == s) & ((y & m1) == 0)))
        ph.append((2, s * MAP.bh, lambda x, y, k: _held(lv, k) & ((x & m2) == 0) & ((y & m2) == s)))
        return ph
    ph = [(3, s * MAP.bh, lambda x, y, k: _held(lv, k) & ((x & m2) == 0) & ((y & m2) == 0)),
          (0, s * MAP.bw, lambda x, y, k: _held(lv, k) & ((x & m2) == 0) & ((y & m1) == 0))]
    if z:
        ph.append(("up", mc, lambda x, y, k: ((x & m1) == 0) & ((y & m1) == 0) & ((k & (2 * mc - 1)) == 0)))
    return ph


def shift_hop_parts(fx, fy, d, pred, t):
    """Arrays fx, fy of PEs, hop t of a shift in direction d: (send, receive, direction of the
    send) per PE (pe.csl sf_start_hop)."""
    k = _chunk(fx, fy)
    x, y = fx >> MAP.lbw, fy >> MAP.lbh

    def ok_at(tt):
        if d in ("up", "dn"):
            ko = k - tt if d == "up" else k + tt
            v = (ko >= 0) & (ko < MAP.nk)
            return v & pred(x, y, np.clip(ko, 0, MAP.nk - 1))
        ex, ey = STEP[d]
        ox, oy = fx - ex * tt, fy - ey * tt
        v = (ox >= 0) & (ox < MAP.width) & (oy >= 0) & (oy < MAP.height)
        ox, oy = np.clip(ox, 0, MAP.width - 1), np.clip(oy, 0, MAP.height - 1)
        return v & pred(ox >> MAP.lbw, oy >> MAP.lbh, _chunk(ox, oy))
    if d in ("up", "dn"):
        sg = 1 if d == "up" else -1
        nb = (k + sg >= 0) & (k + sg < MAP.nk)
        out_dir = np.array([_snake_dir(c, c + sg) if 0 <= c + sg < MAP.nk else 0 for c in range(MAP.nk)])[k]
    else:
        ex, ey = STEP[d]
        nb = (fx + ex >= 0) & (fx + ex < MAP.width) & (fy + ey >= 0) & (fy + ey < MAP.height)
        out_dir = np.full(fx.shape, d)
    return ok_at(t) & nb, ok_at(t + 1), out_dir


def coarse_shifts(pi, scatter):
    """[(direction, hops, predicate)] of the gather (scatter False) or scatter of a compact
    M2L pass, one entry per shift (pe.csl sf_coarse_begin, sf_pred)."""
    _, lv = S.PASSES[pi]
    s, nb = height(lv), 1 << lv
    mc = s // ZP

    def at(v, done, j, step, unit):
        u = v + done * step
        return ((u % unit) == 0) & (u // unit >= j) & (u // unit < nb)
    phases = ("x", "y", "z")[:3 if mc > 1 else 2]          # no z phase for boxes ZP tall (D43)
    phases = phases if not scatter else phases[::-1]
    out = []
    for ph in phases:
        js = range(1, nb) if not scatter else range(nb - 1, 0, -1)
        for j in js:
            done = j - 1 if not scatter else j
            if ph == "x":
                d, hops = (1 if not scatter else 0), (s - 1) * MAP.bw
                pred = (lambda j, done: lambda x, y, k: at(x, done, j, s - 1, s) & ((y % s) == 0) & ((k % mc) == 0))(j, done)
            elif ph == "y":
                d, hops = (2 if not scatter else 3), (s - 1) * MAP.bh
                pred = (lambda j, done: lambda x, y, k: (x < nb) & at(y, done, j, s - 1, s) & ((k % mc) == 0))(j, done)
            else:
                d, hops = ("dn" if not scatter else "up"), mc - 1
                pred = (lambda j, done: lambda x, y, k: (x < nb) & (y < nb) & at(k, done, j, mc - 1, mc))(j, done)
            out.append((d, hops, pred))
    return out


def m2_shifts(pi, reduce):
    """[(direction, hops, predicate)] of the broadcast (reduce False: x east, y south, copy) or the
    reduce (y north, x west, add) of an M2 level, one column each (pe.csl sf_m2_begin, sf_pred)."""
    _, lv = S.PASSES[pi]
    m = height(lv) - 1
    if not reduce:
        return [(0, MAP.bw, lambda x, y, k: ((x & m) == 0) & ((y & m) == 0)),
                (3, MAP.bh, lambda x, y, k: ((x & m) < 2) & ((y & m) == 0))]
    return [(2, MAP.bh, lambda x, y, k: ((x & m) < 2) & ((y & m) == 1)),
            (1, MAP.bw, lambda x, y, k: ((x & m) == 1) & ((y & m) == 0))]


def _shift_counts(fx, fy, shifts, boxes=(1,)):
    """(H, W, 5) counters of a list of shifts, each run once per piece size in boxes."""
    exp = np.zeros(fx.shape + (5,), dtype=np.int64)
    for d, hops, pred in shifts:
        one = np.zeros(fx.shape + (4,), dtype=np.int64)
        last = None
        for t in range(hops):
            tx, rx, od = shift_hop_parts(fx, fy, d, pred, t)
            one[:, :, 1] += tx & (od < 2)
            one[:, :, 2] += tx & (od >= 2)
            one[:, :, 3] += rx
            last = rx
        for b in boxes:
            exp[:, :, :4] += one
            exp[:, :, 0] += last
            exp[:, :, 4] += last * b
    return exp


def shift_expected(pi):
    """(H, W, 5) expected pass_stats[0..4] of shift pass pi: shifts ended here, horizontal
    sends, vertical sends, receives, boxes added or copied."""
    name, lv = S.PASSES[pi]
    fy, fx = np.mgrid[0:MAP.height, 0:MAP.width]
    n = max(1, ZP >> (S.TREE_H - lv))
    return _shift_counts(fx, fy, shift_phases(pi), [min(4, n - f) for f in range(0, n, 4)])


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    var = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--variant=")]
    assert var, "--variant=plain|opt is required"
    mb = int(args[0]) if len(args) > 0 else 4
    c = int(args[1]) if len(args) > 1 else 32
    p = int(args[2]) if len(args) > 2 else 4
    zp = int(args[3]) if len(args) > 3 else 8
    configure(c, p, zp, variant=var[0])
    print(f"{VARIANT}  C={c}  P={p}  ZP={zp}  NK={MAP.nk}  block {MAP.bw}x{MAP.bh}  sweep_lmin {SWEEP_LMIN}  "
          f"rectangle {MAP.width}x{MAP.height} = {len(PES)} PE  max_bodies_pe={mb}  "
          f"NPASS={S.NPASS}  P2P {S.p2p_cells(mb)} cells/piece")
    print(f"{'pass':7s} {'kind':9s} {'stops/ends':>10s} {'sends-h':>9s} {'sends-v':>9s} {'recv':>9s}")
    for pi, (name, lv) in enumerate(S.PASSES):
        kind = "shift" if shifted(pi) else "compact" if compacted(pi) else "m2" if m2_level(lv) else "sweep"
        e = shift_expected(pi)[:, :, :4] if shifted(pi) else sweep_expected(pi, mb)
        t = [int(e[:, :, i].sum()) for i in range(4)]
        print(f"{name:7s} {kind:9s} {t[0]:10d} {t[1]:9d} {t[2]:9d} {t[3]:9d}")
