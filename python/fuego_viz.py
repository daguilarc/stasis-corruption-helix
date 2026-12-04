#!/usr/bin/env python3
"""Fuego visualizer: random fractals x random tessellations, distorted by the
Froggers fuegoization cascade (Crunchy -> Crispy), colored across ROYGBIV.

The scramble is a vectorized, bit-exact port of
python/dsp/Fuegoize.hpp (vendored from frogg3rs app/dsp/; synth_froggers::dsp::Fuegoize and
FuegoStack::ApplyMusicalRow), including float32 arithmetic, truncating
uint16 casts, std::round (half away from zero) and the UB-free modulo divisor.
verify_port.sh checks it against the C++ header.

Mapping of the synth's model onto the image:
  * Crunchy  - one global knob, scrambles every parameter of every page and
               every page's own Crispy (on crispy row 14) -- same as the synth.
  * Pages    - each tessellation tile belongs to one of 6 pages (tile % 6),
               and each page has its own Crispy knob.
  * Rows     - each visual parameter is a "page parameter" slot 0..13, so it
               gets its own scramble pattern, exactly as knob rows do:
                 0 x coordinate      1 y coordinate     2 fractal value
                 3 tile hue offset   4 edge distance    5 saturation
                 6 brightness        7 spectrum warp

Usage:
  python3 fuego_viz.py --watch                  # live view at http://127.0.0.1:8765/
  python3 fuego_viz.py --size 3000 --seed 7 --out fuego.png
  python3 fuego_viz.py --crunchy 0.4 --fractal julia --tess hex
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from PIL import Image

F32 = np.float32
CRISPY_ROW = 14  # kFroggersCrispySlot
N_PAGES = 6


# ---------------------------------------------------------------------------
# Fuegoization -- port of app/dsp/Fuegoize.hpp
# ---------------------------------------------------------------------------

def fuegoize(value, knob, row, fma=True):
    """Vectorized synth_froggers::dsp::Fuegoize(value, fuegKnob, row).

    value, knob: float arrays/scalars (computed as float32). row: int 0..15
    (the header's caller constraint).

    value may slightly exceed 1: a Crunchy stage can emit (255 + remainder)/255,
    and the C++ feeds that straight into the Crispy stage, so we do too. Only
    negatives are clipped (the C++ uint16 cast of a negative is undefined).

    fma: the C++ line `value * 255.0f - float(inputInt)` is contracted into a
    fused multiply-add by compilers that contract by default (clang on arm64,
    GCC in GNU mode). fma=True reproduces that build; fma=False matches
    -ffp-contract=off. Both are checked by verify_port.sh.
    """
    value = np.maximum(np.asarray(value, dtype=F32), F32(0))
    knob = np.asarray(knob, dtype=F32)
    row = np.asarray(row, dtype=np.uint32)
    if np.any(row > 15):
        raise ValueError("row must be within 0..15 (Fuegoize.hpp caller constraint)")
    value, knob, row = np.broadcast_arrays(value, knob, row)

    # mask = (1 << round(knob * 8)) - 1, std::round = half away from zero
    k8 = knob * F32(8.0)
    bits = np.floor(np.abs(k8) + F32(0.5)).astype(np.uint32)  # knob>0 where used
    bits = np.minimum(bits, 16)
    mask = ((np.uint32(1) << bits) - np.uint32(1)) & np.uint32(0xFFFF)

    scaled = value * F32(255.0)
    input_int = scaled.astype(np.uint16).astype(np.uint32)
    if fma:
        # single rounding: value*255 and the subtraction are exact in float64
        remainder = (value.astype(np.float64) * 255.0 - input_int).astype(F32)
    else:
        remainder = scaled - input_int.astype(F32)
    low = input_int & mask

    low ^= (low << 3) & mask
    low ^= (low >> 5) & mask
    low ^= (low << 1) & mask

    divisor = mask + np.uint32(1)  # never 0 at uint32 width
    sh = (np.uint32(1) + (row % divisor).astype(np.uint8)).astype(np.uint32)
    low ^= (low >> sh) & mask

    out_int = (input_int & (~mask & np.uint32(0xFFFF))) | low
    out = (out_int.astype(F32) + remainder) / F32(255.0)
    return np.where(knob <= F32(0), value, out).astype(F32)


def apply_global(value, crunchy, row, fma=True):
    return fuegoize(value, crunchy, row, fma)


def apply_musical_row(value, crunchy, crispy_pre_fuego, row, crispy_row=CRISPY_ROW, fma=True):
    crispy_after_crunchy = apply_global(crispy_pre_fuego, crunchy, crispy_row, fma)
    return apply_musical_row_warped(value, crunchy, crispy_after_crunchy, row, fma)


def apply_musical_row_warped(value, crunchy, crispy_after_crunchy, row, fma=True):
    """ApplyMusicalRow with the Crunchy-warped Crispy knob supplied by the caller.

    The warped knob depends only on (Crispy, Crunchy), so a caller with many
    pixels per page computes it once per page instead of once per pixel."""
    return fuegoize(apply_global(value, crunchy, row, fma), crispy_after_crunchy, row, fma)


# ---------------------------------------------------------------------------
# Tessellations: TESS_DRAW[name](rng) -> params; TESSELLATIONS[name](x, y, params)
# -> (tile_id int64, edge_dist float32 in [0,1]). Draw order matches the
# original inline draws, so every seed renders exactly as before.
# ---------------------------------------------------------------------------

def _rot(x, y, a):
    c, s = np.cos(a), np.sin(a)
    return x * c - y * s, x * s + y * c


def _hex_round(x, y):
    """Pointy-top hex cell (circumradius 1) containing (x, y), by cube rounding.
    Returns axial (rx, rz) and the cube distance d from the cell centre (0.5 at the edge)."""
    q = (np.sqrt(3) / 3 * x - y / 3)
    r = (2 / 3) * y
    cx, cz = q, r
    cy = -cx - cz
    rx, ry, rz = np.round(cx), np.round(cy), np.round(cz)
    dx, dy, dz = np.abs(rx - cx), np.abs(ry - cy), np.abs(rz - cz)
    fx = (dx > dy) & (dx > dz)
    fy = ~fx & (dy > dz)
    rx = np.where(fx, -ry - rz, rx)
    ry = np.where(fy, -rx - rz, ry)
    rz = np.where(~fx & ~fy, -rx - ry, rz)
    d = np.maximum(np.maximum(np.abs(rx - cx), np.abs(ry - cy)), np.abs(rz - cz))
    return rx, rz, d


TILE_ID_OFFSET = 1 << 12


def _tile_id(a, b, c=0):
    """int64 tile id from small integer coordinates (|a|, |b| < 2^12).

    Shifting a, b to non-negative first matters: the unshifted mix used by
    hex/triangle/square gives tiles (a, b) and (-a, -b) the same id about a
    third of the time, and the image is centred on the origin, so mirrored
    tiles share colours. The shifted mix is collision-free over |a|, |b| <= 60."""
    return ((np.asarray(a).astype(np.int64) + TILE_ID_OFFSET) * 73856093) \
        ^ ((np.asarray(b).astype(np.int64) + TILE_ID_OFFSET) * 19349663) \
        ^ (np.asarray(c).astype(np.int64) * 83492791)


def _seg_dist(x, y, ax, ay, bx, by):
    """Distance from points (x, y) to segment a-b (arrays broadcast)."""
    dx, dy = bx - ax, by - ay
    t = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(x - ax - t * dx, y - ay - t * dy)


def tess_hex(x, y, p):
    x, y = _rot(x, y, p["rot"])
    x, y = x * p["scale"], y * p["scale"]
    rx, rz, d = _hex_round(x, y)
    tid = (rx.astype(np.int64) * 73856093) ^ (rz.astype(np.int64) * 19349663)
    return tid, np.clip(1 - d * 2, 0, 1).astype(F32)


def tess_rhombille(x, y, p):
    """Rhombille: every hex cell split into three 60/120-degree rhombi by spokes
    from its centre to alternate vertices (90, 210, 330 degrees)."""
    x, y = _rot(x, y, p["rot"])
    x, y = x * p["scale"], y * p["scale"]
    rx, rz, _ = _hex_round(x, y)
    px, py = x - np.sqrt(3) * (rx + rz / 2), y - 1.5 * rz          # offset from the cell centre
    k = np.minimum(np.floor(np.mod(np.arctan2(py, px) - np.pi / 2, 2 * np.pi) / (2 * np.pi / 3)), 2)
    h = np.sqrt(3) / 2
    d = h - np.maximum(np.maximum(np.abs(px), np.abs(0.5 * px + h * py)), np.abs(-0.5 * px + h * py))
    for vx, vy in ((0.0, 1.0), (-h, -0.5), (h, -0.5)):                # the three spokes
        t = px * vx + py * vy
        d = np.minimum(d, np.where(t > 0, np.abs(px * vy - py * vx), np.hypot(px, py)))
    return _tile_id(rx, rz, k), np.clip(d * 2.5, 0, 1).astype(F32)


def _cairo_segments(ci, cj, a):
    """The five tiling edges inside unit cell (ci, cj) as (ax, ay, bx, by) tuples.
    Canonical cell: segment L-R through the centre, each end joined to the two
    nearest corners; cells alternate horizontal / vertical by (ci + cj) parity."""
    horiz = (ci + cj) % 2 == 0
    L, R = (a, 0.5), (1 - a, 0.5)
    segs = [(L, R), ((0, 0), L), ((0, 1), L), ((1, 0), R), ((1, 1), R)]
    out = []
    for (u0, v0), (u1, v1) in segs:
        out.append((ci + np.where(horiz, u0, v0), cj + np.where(horiz, v0, u0),
                    ci + np.where(horiz, u1, v1), cj + np.where(horiz, v1, u1)))
    return out


def tess_cairo(x, y, p):
    """Cairo pentagonal tiling. Each pentagon = a trapezoid in one cell plus the
    triangle across that cell border, so a pentagon is identified by its border."""
    x, y = _rot(x, y, p["rot"])
    x, y = x * p["scale"], y * p["scale"]
    a = (1 - p["pinch"]) / 2
    i, j = np.floor(x), np.floor(y)
    horiz = (i + j) % 2 == 0
    cu = np.where(horiz, x - i, y - j)                               # canonical coordinates
    cv = np.where(horiz, y - j, x - i)
    w = a * (1 - 2 * np.abs(cv - 0.5))
    side = np.where(cu < w, 0, np.where(1 - cu < w, 1, np.where(cv >= 0.5, 2, 3)))   # left right top bottom
    # border hosting the pentagon: (bx, by, vertical?) per side, horizontal / vertical cell
    bx = i + np.where(horiz, side == 1, side == 2)
    by = j + np.where(horiz, side == 2, side == 1)
    vert = np.where(horiz, side <= 1, side >= 2)
    d = np.full(x.shape, np.inf)
    for di in (-1, 0, 1):                                            # edges from the 3x3 neighbourhood
        for dj in (-1, 0, 1):
            for ax, ay, bx2, by2 in _cairo_segments(i + di, j + dj, a):
                d = np.minimum(d, _seg_dist(x, y, ax, ay, bx2, by2))
    return _tile_id(bx, by, vert), np.clip(d * 3.5, 0, 1).astype(F32)


PENROSE_E = np.stack([np.cos(2 * np.pi * np.arange(5) / 5), np.sin(2 * np.pi * np.arange(5) / 5)], 1)
PENROSE_PAIRS = [(r, s) for r in range(5) for s in range(r + 1, 5)]
PENROSE_OFFSETS = (0, 1)   # line offsets searched around the pentagrid estimate (measured sufficient)


def tess_penrose(x, y, p):
    """Penrose P3 rhombs by de Bruijn's pentagrid (offsets gamma sum to 0).
    The pentagrid point under tiling point X is about z = 2/5 (X - sum gamma_j e_j);
    each candidate rhomb is the dual of a grid-line crossing near z, and the one
    whose parallelogram contains X wins (first in search order)."""
    x, y = _rot(x, y, p["rot"])
    x, y = x * p["scale"], y * p["scale"]
    g = np.asarray(p["gamma"], dtype=np.float64)
    E = PENROSE_E
    shape = x.shape
    X, Y = x.ravel(), y.ravel()
    zx = 0.4 * (X - g @ E[:, 0])
    zy = 0.4 * (Y - g @ E[:, 1])
    tid = np.zeros(X.size, dtype=np.int64)
    edge = np.zeros(X.size)
    todo = np.arange(X.size)
    for pair_ix, (r, s) in enumerate(PENROSE_PAIRS):
        er, es = E[r], E[s]
        det = er[0] * es[1] - er[1] * es[0]
        sin_t = abs(det)
        for dr in PENROSE_OFFSETS:
            for ds in PENROSE_OFFSETS:
                if todo.size == 0:
                    break
                px, py, qx, qy = X[todo], Y[todo], zx[todo], zy[todo]
                nr = np.floor(qx * er[0] + qy * er[1] + g[r]) + dr
                ns = np.floor(qx * es[0] + qy * es[1] + g[s]) + ds
                # crossing of grid lines r = nr and s = ns
                br, bs = nr - g[r], ns - g[s]
                ix = (br * es[1] - bs * er[1]) / det
                iy = (er[0] * bs - es[0] * br) / det
                vx = (nr - 1) * er[0] + (ns - 1) * es[0]
                vy = (nr - 1) * er[1] + (ns - 1) * es[1]
                for j in range(5):
                    if j != r and j != s:
                        kj = np.floor(ix * E[j, 0] + iy * E[j, 1] + g[j])
                        vx = vx + kj * E[j, 0]
                        vy = vy + kj * E[j, 1]
                ox, oy = px - vx, py - vy
                al = (ox * es[1] - oy * es[0]) / det
                be = (er[0] * oy - er[1] * ox) / det
                hit = (al >= 0) & (al < 1) & (be >= 0) & (be < 1)
                if hit.any():
                    idx = todo[hit]
                    tid[idx] = _tile_id(nr[hit], ns[hit], pair_ix)
                    edge[idx] = np.minimum(np.minimum(al[hit], 1 - al[hit]),
                                           np.minimum(be[hit], 1 - be[hit])) * sin_t
                    todo = todo[~hit]
    if todo.size:
        raise RuntimeError(f"penrose: {todo.size} pixels outside every searched rhomb")
    return tid.reshape(shape), np.clip(edge * 2.5, 0, 1).astype(F32).reshape(shape)


def tess_triangle(x, y, p):
    x, y = _rot(x, y, p["rot"])
    x, y = x * p["scale"], y * p["scale"]
    a = y * 2 / np.sqrt(3)
    b = x - a / 2
    fa, fb = np.floor(a), np.floor(b)
    ua, ub = a - fa, b - fb
    up = (ua + ub) < 1
    tid = (fa.astype(np.int64) * 2654435761) ^ (fb.astype(np.int64) * 40503) ^ up.astype(np.int64)
    c = np.where(up, 1 - ua - ub, ua + ub - 1)
    d = np.minimum(np.minimum(ua, ub), c)
    d = np.where(up, d, np.minimum(np.minimum(1 - ua, 1 - ub), c))
    return tid, np.clip(d * 3, 0, 1).astype(F32)


def tess_square(x, y, p):
    x, y = _rot(x, y, p["rot"])
    x, y = x * p["scale"], y * p["scale"]
    # offset alternate rows (brick / basketweave feel)
    fy = np.floor(y)
    x = x + (fy % 2) * p["offset"]
    fx = np.floor(x)
    ux, uy = x - fx, y - fy
    d = np.minimum(np.minimum(ux, 1 - ux), np.minimum(uy, 1 - uy))
    tid = (fx.astype(np.int64) * 73856093) ^ (fy.astype(np.int64) * 83492791)
    return tid, np.clip(d * 2, 0, 1).astype(F32)


VORONOI_BLOCK = 1 << 16  # pixels per block: bounds the (block, seeds) distance matrix


def tess_voronoi(x, y, p):
    pts = np.asarray(p["points"], dtype=F32)
    px, py = pts[:, 0], pts[:, 1]
    xf, yf = x.ravel(), y.ravel()
    tid = np.empty(xf.size, dtype=np.int64)
    best = np.empty(xf.size, dtype=F32)
    second = np.empty(xf.size, dtype=F32)
    for s in range(0, xf.size, VORONOI_BLOCK):
        e = min(s + VORONOI_BLOCK, xf.size)
        d = (xf[s:e, None] - px) ** 2 + (yf[s:e, None] - py) ** 2
        lane = np.arange(e - s)
        nearest = d.argmin(axis=1)  # first index on ties
        tid[s:e] = nearest
        best[s:e] = d[lane, nearest]
        d[lane, nearest] = np.inf
        second[s:e] = d.min(axis=1)
    edge = np.sqrt(second) - np.sqrt(best)
    return tid.reshape(x.shape), np.clip(edge * 12, 0, 1).astype(F32).reshape(x.shape)


TESSELLATIONS = {
    "hex": tess_hex,
    "triangle": tess_triangle,
    "square": tess_square,
    "voronoi": tess_voronoi,
    "rhombille": tess_rhombille,
    "cairo": tess_cairo,
    "penrose": tess_penrose,
}


def _draw_voronoi(rng):
    n = int(rng.integers(40, 160))
    return {"points": rng.uniform(-1.1, 1.1, size=(n, 2)).astype(F32).tolist()}


TESS_DRAW = {
    "hex": lambda rng: {"rot": rng.uniform(0, np.pi), "scale": rng.uniform(6, 18)},
    "triangle": lambda rng: {"rot": rng.uniform(0, np.pi), "scale": rng.uniform(8, 22)},
    "square": lambda rng: {"rot": rng.uniform(0, np.pi / 2), "scale": rng.uniform(5, 20),
                           "offset": rng.uniform(0, 1)},
    "voronoi": _draw_voronoi,
    "rhombille": lambda rng: {"rot": rng.uniform(0, np.pi), "scale": rng.uniform(6, 18)},
    "cairo": lambda rng: {"rot": rng.uniform(0, np.pi / 2), "scale": rng.uniform(5, 16),
                          "pinch": rng.uniform(0.4, 0.7)},
    "penrose": lambda rng: (lambda g: {"rot": rng.uniform(0, np.pi), "scale": rng.uniform(4, 12),
                                       "gamma": (g - g.mean()).tolist()})(rng.uniform(0, 1, 5)),
}


# ---------------------------------------------------------------------------
# Fractals: take complex grid, return smooth value in [0,1]
# ---------------------------------------------------------------------------

def _quadratic(z, c):
    return z * z + c


def _escape(z, c, step, max_iter, bailout=256.0):
    """Escape-time with active-set compaction. c may be a scalar (Julia) or a
    per-pixel array (Mandelbrot family); a scalar is never expanded."""
    of = np.zeros(z.size, dtype=np.float64)
    idx = np.arange(z.size)
    zf = z.ravel()  # never mutated in place: step() returns a new array
    per_pixel_c = np.ndim(c) > 0
    cf = np.ravel(c) if per_pixel_c else c
    for i in range(max_iter):
        zf = step(zf, cf)
        mag = np.abs(zf)
        esc = mag > bailout
        if esc.any():
            of[idx[esc]] = i + 1 - np.log2(np.log2(mag[esc]))
            keep = ~esc
            zf, idx = zf[keep], idx[keep]
            if per_pixel_c:
                cf = cf[keep]
        if idx.size == 0:
            break
    v = of.reshape(z.shape)
    inside = v == 0
    v = np.sqrt(np.clip(v, 0, None) / max_iter)
    escaped = v[~inside]
    if escaped.size:
        v = (v - escaped.min()) / max(np.ptp(escaped), 1e-9)
    v[inside] = 0
    return v.astype(F32)


def frac_julia(z, p, it):
    a = p["angle"]
    c = complex(0.7885 * np.cos(a), 0.7885 * np.sin(a))
    return _escape(z * 1.5, c, _quadratic, it)


# boundary views, each measured <40% inside-set at 300px / 220 iters
MANDELBROT_SPOTS = [(-0.743643887, 0.131825904, 0.004), (-0.10109636, 0.95628651, 0.004),
                    (-0.16070135, 1.0375665, 0.01), (-0.7453, 0.1127, 0.0015),
                    (0.285, 0.011, 0.01), (0.3245, 0.04855, 0.002), (-0.761574, -0.0847596, 0.005)]


def frac_mandelbrot(z, p, it):
    cx, cy, zoom = MANDELBROT_SPOTS[p["spot"]]
    c = complex(cx, cy) + z * zoom
    return _escape(np.zeros_like(c), c, _quadratic, it)


def frac_burning_ship(z, p, it):
    c = complex(-1.762, -0.028) + z * p["zoom"]
    return _escape(np.zeros_like(c), c,
                   lambda z, c: (np.abs(z.real) + 1j * np.abs(z.imag)) ** 2 + c, it)


def frac_newton(z, params, it):
    p = params["roots"]
    z = z * 1.6
    roots = np.exp(2j * np.pi * np.arange(p) / p)
    count = np.zeros(z.shape, dtype=F32)
    for _ in range(min(it, 60)):
        zp = z  # z**(p-1) by repeated multiplication (p-1 in 2..5)
        for _ in range(p - 2):
            zp = zp * z
        dz = (z * zp - 1) / (p * zp + 1e-12)
        z = z - dz
        count += (np.abs(dz) > 1e-4)
    # nearest root, one root at a time (strict < keeps argmin's first-index ties)
    which = np.zeros(z.shape, dtype=np.intp)
    nearest = np.abs(z - roots[0])
    for k in range(1, p):
        dist = np.abs(z - roots[k])
        closer = dist < nearest
        which[closer] = k
        np.minimum(nearest, dist, out=nearest)
    v = (which + np.clip(count / 40.0, 0, 0.999)) / p
    return v.astype(F32)


FRACTALS = {
    "julia": frac_julia,
    "mandelbrot": frac_mandelbrot,
    "burning_ship": frac_burning_ship,
    "newton": frac_newton,
}

FRACTAL_DRAW = {
    "julia": lambda rng: {"angle": rng.uniform(0, 2 * np.pi)},
    "mandelbrot": lambda rng: {"spot": int(rng.integers(len(MANDELBROT_SPOTS)))},
    "burning_ship": lambda rng: {"zoom": rng.uniform(0.03, 0.08)},
    "newton": lambda rng: {"roots": int(rng.integers(3, 7))},
}


# ---------------------------------------------------------------------------
# ROYGBIV coloring
# ---------------------------------------------------------------------------

def hsv_to_rgb(h, s, v):
    i = np.floor(h * 6).astype(np.int32) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    choices_r = [v, q, p, p, t, v]
    choices_g = [t, v, v, q, p, p]
    choices_b = [p, p, t, v, v, q]
    r = np.choose(i, choices_r)
    g = np.choose(i, choices_g)
    b = np.choose(i, choices_b)
    return np.stack([r, g, b], axis=-1)


def roygbiv(t):
    """t in [0,1] -> hue from red (0 deg) through violet (~275 deg)."""
    # clip (not wrap): fuego can emit values a hair over 1, which must stay violet
    return np.clip(t, 0, 1) * (275.0 / 360.0)


# ---------------------------------------------------------------------------
# 11th-harmonic feedback: the undecimal ratio 11/8 (~551.3 cents), applied to
# the generator outputs before fuegoization
# ---------------------------------------------------------------------------

UNDECIMAL = 11 / 8                       # 11th partial, octave-reduced
UNDECIMAL_HUE_STEP = np.log2(UNDECIMAL)  # 551.3 cents / 1200 = 0.4594 of the spectrum
FEEDBACK_PASSES = 4
ATTEN_RANGE = (0.2, 0.6)


def undecimal_indices(size):
    """Nearest-neighbour source index per axis for magnifying by 11/8 about the
    centre. The zoom is separable, so one 1-D table serves both axes."""
    c = (size - 1) / 2
    src = c + (np.arange(size) - c) / UNDECIMAL
    return np.clip(np.rint(src), 0, size - 1).astype(np.intp)


def undecimal_feedback(x, atten, idx, passes=FEEDBACK_PASSES):
    """Video-feedback loop at the 11/8 ratio, with a hue echo per pass.

        y_0 = x;  y_{k+1} = (1 - a) * x + a * Z(y_k)

    Z magnifies the field by 11/8. Each pass is a convex mix of [0,1] fields,
    so y stays in Fuegoize's input domain. Alongside y, the loop tracks h: the
    hue offset (in spectrum units) of the mixture. Dry has offset 0, the echo
    carries Z(h_k) + UNDECIMAL_HUE_STEP, and h_{k+1} is their mean weighted by
    each term's share of y_{k+1}. So the k-th echo sits k undecimal steps away
    in colour, and only where that echo actually shows.

    Returns (y, h). At a == 0 the loop is skipped: (x, None).
    """
    if atten == 0:
        return x, None
    a = F32(atten)
    dry = (F32(1) - a) * x
    rows, cols = idx[:, None], idx[None, :]
    y = x
    h = np.zeros_like(x)
    for _ in range(passes):  # feedback: each pass reads the previous one
        wet = a * y[rows, cols]
        echo_hue = h[rows, cols] + F32(UNDECIMAL_HUE_STEP)
        y = dry + wet
        h = np.divide(wet * echo_hue, y, out=np.zeros_like(y), where=y > 0)
    return y, h


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

def draw_scene(seed, fractal=None, tess=None, crunchy=None, crispy=None,
               atten_fractal=None, atten_tess=None):
    """Every random choice for one scene, as a JSON-serialisable dict.

    All values are drawn first and overrides applied after, so an override never
    shifts the rng stream. Draw order: fractal, tessellation, Crunchy, Crispies,
    tessellation params, fractal params; attenuations come from their own
    stream (seed, 11). render(size, scene) is then fully deterministic, and the
    same dict drives the WebGL port.
    """
    rng = np.random.default_rng(seed)
    hrng = np.random.default_rng([seed, 11])
    drawn_atten_fractal = hrng.uniform(*ATTEN_RANGE)
    drawn_atten_tess = hrng.uniform(*ATTEN_RANGE)
    drawn_fractal = str(rng.choice(list(FRACTALS)))
    drawn_tess = str(rng.choice(list(TESSELLATIONS)))
    drawn_crunchy = rng.uniform(0.15, 0.55)
    drawn_crispies = rng.uniform(0.0, 0.85, N_PAGES)
    fractal = fractal or drawn_fractal
    tess = tess or drawn_tess
    tess_params = TESS_DRAW[tess](rng)
    fractal_params = FRACTAL_DRAW[fractal](rng)
    crispies = drawn_crispies if crispy is None else crispy  # scalar or one per page
    return {
        "seed": seed, "fractal": fractal, "tessellation": tess,
        "crunchy": float(drawn_crunchy if crunchy is None else crunchy),
        "crispy_per_page": [float(c) for c in np.broadcast_to(np.asarray(crispies, dtype=np.float64), (N_PAGES,))],
        "atten_fractal": float(drawn_atten_fractal if atten_fractal is None else atten_fractal),
        "atten_tess": float(drawn_atten_tess if atten_tess is None else atten_tess),
        "tess_params": tess_params, "fractal_params": fractal_params,
    }


def render(size, scene, iters=220, debug=None):
    """debug: optional dict, filled with the intermediate fields (parity tooling)."""
    fractal, tess = scene["fractal"], scene["tessellation"]
    crunchy = F32(scene["crunchy"])
    crispies = np.asarray(scene["crispy_per_page"], dtype=F32)
    atten_fractal, atten_tess = scene["atten_fractal"], scene["atten_tess"]

    lin = np.linspace(0, 1, size, dtype=F32)
    u, v = np.meshgrid(lin, lin)

    tid, edge = TESSELLATIONS[tess](u * 2 - 1, v * 2 - 1, scene["tess_params"])
    zoom_idx = undecimal_indices(size)
    edge_x = edge
    edge, hue_tess = undecimal_feedback(edge, atten_tess, zoom_idx)
    atid = np.abs(tid)
    page = atid % N_PAGES
    # Crunchy-warped Crispy: computed on the 6 page knobs, then gathered per pixel
    crispy_px = apply_global(crispies, crunchy, CRISPY_ROW)[page]
    # reduce before multiplying: (1000003 * 2654435761) < 2**63, so no int64 wrap
    tile_hash = ((atid % 1000003) * 2654435761 % 1000003 / 1000003.0).astype(F32)

    def fz(val, row):
        return apply_musical_row_warped(val, crunchy, crispy_px, row)

    # rows 0/1: domain distortion -- the fractal is sampled at fuegoized coords.
    # u varies only by column and v only by row, so pass the 1-D axis and let
    # the Crunchy stage run on N values; the Crispy stage broadcasts to N x N.
    uf, vf = fz(lin[None, :], 0), fz(lin[:, None], 1)
    z = np.empty(uf.shape, dtype=np.complex128)
    z.real = uf.astype(np.float64) * 2 - 1
    z.imag = vf.astype(np.float64) * 2 - 1
    fv = FRACTALS[fractal](z, scene["fractal_params"], iters)
    fv_raw = fv.copy() if debug is not None else None
    # histogram-equalize the escaped pixels so the value (hence hue) spans the
    # whole red..violet range instead of bunching in one band
    out = fv > 0
    if out.any():
        ranks = np.empty(int(out.sum()), dtype=F32)
        ranks[np.argsort(fv[out], kind="stable")] = np.linspace(0.004, 1, ranks.size, dtype=F32)
        fv[out] = ranks  # fv is this call's own array: no copy needed
    fv_eq = fv.copy() if debug is not None else None
    fv, hue_frac = undecimal_feedback(fv, atten_fractal, zoom_idx)
    # inside-set pixels stay exactly 0 (they gate `val`); echoes show outside only
    fv[~out] = 0
    if hue_frac is not None:
        hue_frac[~out] = 0
    hue_echo = sum(h for h in (hue_tess, hue_frac) if h is not None)  # 0 when both off
    if debug is not None:
        zero = np.zeros_like(fv)
        debug.update(edge=edge_x, fv_raw=fv_raw, tile_hash=tile_hash, page=page.astype(F32),
                     fv_eq=fv_eq, yE=edge, hE=zero if hue_tess is None else hue_tess,
                     yF=fv, hF=zero if hue_frac is None else hue_frac, uf=uf, vf=vf)

    # rows 2..7: value, hue offset, edge, saturation, brightness, spectrum warp
    t = fz(fv, 2)
    hue_off = fz(tile_hash, 3) * F32(0.35) + hue_echo
    e = fz(edge, 4)
    sat = F32(0.75) + F32(0.25) * fz(np.clip(1 - fv * 0.5, 0, 1), 5)
    bri = fz(np.clip(0.35 + 0.65 * np.sqrt(e), 0, 1), 6)
    warp = fz((t + hue_off) % F32(1.0), 7)

    hue = roygbiv(warp)
    val = np.clip(bri * (0.25 + 0.75 * (fv > 0)), 0, 1)
    rgb = hsv_to_rgb(hue.astype(F32), sat.astype(F32), val.astype(F32))
    np.clip(rgb, 0, 1, out=rgb)
    rgb *= 255
    rgb += 0.5
    img = rgb.astype(np.uint8)
    meta = {k: scene[k] for k in ("seed", "fractal", "tessellation", "crunchy",
                                  "crispy_per_page", "atten_fractal", "atten_tess")}
    meta.update(size=size, feedback_ratio="11/8", feedback_passes=FEEDBACK_PASSES)
    return img, meta


# ---------------------------------------------------------------------------
# Live view (--watch): streams frames from render() to a local browser page
# ---------------------------------------------------------------------------

WATCH_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>fuego live</title>
<style>html,body{margin:0;height:100%;background:#0b0b0d;color:#cfcfd4;font:12px ui-monospace,Menlo,monospace}
body{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px}
img{max-width:96vw;max-height:88vh;image-rendering:pixelated}#m{opacity:.8;white-space:pre-wrap;text-align:center;padding:0 8px}</style></head>
<body><img src="/stream" alt="live fuego frame"><div id="m">waiting for first frame...</div>
<script>const m=document.getElementById('m');setInterval(async()=>{try{const d=await (await fetch('/meta')).json();
m.textContent=`seed ${d.seed}  ${d.fractal} x ${d.tessellation}  ${d.fps} fps\n`+
`Crunchy ${d.crunchy.toFixed(3)}   Crispy ${d.crispy_per_page.map(c=>c.toFixed(2)).join(' ')}\n`+
`11/8 feedback atten  fractal ${d.atten_fractal.toFixed(3)}  tess ${d.atten_tess.toFixed(3)}`}catch(e){}},500)</script>
</body></html>"""


def watch_knobs(t):
    """Slow, mutually incommensurate LFOs standing in for hands on the knobs."""
    tau = 2 * np.pi
    crunchy = 0.35 + 0.20 * np.sin(tau * t / 23.0)
    crispies = 0.42 + 0.40 * np.sin(tau * t / (9.0 + 2.3 * np.arange(N_PAGES)) + np.arange(N_PAGES))
    atten_fractal = 0.40 + 0.20 * np.sin(tau * t / 17.0 + 1.0)
    atten_tess = 0.40 + 0.20 * np.sin(tau * t / 13.0 + 2.0)
    return crunchy, crispies, atten_fractal, atten_tess


def watch(size, seed, port, fps, scene_secs, iters, fractal=None, tess=None):
    """Render only while a browser is connected, capped at `fps`."""
    import io
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state = {"jpeg": None, "meta": {}, "clients": 0}
    frame_ready = threading.Condition()
    client_joined = threading.Event()

    def renderer():
        t0 = time.monotonic()
        while True:
            client_joined.wait()  # idle (no CPU) until someone is watching
            start = time.monotonic()
            t = start - t0
            scene_seed = seed + int(t // scene_secs) if scene_secs > 0 else seed
            crunchy, crispies, af, at = watch_knobs(t)
            scene = draw_scene(scene_seed, fractal, tess, crunchy, crispies, af, at)
            img, meta = render(size, scene, iters)
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=90)
            elapsed = time.monotonic() - start
            meta["fps"] = round(1 / max(elapsed, 1 / fps), 1)
            with frame_ready:
                state["jpeg"], state["meta"] = buf.getvalue(), meta
                frame_ready.notify_all()
            time.sleep(max(0.0, 1 / fps - elapsed))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._send(WATCH_PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/meta":
                self._send(json.dumps(state["meta"]).encode(), "application/json")
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with frame_ready:
                    state["clients"] += 1
                    client_joined.set()
                try:
                    while True:
                        with frame_ready:
                            frame_ready.wait()
                            jpeg = state["jpeg"]
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with frame_ready:
                        state["clients"] -= 1
                        if state["clients"] == 0:
                            client_joined.clear()
            else:
                self.send_error(404)

    threading.Thread(target=renderer, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"fuego live view: http://127.0.0.1:{port}/  (size {size}, seed {seed}, max {fps} fps)", flush=True)
    server.serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, help="pixels per side (default 3000; 600 with --watch)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--fractal", choices=list(FRACTALS))
    ap.add_argument("--tess", choices=list(TESSELLATIONS))
    ap.add_argument("--crunchy", type=float, help="global Crunchy 0..1 (random if omitted)")
    ap.add_argument("--crispy", type=float, help="force every page's Crispy 0..1 (random per page if omitted)")
    ap.add_argument("--iters", type=int, default=220)
    ap.add_argument("--atten-fractal", type=float,
                    help="11/8 feedback attenuation on the fractal, 0..1 (random if omitted; 0 = off)")
    ap.add_argument("--atten-tess", type=float,
                    help="11/8 feedback attenuation on the tessellation, 0..1 (random if omitted; 0 = off)")
    ap.add_argument("--out", default="fuego.png")
    ap.add_argument("--watch", action="store_true",
                    help="live view: stream animated frames to http://127.0.0.1:PORT/")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--export-scene", action="store_true",
                    help="print the scene (every random choice) as JSON and exit")
    ap.add_argument("--scene", help="render this scene JSON instead of drawing one from --seed")
    ap.add_argument("--fps", type=float, default=4.0, help="--watch frame-rate cap")
    ap.add_argument("--scene-secs", type=float, default=45.0,
                    help="--watch: seconds per scene before moving to the next seed (0 = never)")
    a = ap.parse_args()
    seed = a.seed if a.seed is not None else int(np.random.SeedSequence().entropy % 2**31)
    if a.watch:
        watch(a.size or 600, seed, a.port, a.fps, a.scene_secs, a.iters, a.fractal, a.tess)
        return
    a.size = a.size or 3000
    t0 = time.time()
    if a.scene:
        with open(a.scene) as f:
            scene = json.load(f)
    else:
        scene = draw_scene(seed, a.fractal, a.tess, a.crunchy, a.crispy, a.atten_fractal, a.atten_tess)
    if a.export_scene:
        print(json.dumps(scene))
        return
    img, meta = render(a.size, scene, a.iters)
    Image.fromarray(img).save(a.out)
    meta["seconds"] = round(time.time() - t0, 1)
    meta["out"] = a.out
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
