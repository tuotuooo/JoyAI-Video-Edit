"""Offline CPU sweep for path-2 local-contrast / frequency-adaptive post-processing.

Reads post-disabled raw frames exported by path_ab.py (raw_s2/), applies a 2x
bicubic enlargement plus the same two-pass USM + 12x12 tile gain as the server,
and evaluates the optional 3x3 local-contrast gate (JOYOMNI_POST_CAS_K) against
sharpness, flat-area noise and halo metrics.

Usage:
  python freq_eval.py path_ab/raw_s2
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
from PIL import Image

K3 = np.array([1.0, 2.0, 1.0], np.float32) / 4.0
K5 = np.array([1.0, 4.0, 6.0, 4.0, 1.0], np.float32) / 16.0


def sep_blur(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    n = len(k) // 2
    p = np.pad(x, ((n, n), (0, 0), (0, 0)), mode="edge")
    t = sum(w * p[i:i + x.shape[0]] for i, w in enumerate(k))
    p = np.pad(t, ((0, 0), (n, n), (0, 0)), mode="edge")
    return sum(w * p[:, i:i + x.shape[1]] for i, w in enumerate(k))


def blur2(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    return sep_blur(sep_blur(x, k), k)


def pool3(x: np.ndarray, maximize: bool) -> np.ndarray:
    g = x.mean(2) if x.ndim == 3 else x
    p = np.pad(g, ((1, 1), (1, 1)), mode="edge")
    st = np.stack([p[i:i + g.shape[0], j:j + g.shape[1]] for i in range(3) for j in range(3)])
    return st.max(0) if maximize else st.min(0)


def tile_gain(x: np.ndarray, blocks: int, lo: float, hi: float) -> np.ndarray:
    g = x.mean(2)
    e = np.abs(g - blur2(g[..., None], K3)[..., 0])
    H, W = g.shape
    bh, bw = H // blocks, W // blocks
    e = e[:bh * blocks, :bw * blocks].reshape(blocks, bh, blocks, bw).mean((1, 3))
    e = (e - e.min()) / (e.max() - e.min() + 1e-6)
    gain = lo + (hi - lo) * e
    return np.asarray(Image.fromarray(gain.astype(np.float32), "F").resize((W, H), Image.BILINEAR))[..., None]


def process(x: np.ndarray, hi: float, cas_k: float, blocks: int = 12,
            lo: float = 0.0, usm1: float = 0.70, usm2: float = 0.35) -> np.ndarray:
    gain = np.ones((x.shape[0], x.shape[1], 1), np.float32)
    if hi > 0:
        gain = tile_gain(x, blocks, lo, hi)
    if cas_k > 0:
        # x is in 0..255 here; server _x is in 0..1 and multiplies by 255
        rng = pool3(x, True) - pool3(x, False)
        gain = gain * (rng / (rng + cas_k))[..., None]
    d3 = x - blur2(x, K3)
    d5 = x - blur2(x, K5)
    return x + gain * (usm1 * d3 + usm2 * d5)


def metrics(x: np.ndarray) -> tuple[float, float, float, float, float]:
    g = x.mean(2)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1]
           + g[1:-1, :-2] + g[1:-1, 2:])
    gy, gx = np.gradient(g)
    gm = np.hypot(gx, gy)
    flat = gm < np.percentile(gm, 50)
    p = np.pad(g, ((1, 1), (1, 1)), mode="edge")
    st = np.stack([p[i:i + g.shape[0], j:j + g.shape[1]] for i in range(3) for j in range(3)])
    mn, mx = st.min(0), st.max(0)
    over = float(((g > mx + 2) | (g < mn - 2)).mean() * 100)
    p90 = float(gm[gm > np.percentile(gm, 90)].mean())
    return (float(lap.var()), float(np.mean(np.abs(gx)) + np.mean(np.abs(gy))),
            float(st.std(0)[flat].mean()), over, p90)


def main() -> None:
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("path_ab/raw_s2")
    fs = sorted(glob.glob(str(d / "*.png")))[:12]
    if not fs:
        print(f"[freq] no raw frames in {d}")
        return
    raws = []
    for f in fs:
        im = Image.open(f).convert("RGB")
        up = im.resize((im.width * 2, im.height * 2), Image.BICUBIC)
        raws.append(np.asarray(up, np.float32))
    print(f"[freq] raw={d} n={len(raws)} size={raws[0].shape}")

    # CAS gate suppresses flat areas ~10x, so tile_hi must be raised to keep
    # edge sharpening at baseline strength; sweep the joint Pareto front.
    grid = [("base_t32", 3.2, 0.0, 12)]
    for k in (2.0, 4.0, 6.0, 10.0):
        for hi in (6.0, 10.0, 16.0, 24.0):
            grid.append((f"cas{k:g}_hi{hi:g}", hi, k, 12))
    grid += [("cas6_t32", 3.2, 6.0, 12), ("cas4_t45", 4.5, 4.0, 12)]

    rows = []
    for name, hi, k, blocks in grid:
        m = np.array([metrics(np.clip(process(x, hi, k, blocks), 0, 255)) for x in raws]).mean(0)
        rows.append((name, hi, k, m))
    b = rows[0][3]
    print(f"{'variant':18s} {'lap_var':>9s} {'sharp':>8s} {'flat_noise':>11s} "
          f"{'over%':>7s} {'p90_grad':>9s}  {'vs base':>24s}")
    for name, hi, k, m in rows:
        rel = f"lap {m[0]/b[0]-1:+.0%} noise {m[2]/b[2]-1:+.1%}"
        print(f"{name:18s} {m[0]:9.1f} {m[1]:8.3f} {m[2]:11.3f} "
              f"{m[3]:7.3f} {m[4]:9.3f}  {rel:>24s}")


if __name__ == "__main__":
    main()
