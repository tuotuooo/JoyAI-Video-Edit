"""Frame-quality metrics for deterministic A/B directories produced by verify_opt.py.

Usage:
    python frame_metrics.py DIR [DIR ...] [--base DIR] [--limit N]

Reports (mean over frames):
    lap_var    - variance of the 4-neighbour Laplacian (edge/detail energy)
    sharpness  - mean |Sobel_x| + mean |Sobel_y|
    flat_noise - local 3x3 std restricted to the flattest 50% of pixels
                 (how much JPEG/compression noise gets amplified in smooth areas)
    overshoot% - fraction of pixels outside their local 3x3 min/max band (halo/ringing)

With --base, also reports PSNR / mean_abs / max_abs vs the baseline frames that
share the same filename (content drift between configs).
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
from PIL import Image


def metrics(x: np.ndarray) -> tuple[float, float, float, float]:
    g = x.mean(2)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1]
           + g[1:-1, :-2] + g[1:-1, 2:])
    gy, gx = np.gradient(g)
    gm = np.hypot(gx, gy)
    flat = gm < np.percentile(gm, 50)
    p = np.pad(g, ((1, 1), (1, 1)), mode="edge")
    st = np.stack([p[i:i + g.shape[0], j:j + g.shape[1]]
                   for i in range(3) for j in range(3)])
    mn, mx = st.min(0), st.max(0)
    return (float(lap.var()),
            float(np.mean(np.abs(gx)) + np.mean(np.abs(gy))),
            float(st.std(0)[flat].mean()),
            float(((g > mx + 2) | (g < mn - 2)).mean() * 100))


def load(d: Path, limit: int = 0) -> dict[str, np.ndarray]:
    fs = sorted(glob.glob(str(d / "*.png")))
    if limit:
        fs = fs[:limit]
    out = {}
    for f in fs:
        a = np.asarray(Image.open(f).convert("RGB"), np.float32)
        out[Path(f).name] = a
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--base", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    base = load(Path(args.base), args.limit) if args.base else {}
    print(f"{'dir':28s} {'n':>3s} {'lap_var':>9s} {'sharpness':>10s} "
          f"{'flat_noise':>11s} {'overshoot%':>11s} {'vs_base':>26s}")
    for d in args.dirs:
        frames = load(Path(d), args.limit)
        if not frames:
            print(f"{d:28s} NO FRAMES")
            continue
        m = np.array([metrics(v) for v in frames.values()]).mean(0)
        extra = ""
        if base:
            ps, ma, mx = [], [], []
            for name, a in frames.items():
                if name not in base:
                    continue
                diff = a - base[name]
                ps.append(20 * np.log10(255.0 / max(1e-6, float(np.mean(diff ** 2)) ** 0.5)))
                ma.append(float(np.mean(np.abs(diff))))
                mx.append(float(np.abs(diff).max()))
            if ps:
                extra = f"psnr={np.mean(ps):.2f}dB ma={np.mean(ma):.3f} mx={max(mx):.1f}"
        print(f"{d:28s} {len(frames):3d} {m[0]:9.1f} {m[1]:10.3f} "
              f"{m[2]:11.3f} {m[3]:11.3f} {extra:>26s}")


if __name__ == "__main__":
    main()
