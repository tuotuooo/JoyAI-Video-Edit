"""Offline post-processing recipe comparison on a raw (post-disabled) output frame."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent


def to_f32(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB"), dtype=np.float32)


def to_u8(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8), "RGB")


def blur3(x: np.ndarray) -> np.ndarray:
    # 3x3 gaussian [1,2,1]/4 separable, edge-replicate
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
    k = np.array([1, 2, 1], np.float32) / 4.0
    t = (p[:, :-2] * k[0] + p[:, 1:-1] * k[1] + p[:, 2:] * k[2])
    t = (t[:-2, :] * k[0] + t[1:-1, :] * k[1] + t[2:, :] * k[2])
    return t


def blur_gauss(x: np.ndarray, sigma: float) -> np.ndarray:
    r = max(1, int(round(sigma * 3)))
    xs = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-(xs * xs) / (2 * sigma * sigma))
    k /= k.sum()
    p = np.pad(x, ((r, r), (0, 0), (0, 0)), mode="edge")
    t = np.zeros_like(x)
    for i, w in enumerate(k):
        t += w * p[i:i + x.shape[0]]
    p = np.pad(t, ((0, 0), (r, r), (0, 0)), mode="edge")
    o = np.zeros_like(x)
    for i, w in enumerate(k):
        o += w * p[:, i:i + x.shape[1]]
    return o


def usm(x: np.ndarray, amount: float, sigma: float | None = None) -> np.ndarray:
    b = blur3(x) if sigma is None else blur_gauss(x, sigma)
    return x + amount * (x - b)


def cas(x: np.ndarray, sharp: float = 0.7) -> np.ndarray:
    """Contrast adaptive sharpening (AMD FidelityFX-CAS style, per channel)."""
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
    n = p[:-2, 1:-1]; s = p[2:, 1:-1]; w = p[1:-1, :-2]; e = p[1:-1, 2:]
    nw = p[:-2, :-2]; ne = p[:-2, 2:]; sw = p[2:, :-2]; se = p[2:, 2:]
    c = x
    mn = np.minimum(np.minimum(np.minimum(n, s), np.minimum(w, e)), c)
    mx = np.maximum(np.maximum(np.maximum(n, s), np.maximum(w, e)), c)
    # soft clamp of diagonals
    dmin = np.minimum(np.minimum(nw, ne), np.minimum(sw, se))
    dmax = np.maximum(np.maximum(nw, ne), np.maximum(sw, se))
    mn = np.minimum(mn, 0.5 * (mn + dmin) + 0.0)
    mx = np.maximum(mx, 0.5 * (mx + dmax))
    mn = np.minimum(mn, c)
    mx = np.maximum(mx, c)
    rng = mx - mn
    rcp = 1.0 / np.maximum(rng, 1.0 / 255.0)
    # peak weight: -1/(8*(0.75-0.5*sharp)) mapped to [0,1]
    peak = -1.0 / (8.0 * (0.75 - 0.5 * sharp))
    amp = np.clip(np.minimum(mn, 1.0 - mx) * rcp, -1.0, 1.0) * peak
    w_ = -amp * rcp * 0.5
    out = c + w_ * ((n + s) + (w_ * 0 + e) + 0.0)
    # full cross + diagonals weighted
    out = (c + w_ * ((n + s + w + e) + 0.5 * (nw + ne + sw + se) - 6.0 * c))
    return out


def sharpen_variants(raw: Image.Image):
    x3 = raw.resize((raw.width * 3, raw.height * 3), Image.BICUBIC)
    xl = raw.resize((raw.width * 3, raw.height * 3), Image.LANCZOS)
    a3 = to_f32(x3)
    al = to_f32(xl)
    out = {}
    out["A_cur45"] = to_u8(usm(a3, 0.45))
    out["B_70_35"] = to_u8(usm(usm(a3, 0.70), 0.35, sigma=1.6))
    out["C_80_40"] = to_u8(usm(usm(a3, 0.80), 0.40, sigma=1.8))
    out["D_90_30"] = to_u8(usm(usm(a3, 0.90), 0.30, sigma=1.5))
    out["E_60_50"] = to_u8(usm(usm(a3, 0.60), 0.50, sigma=2.0))
    out["F_cas_100_30"] = to_u8(usm(usm(cas(a3, 1.0), 0.30), 0.30, sigma=1.6))
    return out


def sharp_metric(im: Image.Image) -> float:
    g = np.asarray(im.convert("L"), dtype=np.float32)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


def main() -> None:
    raw_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "live336_raw" / "last.jpg"
    raw = Image.open(raw_path).convert("RGB")
    variants = sharpen_variants(raw)
    print(f"[post] raw {raw_path.name} size={raw.size}")
    for k, im in variants.items():
        print(f"[post] {k:20s} lap_var={sharp_metric(im):.1f}")
    # contact sheet of a central crop (face region) at full 3x resolution
    w, h = raw.size
    cx, cy = int(w * 0.24), int(h * 0.25)
    cw, ch = int(w * 0.32), int(h * 0.50)
    tiles = []
    for k, im in variants.items():
        im3 = im.resize((w * 3, h * 3), Image.BICUBIC) if im.size != (w * 3, h * 3) else im
        crop = im3.crop((cx * 3, cy * 3, (cx + cw) * 3, (cy + ch) * 3))
        canvas = Image.new("RGB", (crop.width, crop.height + 22), (20, 20, 20))
        canvas.paste(crop, (0, 22))
        ImageDraw.Draw(canvas).text((4, 4), k, fill=(255, 255, 255))
        tiles.append(canvas)
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    tw, th = tiles[0].size
    sheet = Image.new("RGB", (cols * tw, rows * th), (0, 0, 0))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * tw, (i // cols) * th))
    outp = HERE / "_post_sheet.png"
    sheet.save(outp)
    # also full-frame comparison of top 3
    print(f"[post] sheet={outp} size={sheet.size}")


if __name__ == "__main__":
    main()
