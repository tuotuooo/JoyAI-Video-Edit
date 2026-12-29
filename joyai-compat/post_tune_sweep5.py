"""A/B test: luminance-first (YCbCr Y-only) bounded tile-adaptive enhancement.

Tests the "structure/contrast first, color separately" idea without retraining:
the exact production T3 enhancement (halo-free detail + tile-adaptive bounded
USM + face ROI) is applied ONLY to BT.709 Y, leaving Cb/Cr untouched.

Metrics report both detail (lap_var / face_lap_var) and color fidelity
(chroma drift vs raw, chroma high-frequency fringing energy, flat noise).
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

K3 = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]).view(1, 1, 3, 3) / 16.0
FACE = (0.6539440521827111, 0.5094970703125, 0.2593414306640625)


def rgb_to_ycbcr(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = -0.114572 * r - 0.385428 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.454153 * g - 0.045847 * b + 0.5
    return y, cb, cr


def ycbcr_to_rgb(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor) -> torch.Tensor:
    d_b, d_r = cb - 0.5, cr - 0.5
    r = y + 1.5748 * d_r
    g = y - 0.468124 * d_r - 0.187324 * d_b
    b = y + 1.8556 * d_b
    return torch.cat([r, g, b], dim=1).clamp(0, 1)


def tile_gain_map(x: torch.Tensor, lo: float, hi: float, blocks=(7, 12)) -> torch.Tensor:
    c = x.shape[1]
    k = K3.to(x.device, x.dtype).repeat(c, 1, 1, 1)
    blur = F.conv2d(x, k, padding=1, groups=c)
    e = (x - blur).abs().mean(dim=1, keepdim=True)
    e = F.adaptive_avg_pool2d(e, blocks)
    flat = e.flatten()
    p10, p90 = torch.quantile(flat, 0.10), torch.quantile(flat, 0.90)
    e = ((e - p10) / (p90 - p10 + 1e-6)).clamp(0, 1)
    e = F.interpolate(e, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
    return lo + (hi - lo) * e


def enhance_channel(x0: torch.Tensor, *, detail: float = 0.55,
                    g_lo: float = 0.50, g_hi: float = 1.10,
                    f_lo: float = 1.10, f_hi: float = 2.40,
                    g_cap: float = 3.5, f_cap: float = 6.5) -> torch.Tensor:
    """Production T3 enhancement on an arbitrary C-channel tensor."""
    c = x0.shape[1]
    k = K3.to(x0.device, x0.dtype).repeat(c, 1, 1, 1)
    x = x0
    blur0 = F.conv2d(x, k, padding=1, groups=c)
    mn = F.max_pool2d(x, 3, 1, 1)
    mx = -F.max_pool2d(-x, 3, 1, 1)
    if detail > 0:
        rng = (mx - mn) * 255.
        gate = rng / (rng + 8.)
        x = (x + detail * gate * (x - blur0)).clamp(mn, mx)
    blur = F.conv2d(x, k, padding=1, groups=c)
    delta = x - blur
    g = tile_gain_map(x, g_lo, g_hi)
    fg = tile_gain_map(x, f_lo, f_hi)
    y = (x + g * delta).clamp(x - g_cap / 255., x + g_cap / 255.)
    _, _, h, w = x.shape
    cx, cy, csz = FACE
    aspect = w / float(h)
    x0i, x1 = max(0, int((cx - 1.25 * csz / aspect) * w)), min(w, int((cx + 1.25 * csz / aspect) * w))
    y0i, y1 = max(0, int((cy - 0.95 * csz) * h)), min(h, int((cy + 1.15 * csz) * h))
    if x1 > x0i and y1 > y0i:
        yf = (x + fg * delta).clamp(x - f_cap / 255., x + f_cap / 255.)
        yy, xx = torch.meshgrid(
            torch.arange(y0i, y1, device=x.device, dtype=torch.float32),
            torch.arange(x0i, x1, device=x.device, dtype=torch.float32), indexing="ij")
        rx, ry = max(1., (x1 - x0i) * .5), max(1., (y1 - y0i) * .5)
        d = ((xx - (x0i + x1) * .5) / rx) ** 2 + ((yy - (y0i + y1) * .5) / ry) ** 2
        mask = (1. - d).clamp_(0, 1).mul_(2.).clamp_(0, 1).view(1, 1, y1 - y0i, x1 - x0i)
        y = y.clone()
        y[:, :, y0i:y1, x0i:x1] = y[:, :, y0i:y1, x0i:x1] * (1. - mask) + yf[:, :, y0i:y1, x0i:x1] * mask
    return y.clamp(0, 1)


def enhance_rgb(x: torch.Tensor, **kw) -> torch.Tensor:
    return enhance_channel(x, **kw)


def enhance_y_only(x: torch.Tensor, **kw) -> torch.Tensor:
    y, cb, cr = rgb_to_ycbcr(x)
    y2 = enhance_channel(y, **kw)
    return ycbcr_to_rgb(y2, cb, cr)


def to_u8(x: torch.Tensor) -> np.ndarray:
    return ((x.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8)[0]
            .permute(1, 2, 0).cpu().numpy())


def jpeg(u8: np.ndarray, q: int = 95) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, "JPEG", quality=q)
    return np.array(Image.open(buf).convert("RGB"))


def metrics(u8: np.ndarray, raw_u8: np.ndarray) -> dict:
    face = (0.6539, 0.5095, 0.2593)
    g = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    flat = np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.0))
    fm = flat < np.percentile(flat, 60)
    h, w = g.shape
    cx, cy, csz = face
    aspect = w / float(h)
    x0, x1 = int((cx - 1.25 * csz / aspect) * w), int((cx + 1.25 * csz / aspect) * w)
    y0, y1 = int((cy - 0.95 * csz) * h), int((cy + 1.15 * csz) * h)
    # BT.709 chroma via the same matrix used by the enhancement path
    def _chroma(arr: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.)
        _, cb, cr = rgb_to_ycbcr(t)
        return torch.cat([cb, cr], dim=1)[0].permute(1, 2, 0).numpy() * 255.0

    chroma = _chroma(u8)
    raw_chroma = _chroma(raw_u8)
    chroma_blur = cv2.GaussianBlur(chroma, (0, 0), 1.0)
    return {
        "lap_var": round(float(lap.var()), 2),
        "face_lap_var": round(float(lap[y0:y1, x0:x1].var()), 2),
        "flat_noise": round(float(flat[fm].mean()), 3),
        "chroma_drift": round(float(np.abs(chroma - raw_chroma).mean()), 3),
        "chroma_fringe": round(float(np.abs(chroma - chroma_blur).mean()), 3),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", type=Path, default=Path("hq_ab/raw8"))
    p.add_argument("--out", type=Path, default=Path("hq_ab/sweep5"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(args.raw_dir.glob("raw_dit_frame*.png"))
    print("frames", [f.name for f in files], flush=True)
    if len(files) < 4:
        print("need >=4 raw frames")
        return
    seq = []
    for f in files[:8]:
        rgb = np.array(Image.open(f).convert("RGB"))
        t = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.).to(dev)
        seq.append(F.interpolate(t, scale_factor=2, mode="bicubic", align_corners=False))
    ti = len(seq) // 2
    raw_u8 = to_u8(seq[ti])
    rows = []
    variants = [
        ("T3_RGB_baseline", enhance_rgb, {}),
        ("T3_Yonly", enhance_y_only, {}),
        ("T3_Yonly_strong", enhance_y_only,
         {"g_lo": 0.60, "g_hi": 1.40, "f_lo": 1.30, "f_hi": 2.80,
          "g_cap": 4.0, "f_cap": 7.5}),
        ("T3_RGB_strong", enhance_rgb,
         {"g_lo": 0.60, "g_hi": 1.40, "f_lo": 1.30, "f_hi": 2.80,
          "g_cap": 4.0, "f_cap": 7.5}),
    ]
    for name, fn, kw in variants:
        z = fn(seq[ti], **kw)
        u8j = jpeg(to_u8(z))
        m = metrics(u8j, raw_u8)
        m["name"] = name
        rows.append(m)
        Image.fromarray(u8j).save(args.out / f"{name}.png")
        print(name, m, flush=True)
    (args.out / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
