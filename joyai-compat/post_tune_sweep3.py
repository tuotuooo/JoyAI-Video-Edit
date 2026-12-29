"""A/B test for tile-adaptive bounded enhancement and local contrast (CLAHE).

All candidates operate on the same raw DiT frame; bounded clamps prevent halos
and tile gains are bilinearly smoothed to avoid visible block seams.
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


def tile_gain_map(x: torch.Tensor, lo: float, hi: float, blocks: tuple[int, int]) -> torch.Tensor:
    c = x.shape[1]
    k = K3.to(x.device, x.dtype).repeat(c, 1, 1, 1)
    blur = F.conv2d(x, k, padding=1, groups=c)
    e = (x - blur).abs().mean(dim=1, keepdim=True)
    e = F.adaptive_avg_pool2d(e, blocks)
    # robust normalization by percentiles
    flat = e.flatten()
    p10, p90 = torch.quantile(flat, 0.10), torch.quantile(flat, 0.90)
    e = ((e - p10) / (p90 - p10 + 1e-6)).clamp(0, 1)
    e = F.interpolate(e, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
    return lo + (hi - lo) * e


def enhance(x0: torch.Tensor, detail: float, g_gain, g_cap: float,
            f_gain, f_cap: float, face_prior,
            blocks: tuple[int, int] = (7, 12)) -> torch.Tensor:
    """Mirrors production order: detail clamp -> bounded USM + face ROI."""
    c = x0.shape[1]
    k = K3.to(x0.device, x0.dtype).repeat(c, 1, 1, 1)
    x = x0
    if detail > 0:
        blur0 = F.conv2d(x, k, padding=1, groups=c)
        mn = F.max_pool2d(x, 3, 1, 1)
        mx = -F.max_pool2d(-x, 3, 1, 1)
        rng = (mx - mn) * 255.
        gate = rng / (rng + 8.)
        x = (x + detail * gate * (x - blur0)).clamp(mn, mx)
    blur = F.conv2d(x, k, padding=1, groups=c)
    delta = x - blur
    gain = g_gain if isinstance(g_gain, (int, float)) else tile_gain_map(x, g_gain[0], g_gain[1], blocks)
    y = (x + gain * delta).clamp(x - g_cap / 255., x + g_cap / 255.)
    f_enabled = (f_gain[1] if isinstance(f_gain, tuple) else f_gain) > 0
    if f_enabled:
        _, _, h, w = x.shape
        cx, cy, csz = face_prior
        aspect = w / float(h)
        x0i, x1 = max(0, int((cx - 1.25 * csz / aspect) * w)), min(w, int((cx + 1.25 * csz / aspect) * w))
        y0i, y1 = max(0, int((cy - 0.95 * csz) * h)), min(h, int((cy + 1.15 * csz) * h))
        if x1 > x0i and y1 > y0i:
            fg = f_gain if isinstance(f_gain, (int, float)) else tile_gain_map(x, f_gain[0], f_gain[1], blocks)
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


def clahe_rgb(u8: np.ndarray, clip: float, grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def to_u8(x: torch.Tensor) -> np.ndarray:
    return ((x.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8)[0]
            .permute(1, 2, 0).cpu().numpy())


def jpeg(u8: np.ndarray, q: int = 95) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, "JPEG", quality=q)
    return np.array(Image.open(buf).convert("RGB"))


def metrics(u8: np.ndarray, face_prior, base_u8: np.ndarray,
            blocks: tuple[int, int]) -> dict:
    g = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    flat = np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.0))
    flat_mask = flat < np.percentile(flat, 60)
    h, w = g.shape
    cx, cy, csz = face_prior
    fx0, fx1 = max(0, int((cx - 1.25 * csz) * w)), min(w, int((cx + 1.25 * csz) * w))
    fy0, fy1 = max(0, int((cy - 0.95 * csz) * h)), min(h, int((cy + 1.15 * csz) * h))
    # seam check: mean |horizontal gradient| at tile boundaries vs interior
    xs = [round(i * w / blocks[1]) for i in range(1, blocks[1])]
    ys = [round(i * h / blocks[0]) for i in range(1, blocks[0])]
    gx = np.abs(np.diff(g, axis=1))
    gy = np.abs(np.diff(g, axis=0))
    seam_x = float(np.mean([gx[:, max(0, x - 1)].mean() for x in xs]))
    all_x = float(gx.mean())
    seam_y = float(np.mean([gy[max(0, y - 1), :].mean() for y in ys]))
    all_y = float(gy.mean())
    return {
        "lap_var": round(float(lap.var()), 2),
        "face_lap_var": round(float(lap[fy0:fy1, fx0:fx1].var()), 2),
        "flat_noise": round(float(flat[flat_mask].mean()), 3),
        "seam_ratio": round(max(seam_x / (all_x + 1e-6), seam_y / (all_y + 1e-6)), 3),
        "over_3pct": round(float(np.mean(np.abs(u8.astype(np.int16) - base_u8.astype(np.int16)) > 3) * 100), 3),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("hq_ab/sweep3"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    face = (0.6539440521827111, 0.5094970703125, 0.2593414306640625)
    raw_rgb = np.array(Image.open(args.raw).convert("RGB"))
    x = torch.from_numpy(raw_rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.).to(dev)
    base = F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
    base_u8 = jpeg(to_u8(base))
    # name, detail, g_gain(tile or scalar), g_cap, f_gain, f_cap, clahe_clip
    cands = [
        ("I_base",       0.55, 0.60,           3.5, 1.5,           6.5, 0.0),
        ("T1_lo30_hi90", 0.55, (0.30, 0.90),   3.5, (0.9, 2.0),   6.5, 0.0),
        ("T2_lo40_hi100",0.55, (0.40, 1.00),   4.0, (1.0, 2.2),   7.0, 0.0),
        ("T3_lo50_hi110",0.55, (0.50, 1.10),   4.5, (1.1, 2.4),   7.5, 0.0),
        ("C1_clahe10",   0.55, 0.60,           3.5, 1.5,           6.5, 1.0),
        ("C2_clahe15",   0.55, 0.60,           3.5, 1.5,           6.5, 1.5),
        ("TC_tile_clahe",0.55, (0.40, 1.00),   4.0, (1.0, 2.2),   7.0, 1.0),
    ]
    rows = []
    for name, d, g, gc, f, fc, cc in cands:
        z = enhance(base, d, g, gc, f, fc, face)
        u8 = to_u8(z)
        if cc > 0:
            u8 = clahe_rgb(u8, cc)
        u8j = jpeg(u8)
        m = metrics(u8j, face, base_u8, (7, 12))
        m["name"] = name
        rows.append(m)
        Image.fromarray(u8j).save(args.out / f"{name}.png")
        print(name, m, flush=True)
    (args.out / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
