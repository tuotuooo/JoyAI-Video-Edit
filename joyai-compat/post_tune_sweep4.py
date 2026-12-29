"""A/B test: temporal multi-frame high-frequency fusion on static regions.

Uses consecutive raw DiT frames (no JPEG / no enhancement yet). Estimates
global translation by phase correlation, fuses high-frequency residuals only
where neighboring frames agree (static background + stable torso), and keeps
the strict bounded clamp so no ghosting or halo can appear.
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


def enhance(x0: torch.Tensor) -> torch.Tensor:
    """Production T3 tile-adaptive bounded enhancement (fp32)."""
    c = x0.shape[1]
    k = K3.to(x0.device, x0.dtype).repeat(c, 1, 1, 1)
    x = x0
    blur0 = F.conv2d(x, k, padding=1, groups=c)
    mn = F.max_pool2d(x, 3, 1, 1)
    mx = -F.max_pool2d(-x, 3, 1, 1)
    rng = (mx - mn) * 255.
    gate = rng / (rng + 8.)
    x = (x + 0.55 * gate * (x - blur0)).clamp(mn, mx)
    blur = F.conv2d(x, k, padding=1, groups=c)
    delta = x - blur
    g = tile_gain_map(x, 0.50, 1.10)
    fg = tile_gain_map(x, 1.10, 2.40)
    y = (x + g * delta).clamp(x - 3.5 / 255., x + 3.5 / 255.)
    _, _, h, w = x.shape
    face = (0.6539440521827111, 0.5094970703125, 0.2593414306640625)
    cx, cy, csz = face
    aspect = w / float(h)
    x0i, x1 = max(0, int((cx - 1.25 * csz / aspect) * w)), min(w, int((cx + 1.25 * csz / aspect) * w))
    y0i, y1 = max(0, int((cy - 0.95 * csz) * h)), min(h, int((cy + 1.15 * csz) * h))
    yf = (x + fg * delta).clamp(x - 6.5 / 255., x + 6.5 / 255.)
    yy, xx = torch.meshgrid(
        torch.arange(y0i, y1, device=x.device, dtype=torch.float32),
        torch.arange(x0i, x1, device=x.device, dtype=torch.float32), indexing="ij")
    rx, ry = max(1., (x1 - x0i) * .5), max(1., (y1 - y0i) * .5)
    d = ((xx - (x0i + x1) * .5) / rx) ** 2 + ((yy - (y0i + y1) * .5) / ry) ** 2
    mask = (1. - d).clamp_(0, 1).mul_(2.).clamp_(0, 1).view(1, 1, y1 - y0i, x1 - x0i)
    y = y.clone()
    y[:, :, y0i:y1, x0i:x1] = y[:, :, y0i:y1, x0i:x1] * (1. - mask) + yf[:, :, y0i:y1, x0i:x1] * mask
    return y.clamp(0, 1)


def to_u8(x: torch.Tensor) -> np.ndarray:
    return ((x.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8)[0]
            .permute(1, 2, 0).cpu().numpy())


def jpeg(u8: np.ndarray, q: int = 95) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, "JPEG", quality=q)
    return np.array(Image.open(buf).convert("RGB"))


def shift_gray(g: np.ndarray, dx: float, dy: float) -> np.ndarray:
    h, w = g.shape
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def temporal_fuse(cur: torch.Tensor, nbrs: list[torch.Tensor],
                  alpha: float = 0.35, tau: float = 0.025) -> torch.Tensor:
    dev = cur.device
    c = cur.shape[1]
    k = K3.to(dev, torch.float32).repeat(c, 1, 1, 1)
    cur_g = cv2.cvtColor(to_u8(cur), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.
    hf_sum = torch.zeros_like(cur)
    w_sum = torch.zeros((1, 1, cur.shape[2], cur.shape[3]), device=dev)
    for nb in nbrs:
        nb_g = cv2.cvtColor(to_u8(nb), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.
        # global translation via phase correlation (background-anchored)
        (dx, dy), _ = cv2.phaseCorrelate(cur_g, nb_g)
        if not (np.isfinite(dx) and np.isfinite(dy)) or abs(dx) > 12 or abs(dy) > 12:
            dx, dy = 0.0, 0.0
        nb_t = nb
        if abs(dx) > 0.2 or abs(dy) > 0.2:
            # align in tensor space with affine grid
            grid = torch.nn.functional.affine_grid(
                torch.tensor([[[1., 0., -2 * dx / cur.shape[3],
                                0., 1., -2 * dy / cur.shape[2]]]], device=dev, dtype=torch.float32)
                .view(1, 2, 3),
                cur.shape, align_corners=False)
            nb_t = torch.nn.functional.grid_sample(nb, grid, mode="bilinear",
                                                   padding_mode="border", align_corners=False)
        diff = (cur - nb_t).abs().mean(dim=1, keepdim=True)
        diff = F.avg_pool2d(diff, 5, 1, 2)
        gate = (1. - diff / tau).clamp(0, 1)
        nb_blur = F.conv2d(nb_t, k, padding=1, groups=c)
        hf_sum = hf_sum + gate * (nb_t - nb_blur)
        w_sum = w_sum + gate
    cur_blur = F.conv2d(cur, k, padding=1, groups=c)
    hf_cur = cur - cur_blur
    hf_nb = hf_sum / w_sum.clamp(min=1e-4)
    valid = (w_sum > 0.05).float()
    cand = cur + alpha * valid * (hf_nb - hf_cur)
    mn = F.max_pool2d(cur, 3, 1, 1)
    mx = -F.max_pool2d(-cur, 3, 1, 1)
    return cand.clamp(mn, mx).clamp(0, 1)


def metrics(u8: np.ndarray, base_u8: np.ndarray) -> dict:
    face = (0.6539, 0.5095, 0.2593)
    g = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    flat = np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.0))
    fm = flat < np.percentile(flat, 60)
    h, w = g.shape
    cx, cy, csz = face
    x0, x1 = int((cx - 1.25 * csz) * w), int((cx + 1.25 * csz) * w)
    y0, y1 = int((cy - 0.95 * csz) * h), int((cy + 1.15 * csz) * h)
    return {
        "lap_var": round(float(lap.var()), 2),
        "face_lap_var": round(float(lap[y0:y1, x0:x1].var()), 2),
        "flat_noise": round(float(flat[fm].mean()), 3),
        "diff_pct": round(float(np.mean(np.abs(u8.astype(np.int16) - base_u8.astype(np.int16)) > 3) * 100), 3),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", type=Path, default=Path("hq_ab/raw8"))
    p.add_argument("--out", type=Path, default=Path("hq_ab/sweep4"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(args.raw_dir.glob("raw_dit_frame*.png"))
    print("frames", [f.name for f in files], flush=True)
    if len(files) < 5:
        print("need >=5 raw frames")
        return
    seq = []
    for f in files[:8]:
        rgb = np.array(Image.open(f).convert("RGB"))
        t = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.).to(dev)
        seq.append(F.interpolate(t, scale_factor=2, mode="bicubic", align_corners=False))
    enh = [enhance(z) for z in seq]
    ti = len(enh) // 2
    base = jpeg(to_u8(enh[ti]))
    rows = []
    for name, alpha, tau in [("T3_baseline", 0.0, 0.025),
                             ("TF_a020", 0.20, 0.025),
                             ("TF_a035", 0.35, 0.025),
                             ("TF_a060", 0.60, 0.025)]:
        z = enh[ti]
        if alpha > 0:
            z = temporal_fuse(z, [enh[j] for j in range(max(0, ti - 2), min(len(enh), ti + 3)) if j != ti],
                              alpha, tau)
        u8j = jpeg(to_u8(z))
        m = metrics(u8j, base)
        m["name"] = name
        rows.append(m)
        Image.fromarray(u8j).save(args.out / f"{name}.png")
        print(name, m, flush=True)
    (args.out / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
