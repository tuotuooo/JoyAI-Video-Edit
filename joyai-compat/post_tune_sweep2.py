"""A/B test: Lanczos enlargement and background-only guided detail injection.

Uses the exact raw DiT frame (624x360) plus the aligned source frame, so no
diffusion re-run is needed. Person region is protected by a difference gate:
only pixels where generated output is close to the source (background) receive
the source's real high-frequency detail, strictly clamped to local extrema.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import av
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

K3 = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]).view(1, 1, 3, 3) / 16.0


def upsample(x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "bicubic":
        return F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
    # Tensor (1,C,H,W) -> fp32 Lanczos4 per channel via OpenCV on H,W
    arr = x[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
    big = cv2.resize(arr, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
    return torch.from_numpy(big.copy()).permute(2, 0, 1).unsqueeze(0).to(x.device)


def bounded_sharp(x: torch.Tensor, g_gain: float, g_cap: float,
                  f_gain: float, f_cap: float, face_prior) -> torch.Tensor:
    c = x.shape[1]
    k = K3.to(x.device, x.dtype).repeat(c, 1, 1, 1)
    blur = F.conv2d(x, k, padding=1, groups=c)
    delta = x - blur
    y = (x + g_gain * delta).clamp(x - g_cap / 255., x + g_cap / 255.)
    if f_gain > 0:
        _, _, h, w = x.shape
        cx, cy, csz = face_prior
        aspect = w / float(h)
        x0, x1 = max(0, int((cx - 1.25 * csz / aspect) * w)), min(w, int((cx + 1.25 * csz / aspect) * w))
        y0, y1 = max(0, int((cy - 0.95 * csz) * h)), min(h, int((cy + 1.15 * csz) * h))
        if x1 > x0 and y1 > y0:
            yf = (x + f_gain * delta).clamp(x - f_cap / 255., x + f_cap / 255.)
            yy, xx = torch.meshgrid(
                torch.arange(y0, y1, device=x.device, dtype=torch.float32),
                torch.arange(x0, x1, device=x.device, dtype=torch.float32), indexing="ij")
            rx, ry = max(1., (x1 - x0) * .5), max(1., (y1 - y0) * .5)
            d = ((xx - (x0 + x1) * .5) / rx) ** 2 + ((yy - (y0 + y1) * .5) / ry) ** 2
            mask = (1. - d).clamp_(0, 1).mul_(2.).clamp_(0, 1).view(1, 1, y1 - y0, x1 - x0)
            y = y.clone()
            y[:, :, y0:y1, x0:x1] = y[:, :, y0:y1, x0:x1] * (1. - mask) + yf[:, :, y0:y1, x0:x1] * mask
    return y.clamp(0, 1)


def detail_clamped(x: torch.Tensor, detail: float) -> torch.Tensor:
    if detail <= 0:
        return x
    c = x.shape[1]
    k = K3.to(x.device, x.dtype).repeat(c, 1, 1, 1)
    blur = F.conv2d(x, k, padding=1, groups=c)
    mn = F.max_pool2d(-x, 3, 1, 1) * -1
    mx = -F.max_pool2d(-x, 3, 1, 1)
    rng = (mx - mn) * 255.
    gate = rng / (rng + 8.)
    return (x + detail * gate * (x - blur)).clamp(mn, mx)


def bg_guided(y: torch.Tensor, src_up: torch.Tensor, alpha: float, tau: float) -> torch.Tensor:
    """Inject source high-frequency only where generated frame matches source."""
    c = y.shape[1]
    k = K3.to(y.device, y.dtype).repeat(c, 1, 1, 1)
    b_out = F.conv2d(y, k, padding=1, groups=c)
    b_src = F.conv2d(src_up, k, padding=1, groups=c)
    # Per-pixel color difference (blurred 5x5 to tolerate small geometric shifts)
    diff = (y - src_up).abs().mean(dim=1, keepdim=True)
    diff = F.avg_pool2d(diff, 5, 1, 2)
    gate = (1. - diff / tau).clamp(0, 1)
    # Also suppress inside detected face region by using a wide central person gate
    hf_src = src_up - b_src
    hf_out = y - b_out
    # Match local contrast scale so we inject detail, not brightness
    cand = y + alpha * gate * (hf_src - hf_out)
    mn = F.max_pool2d(-y, 3, 1, 1) * -1
    mx = -F.max_pool2d(-y, 3, 1, 1)
    return cand.clamp(mn, mx)


def to_u8(x: torch.Tensor) -> np.ndarray:
    return ((x.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8)[0]
            .permute(1, 2, 0).cpu().numpy())


def jpeg(u8: np.ndarray, q: int = 95) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, "JPEG", quality=q)
    return np.array(Image.open(buf).convert("RGB"))


def metrics(u8: np.ndarray, face_prior, base_u8: np.ndarray) -> dict:
    g = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    flat = np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.0))
    flat_mask = flat < np.percentile(flat, 60)
    h, w = g.shape
    cx, cy, csz = face_prior
    fx0, fx1 = max(0, int((cx - 1.25 * csz) * w)), min(w, int((cx + 1.25 * csz) * w))
    fy0, fy1 = max(0, int((cy - 0.95 * csz) * h)), min(h, int((cy + 1.15 * csz) * h))
    bgm = np.ones((h, w), bool)
    bgm[max(0, fy0 - 20):min(h, fy1 + 20), max(0, fx0 - 20):min(w, fx1 + 20)] = False
    return {
        "lap_var": round(float(lap.var()), 2),
        "face_lap_var": round(float(lap[fy0:fy1, fx0:fx1].var()), 2),
        "bg_lap_var": round(float(lap[bgm].var()), 2),
        "flat_noise": round(float(flat[flat_mask].mean()), 3),
        "over_3pct": round(float(np.mean(np.abs(u8.astype(np.int16) - base_u8.astype(np.int16)) > 3) * 100), 3),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--src-mp4", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("hq_ab/sweep2"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    face = (0.6539440521827111, 0.5094970703125, 0.2593414306640625)
    raw_rgb = np.array(Image.open(args.raw).convert("RGB"))
    with av.open(str(args.src_mp4)) as c:
        src_rgb = next(c.decode(video=0)).to_ndarray(format="rgb24")
    x = torch.from_numpy(raw_rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.).to(dev)
    s = torch.from_numpy(src_rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.).to(dev)
    base = upsample(x, "bicubic")
    src_up = upsample(s, "bicubic")
    base_u8 = jpeg(to_u8(base))
    cands = [
        ("A_cur",        "bicubic", 0.25, 0.35, 2., 0.9, 4., 0.0, 0.0),
        ("F_sharp",      "bicubic", 0.70, 0.70, 4., 1.8, 8., 0.0, 0.0),
        ("L_sharp",      "lanczos", 0.70, 0.70, 4., 1.8, 8., 0.0, 0.0),
        ("L_bg035",      "lanczos", 0.70, 0.70, 4., 1.8, 8., 0.35, 0.06),
        ("L_bg060",      "lanczos", 0.70, 0.70, 4., 1.8, 8., 0.60, 0.06),
        ("F_bg035",      "bicubic", 0.70, 0.70, 4., 1.8, 8., 0.35, 0.06),
        ("F_bg060",      "bicubic", 0.70, 0.70, 4., 1.8, 8., 0.60, 0.06),
        ("I_balanced",   "bicubic", 0.55, 0.60, 3.5, 1.5, 6.5, 0.0, 0.0),
    ]
    rows = []
    for name, up, d, g, gc, f, fc, alpha, tau in cands:
        z = upsample(x, up)
        z = detail_clamped(z, d)
        z = bounded_sharp(z, g, gc, f, fc, face)
        if alpha > 0:
            z = bg_guided(z, src_up, alpha, tau)
        u8j = jpeg(to_u8(z))
        m = metrics(u8j, face, base_u8)
        m["name"] = name
        rows.append(m)
        Image.fromarray(u8j).save(args.out / f"{name}.png")
        print(name, m, flush=True)
    (args.out / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
