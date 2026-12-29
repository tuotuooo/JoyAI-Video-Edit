"""Offline A/B sweep of bounded post-process tuning on a raw DiT frame.

Usage:
  python post_tune_sweep.py --raw hq_ab/raw/raw_dit_frame0.png --out hq_ab/sweep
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


def detect_face_prior(rgb_u8: np.ndarray):
    onnx = Path("../joyai-research/repo/deploy/deps/checkpoints/face_detection_yunet_2023mar.onnx")
    h, w = rgb_u8.shape[:2]
    if not onnx.is_file():
        return (0.62, 0.40, 0.28)
    det = cv2.FaceDetectorYN.create(str(onnx), "", (w, h), score_threshold=0.28)
    _, faces = det.detect(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))
    if faces is None or len(faces) == 0:
        return (0.62, 0.40, 0.28)
    f = max(faces, key=lambda r: r[2] * r[3])
    x, y, fw, fh = [float(v) for v in f[:4]]
    # JoyOmni face_prior is (cx, cy, csz) normalized, csz ~ face height-ish
    return ((x + fw / 2) / w, (y + fh / 2) / h, max(fw / w, fh / h) * 0.6)


def enhance(x: torch.Tensor, detail: float, g_gain: float, g_cap: float,
            f_gain: float, f_cap: float, face_prior) -> torch.Tensor:
    """x: (1,3,H,W) float [0,1], already 2x bicubic enlarged."""
    c = x.shape[1]
    k = K3.to(x.device, x.dtype).repeat(c, 1, 1, 1)
    blur = F.conv2d(x, k, padding=1, groups=c)
    delta = x - blur
    y = (x + g_gain * delta).clamp(x - g_cap / 255.0, x + g_cap / 255.0)
    if detail > 0:
        _mx = -F.max_pool2d(-x, 3, 1, 1)
        _mn = F.max_pool2d(x, 3, 1, 1)
        _rng = (_mx - _mn) * 255.0
        _gate = _rng / (_rng + 8.0)
        y = (y + detail * _gate * (x - blur)).clamp(_mn, _mx)
        del _mx, _mn, _rng, _gate
    if f_gain > 0 and face_prior is not None:
        _, _, h, w = x.shape
        cx, cy, csz = [float(v) for v in face_prior]
        aspect = w / float(h)
        x0 = max(0, int((cx - 1.25 * csz / aspect) * w))
        x1 = min(w, int((cx + 1.25 * csz / aspect) * w))
        y0 = max(0, int((cy - 0.95 * csz) * h))
        y1 = min(h, int((cy + 1.15 * csz) * h))
        if x1 > x0 and y1 > y0:
            yf = (x + f_gain * delta).clamp(x - f_cap / 255.0, x + f_cap / 255.0)
            yy, xx = torch.meshgrid(
                torch.arange(y0, y1, device=x.device, dtype=torch.float32),
                torch.arange(x0, x1, device=x.device, dtype=torch.float32),
                indexing="ij",
            )
            rx, ry = max(1., (x1 - x0) * .5), max(1., (y1 - y0) * .5)
            d = ((xx - (x0 + x1) * .5) / rx) ** 2 + ((yy - (y0 + y1) * .5) / ry) ** 2
            mask = (1. - d).clamp_(0, 1).mul_(2.).clamp_(0, 1).view(1, 1, y1 - y0, x1 - x0)
            y = y.clone()
            y[:, :, y0:y1, x0:x1] = y[:, :, y0:y1, x0:x1] * (1. - mask) + yf[:, :, y0:y1, x0:x1] * mask
    return (y.clamp_(0, 1).mul_(255).add_(0.5)).to(torch.uint8)


def metrics(u8: np.ndarray, face_prior, base_u8: np.ndarray) -> dict:
    g = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    sobel = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    flat = np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.0))
    flat_mask = flat < np.percentile(flat, 60)
    h, w = g.shape
    cx, cy, csz = face_prior
    x0, x1 = max(0, int((cx - 1.25 * csz) * w)), min(w, int((cx + 1.25 * csz) * w))
    y0, y1 = max(0, int((cy - 0.95 * csz) * h)), min(h, int((cy + 1.15 * csz) * h))
    overshoot = float(np.mean(np.maximum(0, u8.astype(np.int16) - base_u8.astype(np.int16)) > 3))
    return {
        "lap_var": round(float(lap.var()), 2),
        "face_lap_var": round(float(lap[y0:y1, x0:x1].var()), 2) if x1 > x0 and y1 > y0 else 0,
        "edge_energy": round(float(sobel.mean()), 3),
        "flat_noise": round(float(flat[flat_mask].mean()), 3),
        "overshoot_gt3": round(overshoot * 100, 3),
    }


def jpeg_roundtrip(u8: np.ndarray, q: int = 95) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, "JPEG", quality=q)
    return np.array(Image.open(buf).convert("RGB"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("hq_ab/sweep"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rgb = np.array(Image.open(args.raw).convert("RGB"))
    face = detect_face_prior(rgb)
    print("face_prior", face, "raw", rgb.shape, flush=True)
    x = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(dev)
    base = F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
    base_u8 = ((base.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8)[0]
               .permute(1, 2, 0).cpu().numpy())
    cands = [
        ("A_cur_hq2",      0.25, 0.35, 2.0, 0.9, 4.0),
        ("B_d040",         0.40, 0.35, 2.0, 0.9, 4.0),
        ("C_d055",         0.55, 0.35, 2.0, 0.9, 4.0),
        ("D_d040_g055",    0.40, 0.55, 3.0, 1.3, 6.0),
        ("E_d055_g055",    0.55, 0.55, 3.0, 1.4, 6.0),
        ("F_d070_g070",    0.70, 0.70, 4.0, 1.8, 8.0),
        ("G_d040_g045",    0.40, 0.45, 2.5, 1.2, 5.0),
        ("H_d055_g045",    0.55, 0.45, 2.5, 1.2, 5.0),
    ]
    rows = []
    for name, d, g, gc, f, fc in cands:
        out = enhance(base, d, g, gc, f, fc, face)
        u8 = out[0].permute(1, 2, 0).cpu().numpy()
        u8j = jpeg_roundtrip(u8)
        m = metrics(u8j, face, jpeg_roundtrip(base_u8))
        m.update({"name": name, "detail": d, "g_gain": g, "g_cap": gc, "f_gain": f, "f_cap": fc})
        rows.append(m)
        Image.fromarray(u8j).save(args.out / f"{name}.png")
        print(name, m, flush=True)
    (args.out / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
