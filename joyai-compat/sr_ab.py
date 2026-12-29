"""A/B: dedicated super-resolution model on raw 624x360 DiT frames vs current pipeline.

Compares ESRGAN-family weights (loaded through spandrel) against the production
maxmax path (fp32 bicubic 2x + Y-only tile-adaptive bounded USM) at both
1248x720 and 1920x1080.  Saves crops + JSON metrics for visual review.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import post_tune_sweep5 as s5

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_rgb(path: Path) -> torch.Tensor:
    rgb = np.array(Image.open(path).convert("RGB"))
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(DEV)


def metrics_at(u8: np.ndarray, scale_ref: np.ndarray) -> dict:
    """Detail metrics at arbitrary resolution (face ROI scaled from normalized prior)."""
    g = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    flat = np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.0))
    fm = flat < np.percentile(flat, 60)
    h, w = g.shape
    cx, cy, csz = s5.FACE
    aspect = w / float(h)
    x0, x1 = int((cx - 1.25 * csz / aspect) * w), int((cx + 1.25 * csz / aspect) * w)
    y0, y1 = int((cy - 0.95 * csz) * h), int((cy + 1.15 * csz) * h)
    return {
        "w": w, "h": h,
        "lap_var": round(float(lap.var()), 2),
        "face_lap_var": round(float(lap[y0:y1, x0:x1].var()), 2),
        "flat_noise": round(float(flat[fm].mean()), 3),
    }


def to_u8(x: torch.Tensor) -> np.ndarray:
    return (x.clamp(0, 1).mul(255.0).add(0.5).to(torch.uint8)[0]
            .permute(1, 2, 0).cpu().numpy())


def resize_pil(u8: np.ndarray, w: int, h: int, resample=Image.LANCZOS) -> np.ndarray:
    return np.array(Image.fromarray(u8).resize((w, h), resample))


def face_crop(u8: np.ndarray, zoom: int = 360) -> np.ndarray:
    h, w = u8.shape[:2]
    cx, cy, csz = s5.FACE
    aspect = w / float(h)
    x0 = int((cx - 1.0 * csz / aspect) * w)
    x1 = int((cx + 1.0 * csz / aspect) * w)
    y0 = int((cy - 0.9 * csz) * h)
    y1 = int((cy + 0.9 * csz) * h)
    crop = u8[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    return np.array(Image.fromarray(crop).resize((zoom, zoom), Image.LANCZOS))


def run_sr(desc, x: torch.Tensor, half: bool = True) -> torch.Tensor:
    model = desc.model.to(DEV).eval()
    if half:
        model = model.half()
    with torch.inference_mode():
        if half:
            out = model(x.half())
        else:
            out = model(x)
    return out.float().clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("hq_ab/raw8/raw_dit_frame2.png"))
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("hq_ab/sr_ab"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = load_rgb(args.raw)
    raw_u8 = to_u8(raw)

    # Production baseline at 1248x720 (fp32 bicubic 2x -> Y-only strong enhancement)
    base = F.interpolate(raw, scale_factor=2, mode="bicubic", align_corners=False)
    prod = F.interpolate(raw, scale_factor=2, mode="bicubic", align_corners=False)
    # mirror production chain: global clamped detail 0.55 + Y-only tile-adapt strong
    k = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]], device=DEV).view(1, 1, 3, 3) / 16.0
    blur = F.conv2d(prod, k.repeat(3, 1, 1, 1), padding=1, groups=3)
    mn = F.max_pool2d(prod, 3, 1, 1); mx = -F.max_pool2d(-prod, 3, 1, 1)
    rng = (mx - mn) * 255.0
    prod = (prod + 0.55 * (rng / (rng + 8.0)) * (prod - blur)).clamp(mn, mx)
    prod_enh = s5.enhance_y_only(prod, g_lo=0.60, g_hi=1.40, f_lo=1.30, f_hi=2.80, g_cap=4.0, f_cap=7.5)
    prod_u8 = s5.jpeg(s5.to_u8(prod_enh))
    prod_1080 = resize_pil(prod_u8, 1920, 1080)
    rows = [
        {"name": "prod_bicubic_usm_720", **metrics_at(prod_u8, raw_u8)},
        {"name": "prod_bicubic_usm_1080", **metrics_at(prod_1080, raw_u8)},
    ]
    Image.fromarray(prod_u8).save(args.out / "prod_720.png")
    Image.fromarray(prod_1080).save(args.out / "prod_1080.png")
    Image.fromarray(face_crop(prod_u8)).save(args.out / "crop_prod_720.png")
    print(rows[0], flush=True)
    print(rows[1], flush=True)

    from spandrel import ModelLoader
    for wp in args.weights:
        wp = Path(wp)
        tag = wp.stem
        try:
            desc = ModelLoader().load_from_file(str(wp))
        except Exception as e:
            print("LOAD FAIL", tag, repr(e), flush=True)
            continue
        scale = getattr(desc, "scale", None)
        print(f"== {tag} arch={type(desc.model).__name__} scale={scale} params={sum(p.numel() for p in desc.model.parameters())/1e6:.1f}M", flush=True)
        # warmup
        try:
            _ = run_sr(desc, raw)
            torch.cuda.synchronize()
            t0 = time.time()
            sr_out = run_sr(desc, raw)
            torch.cuda.synchronize()
            dt = time.time() - t0
        except Exception as e:
            print("RUN FAIL", tag, repr(e), flush=True)
            continue
        print(f"   infer {dt*1000:.0f} ms/frame, out {tuple(sr_out.shape)}", flush=True)
        sr_u8 = to_u8(sr_out)
        Image.fromarray(sr_u8).save(args.out / f"{tag}_native.png")
        row = {"name": f"{tag}_native", **metrics_at(sr_u8, raw_u8), "ms": round(dt * 1000)}
        rows.append(row)
        print(row, flush=True)
        if sr_u8.shape[1] >= 1920:
            sr_1080 = resize_pil(sr_u8, 1920, 1080)
            r = {"name": f"{tag}_1080", **metrics_at(sr_1080, raw_u8)}
            rows.append(r)
            Image.fromarray(sr_1080).save(args.out / f"{tag}_1080.png")
            Image.fromarray(face_crop(sr_1080)).save(args.out / f"crop_{tag}_1080.png")
            print(r, flush=True)
        elif sr_u8.shape[1] >= 1200:
            Image.fromarray(face_crop(sr_u8)).save(args.out / f"crop_{tag}_native.png")
        del desc
        torch.cuda.empty_cache()

    (args.out / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
