"""Evaluate SR output through the production bounded-sharpening stage.

Answers: after a 4x SR model produces 1920x1080, should the existing Y-only
bounded USM / face ROI enhancement stay on (and at which strength), or is the
SR output already sharp enough?  Saves face crops + metrics for visual review.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DEPLOY = HERE.parent / "joyai-research" / "repo" / "deploy"
sys.path.insert(0, str(DEPLOY))

import post_tune_sweep5 as s5
from xvideo.serving.sr_upscaler import SuperResolver, default_sr_dir

DEV = "cuda"
FACE = (0.6539440521827111, 0.5094970703125, 0.2593414306640625)
OUT = HERE / "hq_ab" / "sr_post"


def to_tensor(u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(u8)).permute(2, 0, 1).unsqueeze(0).to(DEV)


def metrics(u8: np.ndarray) -> dict:
    g = u8.mean(axis=2) if False else None
    import cv2
    gray = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    flat = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.0))
    fm = flat < np.percentile(flat, 60)
    h, w = gray.shape
    cx, cy, csz = FACE
    aspect = w / float(h)
    x0, x1 = int((cx - 1.25 * csz / aspect) * w), int((cx + 1.25 * csz / aspect) * w)
    y0, y1 = int((cy - 0.95 * csz) * h), int((cy + 1.15 * csz) * h)
    return {
        "lap_var": round(float(lap.var()), 2),
        "face_lap_var": round(float(lap[y0:y1, x0:x1].var()), 2),
        "flat_noise": round(float(flat[fm].mean()), 3),
    }


def crop(u8: np.ndarray, zoom: int = 420) -> np.ndarray:
    h, w = u8.shape[:2]
    cx, cy, csz = FACE
    aspect = w / float(h)
    x0 = int((cx - 0.9 * csz / aspect) * w)
    x1 = int((cx + 0.9 * csz / aspect) * w)
    y0 = int((cy - 0.8 * csz) * h)
    y1 = int((cy + 0.8 * csz) * h)
    return np.array(Image.fromarray(u8[y0:y1, x0:x1]).resize((zoom, zoom), Image.LANCZOS))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = np.array(Image.open(HERE / "hq_ab" / "raw8" / "raw_dit_frame2.png").convert("RGB"))
    t = torch.from_numpy(raw.copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(DEV)
    from xvideo.serving.joyomni_streaming import JoyOmniV2VStreamingSession

    fn = JoyOmniV2VStreamingSession._apply_bounded_sharpness
    dummy = types.SimpleNamespace(postprocess_device=DEV)

    for model_name, ds in [
        ("4x-UltraSharp.pth", "antialias"),
        ("4x-UltraSharp.pth", "area"),
        ("RealESRGAN_x4plus.pth", "antialias"),
    ]:
        sr = SuperResolver(default_sr_dir() / model_name, DEV, out_w=1920, out_h=1080, half=True, downscale=ds)
        y = sr(t)
        u8 = (y.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8)[0].permute(1, 2, 0).cpu().numpy()
        tag = f"{Path(model_name).stem}_{ds}"
        Image.fromarray(u8).save(OUT / f"{tag}_sr_raw.png")
        Image.fromarray(crop(u8)).save(OUT / f"{tag}_crop_raw.png")
        print(tag, "raw", metrics(u8), flush=True)

        ut = to_tensor(u8)
        for label, env in [
            ("maxmax", {"JOYOMNI_TILE_ADAPT": "1", "JOYOMNI_LUMA_ONLY_SHARP": "1", "JOYOMNI_LUMA_STRONG": "1"}),
            ("mild", {"JOYOMNI_TILE_ADAPT": "1", "JOYOMNI_LUMA_ONLY_SHARP": "1", "JOYOMNI_LUMA_STRONG": "0"}),
        ]:
            for k, v in env.items():
                os.environ[k] = v
            p = fn(dummy, ut, face_prior=FACE)
            arr = p[0].permute(1, 2, 0).cpu().numpy()
            Image.fromarray(crop(arr)).save(OUT / f"{tag}_crop_{label}.png")
            print(tag, label, metrics(arr), flush=True)
            if model_name == "4x-UltraSharp.pth" and ds == "antialias":
                Image.fromarray(arr).save(OUT / f"{tag}_{label}.png")


if __name__ == "__main__":
    main()
