"""Face detail A/B on the offline HD path: raw DiT 624x360 -> SR 1080p -> face boost candidates."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent
DEPLOY = ROOT.parent / "joyai-research" / "repo" / "deploy"
sys.path.insert(0, str(DEPLOY))

from xvideo.serving.sr_upscaler import SuperResolver, default_sr_dir  # noqa: E402


def gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = max(1, int(round(sigma * 3)))
    k = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-(k * k) / (2 * sigma * sigma))
    k = k / k.sum()
    k2 = torch.outer(k, k).view(1, 1, 2 * r + 1, 2 * r + 1)
    c = x.shape[1]
    return F.conv2d(x, k2.repeat(c, 1, 1, 1), padding=r, groups=c)


def luma_delta_boost(img: torch.Tensor, mask: torch.Tensor, g1: float, g2: float, g3: float, cap: float) -> torch.Tensor:
    """img: (1,3,H,W) [0,1]; mask (1,1,H,W). Sharpening applied to BT.709 Y only."""
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    b1 = gauss(y, 1.2)
    b2 = gauss(y, 4.0)
    b3 = gauss(y, 12.0)
    d = g1 * (y - b1) + g2 * (y - b2) + g3 * (b2 - b3)
    d = d.clamp(-cap / 255.0, cap / 255.0) * mask
    out = img + d.repeat(1, 3, 1, 1)
    return out.clamp(0, 1)


def make_ellipse_mask(h: int, w: int, cx: float, cy: float, rx: float, ry: float, feather: float, device) -> torch.Tensor:
    yy = torch.arange(h, device=device, dtype=torch.float32).view(h, 1)
    xx = torch.arange(w, device=device, dtype=torch.float32).view(1, w)
    d = torch.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    m = ((1.0 + feather - d) / feather).clamp(0, 1)
    return (m * m * (3 - 2 * m)).view(1, 1, h, w)


def save_crop(img: torch.Tensor, box: tuple[int, int, int, int], path: str) -> None:
    x0, y0, x1, y1 = box
    arr = (img[0, :, y0:y1, x0:x1].clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    Image.fromarray(arr).save(path)


def main() -> None:
    torch.backends.cudnn.benchmark = True
    raw = np.array(Image.open(ROOT / "hq_ab" / "raw8" / "raw_dit_frame2.png").convert("RGB"))
    t = torch.from_numpy(raw).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).cuda()
    sr = SuperResolver(default_sr_dir() / "4x-UltraSharp.pth", "cuda", out_w=1920, out_h=1080)
    t0 = time.perf_counter()
    hd = sr(t)
    torch.cuda.synchronize()
    print("SR 1 frame", round(time.perf_counter() - t0, 2), "s", tuple(hd.shape), flush=True)
    h, w = hd.shape[2], hd.shape[3]
    # face box in raw (345.8,112.2,107.8,150.4) -> scale 1920/624
    s = w / 624.0
    fx, fy, fw, fh = 345.8 * s, 112.2 * s, 107.8 * s, 150.4 * s
    cx, cy = fx + fw / 2, fy + fh / 2
    outdir = ROOT / "hq_ab" / "face_ab"
    outdir.mkdir(parents=True, exist_ok=True)
    crop = (int(cx - fw * 1.1), int(cy - fh * 0.9), int(cx + fw * 1.1), int(cy + fh * 0.9))
    save_crop(hd, crop, str(outdir / "A_baseline.png"))

    mask = make_ellipse_mask(h, w, cx, cy, fw * 0.95, fh * 0.95, 0.45, hd.device)
    cands = {
        "B_mid": dict(g1=1.2, g2=0.6, g3=0.0, cap=10.0),
        "C_strong": dict(g1=2.0, g2=1.2, g3=0.4, cap=18.0),
        "D_extreme": dict(g1=3.0, g2=2.0, g3=0.8, cap=28.0),
    }
    for name, kw in cands.items():
        out = luma_delta_boost(hd, mask, **kw)
        save_crop(out, crop, str(outdir / f"{name}.png"))
        # lap variance in face box
        g = 0.2126 * out[:, 0:1] + 0.7152 * out[:, 1:2] + 0.0722 * out[:, 2:3]
        lap = g[:, :, 1:-1, 1:-1] * 4 - g[:, :, :-2, 1:-1] - g[:, :, 2:, 1:-1] - g[:, :, 1:-1, :-2] - g[:, :, 1:-1, 2:]
        roi = lap[:, :, int(cy - fh * 0.45):int(cy + fh * 0.45), int(cx - fw * 0.45):int(cx + fw * 0.45)]
        print(name, "face lap", round(float(roi.var()) * 255 * 255, 2), flush=True)

    # native 4x (no downsample)
    sr_native = SuperResolver(default_sr_dir() / "4x-UltraSharp.pth", "cuda", out_w=0, out_h=0)
    hd_n = sr_native(t)
    print("native", tuple(hd_n.shape), flush=True)
    s4 = hd_n.shape[3] / 624.0
    fx4, fy4, fw4, fh4 = 345.8 * s4, 112.2 * s4, 107.8 * s4, 150.4 * s4
    cx4, cy4 = fx4 + fw4 / 2, fy4 + fh4 / 2
    c4 = (int(cx4 - fw4 * 1.1), int(cy4 - fh4 * 0.9), int(cx4 + fw4 * 1.1), int(cy4 + fh4 * 0.9))
    save_crop(hd_n, c4, str(outdir / "E_native4x.png"))
    # resize to match baseline crop height for visual compare
    Image.open(outdir / "E_native4x.png").resize((Image.open(outdir / "A_baseline.png").size), Image.LANCZOS).save(outdir / "E_native4x_1024.png")
    print("done", flush=True)


if __name__ == "__main__":
    main()
