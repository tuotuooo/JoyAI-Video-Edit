"""A/B the high-resolution source information source against current SR+GFPGAN output."""
from __future__ import annotations

import sys
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SERVING = ROOT / "joyai-research" / "repo" / "deploy" / "xvideo" / "serving"
sys.path.insert(0, str(SERVING))

from hi_ref import apply_hi_ref  # noqa: E402
from sr_upscaler import SuperResolver, default_sr_dir  # noqa: E402

REC = ROOT / "joyai-compat" / "recordings" / "1798544193_283435366282453054286448277484112552164"
OUT = ROOT / "joyai-compat" / "hq_ab" / "hi_ref"
OUT.mkdir(parents=True, exist_ok=True)


def read_frames(path: Path) -> list[np.ndarray]:
    c = av.open(str(path))
    out = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    c.close()
    return out


def lap(a: np.ndarray) -> float:
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def main() -> None:
    gen = read_frames(REC / "output_0000.mp4")
    src = read_frames(REC / "input_0000.mp4")
    n = min(len(gen), len(src))
    gen, src = gen[:n], src[:n]
    print(f"loaded gen={gen[0].shape} src={src[0].shape} n={n}", flush=True)

    sr = SuperResolver(
        default_sr_dir() / "4x-UltraSharp.pth", "cuda:0",
        out_w=1920, out_h=1080, half=True, downscale="antialias",
    )
    hi = []
    x = torch.from_numpy(np.stack(src, axis=0)).permute(0, 3, 1, 2).float().div_(255.0)
    with torch.inference_mode():
        y = sr(x)
    y = (y.detach().clone().clamp_(0, 1) * 255.0 + 0.5).to(torch.uint8)
    for i in range(n):
        hi.append(Image.fromarray(y[i].permute(1, 2, 0).cpu().numpy(), "RGB"))

    g_t = torch.from_numpy(np.stack(gen, axis=0)).permute(0, 3, 1, 2).to("cuda:0")
    face_prior = (0.653, 0.522, 0.327)
    out_t, cnt = apply_hi_ref(g_t, hi, face_prior=face_prior, strength=1.0)
    out = out_t.permute(0, 2, 3, 1).cpu().numpy()

    roi = (slice(330, 780), slice(580, 1400))
    bg_roi = (slice(0, 240), slice(0, 400))
    for i in [0, n // 2, n - 1]:
        print(f"frame {i}: full {lap(gen[i]):.1f}->{lap(out[i]):.1f} "
              f"face {lap(gen[i][roi]):.1f}->{lap(out[i][roi]):.1f} "
              f"bg {lap(gen[i][bg_roi]):.1f}->{lap(out[i][bg_roi]):.1f}", flush=True)
    print("mean full %.1f->%.1f  face %.1f->%.1f  bg %.1f->%.1f" % (
        np.mean([lap(f) for f in gen]), np.mean([lap(f) for f in out]),
        np.mean([lap(f[roi]) for f in gen]), np.mean([lap(f[roi]) for f in out]),
        np.mean([lap(f[bg_roi]) for f in gen]), np.mean([lap(f[bg_roi]) for f in out]),
    ), flush=True)

    i = n // 2
    Image.fromarray(gen[i]).save(OUT / "before.png")
    Image.fromarray(out[i]).save(OUT / "after.png")
    comp = np.concatenate([gen[i][:, :960], out[i][:, :960]], axis=1)
    Image.fromarray(comp).save(OUT / "before_after_half.png")
    face_comp = np.concatenate([gen[i][roi], out[i][roi]], axis=1)
    Image.fromarray(face_comp).save(OUT / "face_check.png")
    print("saved to", OUT, flush=True)


if __name__ == "__main__":
    main()
