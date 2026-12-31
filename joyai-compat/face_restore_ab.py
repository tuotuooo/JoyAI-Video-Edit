"""A/B: GFPGAN face restoration on top of the offline HD (4x-UltraSharp) frame."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent
DEPLOY = ROOT.parent / "joyai-research" / "repo" / "deploy"
sys.path.insert(0, str(DEPLOY))

from xvideo.serving.sr_upscaler import SuperResolver, default_sr_dir  # noqa: E402

YUNET = DEPLOY / "deps" / "checkpoints" / "face_detection_yunet_2023mar.onnx"
TEMPLATE = np.array(
    [[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
     [201.26117, 371.41043], [313.08905, 371.15118]], dtype=np.float32)


def load_gfpgan(path: Path, device: str = "cuda"):
    from spandrel import ModelLoader
    desc = ModelLoader().load_from_file(str(path))
    print("desc", desc.architecture.id, "purpose", desc.purpose, "scale", desc.scale, flush=True)
    model = desc.model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def detect_landmarks(bgr: np.ndarray):
    h, w = bgr.shape[:2]
    det = cv2.FaceDetectorYN.create(str(YUNET), "", (w, h), 0.5, 0.3, 5000)
    _, faces = det.detect(bgr)
    if faces is None or len(faces) == 0:
        return None
    f = max(faces, key=lambda r: r[2] * r[3])
    return f[4:14].reshape(5, 2).astype(np.float32), f[:4]


def gfpgan_face(bgr_frame: np.ndarray, model, device="cuda", swap_rb=False, strength=1.0):
    lm = detect_landmarks(bgr_frame)
    if lm is None:
        return None, None
    pts, box = lm
    M, _ = cv2.estimateAffinePartial2D(pts, TEMPLATE, method=cv2.LMEDS)
    aligned = cv2.warpAffine(bgr_frame, M, (512, 512), borderValue=0)
    rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
    if swap_rb:
        rgb = rgb[:, :, ::-1]
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).float().div(127.5).sub(1.0).to(device)
    with torch.inference_mode():
        out = model(x)
    if isinstance(out, (tuple, list)):
        out = out[0]
    out = (out.float().clamp(-1, 1) + 1.0) / 2.0
    arr = (out[0].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    if swap_rb:
        arr = arr[:, :, ::-1]
    rest_bgr = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR)
    h, w = bgr_frame.shape[:2]
    Minv = cv2.invertAffineTransform(M)
    inv = cv2.warpAffine(rest_bgr, Minv, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    # soft elliptical mask from the aligned square (feathered inside the warp)
    mask512 = np.ones((512, 512), np.float32)
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    d = np.maximum(np.abs(xx - 255.5), np.abs(yy - 255.5)) / 255.5
    mask512 = np.clip((1.0 - d) / 0.18, 0, 1)
    mask512 = mask512 * mask512 * (3 - 2 * mask512)
    mask = cv2.warpAffine(mask512, Minv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = np.clip(mask, 0, 1)[..., None] * float(strength)
    blended = bgr_frame.astype(np.float32) * (1 - mask) + inv.astype(np.float32) * mask
    return np.clip(blended, 0, 255).astype(np.uint8), (box, M, inv, mask512)


def main():
    torch.backends.cudnn.benchmark = True
    raw = np.array(Image.open(ROOT / "hq_ab" / "raw8" / "raw_dit_frame2.png").convert("RGB"))
    t = torch.from_numpy(raw).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).cuda()
    sr = SuperResolver(default_sr_dir() / "4x-UltraSharp.pth", "cuda", out_w=1920, out_h=1080)
    hd = sr(t)
    base = (hd[0].clamp(0, 1).mul(255.0).add(0.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy())[:, :, ::-1].copy()  # BGR
    outdir = ROOT / "hq_ab" / "face_restore"
    outdir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(outdir / "A_sr_only.png"), base)
    box = (int(345.8 * 1920 / 624 - 60), int(112.2 * 1080 / 360 - 40),
           int((345.8 + 107.8) * 1920 / 624 + 60), int((112.2 + 150.4) * 1080 / 360 + 40))
    cv2.imwrite(str(outdir / "A_crop.png"), base[box[1]:box[3], box[0]:box[2]])

    wpath = ROOT / "sr_candidates" / "GFPGANv1.4.pth"
    model = load_gfpgan(wpath)
    for tag, swap, strength in [("B_gfp_rgb", False, 1.0), ("B_gfp_bgr", True, 1.0), ("C_gfp_rgb_80", False, 0.8)]:
        t0 = time.perf_counter()
        res, info = gfpgan_face(base, model, swap_rb=swap, strength=strength)
        torch.cuda.synchronize()
        print(tag, round(time.perf_counter() - t0, 2), "s", "ok" if res is not None else "NOFACE", flush=True)
        if res is None:
            continue
        cv2.imwrite(str(outdir / f"{tag}.png"), res)
        cv2.imwrite(str(outdir / f"{tag}_crop.png"), res[box[1]:box[3], box[0]:box[2]])
    print("done")


if __name__ == "__main__":
    main()
