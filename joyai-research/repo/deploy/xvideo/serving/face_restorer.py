"""Face restoration stage for offline HD export (GFPGAN v1.4 via spandrel).

Why: the 624x360 DiT face is only ~110x150 px; ESRGAN super-resolution enlarges
and crisps edges but cannot recover iris / skin structure, leaving a flat
"painterly" face.  GFPGAN (StyleGAN2 face prior) synthesises plausible
high-frequency facial detail from the aligned 512x512 face crop.

Pipeline per frame:
  1. YuNet detects 5 landmarks on the super-resolved frame.
  2. Similarity-warp the face to the FFHQ-512 template (same alignment GFPGAN
     was trained with).
  3. GFPGAN (deterministic, randomize_noise=False) restores the aligned face.
  4. Inverse-warp and feathered alpha-blend back into the 1080p frame.

Opt-in via JOYOMNI_FACE_RESTORE=1 (default on in run_joyai.py); missing weights
or undetected faces simply pass the original frame through unchanged.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch

_ALIASES = {
    "gfpgan": "GFPGANv1.4.pth",
    "gfpganv1.4": "GFPGANv1.4.pth",
    "gfpgan_v1.4": "GFPGANv1.4.pth",
}

# FFHQ 512x512 five-point template used by GFPGAN / facexlib.
_TEMPLATE = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)


def default_face_restore_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "deps" / "checkpoints" / "sr"


def resolve_face_restore_path(spec: str) -> Path:
    spec = (spec or "").strip() or "gfpgan"
    p = Path(spec)
    if p.is_file():
        return p
    alias = _ALIASES.get(spec.lower(), spec)
    return default_face_restore_dir() / alias


def _feather_mask_512() -> np.ndarray:
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    d = np.maximum(np.abs(xx - 255.5), np.abs(yy - 255.5)) / 255.5
    m = np.clip((1.0 - d) / 0.18, 0.0, 1.0)
    return (m * m * (3.0 - 2.0 * m)).astype(np.float32)


class FaceRestorer:
    def __init__(
        self,
        model_path: str | os.PathLike,
        yunet_path: str | os.PathLike,
        device: str | torch.device,
        *,
        strength: float = 1.0,
        score_thresh: float = 0.5,
    ) -> None:
        self.model_path = Path(model_path)
        self.yunet_path = Path(yunet_path)
        self.device = torch.device(device)
        self.strength = float(max(0.0, min(1.0, strength)))
        self.score_thresh = float(score_thresh)
        self.model = None
        self.detector = None
        self._mask512 = _feather_mask_512()
        self._warned = False

    def _ensure_loaded(self) -> None:
        if self.model is not None:
            return
        from spandrel import ModelLoader

        desc = ModelLoader().load_from_file(str(self.model_path))
        model = desc.model.to(self.device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model
        self.detector = cv2.FaceDetectorYN.create(
            str(self.yunet_path), "", (640, 640), self.score_thresh, 0.3, 5000
        )

    def _run(self, x: torch.Tensor) -> torch.Tensor:
        # The launcher enables cudnn.benchmark for the big DiT; benchmarking the
        # 30+ StyleGAN conv shapes costs ~2 minutes on first call, so disable it
        # just for this small network (0.06 s/frame without it).
        prev = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = False
        try:
            with torch.inference_mode():
                out = self.model(x, randomize_noise=False)
        finally:
            torch.backends.cudnn.benchmark = prev
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out

    def restore_frame(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
        """frame_bgr: HxWx3 uint8 BGR. Returns (blended BGR uint8, face_found)."""
        try:
            self._ensure_loaded()
        except Exception as exc:  # noqa: BLE001
            if not self._warned:
                print(f"#####[FACE-RESTORE] init failed: {exc!r}", flush=True)
                self._warned = True
            return frame_bgr, False
        h, w = frame_bgr.shape[:2]
        try:
            self.detector.setInputSize((w, h))
            _, faces = self.detector.detect(frame_bgr)
        except Exception:
            faces = None
        if faces is None or len(faces) == 0:
            return frame_bgr, False
        f = max(faces, key=lambda r: float(r[2]) * float(r[3]))
        pts = np.asarray(f[4:14], dtype=np.float32).reshape(5, 2)
        M, _ = cv2.estimateAffinePartial2D(pts, _TEMPLATE, method=cv2.LMEDS)
        if M is None:
            return frame_bgr, False
        aligned = cv2.warpAffine(frame_bgr, M, (512, 512), borderValue=0)
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
        x = (
            torch.from_numpy(np.ascontiguousarray(rgb))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .div_(127.5)
            .sub_(1.0)
            .to(self.device)
        )
        try:
            out = self._run(x)
        except Exception as exc:  # noqa: BLE001
            if not self._warned:
                print(f"#####[FACE-RESTORE] inference failed: {exc!r}", flush=True)
                self._warned = True
            return frame_bgr, False
        arr = (
            ((out[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5)
            .to(torch.uint8)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        rest = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR)
        Minv = cv2.invertAffineTransform(M)
        inv = cv2.warpAffine(
            rest, Minv, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
        )
        mask = cv2.warpAffine(
            self._mask512, Minv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        mask = np.clip(mask, 0.0, 1.0)[..., None] * self.strength
        blended = frame_bgr.astype(np.float32) * (1.0 - mask) + inv.astype(np.float32) * mask
        return np.clip(blended + 0.5, 0, 255).astype(np.uint8), True

    def restore_chw(self, frames: torch.Tensor) -> tuple[torch.Tensor, int]:
        """frames: (T,3,H,W) uint8 RGB tensor -> restored tensor of same shape + faces restored."""
        if self.strength <= 0:
            return frames, 0
        arr = frames.permute(0, 2, 3, 1).detach().cpu().numpy()
        out = np.empty_like(arr)
        n_ok = 0
        for i in range(arr.shape[0]):
            bgr = cv2.cvtColor(arr[i], cv2.COLOR_RGB2BGR)
            res, ok = self.restore_frame(bgr)
            n_ok += int(ok)
            out[i] = cv2.cvtColor(res, cv2.COLOR_BGR2RGB)
        return (
            torch.from_numpy(np.ascontiguousarray(out))
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(device=frames.device, dtype=torch.uint8),
            n_ok,
        )
