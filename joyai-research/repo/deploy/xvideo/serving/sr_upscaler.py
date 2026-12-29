"""Dedicated super-resolution upscaler for offline HD export (ESRGAN family).

Loads a local .pth weights file through spandrel (already shipped with the
portable Python env, no basicsr / network access needed) and runs per-frame
inference on the postprocess CUDA stream.

Design notes:
- Offline-only by default (JOYOMNI_SR_MODE=offline): live camera sessions keep
  their realtime fps untouched; source=file sessions (recorded / imported MP4)
  get the HD super-resolved output.
- Input is the raw VAE-decoded 624x360 frame (clean, no JPEG/sharpen artifacts)
  so the SR network sees the best possible signal; its x4 result (2496x1440)
  is downsampled with an antialiased filter to the requested 1920x1080.
- Model is loaded lazily on first use and kept in fp16 on the postprocess GPU.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn.functional as F

_ALIASES = {
    "ultrasharp": "4x-UltraSharp.pth",
    "x4plus": "RealESRGAN_x4plus.pth",
    "realesrgan_x4plus": "RealESRGAN_x4plus.pth",
    "x2": "RealESRGAN_x2.pth",
    "realesrgan_x2": "RealESRGAN_x2.pth",
}


def default_sr_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "deps" / "checkpoints" / "sr"


def resolve_sr_model_path(spec: str) -> Path | None:
    """Resolve a model alias (ultrasharp/x4plus/x2) or an explicit path."""
    spec = (spec or "").strip()
    if not spec:
        spec = "ultrasharp"
    p = Path(spec)
    if p.is_file():
        return p
    alias = _ALIASES.get(spec.lower(), spec)
    cand = default_sr_dir() / alias
    return cand if cand.is_file() else cand


class SuperResolver:
    """ESRGAN-family per-frame upscaler with optional output-size downsample."""

    def __init__(
        self,
        model_path: str | os.PathLike,
        device: str | torch.device,
        *,
        out_w: int = 1920,
        out_h: int = 1080,
        half: bool = True,
        downscale: str = "antialias",
    ) -> None:
        self.model_path = Path(model_path)
        self.device = torch.device(device)
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.half = bool(half)
        self.downscale = (downscale or "antialias").lower()
        self.scale: int | None = None
        self.model = None

    def _ensure_loaded(self) -> None:
        if self.model is not None:
            return
        from spandrel import ModelLoader

        desc = ModelLoader().load_from_file(str(self.model_path))
        self.scale = int(getattr(desc, "scale", 4) or 4)
        model = desc.model.to(self.device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if self.half:
            model = model.half()
        # NHWC (channels_last) runs the dense 3x3 RRDB convs ~30% faster on
        # Blackwell (bench: 740 -> 515 ms/frame at 624x360 -> 2496x1440).
        try:
            model = model.to(memory_format=torch.channels_last)
        except Exception:
            pass
        self.model = model

    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        """frames: (T, C, H, W) float32 in [0, 1] -> (T, C, H_out, W_out) float32 [0, 1]."""
        self._ensure_loaded()
        assert self.model is not None
        outs: list[torch.Tensor] = []
        with torch.inference_mode():
            for i in range(frames.shape[0]):
                inp = frames[i : i + 1].to(self.device)
                if self.half:
                    inp = inp.half()
                inp = inp.contiguous(memory_format=torch.channels_last)
                y = self.model(inp)
                y = y.float().clamp_(0.0, 1.0)
                th, tw = self.out_h, self.out_w
                if th <= 0 or tw <= 0:
                    th, tw = y.shape[2], y.shape[3]
                if y.shape[2] != th or y.shape[3] != tw:
                    if self.downscale == "area":
                        y = F.interpolate(y, size=(th, tw), mode="area")
                    else:
                        y = F.interpolate(
                            y, size=(th, tw), mode="bicubic", align_corners=False, antialias=True
                        )
                outs.append(y)
        # Tensors created under inference_mode cannot be updated in place by the
        # caller (postprocess does clamp_/mul_ outside inference mode); clone
        # outside the context to hand back normal tensors.
        return torch.cat(outs, dim=0).clone()
