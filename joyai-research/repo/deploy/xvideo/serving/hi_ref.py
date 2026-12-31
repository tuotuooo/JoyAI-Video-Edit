"""High-resolution source-frame information source for offline MP4 edits.

The DiT only sees 624x360 frames, so its rendered background is an
approximation of the scene even when the source video was 1080p.  When the
client supplies an auxiliary full-resolution copy of each source frame, this
module restores the *true* source pixels wherever the edit did not change the
scene, while keeping the generated character (and an explicitly protected face
region) intact.

The changed-region mask is difference-guided rather than a hard bounding box:
the replaced character can be any shape/size and is never clipped, and the
boundary falls on background where source and output already agree, so no
double-exposure / ghosting is introduced.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def _gauss_kernel(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(round(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    return k


def _blur1d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    k = _gauss_kernel(sigma, x.device, x.dtype)
    c = x.shape[1]
    # (T,1,H,W) separable blur
    kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    x = F.conv2d(x, kx, padding=(0, k.numel() // 2), groups=c)
    x = F.conv2d(x, ky, padding=(k.numel() // 2, 0), groups=c)
    return x


def apply_hi_ref(
    frames_chw: torch.Tensor,
    hi_frames: list[Any],
    *,
    face_prior: tuple[float, float, float] | None = None,
    strength: float = 1.0,
    threshold_lo: float = 7.0,
    threshold_hi: float = 22.0,
) -> tuple[torch.Tensor, int]:
    """Blend true high-res source background into generated uint8 frames.

    frames_chw: (T,C,H,W) uint8 on GPU; returned tensor has the same shape/device.
    hi_frames:  list of PIL Images aligned with frames_chw (one per frame).
    strength:   0..1, 1 = full source background outside the edited region.
    Returns (out, n_applied).
    """
    if not hi_frames or strength <= 0:
        return frames_chw, 0
    t, c, h, w = frames_chw.shape
    if c != 3:
        return frames_chw, 0

    dev = frames_chw.device
    gen = frames_chw.float()
    n = min(t, len(hi_frames))
    if n <= 0:
        return frames_chw, 0

    masks = []
    hi_stack = []
    for i in range(n):
        im = hi_frames[i]
        arr = np.array(im.convert("RGB"), dtype=np.uint8, copy=True)
        hi_t = torch.from_numpy(arr).to(device=dev, dtype=torch.float32)
        hi_t = hi_t.permute(2, 0, 1).unsqueeze(0)  # (1,3,Hs,Ws)
        if hi_t.shape[2:] != (h, w):
            hi_t = F.interpolate(hi_t, size=(h, w), mode="bicubic", align_corners=False)
            hi_t = hi_t.clamp_(0, 255)
        hi_stack.append(hi_t)

        # Per-pixel absolute difference between the generated frame and the
        # true source frame; smoothed before thresholding so that fine texture
        # differences do not create speckles in the background mask.
        d = (gen[i : i + 1] - hi_t).abs().mean(dim=1, keepdim=True)
        d = _blur1d(d, 5.0)
        m = ((d - threshold_lo) / max(1e-3, threshold_hi - threshold_lo)).clamp_(0, 1)
        m = m * m * (3.0 - 2.0 * m)  # smoothstep
        # Close small holes, then dilate slightly and feather the boundary.
        m = -F.max_pool2d(-m, 11, 1, 5)
        m = F.max_pool2d(m, 15, 1, 7)
        m = _blur1d(m, 6.0)

        # Always protect the face region with generated pixels: even if the
        # new identity happens to match the original's color statistics, the
        # original person's face must never bleed back through.
        if face_prior is not None:
            cx, cy, sz = face_prior
            sx = sz * (min(w, h) / w) * 1.35
            sy = sz * (min(w, h) / h) * 1.50
            x0 = max(0.0, (cx - sx) * w)
            x1 = min(float(w), (cx + sx) * w)
            y0 = max(0.0, (cy - sy) * h)
            y1 = min(float(h), (cy + sy) * h)
            if x1 > x0 and y1 > y0:
                m[:, :, int(y0) : int(y1), int(x0) : int(x1)] = 1.0
        masks.append(m)

    hi_all = torch.cat(hi_stack, dim=0)
    mask_all = torch.cat(masks, dim=0) * float(strength)
    out = hi_all * (1.0 - mask_all) + gen[:n] * mask_all
    out = out.clamp_(0, 255).add_(0.5).to(torch.uint8)
    result = frames_chw.clone()
    result[:n] = out
    bg_ratio = float((1.0 - mask_all).mean().item())
    print(
        f"#####[HI-REF] applied n={n} bg_ratio={bg_ratio:.3f} "
        f"strength={strength:.2f} size={w}x{h}",
        flush=True,
    )
    return result, n
