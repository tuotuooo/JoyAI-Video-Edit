"""Launch JoyAI-Video-Edit through the local compatibility layer.

Usage:
  python run_joyai.py [extra JoyAI args]

Defaults select the tuned >=25 fps profile: native ATen operator layer
(replacing the compiled joyomni_ops + pure-Python shim), hand-written NVRTC
fused CUDA kernels, FP8 image/text linear layers via cuBLASLt
(torch._scaled_mm), whole-chunk CUDA Graph replay, cuDNN autotune for the VAE
conv3d stack, per-shape CUDA graphs for the causal VAE calls, 2-step inference
with exact clean-KV store, static text-stream KV caching seeded from the real
chunk-0 text pass, a fast fp16 output-sharpening chain, and no prompt enhancement.
The operator layer is injected via PYTHONPATH before imports.
"""

from __future__ import annotations

import argparse
import os
import re
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
SHIM = HERE / "shim"
DEPLOY = WORKSPACE / "joyai-research" / "repo" / "deploy"
ENTRY = DEPLOY / "xvideo" / "serving" / "serve_joyomni_streaming.py"
CKPT = DEPLOY / "deps" / "checkpoints"
DIT_CKPT = CKPT / "JoyAI-Video-Edit" / "dit" / "joyai_video_edit_dit_1101_face++.pth"
VAE_CKPT = CKPT / "JoyAI-Video-Edit" / "vae"
TEXT_CKPT = CKPT / "MiMo-VL-7B-RL-2508"

# 嵌入式 Python 忽略 PYTHONPATH,必须显式注入 sys.path(spawn 子进程会重新导入本模块)
sys.path.insert(0, str(SHIM))
sys.path.insert(0, str(DEPLOY))

ENV = {
    # FP8 linear layers for both streams (cuBLASLt per-tensor scaling)
    "JOYOMNI_FP8_IMG": "1",
    "JOYOMNI_FP8_TXT": "1",
    "JOYOMNI_FA4_ATTN": "0",
    "JOYOMNI_SAGE_ATTN": "0",
    # whole-chunk CUDA Graph (2 denoise steps + KV store/commit)
    "JOYOMNI_CUDA_GRAPH": "1",
    "JOYOMNI_PE_BACKEND": "none",
    "JOYOMNI_DEVICE": "cuda:0",
    "JOYOMNI_LOW_VRAM": "1",
    # native_ops.py replaces the Python shim with fused ATen kernels
    "JOYOMNI_NATIVE_OPS": "1",
    "JOYOMNI_NATIVE_FP8": "1",
    # single saturating cast instead of per-linear dynamic amax rescale; A/B vs
    # dynamic on 57 frames: 42.1 dB PSNR / mean abs diff 1.2/255, +4-5% fps
    "JOYOMNI_FP8_STATIC": "1",
    # hand-written CUDA kernels JIT-compiled through NVRTC (fused LN+modulate,
    # QK-norm+RoPE, cached-KV RoPE, add-gate)
    "JOYOMNI_NVRTC_KERNELS": "1",
    # cuDNN autotune for the causal VAE conv3d stack
    "JOYOMNI_CUDNN_BENCHMARK": "1",
    # quality-first preset at 432x240 (enabled by the 64 GB GPU carveout):
    # - static text stream: chunk 0 runs the full dynamic txt branch once and its
    #   real per-layer txt K/V is frozen for every later chunk (pure prompt-only
    #   zero-order cache makes the edit instruction ineffective -> mode=first)
    # - 3 denoise steps + exact clean-KV store (2 steps at this resolution lets
    #   identity/composition drift; exact store avoids the noisy last-step K/V)
    # - static FP8: single saturating cast, 42 dB vs dynamic, slightly faster
    "JOYOMNI_STATIC_TEXT": "1",
    "JOYOMNI_STATIC_TEXT_MODE": "first",
    "JOYOMNI_KVSTORE_APPROX": "0",
    "JOYOMNI_KVSTORE_APPROX_1STEP": "0",
    # VAE in fp16 instead of bf16: same speed (tensor cores), decode error vs fp32
    # drops 59.4 -> 68.4 dB and encode latent diff 10x smaller; training config
    # also uses fp16 for the VAE.
    "JOYOMNI_VAE_PRECISION": "fp16",
    # replay the fixed-shape causal VAE calls (encode window / decode window /
    # pseudo encode) through per-shape CUDA graphs: identical outputs, fewer
    # kernel launches (~20-30ms/chunk at 576x336).
    "JOYOMNI_VAE_GRAPH": "1",
    # NVRTC-fused VAE RMSNorm(+swish): upstream F.normalize promotes fp16 -> fp32
    # under autocast, so every residual block ran swish/adds in fp32 and re-cast
    # to fp16 at the next conv. One fused fp32-math/fp16-IO pass per norm:
    # decode 172 -> 104 ms, encode 93 -> 51 ms, pseudo 21 -> 13 ms (1-ULP diffs).
    "JOYOMNI_VAE_FUSED_NORM": "1",
    # DiT fused attention KV buffer: pool + static txt + img K/V in one persistent
    # per-layer buffer instead of two torch.cat copies of K/V per layer per step
    # (cats were ~50 ms/chunk in the eager kernel profile).
    "JOYOMNI_FUSED_KV": "1",
    # browser uplink JPEG quality tier ("高"/auto-high was 0.6)
    "JOYOMNI_UI_UPLINK_QUALITY": "0.92",
    # browser downlink quality tiers: UI Q_TIERS=[20,40,60] capped even "auto"
    # and "高" at q60, silently overriding --output-quality 92 in real sessions.
    # Keep 60 as the network-degraded floor, make "中" 85 and "高"/auto 92.
    "JOYOMNI_UI_DOWNLINK_TIERS": "60,85,92",
    # crisp enlargement before JPEG: 2x bicubic fp16 chain + two unsharp passes
    # (3x3 fine 70% + 5x5 medium-radius 35%); lap_var 3.4 -> ~6 on a 336x192
    # raw frame, i.e. the "soft" look of the 2-step/low-res preset is mostly a
    # post-process limit. The fp16 chain is also cheaper than the old fp32/u8
    # round-trip, so the extra sharpening pass costs <3 ms/chunk.
    "JOYOMNI_POST_SCALE": "2",
    "JOYOMNI_POST_USM": "70",
    "JOYOMNI_POST_USM2": "35",
    # Block-adaptive gain (round 23-25): scale the two USM passes by the local
    # high-frequency energy of a 12x12 tile grid (bilinear feathering), then a
    # per-pixel 3x3 local-contrast gate (CAS idea) suppresses noise inside flat
    # patches of a textured tile. Deterministic 33-frame A/B at 360x192/2-step/q60:
    # lap_var 73.5(base) -> 111.3(tile 3.2) -> 206.5(CAS K=6, tile 6.0), i.e.
    # +181% vs global USM; flat-area noise 1.033 -> 1.007 (LOWER than baseline),
    # PSNR 37.6 dB vs tile-3.2, zero overshoot, no measurable FPS cost.
    # Round 26 real-UI A/B with a captured webcam frame: HI=6 over-sharpens
    # real faces/collars into white halo outlines (lap_var 97.2 mostly fake
    # edge overshoot), while HI=3.2 with the same CAS_K=6 stays crisp and
    # natural (40.6, zero halo). Keep the higher HI=6 as an optional preset.
    "JOYOMNI_POST_TILE_HI": "3.2",
    "JOYOMNI_POST_TILE_LO": "0",
    "JOYOMNI_POST_TILE_BLOCKS": "12",
    "JOYOMNI_POST_CAS": "1",
    "JOYOMNI_POST_CAS_K": "6",
    # Local character composite: keep the original sharp camera background and
    # compute/paste only the detected person's ROI (diff mask + face prior +
    # dedicated foreground USM). Set JOYOMNI_LOCAL_COMP=0 to roll back to the
    # global CAS-gated tile-adaptive USM chain.
    "JOYOMNI_LOCAL_COMP": "1",
    "JOYOMNI_LOCAL_COMP_USM": "110",
    "JOYOMNI_LOCAL_COMP_USM2": "35",
    "JOYOMNI_LOCAL_COMP_DIFF_LO": "0.03",
    "JOYOMNI_LOCAL_COMP_DIFF_HI": "0.11",
    "JOYOMNI_LOCAL_COMP_PRIOR": "1",
}

DEFAULT_ARGS = [
    "--port", "8081",
    # 360x192 + 2 steps + exact KV store: the highest-resolution preset that
    # still holds >=25 fps live (bench 26.4 fps, output 720x384 after the 2x
    # post upscale). +7% generated pixels vs 336x192, plus a two-pass sharpen
    # chain that removes most of the "soft" look without costing fps.
    # 384x192/2 (25.1 sweep), 336x216/2 (25.3), 384x216/2 (~21 live) are slower;
    # 288x168/3 steps measured 22.6 fps live (below 25); 576x336/3 ~10 fps.
    "--width", "360",
    "--height", "192",
    "--num-inference-steps", "2",
    "--fps", "30",
    # face-gate ergonomics: the entry gate (and the gate re-armed after a
    # periodic recalibration / person-return / person-count reset) was asking
    # for 24 consecutive still frames (1 s at 24 fps) with very tight per-frame
    # motion; natural micro-motion reset the streak and the UI kept showing
    # "hold still, focusing". Shorter streak + slightly looser motion, and
    # recalibrate every 1800 accepted frames (~60 s at 30 fps) instead of 600
    # (~20 s), which was the main reason the prompt came back so often.
    "--face-gate-stable-frames", "12",
    "--face-gate-move-eps", "0.03",
    "--face-gate-settle-drift", "0.07",
    # in-session presence tolerance: YuNet can briefly lose a face behind
    # glasses glare / a nod. Default absent=12 (~16 frames at 32fps = 0.5s)
    # immediately black-holds, then person_returned re-runs the startup gate
    # and resets the KV session -> the character replacement visibly "drops".
    # Lower the detector score and wait ~1.7s before black-hold / re-edit.
    "--face-gate-score", "0.28",
    "--presence-absent-frames", "40",
    "--person-count-change-frames", "48",
    "--kv-reset-frames", "3600",
    # clarity transport: MJPEG both ways (no x264 smearing) at high JPEG quality
    # (the UI's 20/40/60 tiers resolved to q60; 92 dB-vs-raw is ~+4 dB over 60 and
    # ~+8 dB over the h264 crf20 downlink the browser would otherwise pick)
    "--output-quality", "92",
    "--downlink-codec", "mjpeg",
    "--uplink-codec", "mjpeg",
    "--device", "cuda:0",
    "--vae-encode-device", "cuda:0",
    "--vae-decode-device", "cuda:0",
    "--vae-pseudo-device", "cuda:0",
    "--dit-ckpt", str(DIT_CKPT),
    "--vae-ckpt", str(VAE_CKPT),
    "--text-encoder-ckpt", str(TEXT_CKPT),
    "--pe-backend", "none",
    "--no-use-pe",
]


def apply_compat_env() -> None:
    """Apply default env switches (existing environment wins) + runtime patches."""
    for key, value in ENV.items():
        os.environ.setdefault(key, value)
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

    # Windows ARM64 没有可用 Triton;关闭 torch.compile,保留 eager 执行
    import torch

    torch.compile = lambda fn, *args, **kwargs: fn

    # cuDNN autotune for the causal VAE conv3d stack (opt-in via env)
    if os.environ.get("JOYOMNI_CUDNN_BENCHMARK", "0").lower() in {"1", "true", "yes", "on"}:
        torch.backends.cudnn.benchmark = True

    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(SHIM), str(DEPLOY), os.environ.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)

    # 原生算子层:融合 ATen 内核 + cuBLASLt FP8,替代纯 Python 的 joyomni_ops shim
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import native_ops

    native_ops.install()


def main() -> None:
    apply_compat_env()
    if not ENTRY.is_file():
        raise SystemExit(f"JoyAI entry point not found: {ENTRY}")

    # Python 3.14 的 argparse 会严格解析 help 里的 %;JoyAI 原文有裸百分号
    _add_argument = argparse.ArgumentParser.add_argument

    def _safe_add_argument(self, *args, **kwargs):
        help_text = kwargs.get("help")
        if isinstance(help_text, str):
            kwargs["help"] = re.sub(r"%(?!\(|%)", "%%", help_text)
        return _add_argument(self, *args, **kwargs)

    argparse.ArgumentParser.add_argument = _safe_add_argument

    # 官方入口硬编码 uvloop;Windows 没有 uvloop wheel,改用标准 asyncio loop
    import uvicorn

    _uvicorn_run = uvicorn.run

    def _run_with_asyncio(*args, **kwargs):
        if sys.platform.startswith("win"):
            kwargs["loop"] = "asyncio"
        return _uvicorn_run(*args, **kwargs)

    uvicorn.run = _run_with_asyncio

    # extra args are appended so a single flag (e.g. --width 432) overrides the default
    extra = sys.argv[1:]
    args = DEFAULT_ARGS + extra
    sys.argv = [str(ENTRY)] + args
    print("[compat] fast profile: native ATen ops + FP8 linear + CUDA Graph + NVRTC kernels")
    _post_desc = (
        "2x post upscale + local character composite (sharp original background + foreground USM)"
        if os.environ.get("JOYOMNI_LOCAL_COMP", "0") == "1"
        else "2x post upscale + 2-pass CAS-gated tile-adaptive USM"
    )
    print(f"[compat] quality preset: first-capture static text KV + 2-step + exact KV store + static FP8, 360x192 @30fps ({_post_desc}, MJPEG q92 both ways, VAE fp16)")
    print(f"[compat] launch: {ENTRY} {' '.join(args)}")
    runpy.run_path(str(ENTRY), run_name="__main__")


if __name__ == "__main__":
    main()
