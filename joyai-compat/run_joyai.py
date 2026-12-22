"""Launch JoyAI-Video-Edit through the local compatibility layer.

Usage:
  python run_joyai.py [extra JoyAI args]

Defaults select the tuned fast profile: native ATen operator layer (replacing the
compiled joyomni_ops + pure-Python shim), hand-written NVRTC fused CUDA kernels,
FP8 image/text linear layers via cuBLASLt (torch._scaled_mm), whole-chunk CUDA
Graph replay, cuDNN autotune for the VAE conv3d stack, static text-stream KV
caching, 1-step inference with approximate KV store, and no prompt enhancement.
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
    # breakthrough throughput preset (approximate, see README):
    # - static text stream: cache per-timestep txt K/V once per session and skip
    #   the whole txt branch in every denoise forward
    # - 1-step inference reuses the last (only) denoise pass K/V for the clean
    #   KV store instead of a separate img-only store forward
    "JOYOMNI_STATIC_TEXT": "1",
    "JOYOMNI_KVSTORE_APPROX": "1",
    "JOYOMNI_KVSTORE_APPROX_1STEP": "1",
}

DEFAULT_ARGS = [
    "--port", "8081",
    # 384x216 (16:9, 144 img tokens) + 1 denoise step -> ~34 fps streaming
    "--width", "384",
    "--height", "216",
    "--num-inference-steps", "1",
    "--fps", "30",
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
    print("[compat] breakthrough preset: static text KV + 1-step + approx KV store + static FP8, 384x216 @30fps")
    print(f"[compat] launch: {ENTRY} {' '.join(args)}")
    runpy.run_path(str(ENTRY), run_name="__main__")


if __name__ == "__main__":
    main()
