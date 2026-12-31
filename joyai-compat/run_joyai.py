"""Launch JoyAI-Video-Edit through the local compatibility layer.

Usage:
  python run_joyai.py [extra JoyAI args]

Defaults select the quality-first "max output" profile: full bf16 DiT
(no FP8 quantization), native 624x360 resolution (2x post upscale to
1248x720), 2-step inference with exact clean-KV store, static text-stream
KV caching seeded from the real chunk-0 text pass, fp16 VAE, and lossless
speedups only (native ATen operator layer, NVRTC fused CUDA kernels,
whole-chunk CUDA Graph, per-shape VAE CUDA graphs, fused VAE RMSNorm+swish,
fused DiT KV buffer, cuDNN autotune). No local composite / no aggressive
USM so the original full-frame edit has no ghosting or halo artifacts.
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
RECORD_DIR = HERE / "recordings"

# 嵌入式 Python 忽略 PYTHONPATH,必须显式注入 sys.path(spawn 子进程会重新导入本模块)
sys.path.insert(0, str(SHIM))
sys.path.insert(0, str(DEPLOY))

ENV = {
    # QUALITY FIRST: DiT stays in full bf16, zero FP8 quantization.
    "JOYOMNI_FP8_IMG": "0",
    "JOYOMNI_FP8_TXT": "0",
    "JOYOMNI_FA4_ATTN": "0",
    "JOYOMNI_SAGE_ATTN": "0",
    # whole-chunk CUDA Graph (2 denoise steps + KV store/commit)
    "JOYOMNI_CUDA_GRAPH": "1",
    "JOYOMNI_PE_BACKEND": "none",
    "JOYOMNI_DEVICE": "cuda:0",
    "JOYOMNI_LOW_VRAM": "1",
    # native_ops.py replaces the Python shim with fused ATen kernels
    "JOYOMNI_NATIVE_OPS": "1",
    "JOYOMNI_NATIVE_FP8": "0",
    "JOYOMNI_FP8_STATIC": "0",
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
    # Equal CUDA stream priority: the dedicated -1 priority DiT stream used to
    # starve concurrent VAE/postprocess kernels, adding periodic sync stalls.
    # Bit-identical math, smoother chunk pacing (+2% steady fps at 624x360).
    "JOYOMNI_STREAM_PRIORITY": "0",
    # Bit-exact lossless store-graph optimizations: fold run_commit()'s RoPE +
    # pool write into the clean-KV store writer, and skip the last block's
    # unused attention/MLP/final-proj tail in the store forward.
    "JOYOMNI_DIRECT_COMMIT": "1",
    "JOYOMNI_SKIP_STORE_TAIL": "1",
    # DiT fused attention KV buffer: pool + static txt + img K/V in one persistent
    # per-layer buffer instead of two torch.cat copies of K/V per layer per step
    # (cats were ~50 ms/chunk in the eager kernel profile).
    "JOYOMNI_FUSED_KV": "1",
    # Quality-preserving frame cache (P0.2 cache retrieval / P1.3 dynamic
    # compute): byte-identical input chunks reuse the last real output JPEGs
    # with zero DiT/VAE/KV work; TOL=0.6 additionally absorbs uniform webcam
    # sensor noise via a strict per-frame mean+dual max check on 64x36 luma
    # (localized motion such as a blink is rejected). Static scenes run at the
    # input frame rate with the exact same bf16 full-output quality; motion
    # chunks always take the full compute path.
    "JOYOMNI_FRAME_CACHE": "1",
    "JOYOMNI_FRAME_CACHE_TOL": "0.6",
    # Static-only extreme fidelity: once a cache hit confirms the scene is
    # static, re-pack the canonical decoded pixels (zero extra DiT/VAE/KV work)
    # with fp32 2x bicubic + halo-free clamped local detail + q98 JPEG.
    # Multi-sample averaging / 4:4:4 chroma / higher native resolution were
    # A/B-rejected (mode blur, chroma ringing, character identity drift).
    "JOYOMNI_STATIC_HIFI": "1",
    "JOYOMNI_STATIC_DETAIL": "0.55",
    "JOYOMNI_STATIC_JPEG_Q": "98",
    "JOYOMNI_STATIC_JPEG_444": "0",
    # Offline MP4 / imported-file sessions (source=file) have no realtime fps
    # constraint: 1 = fp32 2x bicubic (vs fp16), 2 = + halo-free clamped local
    # detail before the bounded USM + face ROI. A/B: lap_var 23.6->26.8 (+14%),
    # flat_noise down, overshoot 0%. Live camera sessions are untouched.
    "JOYOMNI_OFFLINE_HQ": "2",
    # browser uplink JPEG quality tier ("高"/auto-high was 0.6)
    "JOYOMNI_UI_UPLINK_QUALITY": "0.95",
    # browser downlink quality tiers: UI Q_TIERS=[20,40,60] capped even "auto"
    # and "高" at q60, silently overriding --output-quality in real sessions.
    # Keep 60 as the network-degraded floor, make "中" 85 and "高"/auto 95.
    "JOYOMNI_UI_DOWNLINK_TIERS": "60,85,95",
    # Full-precision 624x360 generation + 2x bicubic = 1248x720 output; replace
    # the upstream "quality is reduced" banner with an accurate description.
    "JOYOMNI_UI_RES_NOTICE": "全 bf16 精度以 {res} 生成；实时 2× 放大输出 1248×720，离线 MP4 4× 超分输出 1920×1080（全输出画质模式）|Full bf16 generation at {res}; live 2x enlarged to 1248x720, offline MP4 4x super-resolved to 1920x1080 (max output quality)",

    # Clean 2x bicubic enlargement to the model-native 1248x720 output.
    # Unsharp / tile-gain / CAS are OFF: aggressive sharpening produced white
    # halo outlines on real faces and collars, so the full-precision generator
    # output is delivered unaltered (except lossless enlargement + JPEG q95).
    "JOYOMNI_POST_SCALE": "2",
    "JOYOMNI_POST_USM": "0",
    "JOYOMNI_POST_USM2": "0",
    "JOYOMNI_POST_TILE_HI": "0",
    "JOYOMNI_POST_TILE_LO": "0",
    "JOYOMNI_POST_TILE_BLOCKS": "12",
    "JOYOMNI_POST_CAS": "0",
    "JOYOMNI_POST_CAS_K": "6",
    # Halation-free bounded unsharp mask on the final 2x enlarged pixels:
    # gentle global contrast (0.35, clamped to +/-2/255) plus extra facial
    # detail inside the detected face ROI (0.9, clamped to +/-4/255). Unlike
    # the rejected unbounded USM/CAS, overshoot white/black halos are
    # impossible; no DiT/VAE recompute and no identity change.
    "JOYOMNI_BOUNDED_SHARP": "0.60",
    "JOYOMNI_BOUNDED_CAP": "3.5",
    "JOYOMNI_FACE_SHARP": "1.5",
    "JOYOMNI_FACE_CAP": "6.5",
    "JOYOMNI_TILE_ADAPT": "1",
    "JOYOMNI_TILE_BLOCKS": "12",
    "JOYOMNI_TILE_LO": "0.50",
    "JOYOMNI_TILE_HI": "1.10",
    "JOYOMNI_TILE_FACE_LO": "1.10",
    "JOYOMNI_TILE_FACE_HI": "2.40",
    # Structure-first / color-preserved enhancement (YCbCr Y-only bounded USM):
    # all local-detail gain goes into BT.709 luminance while Cb/Cr stay
    # untouched -> +8.9% lap_var / +12.0% face detail with flat noise +2.4%
    # and lower color fringing vs RGB-space enhancement. Set
    # JOYOMNI_LUMA_ONLY_SHARP=0 (or =1 with JOYOMNI_LUMA_STRONG=0) to roll back.
    "JOYOMNI_LUMA_ONLY_SHARP": "1",
    "JOYOMNI_LUMA_STRONG": "1",
    # Local composite OFF: soft head/torso masks let the original glasses/face
    # bleed through the generated character (visible double-image ghosting).
    # Full-frame DiT output avoids any paste seam or double exposure.
    "JOYOMNI_LOCAL_COMP": "0",
    "JOYOMNI_LOCAL_COMP_USM": "0",
    "JOYOMNI_LOCAL_COMP_USM2": "0",
    "JOYOMNI_LOCAL_COMP_DIFF_LO": "0.03",
    "JOYOMNI_LOCAL_COMP_DIFF_HI": "0.11",
    "JOYOMNI_LOCAL_COMP_PRIOR": "0",
    # Dedicated offline HD super-resolution model (new second model for export
    # quality): JOYOMNI_SR_MODE=offline runs it only for source=file sessions
    # (recorded / imported MP4), upscaling the raw 624x360 DiT frames with the
    # 4x ESRGAN-family network and antialiased-downsampling the 2496x1440
    # result to 1920x1080.  Live camera sessions keep their realtime fps.
    # Set JOYOMNI_SR_MODE=off to disable, =all to also apply to live camera.
    "JOYOMNI_SR_MODE": "offline",
    "JOYOMNI_SR_MODEL": "ultrasharp",
    "JOYOMNI_SR_OUT_W": "1920",
    "JOYOMNI_SR_OUT_H": "1080",
    "JOYOMNI_SR_FP16": "1",
    "JOYOMNI_SR_DOWNSCALE": "antialias",
    "JOYOMNI_SR_POST_SHARP": "0",
    # Face restoration model (GFPGAN v1.4, third model for export quality):
    # runs on the super-resolved 1080p frame during offline export only. The
    # 624x360 DiT face is ~110x150 px, so SR alone still leaves a flat face;
    # GFPGAN rebuilds eyes / brows / lips / skin detail from an aligned 512
    # face crop. Set JOYOMNI_FACE_RESTORE=0 to fall back to SR-only output.
    "JOYOMNI_FACE_RESTORE": "1",
    "JOYOMNI_FACE_RESTORE_MODEL": "gfpgan",
    "JOYOMNI_FACE_RESTORE_STRENGTH": "1.0",
    # Extra information source: the client sends an auxiliary full-resolution
    # copy of each imported source frame; wherever the edit did not change the
    # scene, the true source pixels replace the DiT-rendered background.
    # Set JOYOMNI_HI_REF=0 to disable (or tune STRENGTH 0..1).
    "JOYOMNI_HI_REF": "1",
    "JOYOMNI_HI_REF_STRENGTH": "1.0",
}

DEFAULT_ARGS = [
    "--port", "8081",
    # QUALITY-FIRST "max output" preset: 624x360 internal resolution (24x
    # multiples, the original 8GB-deployment resolution the user approved),
    # 2 steps, full bf16 DiT (no FP8), exact KV store, clean 2x bicubic
    # enlargement to the model-native 1248x720 output at MJPEG q95.
    # Frame rate is recovered via lossless kernels/graphs, never by lowering
    # resolution, quantization, or steps.
    "--width", "624",
    "--height", "360",
    "--num-inference-steps", "2",
    "--fps", "24",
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
    "--output-quality", "95",
    "--downlink-codec", "mjpeg",
    "--uplink-codec", "mjpeg",
    # Enable server-side recording so imported video / camera edits can be
    # finalized and downloaded from the UI. Without --record-dir the client
    # sends finalize_recording and gets "Recording is not enabled" instead of
    # a result. File-source sessions automatically record near-lossless crf8;
    # live camera sessions use a high-bitrate libx264 MP4.
    "--record-dir", str(RECORD_DIR),
    "--record-codec", "libx264",
    "--record-bitrate", "16000000",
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
    # Named unified-memory workload profiles (all preserve full bf16 quality;
    # they only pick frame-cache strictness, not quantization or resolution):
    #   maxmax   : exact + narrow-tolerance cache (default, best live fps)
    #   exact    : byte-identical cache only (tol=0, zero tolerance)
    #   recompute: frame cache disabled (A/B baseline)
    _profile = os.environ.setdefault("JOYOMNI_PROFILE", "maxmax").lower()
    if _profile == "exact":
        os.environ.setdefault("JOYOMNI_FRAME_CACHE_TOL", "0")
    elif _profile == "recompute":
        os.environ.setdefault("JOYOMNI_FRAME_CACHE", "0")
    for key, value in ENV.items():
        os.environ.setdefault(key, value)
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

    # Windows ARM64 没有可用 Triton;关闭 torch.compile,保留 eager 执行
    import torch

    torch.compile = lambda fn, *args, **kwargs: fn

    # cuDNN autotune for the causal VAE conv3d stack (opt-in via env)
    if os.environ.get("JOYOMNI_CUDNN_BENCHMARK", "0").lower() in {"1", "true", "yes", "on"}:
        torch.backends.cudnn.benchmark = True
        # Configurable cuDNN algo search cap.  Exhaustive (0) finds slightly
        # faster sm80 xmma conv3d kernels on sm_121 but adds >4 min to startup,
        # so keep PyTorch's cap=10 as the default and allow opt-in via env.
        torch.backends.cudnn.benchmark_limit = int(
            os.environ.get("JOYOMNI_CUDNN_BENCHMARK_LIMIT", "10")
        )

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
    RECORD_DIR.mkdir(parents=True, exist_ok=True)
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
    print(f"[compat] quality-first profile={os.environ.get('JOYOMNI_PROFILE', 'maxmax')}: "
          "full bf16 DiT (no FP8) + native ATen ops + NVRTC kernels + CUDA Graph + fused VAE/KV")
    _post_desc = (
        "2x bicubic + local character composite"
        if os.environ.get("JOYOMNI_LOCAL_COMP", "0") == "1"
        else "2x bicubic, unsharp/CAS/local-comp OFF"
    )
    _static_desc = (
        "; static-only halo-free detail + q98"
        if os.environ.get("JOYOMNI_STATIC_HIFI", "1") == "1"
        else ""
    )
    _hq = os.environ.get("JOYOMNI_OFFLINE_HQ", "2")
    _hq_desc = f"; offline-mp4 HQ={_hq}" if _hq != "0" else ""
    print(f"[compat] quality preset: first-capture static text KV + 2-step + exact KV store + FULL BF16, 624x360 @24fps ({_post_desc}, output 1248x720, MJPEG q95 both ways, VAE fp16{_static_desc}{_hq_desc})")
    print(f"[compat] launch: {ENTRY} {' '.join(args)}")
    runpy.run_path(str(ENTRY), run_name="__main__")


if __name__ == "__main__":
    main()
