"""Attribute per-chunk GPU time to JoyAI op groups using CUDA events."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("JOYOMNI_SKIP_LOAD_WARMUP", "1")

import run_joyai  # noqa: E402

run_joyai.apply_compat_env()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import native_ops  # noqa: E402
from xvideo.models.dit import dit as dit_mod  # noqa: E402
from xvideo.models.dit import fp8_linear as fp8_mod  # noqa: E402
from xvideo.models.dit import sgl_fused_ops as sfo  # noqa: E402
from xvideo.serving.joyomni_streaming import JoyOmniRuntime, StreamingSettings  # noqa: E402

STATS: dict[str, list] = {}


def wrap(mod, attr, label):
    orig = getattr(mod, attr)

    def timed(*a, **k):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        r = orig(*a, **k)
        e.record()
        STATS.setdefault(label, []).append((s, e))
        return r

    setattr(mod, attr, timed)


def wrap_class_forward(cls, label):
    orig = cls.forward

    def timed(self, *a, **k):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        r = orig(self, *a, **k)
        e.record()
        STATS.setdefault(label, []).append((s, e))
        return r

    cls.forward = timed


def install_wrappers():
    if native_ops.native_fp8_enabled():
        wrap_class_forward(fp8_mod.Fp8Linear, "fp8_linear")
    wrap(sfo, "fused_layernorm_modulate", "ln_modulate")
    wrap(sfo, "fused_qk_norm_rope_3d", "qk_norm_rope")
    wrap(sfo, "rmsnorm_qk_bf16", "rmsnorm_qk_cache")
    wrap(dit_mod, "apply_rotary_emb", "rope_apply_cached_kv")
    wrap(sfo, "fused_add_gate", "add_gate")
    wrap(dit_mod, "_sdpa_attention", "attention_sdpa")
    wrap(dit_mod, "_concat_kv_entries", "kv_concat")
    # vectorised linear modules in the non-FP8 path
    wrap_class_forward(torch.nn.Linear, "torch_linear")


def report():
    torch.cuda.synchronize()
    print("[regions] GPU time per op group (one steady chunk):")
    rows = []
    for label, pairs in STATS.items():
        total = sum(s.elapsed_time(e) for s, e in pairs)
        rows.append((total, label, len(pairs)))
    for total, label, n in sorted(rows, reverse=True):
        print(f"[regions] {label:26s} {total:8.1f} ms  calls={n:5d}  avg={total / max(n,1):7.3f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=624)
    ap.add_argument("--height", type=int, default=360)
    args = ap.parse_args()

    runtime = JoyOmniRuntime.load(
        str(run_joyai.DIT_CKPT), vae_ckpt=str(run_joyai.VAE_CKPT), text_encoder_ckpt=str(run_joyai.TEXT_CKPT),
        device="cuda:0", vae_encode_device="cuda:0", vae_decode_device="cuda:0", vae_pseudo_device="cuda:0",
        warmup_height=args.height, warmup_width=args.width,
    )
    settings = StreamingSettings(height=args.height, width=args.width, num_inference_steps=2,
                                 max_temporal_ids=8, profile_timings=True)
    session = runtime.create_v2v_session(
        prompt="Keep the person and scene temporally consistent while applying the requested edit.",
        settings=settings,
    )
    rng = np.random.default_rng(0)
    frames = [Image.fromarray(rng.integers(0, 256, size=(args.height, args.width, 3), dtype=np.uint8), mode="RGB") for _ in range(80)]

    def run_chunk(fr):
        out = []
        for f in fr:
            out.extend(session.push_frame(f, frame_meta={"seq": 1, "t_capture_ms": 0.0}))
        deadline = time.time() + 120
        while not out and time.time() < deadline:
            r = session.wait_async_result(timeout=0.5)
            if r is not None:
                out.append(r)
        return out

    run_chunk(frames[0:1])
    run_chunk(frames[1:9])
    run_chunk(frames[9:17])

    install_wrappers()
    t0 = time.time()
    torch.cuda.synchronize()
    res = run_chunk(frames[17:25])
    wall = time.time() - t0
    report()
    print(f"[regions] wall for profiled chunk: {wall:.2f}s")
    for r in res:
        print("[regions] profile:", {k: r.profile.get(k) for k in ("dit_denoise_s", "kv_store_s", "vae_decode_s", "vae_encode_s", "jpeg_encode_s")})
    session.close(timeout=30)


if __name__ == "__main__":
    main()
