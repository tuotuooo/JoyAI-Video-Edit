"""End-to-end streaming benchmark for the JoyAI compatibility layer.

Loads the official JoyOmniRuntime, runs a synthetic camera session at a fixed
resolution, and measures the *true delivered frame rate*: a producer thread
pushes frames continuously while the consumer drains results with
``wait_async_result`` (arrival timestamps recorded on receipt). It also prints
JoyAI's own per-stage ``profile_timings`` breakdown for the last chunks.

Usage (inside the embedded ARM64 runtime):
  python_embeded/python.exe joyai-compat/bench.py [--seconds 30] [--width 624] [--height 360]

Environment switches (same as run_joyai.py):
  JOYOMNI_NATIVE_OPS=0|1     fused ATen kernels vs pure-Python shim
  JOYOMNI_NATIVE_FP8=0|1     torch._scaled_mm FP8 linear
  JOYOMNI_FP8_IMG=0|1        enable FP8 for the image stream
  JOYOMNI_FP8_TXT=0|1        enable FP8 for the text stream
  JOYOMNI_CUDA_GRAPH=0|1     capture whole-chunk CUDA graph
  JOYOMNI_CUDNN_BENCHMARK=0|1  cuDNN autotune for the VAE conv3d stack
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Benchmarks skip the two-orientation load warmup; the session itself warms up.
os.environ.setdefault("JOYOMNI_SKIP_LOAD_WARMUP", "1")

import run_joyai  # noqa: E402

run_joyai.apply_compat_env()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from xvideo.serving.joyomni_streaming import JoyOmniRuntime, StreamingSettings  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30.0, help="steady measurement window")
    ap.add_argument("--warmup-chunks", type=int, default=4)
    ap.add_argument("--push-fps", type=float, default=24.0, help="simulated camera capture rate (frame pushes/s)")
    ap.add_argument("--max-results", type=int, default=0, help="stop after this many results (0 = no limit)")
    ap.add_argument("--width", type=int, default=624)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--max-temporal-ids", type=int, default=8)
    args = ap.parse_args()

    print(
        "[bench] config:",
        {k: os.environ.get(k) for k in (
            "JOYOMNI_NATIVE_OPS", "JOYOMNI_NATIVE_FP8", "JOYOMNI_FP8_IMG",
            "JOYOMNI_FP8_TXT", "JOYOMNI_CUDA_GRAPH", "JOYOMNI_CUDNN_BENCHMARK",
            "JOYOMNI_LOW_VRAM")},
        flush=True,
    )

    t0 = time.time()
    runtime = JoyOmniRuntime.load(
        str(run_joyai.DIT_CKPT),
        vae_ckpt=str(run_joyai.VAE_CKPT),
        text_encoder_ckpt=str(run_joyai.TEXT_CKPT),
        device="cuda:0",
        # official run_server.sh passes per-role devices; that makes the runtime
        # clone the VAE into separate (weight-sharing) instances so the parallel
        # encode / decode / pseudo workers don't clobber each other's feat_cache
        vae_encode_device="cuda:0",
        vae_decode_device="cuda:0",
        vae_pseudo_device="cuda:0",
        warmup_height=args.height,
        warmup_width=args.width,
    )
    print(f"[bench] load_s={time.time() - t0:.1f}", flush=True)
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        print(f"[bench] gpu_used={(total_b - free_b) / 2**30:.1f} GiB / {total_b / 2**30:.1f} GiB", flush=True)

    settings = StreamingSettings(
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        max_temporal_ids=args.max_temporal_ids,
        profile_timings=True,
    )
    session = runtime.create_v2v_session(
        prompt="Keep the person and scene temporally consistent while applying the requested edit.",
        settings=settings,
    )

    rng = np.random.default_rng(0)
    frames = [
        Image.fromarray(rng.integers(0, 256, size=(args.height, args.width, 3), dtype=np.uint8), mode="RGB")
        for _ in range(120)
    ]

    results: list = []
    arrivals: list[float] = []
    stop = threading.Event()
    push_error: list[BaseException] = []

    def producer() -> None:
        i = 0
        period = 1.0 / max(1e-3, args.push_fps)
        t_p0 = time.time()
        try:
            while not stop.is_set():
                # drain_results=False keeps completed chunks in the result queue
                # so the consumer below timestamps them precisely on receipt
                session.push_frame(
                    frames[i % len(frames)],
                    frame_meta={"seq": i + 1, "t_capture_ms": float(i) * 33.0},
                    drain_results=False,
                )
                i += 1
                # pace like a real camera; also yields the GIL so consumer
                # wakeups aren't delayed by a hot producer thread
                delay = t_p0 + i * period - time.time()
                if delay > 0:
                    time.sleep(delay)
        except BaseException as exc:  # noqa: BLE001
            push_error.append(exc)

    t_start = time.time()
    th = threading.Thread(target=producer, name="bench-producer", daemon=True)
    th.start()

    geometry_printed = False
    t_window_start = None
    chunks_window = 0
    window_start_idx = None
    deadline = t_start + 600
    while time.time() < deadline:
        r = session.wait_async_result(timeout=0.5)
        if r is None:
            if stop.is_set() or push_error:
                break
            continue
        now = time.time()
        results.append(r)
        arrivals.append(now)
        if not geometry_printed:
            geometry_printed = True
            print(
                "[bench] session geometry:",
                {k: (tuple(v.shape) if hasattr(v, "shape") else v) for k, v in (
                    ("latent_h", getattr(session, "latent_h", None)),
                    ("latent_w", getattr(session, "latent_w", None)),
                    ("chunk_size", getattr(session, "chunk_size", None)),
                    ("ffactor_t", getattr(session, "ffactor_t", None)),
                    ("txt_embeds", getattr(session, "streaming_cond_embeds", None)),
                )},
                flush=True,
            )
        if len(results) == args.warmup_chunks:
            t_window_start = now
            window_start_idx = len(arrivals) - 1
            chunks_window = 0
        elif len(results) > args.warmup_chunks:
            chunks_window += 1
            if now - t_window_start >= args.seconds:
                break
        if args.max_results and len(results) >= args.max_results:
            break

    stop.set()
    th.join(timeout=30)
    if push_error:
        print("[bench] producer error:", repr(push_error[0]), flush=True)

    keys = [
        "total_server_chunk_s", "dit_denoise_s", "kv_store_s",
        "vae_encode_s", "vae_decode_s", "jpeg_encode_s",
        "dit_forward_cond_s", "kv_store_forward_s",
    ]
    for r in results[-4:]:
        p = r.profile
        line = " ".join(f"{k}={float(p.get(k, float('nan'))):.3f}" for k in keys if k in p)
        print(f"[bench] chunk={p.get('chunk_idx')} {line}")
    steady = results[args.warmup_chunks:] if len(results) > args.warmup_chunks + 1 else results
    print("[bench] ---- median over steady chunks ----")
    for k in keys:
        vals = [float(r.profile[k]) for r in steady if k in r.profile]
        if vals:
            print(f"[bench] {k} = {statistics.median(vals):.3f} s")

    ff = int(getattr(session, "ffactor_t", 1))
    if t_window_start is not None and chunks_window > 0 and arrivals[-1] > t_window_start:
        window = arrivals[-1] - t_window_start
        print(f"[bench] steady window: chunks={chunks_window} frames={chunks_window * ff} window_s={window:.2f}")
        print(f"[bench] TRUE delivered fps = {chunks_window * ff / window:.2f} (chunk period {window / chunks_window:.3f} s)")
        periods = [round(b - a, 2) for a, b in zip(arrivals[-8:-1], arrivals[-7:])]
        print("[bench] recent chunk intervals_s =", periods)
        if window_start_idx is not None and len(arrivals) > window_start_idx + 2:
            all_p = [arrivals[i] - arrivals[i - 1] for i in range(window_start_idx + 1, len(arrivals))]
            print(f"[bench] steady intervals: n={len(all_p)} min={min(all_p):.2f} "
                  f"median={statistics.median(all_p):.2f} max={max(all_p):.2f}")
    else:
        print("[bench] warmup did not finish; no steady fps")

    dit_worker = statistics.median([float(r.profile.get("dit_denoise_s", 0)) + float(r.profile.get("kv_store_s", 0)) for r in steady])
    decode_worker = statistics.median([float(r.profile.get("vae_decode_s", 0)) for r in steady])
    encode_worker = statistics.median([float(r.profile.get("vae_encode_s", 0)) for r in steady])
    print(f"[bench] workers: encode={encode_worker:.3f}s dit={dit_worker:.3f}s decode={decode_worker:.3f}s")
    print(f"[bench] wall_s={time.time() - t_start:.1f} chunks_done={len(results)}")
    session.close(timeout=30)
    print("[bench] done", flush=True)


if __name__ == "__main__":
    main()
