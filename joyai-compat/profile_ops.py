"""Op-level GPU attribution for one steady-state chunk (eager mode, no CUDA graphs).

Runs the streaming pipeline with JOYOMNI_CUDA_GRAPH=0 / JOYOMNI_VAE_GRAPH=0 so
each aten op launches its own kernels, then prints torch.profiler's
key_averages(group_by_input_shape=True) so every kernel sum is attributed to
the aten op + tensor shapes that produced it.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("JOYOMNI_SKIP_LOAD_WARMUP", "1")
os.environ["JOYOMNI_CUDA_GRAPH"] = "0"
os.environ["JOYOMNI_VAE_GRAPH"] = "0"

import run_joyai  # noqa: E402

run_joyai.apply_compat_env()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from xvideo.serving.joyomni_streaming import JoyOmniRuntime, StreamingSettings  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=576)
    ap.add_argument("--height", type=int, default=336)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--min-ms", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=90)
    args = ap.parse_args()

    runtime = JoyOmniRuntime.load(
        str(run_joyai.DIT_CKPT),
        vae_ckpt=str(run_joyai.VAE_CKPT),
        text_encoder_ckpt=str(run_joyai.TEXT_CKPT),
        device="cuda:0",
        vae_encode_device="cuda:0",
        vae_decode_device="cuda:0",
        vae_pseudo_device="cuda:0",
        warmup_height=args.height,
        warmup_width=args.width,
    )
    settings = StreamingSettings(
        height=args.height, width=args.width, num_inference_steps=args.steps,
        max_temporal_ids=8, profile_timings=True,
    )
    session = runtime.create_v2v_session(
        prompt="Keep the person and scene temporally consistent while applying the requested edit.",
        settings=settings,
    )
    rng = np.random.default_rng(0)
    frames = [
        Image.fromarray(rng.integers(0, 256, size=(args.height, args.width, 3), dtype=np.uint8), mode="RGB")
        for _ in range(80)
    ]

    def run_chunk(fr):
        out = []
        for f in fr:
            out.extend(session.push_frame(f, frame_meta={"seq": 1, "t_capture_ms": 0.0}))
        deadline = time.time() + 240
        while not out and time.time() < deadline:
            r = session.wait_async_result(timeout=0.5)
            if r is not None:
                out.append(r)
        return out

    run_chunk(frames[0:1])
    run_chunk(frames[1:9])
    run_chunk(frames[9:17])

    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    t0 = time.time()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=True, acc_events=True) as prof:
        run_chunk(frames[17:25])
    torch.cuda.synchronize()
    print(f"[profile_ops] eager chunk wall {time.time() - t0:.3f}s", flush=True)

    avgs = prof.key_averages(group_by_input_shape=True)
    rows = []
    for e in avgs:
        t = getattr(e, "self_device_time_total", None)
        if t is None:
            t = getattr(e, "self_cuda_time_total", 0.0)
        if t / 1000.0 >= args.min_ms:
            rows.append((t / 1000.0, e.key, e.count, getattr(e, "input_shapes", None)))
    rows.sort(reverse=True, key=lambda r: r[0])
    total = sum(r[0] for r in rows)
    print(f"[profile_ops] ops with self CUDA >= {args.min_ms} ms: {len(rows)} rows, sum {total:.1f} ms", flush=True)
    for ms, key, count, dims in rows[: args.limit]:
        print(f"{ms:8.2f} ms  n={count:<5d} {key[:110]}  dims={str(dims)[:130]}", flush=True)
    # Attribute GPU kernel time to the top-level CPU op (via "External id").
    trace_path = HERE / "profile_ops_trace.json"
    prof.export_chrome_trace(str(trace_path))
    import json as _json
    events = _json.load(open(trace_path, encoding="utf-8"))["traceEvents"]
    op_by_eid: dict[int, tuple[str, str]] = {}
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = ev.get("cat", "")
        if cat in ("kernel", "gpu_memcpy", "gpu_memset", "cuda_runtime", "cuda_driver", "cpu_op", "python_function", "user_annotation") or cat.startswith("gpu_"):
            if cat == "cpu_op":
                args = ev.get("args", {})
                eid = args.get("External id")
                if eid is not None and eid not in op_by_eid:
                    dims = args.get("Input Dims", "")
                    op_by_eid[eid] = (ev.get("name", ""), str(dims))
    by_op: dict[tuple[str, str], list] = {}
    for ev in events:
        if ev.get("ph") != "X" or ev.get("cat") != "kernel":
            continue
        eid = ev.get("args", {}).get("External id")
        name, dims = op_by_eid.get(eid, ("<unattributed>", ""))
        key = (name, dims)
        rec = by_op.setdefault(key, [0.0, 0])
        rec[0] += float(ev.get("dur", 0.0)) / 1000.0
        rec[1] += 1
    rows2 = sorted(((v[0], k[0], k[1], v[1]) for k, v in by_op.items()), reverse=True)
    print(f"\n[profile_ops] GPU kernel time by CPU op (sum {sum(r[0] for r in rows2):.1f} ms):", flush=True)
    for ms, name, dims, cnt in rows2[: args.limit]:
        print(f"{ms:8.2f} ms  k={cnt:<5d} {name}  dims={dims[:150]}", flush=True)
    session.close(timeout=30)


if __name__ == "__main__":
    main()
