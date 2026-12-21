"""Profile one steady-state chunk of the JoyAI streaming pipeline.

Prints the top CUDA kernels by total time so we can see which stage dominates.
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

import run_joyai  # noqa: E402

run_joyai.apply_compat_env()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from xvideo.serving.joyomni_streaming import JoyOmniRuntime, StreamingSettings  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=624)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--steps", type=int, default=2)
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
        deadline = time.time() + 120
        while not out and time.time() < deadline:
            r = session.wait_async_result(timeout=0.5)
            if r is not None:
                out.append(r)
        return out

    # warmup: chunk0 (1 frame) + chunk1 + chunk2 (8 frames each)
    run_chunk(frames[0:1])
    run_chunk(frames[1:9])
    run_chunk(frames[9:17])

    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        run_chunk(frames[17:25])
    torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=35))
    session.close(timeout=30)


if __name__ == "__main__":
    main()
