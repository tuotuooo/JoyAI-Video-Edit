"""Multi-config streaming sweep: load the runtime once and benchmark several
(resolution / steps / prompt-cap / KV-approx) working points in one process.

Usage:
  python sweep.py --configs '<json list>'

Each config: {"name": "...", "w": 480, "h": 288, "steps": 1,
              "prompt_tokens": 64, "approx": 1, "approx1": 1, "seconds": 7}
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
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

PROMPT = "Keep the person and scene temporally consistent while applying the requested edit."


def run_one(runtime, cfg: dict, frames_cache: dict, ref_image=None) -> dict:
    os.environ["JOYOMNI_KVSTORE_APPROX"] = str(int(cfg.get("approx", 0)))
    os.environ["JOYOMNI_KVSTORE_APPROX_1STEP"] = str(int(cfg.get("approx1", 0)))
    os.environ["JOYOMNI_PROMPT_MAX_TOKENS"] = str(int(cfg.get("prompt_tokens", 0)))
    os.environ["JOYOMNI_STATIC_TEXT"] = str(int(cfg.get("static_text", 0)))
    os.environ["JOYOMNI_STATIC_TEXT_MODE"] = str(cfg.get("static_mode", "zero"))
    os.environ.pop("JOYOMNI_SIGMA_SHIFT", None)
    os.environ.pop("JOYOMNI_SIGMAS", None)
    if cfg.get("sigma_shift") is not None:
        os.environ["JOYOMNI_SIGMA_SHIFT"] = str(cfg["sigma_shift"])
    if cfg.get("sigmas"):
        os.environ["JOYOMNI_SIGMAS"] = str(cfg["sigmas"])
    w, h, steps = int(cfg["w"]), int(cfg["h"]), int(cfg["steps"])
    name = cfg.get("name") or f"{w}x{h}-s{steps}-p{cfg.get('prompt_tokens', 0)}-a{cfg.get('approx', 0)}{cfg.get('approx1', 0)}"
    warm = int(cfg.get("warmup", 3))
    secs = float(cfg.get("seconds", 7.0))

    settings = StreamingSettings(
        height=h, width=w, num_inference_steps=steps,
        max_temporal_ids=8, profile_timings=True,
    )
    t0 = time.time()
    session = runtime.create_v2v_session(prompt=PROMPT, settings=settings, ref_image=ref_image)
    txt_len = int(session.streaming_cond_embeds.shape[1]) if getattr(session, "streaming_cond_embeds", None) is not None else -1

    key = (w, h)
    if key not in frames_cache:
        rng = np.random.default_rng(0)
        frames_cache[key] = [
            Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8), mode="RGB")
            for _ in range(96)
        ]
    frames = frames_cache[key]

    results, arrivals = [], []
    stop = threading.Event()
    err: list[BaseException] = []

    _push_fps = float(os.environ.get("SWEEP_PUSH_FPS", "24"))
    _push_period = (1.0 / _push_fps) if _push_fps > 0 else 0.0

    def producer() -> None:
        i = 0
        tp = time.time()
        try:
            while not stop.is_set():
                session.push_frame(frames[i % len(frames)], frame_meta={"seq": i + 1}, drain_results=False)
                i += 1
                if _push_period <= 0:
                    continue
                d = tp + i * _push_period - time.time()
                if d > 0:
                    time.sleep(d)
        except BaseException as exc:  # noqa: BLE001
            err.append(exc)

    th = threading.Thread(target=producer, daemon=True)
    th.start()
    t_start = time.time()
    win_start = None
    win_chunks = 0
    win_idx = None
    deadline = t_start + 300
    while time.time() < deadline:
        r = session.wait_async_result(timeout=0.5)
        if r is None:
            if stop.is_set() or err:
                break
            continue
        now = time.time()
        results.append(r)
        arrivals.append(now)
        if len(results) == warm:
            win_start = now
            win_idx = len(arrivals) - 1
            win_chunks = 0
        elif len(results) > warm:
            win_chunks += 1
            if now - win_start >= secs:
                break
    stop.set()
    th.join(timeout=20)
    session.close(timeout=30)

    ff = int(getattr(session, "ffactor_t", 1))
    steady = results[warm:] if len(results) > warm + 1 else results
    def med(k: str, keys=("profile",)) -> float:
        vals = [float(r.profile.get(k, 0.0)) for r in steady]
        return statistics.median(vals) if vals else 0.0
    dit = med("dit_denoise_s") + med("kv_store_s")
    info = {
        "name": name, "w": w, "h": h, "steps": steps,
        "prompt_tokens": cfg.get("prompt_tokens", 0), "txt_len": txt_len,
        "approx": cfg.get("approx", 0), "approx1": cfg.get("approx1", 0),
        "chunks": len(results),
    }
    if win_start is not None and win_chunks > 0 and arrivals[-1] > win_start:
        window = arrivals[-1] - win_start
        info["period_s"] = round(window / win_chunks, 3)
        info["fps"] = round(win_chunks * ff / window, 2)
        if win_idx is not None and len(arrivals) > win_idx + 2:
            ps = [arrivals[i] - arrivals[i - 1] for i in range(win_idx + 1, len(arrivals))]
            info["iv_min"] = round(min(ps), 3)
            info["iv_med"] = round(statistics.median(ps), 3)
            info["iv_max"] = round(max(ps), 3)
    info.update({
        "dit_s": round(dit, 3), "dit_denoise_s": round(med("dit_denoise_s"), 3),
        "kv_store_s": round(med("kv_store_s"), 3),
        "vae_encode_s": round(med("vae_encode_s"), 3),
        "vae_decode_s": round(med("vae_decode_s"), 3),
        "pseudo_encode_s": round(med("pseudo_encode_s"), 3),
        "session_init_s": round(t_start - t0, 1),
    })
    print("[sweep]", json.dumps({k: info.get(k) for k in (
        "name", "w", "h", "steps", "prompt_tokens", "txt_len", "approx", "approx1",
        "fps", "period_s", "iv_min", "iv_med", "iv_max", "dit_s", "kv_store_s",
        "vae_encode_s", "vae_decode_s", "pseudo_encode_s", "chunks", "session_init_s")}, ensure_ascii=False), flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True)
    ap.add_argument("--ref-ip", default="", help="reference image id/path (RV2V sessions, adds ref KV tokens)")
    args = ap.parse_args()
    configs = json.loads(args.configs)
    ref_image = None
    if args.ref_ip:
        ref_path = Path(args.ref_ip)
        if not ref_path.is_file():
            ref_path = (HERE.parent / "joyai-research" / "repo" / "deploy" / "rv2v_reference" / "ip"
                        / f"{args.ref_ip}.png")
        ref_image = Image.open(ref_path).convert("RGB")
        print(f"[sweep] ref image: {ref_path.name} {ref_image.size}", flush=True)
    default_env = {k: os.environ.get(k) for k in (
        "JOYOMNI_NATIVE_OPS", "JOYOMNI_NATIVE_FP8", "JOYOMNI_FP8_IMG", "JOYOMNI_FP8_TXT",
        "JOYOMNI_CUDA_GRAPH", "JOYOMNI_CUDNN_BENCHMARK", "JOYOMNI_NVRTC_KERNELS")}
    print("[sweep] env:", default_env, flush=True)
    t0 = time.time()
    runtime = JoyOmniRuntime.load(
        str(run_joyai.DIT_CKPT),
        vae_ckpt=str(run_joyai.VAE_CKPT),
        text_encoder_ckpt=str(run_joyai.TEXT_CKPT),
        device="cuda:0",
        vae_encode_device="cuda:0",
        vae_decode_device="cuda:0",
        vae_pseudo_device="cuda:0",
        warmup_height=int(configs[0]["h"]),
        warmup_width=int(configs[0]["w"]),
    )
    print(f"[sweep] load_s={time.time() - t0:.1f}", flush=True)
    if os.environ.get("SWEEP_OUTPUT_QUALITY"):
        runtime.output_quality = int(os.environ["SWEEP_OUTPUT_QUALITY"])
    frames_cache: dict = {}
    out = []
    for cfg in configs:
        try:
            out.append(run_one(runtime, cfg, frames_cache, ref_image=ref_image))
        except BaseException as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"[sweep] FAILED {cfg}: {exc!r}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("[sweep] DONE", flush=True)


if __name__ == "__main__":
    main()
