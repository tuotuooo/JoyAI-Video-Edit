"""A/B quality + speed test for JOYOMNI_KVSTORE_APPROX (clean-KV store from the
last denoise pass instead of a separate img-only store forward).

Loads the runtime once, then runs two deterministic streaming sessions with the
same seed, prompt and 624x360 synthetic camera frames:
  baseline : JOYOMNI_KVSTORE_APPROX=0 (separate store forward, exact reference)
  approx   : JOYOMNI_KVSTORE_APPROX=1 (reuse last denoise pass K/V)

Both sessions push frames chunk-by-chunk (1 frame for chunk 0, then 8 per
chunk) and collect every returned chunk.  Output JPEG frames are decoded and
compared per frame (PSNR / mean abs diff) between the two modes; timings come
from the server's own profile dict.

Usage:
  python quality_ab.py [--chunks 10] [--steps 2] [--modes baseline,approx] [--save-dir DIR]
"""

from __future__ import annotations

import argparse
import io
import os
import statistics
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


def make_frames(width: int, height: int, count: int = 120) -> list[Image.Image]:
    """Deterministic, camera-like smooth frames (gradient + moving shapes)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    frames: list[Image.Image] = []
    for i in range(count):
        t = i * 0.15
        img = np.zeros((height, width, 3), dtype=np.float32)
        img[..., 0] = 40 + 140 * (xx / width) + 30 * np.sin(t)
        img[..., 1] = 50 + 120 * (yy / height)
        img[..., 2] = 90 + 60 * np.cos(t * 0.7 + xx / max(1.0, width) * 3.0)
        cx = int(width * (0.3 + 0.35 * (0.5 + 0.5 * np.sin(t))))
        cy = int(height * (0.5 + 0.15 * np.cos(t * 1.3)))
        r = int(min(width, height) * 0.18)
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mask = d2 < r * r
        img[..., 0][mask] = 210
        img[..., 1][mask] = 90 + 40 * np.sin(t * 2.0)
        img[..., 2][mask] = 70
        bx = int((i * 7) % max(1, width - 80))
        img[int(height * 0.1):int(height * 0.1) + 40, bx:bx + 80] = (235, 225, 200)
        frames.append(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode="RGB"))
    return frames


def decode_jpeg(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.float32)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(255.0 * 255.0 / mse))


def run_mode(runtime, name: str, args, frames: list[Image.Image], out_dir: Path | None):
    os.environ["JOYOMNI_KVSTORE_APPROX"] = "1" if name == "approx" else "0"
    settings = StreamingSettings(
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        seed=42,
        max_temporal_ids=8,
        profile_timings=True,
    )
    session = runtime.create_v2v_session(
        prompt="Keep the person and scene temporally consistent while applying the requested edit.",
        settings=settings,
    )
    print(f"[ab] === mode={name} approx={os.environ['JOYOMNI_KVSTORE_APPROX']} ===", flush=True)
    chunk_results = []
    t0 = time.time()
    next_frame = 0

    def push_chunk(n_frames: int) -> None:
        nonlocal next_frame
        for _ in range(n_frames):
            session.push_frame(
                frames[next_frame % len(frames)],
                frame_meta={"seq": next_frame + 1, "t_capture_ms": float(next_frame) * 33.0},
                drain_results=False,
            )
            next_frame += 1

    def wait_result(timeout: float = 180.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = session.wait_async_result(timeout=2.0)
            if r is not None:
                return r
        return None

    try:
        push_chunk(1)  # chunk 0 takes a single frame
        for ci in range(args.chunks):
            if ci > 0:
                push_chunk(int(getattr(session, "ffactor_t", 8)))
            r = wait_result()
            assert r is not None, f"{name}: timeout waiting for chunk {ci}"
            chunk_results.append(r)
            p = r.profile
            local = out_dir / name if out_dir is not None else None
            if local is not None and r.jpegs:
                local.mkdir(parents=True, exist_ok=True)
                for j, data in enumerate(r.jpegs):
                    (local / f"c{ci:02d}_f{j}.jpg").write_bytes(data)
            print(
                f"[ab] {name} chunk={ci} frames={len(r.jpegs or [])} "
                f"dit={float(p.get('dit_denoise_s', 0)):.3f}s "
                f"kv_store={float(p.get('kv_store_s', 0)):.3f}s "
                f"dec={float(p.get('vae_decode_s', 0)):.3f}s "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )
    finally:
        session.close(timeout=30)
    dit = statistics.median([float(r.profile.get("dit_denoise_s", 0)) for r in chunk_results[2:]])
    kv = statistics.median([float(r.profile.get("kv_store_s", 0)) for r in chunk_results[2:]])
    print(f"[ab] {name}: steady median dit_denoise={dit:.3f}s kv_store={kv:.3f}s", flush=True)
    return chunk_results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--width", type=int, default=624)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--modes", default="baseline,approx")
    ap.add_argument("--save-dir", default="")
    args = ap.parse_args()
    out_root = Path(args.save_dir) if args.save_dir else None

    t0 = time.time()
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
    print(f"[ab] load_s={time.time() - t0:.1f}", flush=True)
    frames = make_frames(args.width, args.height)

    runs: dict[str, list] = {}
    for name in [m.strip() for m in args.modes.split(",") if m.strip()]:
        runs[name] = run_mode(runtime, name, args, frames, out_root)

    if "baseline" in runs and "approx" in runs:
        print("[ab] ---- frame comparison (approx vs baseline) ----", flush=True)
        all_psnr = []
        for ci, (rb, ra) in enumerate(zip(runs["baseline"], runs["approx"])):
            jb, ja = rb.jpegs or [], ra.jpegs or []
            if not jb or not ja:
                print(f"[ab] chunk {ci}: no jpegs (baseline={len(jb)} approx={len(ja)})")
                continue
            ps = []
            for fb, fa in zip(jb, ja):
                b, a = decode_jpeg(fb), decode_jpeg(fa)
                if a.shape != b.shape:
                    print(f"[ab] chunk {ci}: shape mismatch {a.shape} vs {b.shape}")
                    continue
                ps.append((psnr(a, b), float(np.mean(np.abs(a - b)))))
            if ps:
                mp = statistics.mean(p for p, _ in ps)
                md = statistics.mean(d for _, d in ps)
                all_psnr.append(mp)
                print(
                    f"[ab] chunk {ci:2d} frames={len(ps)} mean_psnr={mp:6.2f} dB "
                    f"min_psnr={min(p for p, _ in ps):6.2f} mean_abs={md:5.2f}",
                    flush=True,
                )
        if all_psnr:
            print(
                f"[ab] overall mean_psnr={statistics.mean(all_psnr):.2f} dB "
                f"min_chunk_psnr={min(all_psnr):.2f} dB",
                flush=True,
            )
    print("[ab] done", flush=True)


if __name__ == "__main__":
    main()
