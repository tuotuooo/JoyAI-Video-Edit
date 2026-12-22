"""Micro-benchmark: eager vs CUDA-graph-captured VAE encode/decode/pseudo calls.

Tests whether capturing the per-chunk causal VAE calls (fixed input shapes) in
CUDA graphs removes enough launch overhead to matter for the streaming budget.
"""

from __future__ import annotations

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

import torch  # noqa: E402

from xvideo.serving.joyomni_streaming import JoyOmniRuntime  # noqa: E402


def _time(fn, iters: int = 20, warm: int = 5) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def _capture(fn, *inputs):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn(*inputs)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        out = fn(*inputs)
    torch.cuda.synchronize()
    return g, out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=288)
    ap.add_argument("--height", type=int, default=168)
    args = ap.parse_args()
    w, h = args.width, args.height
    t0 = time.time()
    runtime = JoyOmniRuntime.load(
        str(run_joyai.DIT_CKPT), vae_ckpt=str(run_joyai.VAE_CKPT),
        text_encoder_ckpt=str(run_joyai.TEXT_CKPT), device="cuda:0",
        vae_encode_device="cuda:0", vae_decode_device="cuda:0", vae_pseudo_device="cuda:0",
        warmup_height=h, warmup_width=w,
    )
    print(f"[bench_vae] load_s={time.time() - t0:.1f}", flush=True)

    dec_vae = runtime.decode_vae
    enc_vae = runtime.pipeline.vae
    ps_vae = runtime.pseudo_encode_vae
    lat_c = int(getattr(dec_vae, "latent_channels", 0))
    lat_h, lat_w = h // 24, w // 24
    print(f"[bench_vae] latent_channels={lat_c} lat=({lat_h},{lat_w}) "
          f"dec_dtype={next(dec_vae.parameters()).dtype}", flush=True)
    dtype = next(dec_vae.parameters()).dtype
    dev = torch.device("cuda:0")

    def run_dec(z):
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=dtype != torch.float32):
            return dec_vae.decode(z, return_dict=False)[0]

    def run_enc(x):
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=dtype != torch.float32):
            return enc_vae.encode(x).latent_dist.mode()

    def run_ps(x):
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=dtype != torch.float32):
            return ps_vae.encode(x).latent_dist.sample()

    with torch.no_grad():
        for t_dec in (1, 2):
            z = torch.randn(1, lat_c, t_dec, lat_h, lat_w, device=dev, dtype=torch.float32).to(memory_format=torch.channels_last_3d).to(dtype)
            eager = _time(lambda: run_dec(z))
            zs = z.clone()
            try:
                g, out = _capture(run_dec, zs)
                ref = run_dec(z)
                g.replay()
                d1 = (out.float() - ref.float()).abs()
                g.replay()
                d2 = (out.float() - ref.float()).abs()
                ok = bool(d1.max().item() < 5e-2)
                graph_t = _time(lambda: g.replay())
                print(f"[bench_vae] decode t={t_dec}: eager={eager * 1e3:.1f}ms graph={graph_t * 1e3:.1f}ms "
                      f"match={ok} maxdiff={d1.max().item():.4f} meandiff={d1.mean().item():.5f} "
                      f"replay2_maxdiff={d2.max().item():.4f} ref_absmax={ref.abs().max().item():.2f} "
                      f"out={tuple(out.shape)}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[bench_vae] decode t={t_dec} capture FAILED: {exc!r}", flush=True)

        x9 = torch.randn(1, 3, 9, h, w, device=dev, dtype=dtype).to(memory_format=torch.channels_last_3d)
        eager = _time(lambda: run_enc(x9))
        xs = x9.clone()
        try:
            g, out = _capture(run_enc, xs)
            ref = run_enc(x9)
            g.replay()
            d1 = (out.float() - ref.float()).abs()
            ok = bool(d1.max().item() < 5e-2)
            graph_t = _time(lambda: g.replay())
            print(f"[bench_vae] encode t=9: eager={eager * 1e3:.1f}ms graph={graph_t * 1e3:.1f}ms "
                  f"match={ok} maxdiff={d1.max().item():.4f} meandiff={d1.mean().item():.5f} "
                  f"out={tuple(out.shape)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[bench_vae] encode t=9 capture FAILED: {exc!r}", flush=True)

        x1 = torch.randn(1, 3, 1, h, w, device=dev, dtype=dtype).to(memory_format=torch.channels_last_3d)
        eager = _time(lambda: run_ps(x1))
        xs = x1.clone()
        try:
            g, out = _capture(run_ps, xs)
            graph_t = _time(lambda: g.replay())
            print(f"[bench_vae] pseudo t=1: eager={eager * 1e3:.1f}ms graph={graph_t * 1e3:.1f}ms "
                  f"out={tuple(out.shape)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[bench_vae] pseudo t=1 capture FAILED: {exc!r}", flush=True)
    print("[bench_vae] done", flush=True)


if __name__ == "__main__":
    main()
