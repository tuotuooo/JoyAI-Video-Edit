"""Correctness check: VAE CUDA-graph replay vs eager on identical inputs."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("JOYOMNI_SKIP_LOAD_WARMUP", "1")

import run_joyai  # noqa: E402

run_joyai.apply_compat_env()

import torch  # noqa: E402

from xvideo.serving.joyomni_streaming import (  # noqa: E402
    JoyOmniRuntime, StreamingSettings, _autocast_ctx, _run_vae_graph,
    _vae_compile_module,
)


def main() -> None:
    w, h = 576, 336
    t0 = time.time()
    runtime = JoyOmniRuntime.load(
        str(run_joyai.DIT_CKPT), vae_ckpt=str(run_joyai.VAE_CKPT),
        text_encoder_ckpt=str(run_joyai.TEXT_CKPT), device="cuda:0",
        vae_encode_device="cuda:0", vae_decode_device="cuda:0", vae_pseudo_device="cuda:0",
        warmup_height=h, warmup_width=w,
    )
    print(f"[vg] load_s={time.time() - t0:.1f}", flush=True)
    session = runtime.create_v2v_session(
        prompt="Keep the person and scene temporally consistent while applying the requested edit.",
        settings=StreamingSettings(height=h, width=w, num_inference_steps=3, max_temporal_ids=8),
    )
    torch.manual_seed(1234)
    torch.cuda.manual_seed(1234)
    dev = torch.device("cuda:0")
    enc_vae = session.pipeline.vae
    dec_vae = session.decode_vae
    ps_vae = session.pseudo_encode_vae
    lat_c = session.latent_channels
    lat_h, lat_w = session.latent_h, session.latent_w
    vc = _vae_compile_module()
    vc.maybe_setup_encode(enc_vae)
    vc.maybe_setup_encode(ps_vae)
    vc.maybe_setup_decode(dec_vae)

    def diff(name, a, b):
        af, bf = a.float(), b.float()
        d = (af - bf).abs()
        rel = float(d.max() / max(float(bf.abs().max()), 1e-6))
        print(f"[vg] {name}: shape={tuple(a.shape)} dtype={a.dtype} maxdiff={float(d.max()):.6g} "
              f"meandiff={float(d.mean()):.6g} relmax={rel:.6g}", flush=True)

    with torch.no_grad():
        # encode window t=9 (bfloat16 input, channels_last_3d)
        x9 = torch.randn(1, 3, 9, h, w, device=dev, dtype=session.target_dtype).to(memory_format=torch.channels_last_3d)
        x9 = vc.prep_input(x9)
        _ctx = lambda: _autocast_ctx("cuda", session.vae_dtype, session.vae_autocast_enabled)
        with _ctx():
            eager_h = enc_vae._encode(x9)
        def enc_fn(x):
            with _ctx():
                return enc_vae._encode(x)
        graph_h = _run_vae_graph(("test-enc", id(enc_vae), str(dev)), enc_fn, x9)
        diff("encode t=9", graph_h, eager_h)

        # decode t=2 (float32 input as in production)
        z2 = torch.randn(1, lat_c, 2, lat_h, lat_w, device=dev, dtype=torch.float32).to(memory_format=torch.channels_last_3d)
        z2 = vc.prep_input(z2)
        with _ctx():
            eager_px = dec_vae.decode(z2, return_dict=False)[0]
        def dec_fn(x):
            with _ctx():
                return dec_vae.decode(x, return_dict=False)[0]
        graph_px = _run_vae_graph(("test-dec", id(dec_vae), str(dev)), dec_fn, z2)
        diff("decode t=2", graph_px, eager_px)

        # pseudo encode t=1 (fp16 input)
        x1 = torch.randn(1, 3, 1, h, w, device=dev, dtype=session.vae_dtype).to(memory_format=torch.channels_last_3d)
        x1 = vc.prep_input(x1)
        with _ctx():
            eager_ph = ps_vae._encode(x1)
        def ps_fn(x):
            with _ctx():
                return ps_vae._encode(x)
        graph_ph = _run_vae_graph(("test-ps", id(ps_vae), str(dev)), ps_fn, x1)
        diff("pseudo encode t=1", graph_ph, eager_ph)

    session.close(timeout=30)
    print("[vg] done", flush=True)


if __name__ == "__main__":
    main()
