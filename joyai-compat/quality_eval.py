"""Quality + speed evaluation across working points / approximations.

Loads the runtime once, runs deterministic same-seed streaming sessions for a
list of configs (resolution, steps, prompt cap, KV-store approx, static text),
saves every output JPEG frame and compares each candidate against a reference
config (resizing when resolutions differ): PSNR / mean abs diff / sharpness.

Config keys: name, w, h, steps, prompt_tokens, approx, approx1, static_text

Optional realistic RV2V mode (closer to how the UI is used):
  --ref-ip <name>    reference image id under deploy/rv2v_reference/ip (or path)
  --source-ip <name> build moving 624x360 source frames from an image (or path)
  --prompt <text>    prompt sent to the session
"""

from __future__ import annotations

import argparse
import io
import json
import math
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

PROMPT = "Keep the person and scene temporally consistent while applying the requested edit."


def make_frames(width: int, height: int, count: int = 120) -> list[Image.Image]:
    """Deterministic camera-like smooth frames (gradient + moving shapes)."""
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


def sharpness(arr: np.ndarray) -> float:
    g = arr.mean(axis=2)
    gx = np.abs(np.diff(g, axis=1)).mean()
    gy = np.abs(np.diff(g, axis=0)).mean()
    return float((gx + gy) / 2.0)


def make_motion_frames(image_path: Path, width: int = 624, height: int = 360, count: int = 120) -> list[Image.Image]:
    """Deterministic camera-like pan/zoom over a still image (natural content)."""
    src = Image.open(image_path).convert("RGB")
    frames: list[Image.Image] = []
    # work at 2x target so that zoom >= 1.0 always has pixels to crop from
    big = src.resize((width * 2, int(round(src.height * (width * 2) / src.width))), Image.LANCZOS)
    bw, bh = big.size
    for i in range(count):
        t = i * 0.15
        zoom = 1.55 - 0.35 * (0.5 + 0.5 * math.sin(t * 0.6))
        cw = int(width * zoom)
        ch = int(height * zoom)
        cw = min(cw, bw)
        ch = min(ch, bh)
        cx = (bw - cw) * (0.5 + 0.25 * math.sin(t * 0.9))
        cy = (bh - ch) * (0.5 + 0.25 * math.cos(t * 0.7))
        box = (int(cx), int(cy), int(cx) + cw, int(cy) + ch)
        f = big.crop(box).resize((width, height), Image.LANCZOS)
        frames.append(f)
    return frames


def resolve_ref(str_value: str) -> Path:
    p = Path(str_value)
    if p.is_file():
        return p
    return HERE.parent / "joyai-research" / "repo" / "deploy" / "rv2v_reference" / "ip" / f"{str_value}.png"


def run_config(runtime, cfg: dict, src_frames: list[Image.Image], out_root: Path,
               *, ref_image: Image.Image | None = None, prompt: str = PROMPT) -> dict:
    os.environ["JOYOMNI_KVSTORE_APPROX"] = str(int(cfg.get("approx", 0)))
    os.environ["JOYOMNI_KVSTORE_APPROX_1STEP"] = str(int(cfg.get("approx1", 0)))
    os.environ["JOYOMNI_PROMPT_MAX_TOKENS"] = str(int(cfg.get("prompt_tokens", 0)))
    os.environ["JOYOMNI_STATIC_TEXT"] = str(int(cfg.get("static_text", 0)))
    os.environ["JOYOMNI_STATIC_TEXT_MODE"] = str(cfg.get("static_mode", "zero"))
    runtime.output_quality = int(cfg.get("output_quality", 60))
    runtime.lossless_output = bool(cfg.get("lossless", 0))
    w, h, steps = int(cfg["w"]), int(cfg["h"]), int(cfg["steps"])
    chunks = int(cfg.get("chunks", 8))
    name = cfg["name"]
    frames = src_frames if (w, h) == (src_frames[0].width, src_frames[0].height) else [
        f.resize((w, h), Image.LANCZOS) for f in src_frames
    ]
    settings = StreamingSettings(height=h, width=w, num_inference_steps=steps, seed=42,
                                 max_temporal_ids=8, profile_timings=True)
    t0 = time.time()
    session = runtime.create_v2v_session(prompt=prompt, settings=settings, ref_image=ref_image)
    # VAE latent sampling uses the global RNG -> pin it so configs are comparable
    torch.manual_seed(1234)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1234)
    local = out_root / name
    local.mkdir(parents=True, exist_ok=True)
    profile_rows = []
    next_frame = 0

    def push(n: int) -> None:
        nonlocal next_frame
        for _ in range(n):
            session.push_frame(frames[next_frame % len(frames)],
                               frame_meta={"seq": next_frame + 1}, drain_results=False)
            next_frame += 1

    def wait_result(timeout: float = 180.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = session.wait_async_result(timeout=2.0)
            if r is not None:
                return r
        return None

    txt_len = -1
    try:
        push(1)
        for ci in range(chunks):
            if ci > 0:
                push(int(getattr(session, "ffactor_t", 8)))
            r = wait_result()
            if r is None:
                print(f"[qe] {name}: timeout at chunk {ci}", flush=True)
                break
            if txt_len < 0 and getattr(session, "streaming_cond_embeds", None) is not None:
                txt_len = int(session.streaming_cond_embeds.shape[1])
            for j, data in enumerate(r.jpegs or []):
                if isinstance(data, np.ndarray):
                    Image.fromarray(data).save(local / f"c{ci:02d}_f{j}.png")
                else:
                    (local / f"c{ci:02d}_f{j}.jpg").write_bytes(data)
            profile_rows.append(r.profile)
            print(f"[qe] {name} chunk={ci} frames={len(r.jpegs or [])} "
                  f"dit={float(r.profile.get('dit_denoise_s', 0)):.3f} "
                  f"dec={float(r.profile.get('vae_decode_s', 0)):.3f} "
                  f"enc={float(r.profile.get('vae_encode_s', 0)):.3f} "
                  f"elapsed={time.time() - t0:.1f}s", flush=True)
    finally:
        session.close(timeout=30)
    steady = profile_rows[2:] or profile_rows
    dit = statistics.median([float(p.get("dit_denoise_s", 0)) + float(p.get("kv_store_s", 0)) for p in steady])
    dec = statistics.median([float(p.get("vae_decode_s", 0)) for p in steady])
    print(f"[qe] {name}: done chunks={len(profile_rows)} txt_len={txt_len} "
          f"dit={dit:.3f}s dec={dec:.3f}s init={time.time() - t0 - sum(1 for _ in profile_rows):.0f}s", flush=True)
    return {"name": name, "w": w, "h": h, "steps": steps, "txt_len": txt_len,
            "output_quality": int(cfg.get("output_quality", 60)),
            "prompt_tokens": cfg.get("prompt_tokens", 0), "approx": cfg.get("approx", 0),
            "approx1": cfg.get("approx1", 0), "static_text": cfg.get("static_text", 0),
            "dit_s": round(dit, 3), "dec_s": round(dec, 3)}


def load_frames(out_root: Path, name: str) -> list[tuple[int, int, np.ndarray]]:
    d = out_root / name
    files = sorted(d.glob("c*_f*.jpg"))
    out = []
    for fp in files:
        ci = int(fp.name[1:3])
        arr = decode_jpeg(fp.read_bytes())
        out.append((ci, int(fp.name[5]), arr))
    return out


def compare(out_root: Path, ref_name: str, names: list[str], ref_w: int, ref_h: int) -> None:
    ref = load_frames(out_root, ref_name)
    if not ref:
        return
    ref_by = {(ci, fi): arr for ci, fi, arr in ref}
    print(f"[qe] sharpness ref {ref_name}: {statistics.mean(sharpness(a) for _, _, a in ref):.2f}", flush=True)
    for name in names:
        if name == ref_name:
            continue
        cand = load_frames(out_root, name)
        if not cand:
            continue
        ps, md, sh = [], [], []
        for ci, fi, arr in cand:
            r = ref_by.get((ci, fi))
            if r is None:
                continue
            c = arr
            if c.shape != r.shape:
                c = np.asarray(Image.fromarray(c.astype(np.uint8)).resize((r.shape[1], r.shape[0]), Image.BICUBIC), dtype=np.float32)
            ps.append(psnr(c, r))
            md.append(float(np.mean(np.abs(c - r))))
            sh.append(sharpness(arr))
        if ps:
            print(f"[qe] {name} vs {ref_name}: n={len(ps)} mean_psnr={statistics.mean(ps):.2f}dB "
                  f"min_psnr={min(ps):.2f}dB mean_abs={statistics.mean(md):.2f} "
                  f"sharpness={statistics.mean(sh):.2f} (ref {statistics.mean(sharpness(a) for _, _, a in ref):.2f})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True)
    ap.add_argument("--out", default=str(HERE / "qe_out"))
    ap.add_argument("--ref", default="")
    ap.add_argument("--no-run", action="store_true")
    ap.add_argument("--ref-ip", default="", help="reference image id/path for RV2V sessions")
    ap.add_argument("--source-ip", default="", help="build moving source frames from this image id/path")
    ap.add_argument("--prompt", default=PROMPT)
    args = ap.parse_args()
    configs = json.loads(args.configs)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.no_run:
        ref_name = args.ref or configs[0]["name"]
        ref_w = int(configs[0].get("w", 624))
        ref_h = int(configs[0].get("h", 360))
        names = [c["name"] for c in configs]
        compare(out_root, ref_name, names, ref_w, ref_h)
        return

    t0 = time.time()
    runtime = JoyOmniRuntime.load(
        str(run_joyai.DIT_CKPT), vae_ckpt=str(run_joyai.VAE_CKPT),
        text_encoder_ckpt=str(run_joyai.TEXT_CKPT), device="cuda:0",
        vae_encode_device="cuda:0", vae_decode_device="cuda:0", vae_pseudo_device="cuda:0",
        warmup_height=int(configs[0]["h"]), warmup_width=int(configs[0]["w"]),
    )
    print(f"[qe] load_s={time.time() - t0:.1f}", flush=True)
    ref_image = Image.open(resolve_ref(args.ref_ip)).convert("RGB") if args.ref_ip else None
    if args.source_ip:
        src_frames = make_motion_frames(resolve_ref(args.source_ip))
    else:
        src_frames = make_frames(624, 360)
    summary = []
    for cfg in configs:
        try:
            summary.append(run_config(runtime, cfg, src_frames, out_root,
                                      ref_image=ref_image, prompt=args.prompt))
        except BaseException as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"[qe] FAILED {cfg}: {exc!r}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("[qe] SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    ref_name = args.ref or configs[0]["name"]
    compare(out_root, ref_name, [c["name"] for c in configs], int(configs[0]["w"]), int(configs[0]["h"]))
    print("[qe] done", flush=True)


if __name__ == "__main__":
    main()
