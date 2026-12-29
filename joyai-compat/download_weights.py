"""Download JoyAI runtime weights through hf-mirror.com.

Run with the ComfyUI ARM64 embedded Python, with proxy env vars cleared:
  env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy python download_weights.py

Options:
  --skip-qwen   Omit the ~20 GB Qwen3.6 prompt-enhancement checkpoint (safe when
                the service is used with use_pe=false / JOYOMNI_PE_BACKEND=none,
                which is the default maxmax profile).

YuNet face detector (face_detection_yunet_2023mar.onnx, 232 KB) is committed in
this repository and does not need downloading.

The offline HD super-resolution model (4x-UltraSharp.pth, 67 MB) is fetched
from lokCX/4x-Ultrasharp into deps/checkpoints/sr/; if it is missing the
service simply falls back to the bicubic 1248x720 offline path.

No global proxy or Clash changes are made.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ["HF_ENDPOINT"] = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_HUB_DISABLE_XET"] = "1"

from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
CKPT = WORKSPACE / "joyai-research" / "repo" / "deploy" / "deps" / "checkpoints"
JOY_DIR = CKPT / "JoyAI-Video-Edit"
MIMO_DIR = CKPT / "MiMo-VL-7B-RL-2508"
QWEN_DIR = CKPT / "Qwen3.6-27B-GPTQ-Int4-FOEM"

DIT_FILE = "dit/joyai_video_edit_dit_1101_face++.pth"
QWEN_REVISION = "bcfe8a7ec20eec6ce67ded4669819ae77e73af3a"

# Minimum plausible sizes (GiB) used to catch truncated / interrupted downloads.
MIN_DIT_GIB = 25.0
MIN_VAE_GIB = 1.0
MIN_MIMO_GIB = 10.0
MIN_QWEN_GIB = 10.0


def log(message: str) -> None:
    print(f"[weights] {message}", flush=True)


def dir_gib(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / 2**30
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 2**30


def verify(label: str, path: Path, minimum_gib: float) -> None:
    if not path.exists():
        raise RuntimeError(f"{label} missing: {path}")
    size = dir_gib(path)
    if size < minimum_gib:
        raise RuntimeError(
            f"{label} looks incomplete ({size:.2f} GiB < {minimum_gib:.2f} GiB): {path}. "
            "Re-run to resume the download."
        )
    log(f"  verified {label}: {size:.2f} GiB")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skip-qwen", action="store_true", help="skip ~20 GB prompt-enhancement weights")
    args = p.parse_args()

    CKPT.mkdir(parents=True, exist_ok=True)
    JOY_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    log("1/4 DiT 1.1 face++ (~32.5 GB)")
    dit = hf_hub_download(
        repo_id="jdopensource/JoyAI-Video-Edit",
        filename=DIT_FILE,
        local_dir=str(JOY_DIR),
    )
    log(f"DiT ok: {dit}")

    log("2/4 VAE (~1.5 GB)")
    vae = snapshot_download(
        repo_id="jdopensource/JoyAI-Video-Edit",
        allow_patterns=["vae/*"],
        local_dir=str(JOY_DIR),
        max_workers=8,
    )
    log(f"VAE ok: {vae}")

    log("3/4 MiMo-VL-7B text encoder (~15 GB)")
    mimo = snapshot_download(
        repo_id="XiaomiMiMo/MiMo-VL-7B-RL-2508",
        local_dir=str(MIMO_DIR),
        max_workers=8,
    )
    log(f"MiMo ok: {mimo}")

    if args.skip_qwen:
        log("4/5 Qwen3.6-27B INT4 skipped (--skip-qwen; only needed for use_pe=true)")
    else:
        log("4/5 Qwen3.6-27B INT4 prompt enhancement (~20 GB)")
        qwen = snapshot_download(
            repo_id="btbtyler09/Qwen3.6-27B-GPTQ-4bit",
            revision=QWEN_REVISION,
            local_dir=str(QWEN_DIR),
            max_workers=8,
        )
        log(f"Qwen ok: {qwen}")

    log("5/5 offline HD super-resolution (4x-UltraSharp ~67 MB) + face restoration (GFPGANv1.4 ~332 MB)")
    sr_path = hf_hub_download(
        repo_id="lokCX/4x-Ultrasharp",
        filename="4x-UltraSharp.pth",
        local_dir=str(CKPT / "sr"),
    )
    log(f"SR ok: {sr_path}")
    gfp_path = hf_hub_download(
        repo_id="th3w33knd/GFPGANv1.4",
        filename="GFPGANv1.4.pth",
        local_dir=str(CKPT / "sr"),
    )
    log(f"GFPGAN ok: {gfp_path}")

    log("checking sizes")
    verify("DiT", Path(dit), MIN_DIT_GIB)
    verify("VAE", JOY_DIR / "vae", MIN_VAE_GIB)
    verify("MiMo", MIMO_DIR, MIN_MIMO_GIB)
    if not args.skip_qwen:
        verify("Qwen", QWEN_DIR, MIN_QWEN_GIB)
    for name, path, min_mb in (
        ("4x-UltraSharp", CKPT / "sr" / "4x-UltraSharp.pth", 60),
        ("GFPGANv1.4", CKPT / "sr" / "GFPGANv1.4.pth", 320),
    ):
        if not path.is_file():
            raise RuntimeError(f"{name} weights missing: {path}")
        if path.stat().st_size < min_mb * 1024 * 1024:
            raise RuntimeError(f"{name} weights look incomplete ({path.stat().st_size} B): {path}")
        log(f"  {name}: {path.stat().st_size / 1e6:.1f} MB")
    yunet = CKPT / "face_detection_yunet_2023mar.onnx"
    log(f"  YuNet onnx: {'OK' if yunet.is_file() else 'MISSING (must be committed in repo)'} {yunet}")
    log(f"all weights ready in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[weights] FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
