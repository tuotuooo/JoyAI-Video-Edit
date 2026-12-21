"""Download JoyAI runtime weights through hf-mirror.com.

Run with the ComfyUI ARM64 embedded Python, with proxy env vars cleared:
  env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy python download_weights.py

No global proxy or Clash changes are made.
"""

from __future__ import annotations

import os
import sys

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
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


def log(message: str) -> None:
    print(f"[weights] {message}", flush=True)


def main() -> None:
    CKPT.mkdir(parents=True, exist_ok=True)
    JOY_DIR.mkdir(parents=True, exist_ok=True)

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

    log("4/4 Qwen3.6-27B INT4 prompt enhancement (~20 GB)")
    qwen = snapshot_download(
        repo_id="btbtyler09/Qwen3.6-27B-GPTQ-4bit",
        revision=QWEN_REVISION,
        local_dir=str(QWEN_DIR),
        max_workers=8,
    )
    log(f"Qwen ok: {qwen}")

    log("all weights downloaded")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[weights] FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
