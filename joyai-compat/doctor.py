"""JoyAI compatibility-layer doctor.

Checks the local runtime, the pure-PyTorch operator shim, JoyAI imports and
checkpoint presence. Does not download anything.
"""

from __future__ import annotations

import importlib
import os
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
SHIM = HERE / "shim"
DEPLOY = WORKSPACE / "joyai-research" / "repo" / "deploy"
CKPT = DEPLOY / "deps" / "checkpoints"

sys.path.insert(0, str(SHIM))
sys.path.insert(0, str(DEPLOY))


def section(title: str) -> None:
    print(f"\n== {title} ==")


def check_import(name: str) -> str:
    try:
        mod = importlib.import_module(name)
    except Exception as exc:
        return f"MISSING ({type(exc).__name__}: {exc})"
    ver = getattr(mod, "__version__", "")
    return f"OK {ver}".rstrip()


def check_file(path: Path, label: str) -> None:
    if path.is_file():
        mb = path.stat().st_size / (1024 * 1024)
        print(f"  {label}: OK ({mb:.1f} MB) {path}")
    else:
        print(f"  {label}: MISSING {path}")


def main() -> None:
    print("JoyAI compatibility doctor")
    print(f"  Python: {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    print(f"  Shim:   {SHIM}")
    print(f"  Deploy: {DEPLOY}")

    section("runtime")
    try:
        torch = importlib.import_module("torch")
        print(f"  torch: {torch.__version__} | cuda build: {torch.version.cuda}")
        print(f"  cuda available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  device: {torch.cuda.get_device_name(0)}")
            cc = torch.cuda.get_device_capability(0)
            print(f"  compute capability: sm_{cc[0]}{cc[1]}")
    except Exception as exc:
        print(f"  torch: MISSING ({exc})")

    section("operator shim")
    try:
        jo = importlib.import_module("joyomni_ops")
        print(f"  joyomni_ops shim: OK from {jo.__file__}")
        print(f"  has_fp8: {jo.has_fp8()}")
        if "torch" in sys.modules:
            t = sys.modules["torch"]
            x = t.randn(8, 16, dtype=t.float32)
            w = t.randn(16, dtype=t.float32)
            y = jo.rmsnorm(x, w, 1e-6)
            print(f"  rmsnorm self-test: OK shape={tuple(y.shape)}")
    except Exception as exc:
        print(f"  joyomni_ops shim: FAIL ({exc})")

    section("python dependencies")
    for name in (
        "numpy", "PIL", "cv2", "fastapi", "uvicorn", "uvloop", "httpx",
        "websockets", "transformers", "diffusers", "peft", "accelerate",
        "einops", "av", "imageio_ffmpeg", "loguru", "spandrel",
    ):
        print(f"  {name:18s}: {check_import(name)}")

    section("joyai modules")
    for name in (
        "xvideo.config",
        "xvideo.models.pipeline",
        "xvideo.models.dit.dit",
        "xvideo.serving.pe",
        "xvideo.serving.reference_images",
        "xvideo.serving.joyomni_streaming",
    ):
        print(f"  {name:42s}: {check_import(name)}")

    section("checkpoints")
    check_file(CKPT / "JoyAI-Video-Edit" / "dit" / "joyai_video_edit_dit_1101_face++.pth", "DiT")
    check_file(CKPT / "JoyAI-Video-Edit" / "vae" / "diffusion_pytorch_model.safetensors", "VAE")
    mimo = CKPT / "MiMo-VL-7B-RL-2508"
    print(f"  MiMo-VL dir: {'OK' if mimo.is_dir() else 'MISSING'} {mimo}")
    check_file(CKPT / "face_detection_yunet_2023mar.onnx", "YuNet (required by face gate / ROI)")
    check_file(CKPT / "sr" / "4x-UltraSharp.pth", "SR 4x-UltraSharp (optional, offline HD export)")
    check_file(CKPT / "sr" / "GFPGANv1.4.pth", "GFPGANv1.4 face restoration (optional, offline HD export)")

    section("environment for compatibility mode")
    for key in (
        "JOYOMNI_FP8_IMG", "JOYOMNI_FP8_TXT", "JOYOMNI_FA4_ATTN",
        "JOYOMNI_SAGE_ATTN",         "JOYOMNI_CUDA_GRAPH", "JOYOMNI_PE_BACKEND",
        "JOYOMNI_DEVICE", "JOYOMNI_SR_MODE", "JOYOMNI_FACE_RESTORE",
        "JOYOMNI_HI_REF", "JOYOMNI_HI_REF_STRENGTH",
    ):
        print(f"  {key}={os.environ.get(key, '<unset>')}")

    section("verdict")
    required = [
        ("CUDA torch", "torch" in sys.modules and getattr(sys.modules["torch"], "cuda", None) is not None
         and sys.modules["torch"].cuda.is_available()),
        ("DiT ckpt", (CKPT / "JoyAI-Video-Edit" / "dit" / "joyai_video_edit_dit_1101_face++.pth").is_file()),
        ("VAE ckpt", (CKPT / "JoyAI-Video-Edit" / "vae" / "diffusion_pytorch_model.safetensors").is_file()),
        ("MiMo ckpt", mimo.is_dir()),
        ("YuNet onnx", (CKPT / "face_detection_yunet_2023mar.onnx").is_file()),
        ("operator shim", "joyomni_ops" in sys.modules),
        ("xvideo modules", "xvideo.serving.joyomni_streaming" in sys.modules),
    ]
    missing = [name for name, ok in required if not ok]
    if missing:
        print("  NOT READY — missing: " + ", ".join(missing))
        print("  Fix: use ComfyUI ARM64 embedded Python, then run joyai-compat/download_weights.py")
    else:
        print("  READY — all runtime prerequisites present; start via joyai-compat/run_joyai.py")
    print("  Note: Qwen3.6-27B is only needed when use_pe=true (JOYOMNI_PE_BACKEND=qwen).")


if __name__ == "__main__":
    main()
