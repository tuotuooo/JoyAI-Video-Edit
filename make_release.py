"""Build a clean, self-contained JoyAI-Video-Edit release archive.

Includes all git-tracked sources/docs, the desktop launcher exe, gradient logo,
key A/B evidence images and a MANIFEST with commit hash + SHA256.
Excludes model weights, recordings, probe scratch and logs.
"""
from __future__ import annotations

import hashlib
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
EXE = Path(r"C:\Users\asus\Desktop\JoyAI-Video-Edit.exe")
NAME = "JoyAI-Video-Edit-v1.1-maxmax"
EVIDENCE = [
    "joyai-compat/qprobe_bounded_usm_ab.png",
    "joyai-compat/static_hifi_ab.png",
    "joyai-compat/frame_cache_ab.png",
    "joyai-compat/hq_ab/face_restore/before_after_face.png",
    "joyai-compat/hq_ab/hi_ref_e2e/before_after_half.png",
    "joyai-compat/hq_ab/hi_ref/before_after_half.png",
]


def main() -> None:
    DIST.mkdir(exist_ok=True)
    # Exclude release binaries (zip-in-zip recursion) and workspace-private .workbuddy data.
    tracked = [
        p for p in subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
        if p and not p.startswith(("releases/", ".workbuddy/"))
    ]
    extra = []
    if EXE.is_file():
        extra.append((EXE, "dist/JoyAI-Video-Edit.exe"))
    for rel in EVIDENCE:
        p = ROOT / rel
        if p.is_file():
            extra.append((p, rel))

    out = DIST / f"{NAME}.zip"
    files: list[tuple[Path, str]] = [(ROOT / r, r) for r in tracked if (ROOT / r).is_file()] + extra
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, rel in files:
            zf.write(src, f"{NAME}/{rel}")
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
        manifest = (
            f"JoyAI-Video-Edit release {NAME}\n"
            f"built_at: {datetime.now().isoformat(timespec='seconds')}\n"
            f"git_commit: {commit}\n"
            f"files: {len(files)}\n"
            f"weights: NOT included; run joyai-compat/download_weights.py (hf-mirror)\n"
            f"start: double-click dist/JoyAI-Video-Edit.exe or run joyai-compat/run_joyai.py\n"
            f"docs: RELEASE_NOTES.md, ENVIRONMENT.md, PITFALLS.md, joyai-compat/README.md\n"
        )
        zf.writestr(f"{NAME}/MANIFEST.txt", manifest)

    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print("ZIP", out, f"{out.stat().st_size/1e6:.2f} MB", f"files={len(files)}")
    print("SHA256", sha)
    print("COMMIT", commit)


if __name__ == "__main__":
    main()
