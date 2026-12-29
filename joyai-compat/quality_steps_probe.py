"""Replay a recorded file-source edit and inspect the downloaded MP4 quality.

File-source sessions return numpy frames (no live websocket preview) and write
them to recordings/<rec>/output_0000.mp4, so this probe finalizes the recording
and decodes a stable frame from the actual deliverable.

Usage:
  python quality_steps_probe.py --rec recordings/<id> --steps 2,4 --frames 25
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import time
from pathlib import Path

import av
import websockets
from PIL import Image


def make_ref_crop(ref_path: Path, out_path: Path) -> Path:
    """Crop the poster down to the depicted person (head + torso) using YuNet."""
    import cv2
    import numpy as np

    onnx = Path(
        "../joyai-research/repo/deploy/deps/checkpoints/"
        "face_detection_yunet_2023mar.onnx"
    )
    img = Image.open(ref_path).convert("RGB")
    w, h = img.size
    crop = None
    if onnx.is_file():
        det = cv2.FaceDetectorYN.create(str(onnx), "", (w, h), score_threshold=0.3)
        _, faces = det.detect(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        if faces is not None and len(faces):
            f = max(faces, key=lambda r: r[2] * r[3])
            x, y, fw, fh = [float(v) for v in f[:4]]
            cx, cy = x + fw / 2, y + fh / 2
            # Head + shoulders + torso; keep original aspect ratio of the crop.
            cw, ch = min(w, fw * 4.2), min(h, fh * 5.6)
            x0, y0 = int(max(0, cx - cw / 2)), int(max(0, cy - ch * 0.42))
            x1, y1 = int(min(w, x0 + cw)), int(min(h, y0 + ch))
            crop = img.crop((x0, y0, x1, y1))
    if crop is None:
        # Poster fallback: safest central-person window.
        crop = img.crop((int(w * 0.12), int(h * 0.20), int(w * 0.90), int(h * 0.72)))
    crop.save(out_path)
    print(f"  ref crop {img.size} -> {crop.size}", flush=True)
    return out_path


async def run_one(
    rec: Path,
    steps: int,
    nframes: int,
    out_dir: Path,
    ref_override: Path | None = None,
    tag: str = "",
    width: int = 624,
    height: int = 360,
    upq: int = 95,
    out_dir_override: Path | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    input_mp4 = rec / "input_0000.mp4"
    ref_png = ref_override or (rec / "ref.png")
    prompt = json.loads((rec / "prompts.json").read_text(encoding="utf-8"))["raw_prompt"].strip()
    ref_b64 = "data:image/png;base64," + base64.b64encode(ref_png.read_bytes()).decode() if ref_png.is_file() else None

    frames: list[bytes] = []
    with av.open(str(input_mp4)) as cont:
        for fi, frame in enumerate(cont.decode(video=0)):
            if fi >= nframes:
                break
            img = frame.to_image().convert("RGB")
            if img.size != (width, height):
                img = img.resize((width, height), Image.Resampling.BICUBIC)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=upq)
            frames.append(buf.getvalue())

    sid = f"qprobe{tag}-s{steps}-{int(time.time())}"
    state = {"started": False, "chunks": 0, "finalized": None, "error": None}

    async with websockets.connect("ws://127.0.0.1:8081/ws", max_size=None) as ws:
        start = {
            "type": "start",
            "session_id": sid,
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_inference_steps": steps,
            "use_pe": False,
            "detection_mode": "off",
            "seed": 42,
            "output_quality": 95,
            "fps": 24,
            "output_codec": "mjpeg",
            "input_codec": "mjpeg",
            "source": "file",
            "max_temporal_ids": 8,
        }
        if ref_b64:
            start["ref_image"] = ref_b64
        await ws.send(json.dumps(start))

        async def recv_loop() -> None:
            while True:
                msg = await asyncio.wait_for(ws.recv(), 180)
                if isinstance(msg, bytes):
                    continue
                data = json.loads(msg)
                t = data.get("type")
                if t == "started":
                    state["started"] = True
                elif t == "chunk_done":
                    state["chunks"] += 1
                    print(f"  {tag} steps={steps} chunk_done={state['chunks']}", flush=True)
                    if state["chunks"] >= 3:
                        await ws.send(json.dumps({"session_id": sid, "type": "finalize_recording"}))
                elif t == "recording_finalized":
                    state["finalized"] = data
                    print(f"  {tag} steps={steps} finalized={data.get('ok')} rec={data.get('rec')}", flush=True)
                    return
                elif t == "error":
                    state["error"] = data.get("message")
                    print("  ERROR", data.get("message"), flush=True)
                    return

        rtask = asyncio.create_task(recv_loop())
        while not state["started"] and state["error"] is None:
            await asyncio.sleep(0.05)
        if state["error"]:
            return
        for i, jpg in enumerate(frames, 1):
            await ws.send(json.dumps({"session_id": sid, "type": "frame_meta", "seq": i, "t_capture_ms": time.time() * 1000}))
            await ws.send(jpg)
            await asyncio.sleep(0.02)
        try:
            await asyncio.wait_for(rtask, 240)
        except asyncio.TimeoutError:
            pass

    fin = state["finalized"]
    if not fin or not fin.get("ok"):
        print("  no recording finalized", flush=True)
        return
    mp4 = Path("recordings") / fin["rec"] / "output_0000.mp4"
    if not mp4.is_file():
        print("  missing", mp4, flush=True)
        return
    with av.open(str(mp4)) as cont:
        for fi, frame in enumerate(cont.decode(video=0)):
            if fi == 8:
                img = frame.to_image()
                dst = out_dir / f"out{tag}_s{steps}_{width}x{height}.png"
                img.save(dst)
                print("  SAVED", dst, img.size, flush=True)
                break


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rec", required=True, type=Path)
    p.add_argument("--steps", default="2,4")
    p.add_argument("--frames", type=int, default=25)
    p.add_argument("--ref-crop", action="store_true")
    p.add_argument("--ref-file", type=Path)
    p.add_argument("--tag", default="")
    p.add_argument("--width", type=int, default=624)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--upq", type=int, default=95, help="uplink JPEG quality (4:2:0)")
    p.add_argument("--out", type=Path, default=None, help="output directory")
    args = p.parse_args()
    ref_override = args.ref_file
    if args.ref_crop and ref_override is None:
        ref_override = make_ref_crop(args.rec / "ref.png", Path("qprobe_ref_cropped.png"))
    for s in [int(x) for x in args.steps.split(",")]:
        tag = args.tag
        asyncio.run(run_one(
            args.rec, s, args.frames, args.out or Path(f"qprobe{tag}"),
            ref_override=ref_override, tag=tag, width=args.width, height=args.height,
            upq=args.upq,
        ))


if __name__ == "__main__":
    main()
