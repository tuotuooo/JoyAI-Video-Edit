"""Smoke-test the running JoyAI server's RV2V path with a reference image.

Connects to ws://127.0.0.1:8081/ws, sends a 'start' payload with a built-in
reference image (same data URL the UI injects when a preset card is clicked),
then streams a few JPEG frames and reports whether edited frames come back.

Usage: python smoke_ws.py [--ref a415345b-7761-5c1c-bf6b-d9e6a362141c] [--port 8081]
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

WORKSPACE = Path(__file__).resolve().parent.parent
REF_DIR = WORKSPACE / "joyai-research" / "repo" / "deploy" / "rv2v_reference" / "ip"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="a415345b-7761-5c1c-bf6b-d9e6a362141c")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--detection", default="off")
    ap.add_argument("--no-ref", action="store_true", help="run plain V2V without ref image")
    ap.add_argument("--steps", type=int, default=1, help="num_inference_steps sent in start payload")
    args = ap.parse_args()

    import websockets

    ref_path = REF_DIR / f"{args.ref}.png"
    ref_img = Image.open(ref_path).convert("RGB")
    buf = io.BytesIO()
    ref_img.save(buf, format="PNG")
    ref_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    print(f"[smoke] ref {ref_path.name} {ref_img.size} data_url={len(ref_url)}B")

    # source frames: a smooth synthetic scene (no face needed with detection=off)
    w, h = 624, 360
    base = np.zeros((h, w, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    base[..., 0] = (xx * 255 // w).astype(np.uint8)
    base[..., 1] = (yy * 255 // h).astype(np.uint8)
    base[..., 2] = 128
    # paste the reference image on the left as a recognizable "person" stand-in
    thumb = np.asarray(ref_img.resize((int(h * ref_img.width / ref_img.height), h)))
    tw = min(thumb.shape[1], w // 2)
    base[:, :tw] = thumb[:, :tw]

    jpegs = []
    for i in range(args.frames):
        arr = base.copy()
        arr[:, :, 2] = (128 + 40 * np.sin(i * 0.4)).astype(np.uint8)
        b = io.BytesIO()
        Image.fromarray(arr).save(b, format="JPEG", quality=85)
        jpegs.append(b.getvalue())

    sid = uuid.uuid4().hex
    state = {"granted": False, "started": False, "binary": 0, "binary_bytes": 0, "json": [],
             "last_fn": None, "last_size": None, "last_bytes": 0}
    t0 = time.time()

    async with websockets.connect(f"ws://127.0.0.1:{args.port}/ws", max_size=None, open_timeout=30) as ws:
        first = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
        print("[smoke] first message:", first)
        state["granted"] = first.get("type") == "session_granted"

        start = {
            "type": "start",
            "session_id": sid,
            "prompt": "将我替换为参考图片中的角色。",
            "width": w,
            "height": h,
            "num_inference_steps": args.steps,
            "use_pe": False,
            "detection_mode": args.detection,
            "seed": 42,
            "kv_reset_frames": 0,
            "output_quality": 80,
            "fps": 24,
            "output_codec": "mjpeg",
            "input_codec": "mjpeg",
            "max_temporal_ids": 8,
            "freeze_kv_on_static": False,
            "profile_timings": True,
        }
        if not args.no_ref:
            start["ref_image"] = ref_url
        await ws.send(json.dumps(start))
        print(f"[smoke] start sent (ref={'no' if args.no_ref else 'yes'})")

        done = asyncio.Event()
        sent = {"n": 0}

        async def reader() -> None:
            try:
                async for msg in ws:
                    if isinstance(msg, (bytes, bytearray)):
                        state["binary"] += 1
                        state["binary_bytes"] += len(msg)
                        state["last_bytes"] = len(msg)
                        try:
                            state["last_size"] = Image.open(io.BytesIO(msg)).size
                        except Exception:
                            state["last_size"] = None
                        if state["binary"] in (1, 5, 10, 20):
                            print(f"[smoke] binary #{state['binary']} {len(msg)}B at +{time.time() - t0:.1f}s "
                                  f"hdr={bytes(msg[:16])!r}")
                        if state["binary"] >= 10:
                            done.set()
                            return
                    else:
                        data = json.loads(msg)
                        t = data.get("type")
                        state["json"].append(t)
                        if t == "started":
                            state["started"] = True
                            print("[smoke] started:", {k: data.get(k) for k in (
                                "width", "height", "task_type", "output_codec", "input_codec", "pe_deferred")})
                        elif t in ("error", "session_timeout", "worker_error"):
                            print(f"[smoke] {t}:", data)
                            done.set()
                            return
                        elif t in ("waiting_face", "no_person", "accepted", "queue_position", "pe_running"):
                            print(f"[smoke] json {t}:", {k: v for k, v in data.items() if k != "type"})
                        elif t == "profile" or "dlt" in str(t):
                            pass
                        else:
                            print(f"[smoke] json {t}:", str(data)[:160])
            except Exception as exc:  # noqa: BLE001
                print("[smoke] reader error:", repr(exc))
                done.set()

        rtask = asyncio.create_task(reader())

        async def sender() -> None:
            while not state["started"] and not done.is_set():
                await asyncio.sleep(0.1)
            for i, jpg in enumerate(jpegs):
                if done.is_set():
                    break
                await ws.send(json.dumps({"session_id": sid, "type": "frame_meta", "seq": i + 1,
                                          "t_capture_ms": time.time() * 1000.0}))
                await ws.send(jpg)
                sent["n"] += 1
                await asyncio.sleep(0.04)
            print(f"[smoke] sent {sent['n']} frames, waiting for output...")

        stask = asyncio.create_task(sender())
        try:
            await asyncio.wait_for(done.wait(), timeout=args.timeout)
        except asyncio.TimeoutError:
            print(f"[smoke] timeout after {args.timeout}s: binary={state['binary']} json_types={state['json']}")
        stask.cancel()
        rtask.cancel()
        print(f"[smoke] RESULT: started={state['started']} binary_frames={state['binary']} "
              f"bytes={state['binary_bytes']} frame_size={state['last_size']} "
              f"last_bytes={state['last_bytes']} elapsed={time.time() - t0:.1f}s")
        if state["binary"] == 0:
            sys.exit(2)


if __name__ == "__main__":
    asyncio.run(main())
