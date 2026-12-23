"""Mimic the real browser UI session (face gate + profile timings) to locate stalls."""
import argparse
import asyncio
import base64
import io
import json
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

WORKSPACE = Path(__file__).resolve().parent.parent
REF_DIR = WORKSPACE / "joyai-research" / "repo" / "deploy" / "rv2v_reference" / "ip"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--ref", default="032fa073-cff1-4f80-8871-2638d24e01d5")
    ap.add_argument("--source", default="0d0ce291-a7e3-4a13-9849-7dc8f179008b")
    ap.add_argument("--source-file", default="", help="use a real captured frame instead of a reference PNG")
    ap.add_argument("--fps", type=float, default=32.0)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--detection", default="near")
    ap.add_argument("--save-dir", default="")
    args = ap.parse_args()

    import websockets

    ref = Image.open(REF_DIR / f"{args.ref}.png").convert("RGB")
    buf = io.BytesIO()
    ref.save(buf, format="PNG")
    ref_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    src = Image.open(args.source_file if args.source_file else REF_DIR / f"{args.source}.png").convert("RGB")

    sid = uuid.uuid4().hex
    t0 = time.time()
    chunks = []
    frames_out = 0
    started = asyncio.Event()
    done = asyncio.Event()

    async with websockets.connect(f"ws://127.0.0.1:{args.port}/ws", max_size=None, open_timeout=30) as ws:
        first = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
        print("[ui_probe] first:", first, flush=True)
        start = {
            "type": "start", "session_id": sid,
            "prompt": "将我替换为参考图片中的角色。",
            "width": 360, "height": 192, "num_inference_steps": 2,
            "use_pe": False, "detection_mode": args.detection, "seed": 42,
            "kv_reset_frames": 0, "output_quality": 92, "fps": args.fps,
            "output_codec": "mjpeg", "input_codec": "mjpeg",
            "max_temporal_ids": 8, "freeze_kv_on_static": False,
            "profile_timings": True, "ref_image": ref_url,
        }
        await ws.send(json.dumps(start))
        print("[ui_probe] start sent", flush=True)

        async def reader():
            nonlocal frames_out
            try:
                async for msg in ws:
                    if isinstance(msg, (bytes, bytearray)):
                        frames_out += 1
                        if args.save_dir and frames_out % 20 == 0:
                            (Path(args.save_dir) / f"f{frames_out:04d}.jpg").write_bytes(bytes(msg))
                    else:
                        d = json.loads(msg)
                        t = d.get("type")
                        if t == "started":
                            print(f"[ui_probe] started at +{time.time()-t0:.1f}s", flush=True)
                            started.set()
                        elif t == "chunk_done":
                            chunks.append((time.time(), d))
                            print(f"[ui_probe] chunk {d.get('chunk')} +{time.time()-t0:.2f}s prof={d.get('profile')}", flush=True)
                        elif t in ("gate_hold", "gate_settling", "status"):
                            print(f"[ui_probe] {t}: {str(d)[:220]}", flush=True)
            except Exception as exc:
                print("[ui_probe] reader ended:", exc, flush=True)
                done.set()

        rtask = asyncio.create_task(reader())
        await asyncio.wait_for(started.wait(), timeout=60)
        w, h = 360, 192
        big = src.resize((w * 2, int(round(src.height * w * 2 / src.width))), Image.LANCZOS)
        period = 1.0 / args.fps
        i = 0
        send_t0 = time.time()
        while time.time() - send_t0 < args.seconds and not done.is_set():
            t = max(0.0, (time.time() - send_t0) - 2.0) * 0.12
            zoom = 1.02 - 0.02 * (0.5 + 0.5 * np.sin(t * 0.6))
            cw, ch = int(w * zoom), int(h * zoom)
            cx = (big.width - cw) * (0.5 + 0.03 * np.sin(t * 0.9))
            cy = (big.height - ch) * (0.5 + 0.03 * np.cos(t * 0.7))
            fr = big.crop((int(cx), int(cy), int(cx) + cw, int(cy) + ch)).resize((w, h), Image.BILINEAR)
            b = io.BytesIO()
            fr.save(b, format="JPEG", quality=92)
            await ws.send(json.dumps({"session_id": sid, "type": "frame_meta", "seq": i + 1,
                                      "t_capture_ms": time.time() * 1000.0}))
            await ws.send(b.getvalue())
            i += 1
            d = send_t0 + i * period - time.time()
            if d > 0:
                await asyncio.sleep(d)
        print(f"[ui_probe] sent {i} frames", flush=True)
        await asyncio.sleep(2.0)
        done.set()
        rtask.cancel()

    if len(chunks) > 1:
        ts = [c[0] for c in chunks]
        gaps = np.diff(ts)
        print(f"[ui_probe] RESULT chunks={len(chunks)} frames_out={frames_out} "
              f"gap mean={gaps.mean():.3f}s med={np.median(gaps):.3f}s max={gaps.max():.3f}s "
              f"est_fps={8/gaps.mean():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
