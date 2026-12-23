"""Live end-to-end websocket throughput bench for the running JoyAI server.

Mimics the browser: waits for `started`, then streams JPEG frames at a fixed
fps for a fixed duration and records output binary frames / chunk_done timing.
"""

from __future__ import annotations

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


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--ref", default="032fa073-cff1-4f80-8871-2638d24e01d5")
    ap.add_argument("--steps", type=int, default=0,
                    help="0 = omit num_inference_steps and use the server's --num-inference-steps")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--warmup", type=float, default=3.0)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--save-dir", default="")
    ap.add_argument("--static", action="store_true", help="send byte-identical frames to exercise the frame cache")
    ap.add_argument("--jitter", type=float, default=0.0, help="pixel jitter amplitude (0-255) added per frame")
    ap.add_argument("--blink-every", type=int, default=0, help="insert a localized blink-like patch every N frames")
    ap.add_argument("--profile", action="store_true", help="ask the server to include per-stage timings")
    args = ap.parse_args()

    import websockets

    ref_path = REF_DIR / f"{args.ref}.png"
    ref_img = Image.open(ref_path).convert("RGB")
    buf = io.BytesIO()
    ref_img.save(buf, format="PNG")
    ref_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    sid = uuid.uuid4().hex
    state = {"started": False, "frames_out": 0, "times": [], "chunks": [], "size": None, "bytes": 0,
             "cache_hits": 0, "cache_misses": 0}
    t0 = time.time()

    async with websockets.connect(f"ws://127.0.0.1:{args.port}/ws", max_size=None, open_timeout=30) as ws:
        first = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
        if first.get("type") != "session_granted":
            print("[bench_ws] unexpected first message:", first)
            return
        start = {
            "type": "start", "session_id": sid,
            "prompt": "将我替换为参考图片中的角色。",
            "width": 576, "height": 336,
            "use_pe": False, "detection_mode": "off", "seed": 42,
            "kv_reset_frames": 0, "output_quality": 92, "fps": args.fps,
            "output_codec": "mjpeg", "input_codec": "mjpeg",
            "max_temporal_ids": 8, "freeze_kv_on_static": False, "profile_timings": bool(args.profile),
            "ref_image": ref_url,
        }
        if args.steps > 0:
            start["num_inference_steps"] = args.steps
        await ws.send(json.dumps(start))

        done = asyncio.Event()
        stop_send = asyncio.Event()
        send_state = {"w": 0, "h": 0}

        async def reader() -> None:
            try:
                async for msg in ws:
                    if isinstance(msg, (bytes, bytearray)):
                        now = time.time() - t0
                        state["frames_out"] += 1
                        state["bytes"] += len(msg)
                        state["times"].append(now)
                        if args.save_dir:
                            Path(args.save_dir).mkdir(parents=True, exist_ok=True)
                            (Path(args.save_dir) / "last.jpg").write_bytes(bytes(msg))
                        if state["size"] is None:
                            try:
                                state["size"] = Image.open(io.BytesIO(msg)).size
                            except Exception:
                                pass
                    else:
                        data = json.loads(msg)
                        t = data.get("type")
                        if t == "started":
                            state["started"] = True
                            send_state["w"], send_state["h"] = int(data["width"]), int(data["height"])
                            print(f"[bench_ws] started {send_state['w']}x{send_state['h']} "
                                  f"out={data.get('output_codec')} in={data.get('input_codec')}", flush=True)
                        elif t == "output_frame":
                            prof = data.get("profile") or {}
                            if prof.get("cache_hit"):
                                state["cache_hits"] += 1
                            elif prof.get("chunk_idx") is not None:
                                state["cache_misses"] += 1
                        elif t == "chunk_done":
                            now = time.time() - t0
                            state["chunks"].append((now, int(data.get("count", 0)), float(data.get("server_residence_s", 0.0))))
                            if not stop_send.is_set() and now > args.warmup + args.seconds:
                                done.set()
                        elif t in ("error", "session_timeout", "worker_error"):
                            print("[bench_ws]", t, data, flush=True)
                            done.set()
            except Exception as exc:  # noqa: BLE001
                print("[bench_ws] reader error:", repr(exc), flush=True)
                done.set()

        rtask = asyncio.create_task(reader())

        # source image: reference thumb on gradient, animated slightly
        base = Image.open(REF_DIR / "0d0ce291-a7e3-4a13-9849-7dc8f179008b.png").convert("RGB") \
            if (REF_DIR / "0d0ce291-a7e3-4a13-9849-7dc8f179008b.png").is_file() else ref_img

        async def sender() -> None:
            while not state["started"]:
                await asyncio.sleep(0.05)
            w, h = send_state["w"], send_state["h"]
            big = base.resize((w * 2, int(round(base.height * w * 2 / base.width))), Image.LANCZOS)
            t_start = time.time()
            i = 0
            period = 1.0 / args.fps
            static_frame = None
            while not stop_send.is_set() and not done.is_set():
                if args.static:
                    if static_frame is None:
                        t = 0.12
                        zoom = 1.35 - 0.15 * (0.5 + 0.5 * np.sin(t * 0.6))
                        cw, ch = int(w * zoom), int(h * zoom)
                        cx = (big.width - cw) * (0.5 + 0.25 * np.sin(t * 0.9))
                        cy = (big.height - ch) * max(0.0, 0.5 + 0.25 * np.cos(t * 0.7))
                        static_frame = big.crop((int(cx), int(cy), int(cx) + cw, int(cy) + ch)).resize((w, h), Image.BILINEAR)
                    fr = static_frame
                    if args.jitter > 0:
                        arr = np.asarray(fr, dtype=np.int16)
                        rng = np.random.default_rng(i + 1)
                        arr = np.clip(arr + rng.integers(-int(args.jitter), int(args.jitter) + 1,
                                                         size=arr.shape, dtype=np.int16), 0, 255).astype(np.uint8)
                        fr = Image.fromarray(arr, "RGB")
                else:
                    t = i * 0.12
                    zoom = 1.35 - 0.15 * (0.5 + 0.5 * np.sin(t * 0.6))
                    cw, ch = int(w * zoom), int(h * zoom)
                    cx = (big.width - cw) * (0.5 + 0.25 * np.sin(t * 0.9))
                    cy = (big.height - ch) * max(0.0, 0.5 + 0.25 * np.cos(t * 0.7))
                    fr = big.crop((int(cx), int(cy), int(cx) + cw, int(cy) + ch)).resize((w, h), Image.BILINEAR)
                if args.blink_every > 0 and (i + 1) % args.blink_every == 0:
                    arr = np.asarray(fr, dtype=np.int16).copy()
                    arr[int(h * 0.42):int(h * 0.47), int(w * 0.44):int(w * 0.50), :] -= 90
                    fr = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
                b = io.BytesIO()
                fr.save(b, format="JPEG", quality=args.quality)
                await ws.send(json.dumps({"session_id": sid, "type": "frame_meta", "seq": i + 1,
                                          "t_capture_ms": time.time() * 1000.0}))
                await ws.send(b.getvalue())
                i += 1
                d = t_start + i * period - time.time()
                if d > 0:
                    await asyncio.sleep(d)
            print(f"[bench_ws] sent {i} frames", flush=True)

        stask = asyncio.create_task(sender())
        try:
            await asyncio.wait_for(done.wait(), timeout=args.warmup + args.seconds + 120)
        except asyncio.TimeoutError:
            print("[bench_ws] timeout", flush=True)
        stop_send.set()
        stask.cancel()
        rtask.cancel()

    ch = state["chunks"]
    t_end = time.time() - t0
    if len(ch) >= 4:
        # steady window: chunks whose completion is between warmup and end
        win = [(t, n, r) for t, n, r in ch if t >= args.warmup]
        if len(win) >= 2:
            span = win[-1][0] - win[0][0]
            nch = len(win) - 1
            frames = sum(n for _, n, _ in win[1:])
            print(f"[bench_ws] steady: chunks={nch} span={span:.2f}s period={span / nch:.3f}s "
                  f"out_fps={frames / span:.2f} frames/sec={frames}")
            print(f"[bench_ws] chunk_done (t, count, residence_s): "
                  + ", ".join(f"({t:.1f},{n},{r:.2f})" for t, n, r in ch[-8:]))
    print(f"[bench_ws] RESULT: elapsed={t_end:.1f}s chunks={len(ch)} frames_out={state['frames_out']} "
          f"frame_size={state['size']} avg_bytes={state['bytes'] // max(1, state['frames_out'])} "
          f"cache_hits={state['cache_hits']} cache_misses={state['cache_misses']}")


if __name__ == "__main__":
    asyncio.run(main())
