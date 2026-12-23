"""Capture paired source/output frames from a real session at arbitrary resolution/quality."""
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
    ap.add_argument("--ref", default="9db1285f-ef8c-4798-a300-001365653712")
    ap.add_argument("--source-file", default=str(WORKSPACE / "joyai-compat" / "ui_probe_input.png"))
    ap.add_argument("--width", type=int, default=624)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--seconds", type=float, default=14.0)
    ap.add_argument("--save-dir", default=str(WORKSPACE / "joyai-compat" / "maxmax_data"))
    args = ap.parse_args()
    import websockets

    out_dir = Path(args.save_dir)
    src_dir = out_dir / "src"
    dst_dir = out_dir / "out"
    src_dir.mkdir(parents=True, exist_ok=True)
    dst_dir.mkdir(parents=True, exist_ok=True)

    ref = Image.open(REF_DIR / f"{args.ref}.png").convert("RGB")
    buf = io.BytesIO()
    ref.save(buf, format="PNG")
    ref_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    src0 = Image.open(args.source_file).convert("RGB")

    sid = uuid.uuid4().hex
    t0 = time.time()
    chunks = []
    frames_out = 0
    started = asyncio.Event()
    done = asyncio.Event()

    async with websockets.connect(f"ws://127.0.0.1:{args.port}/ws", max_size=None, open_timeout=30) as ws:
        first = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
        print("[probe] first:", first, flush=True)
        start = {
            "type": "start", "session_id": sid,
            "prompt": "将我替换为参考图片中的角色。",
            "width": args.width, "height": args.height, "num_inference_steps": args.steps,
            "use_pe": False, "detection_mode": "near", "seed": 42,
            "kv_reset_frames": 0, "output_quality": args.quality, "fps": args.fps,
            "output_codec": "mjpeg", "input_codec": "mjpeg",
            "max_temporal_ids": 8, "freeze_kv_on_static": False,
            "profile_timings": True, "ref_image": ref_url,
        }
        await ws.send(json.dumps(start))
        print("[probe] start sent", flush=True)

        async def reader():
            nonlocal frames_out
            try:
                async for msg in ws:
                    if isinstance(msg, (bytes, bytearray)):
                        frames_out += 1
                        (dst_dir / f"f{frames_out:04d}.jpg").write_bytes(bytes(msg))
                    else:
                        d = json.loads(msg)
                        t = d.get("type")
                        if t == "started":
                            print(f"[probe] started at +{time.time()-t0:.1f}s", flush=True)
                            started.set()
                        elif t == "chunk_done":
                            chunks.append((time.time(), d))
                        elif t in ("gate_hold", "gate_settling", "status"):
                            print(f"[probe] {t}: {str(d)[:180]}", flush=True)
            except Exception as exc:
                print("[probe] reader ended:", exc, flush=True)
                done.set()

        rtask = asyncio.create_task(reader())
        await asyncio.wait_for(started.wait(), timeout=120)
        w, h = args.width, args.height
        big = src0.resize((w * 2, int(round(src0.height * w * 2 / src0.width))), Image.LANCZOS)
        period = 1.0 / args.fps
        i = 0
        send_t0 = time.time()
        while not done.is_set() and time.time() - send_t0 < args.seconds:
            t = max(0.0, time.time() - send_t0 - 2.0) * 0.12
            zoom = 1.02 - 0.02 * (0.5 + 0.5 * np.sin(t * 0.6))
            cw, ch = int(w * zoom), int(h * zoom)
            cx = (big.width - cw) * (0.5 + 0.03 * np.sin(t * 0.9))
            cy = (big.height - ch) * (0.5 + 0.03 * np.cos(t * 0.7))
            fr = big.crop((int(cx), int(cy), int(cx) + cw, int(cy) + ch)).resize((w, h), Image.BILINEAR)
            b = io.BytesIO()
            fr.save(b, format="JPEG", quality=args.quality)
            (src_dir / f"f{i+1:04d}.jpg").write_bytes(b.getvalue())
            await ws.send(json.dumps({"session_id": sid, "type": "frame_meta", "seq": i + 1,
                                      "t_capture_ms": time.time() * 1000.0}))
            await ws.send(b.getvalue())
            i += 1
            d = send_t0 + i * period - time.time()
            if d > 0:
                await asyncio.sleep(d)
        print(f"[probe] sent {i} frames, got {frames_out}", flush=True)
        await asyncio.sleep(3)
        await ws.close()
        await asyncio.wait_for(rtask, timeout=10)

    dt = chunks[-1][0] - chunks[0][0] if len(chunks) > 1 else 1.0
    print(f"[probe] src={i} out={frames_out} chunks={len(chunks)} elapsed={dt:.2f}s "
          f"out_fps={frames_out / max(dt, 1e-6):.2f}", flush=True)
    # Steady-state throughput ignores warmup/burst chunks at both ends.
    if len(chunks) >= 5:
        steady = chunks[2:-1]
        sdt = steady[-1][0] - steady[0][0]
        sframes = sum(int(c[1].get("count", 8)) for c in steady[1:])
        print(f"[probe] steady: chunks={len(steady)} dt={sdt:.2f}s frames={sframes} "
              f"fps={sframes / max(sdt, 1e-6):.2f}", flush=True)
    if chunks:
        p = chunks[-1][1].get("profile", {})
        keys = ["vae_encode_s", "dit_denoise_s", "kv_store_s", "vae_decode_s", "pseudo_encode_s",
                "postprocess_s", "total_server_chunk_s"]
        print("[probe] last profile:", {k: round(float(p[k]), 3) for k in keys if k in p}, flush=True)
        if len(chunks) >= 3:
            avg = {}
            for k in keys:
                vals = [float(c[1].get("profile", {}).get(k, 0)) for c in chunks[2:-1]]
                vals = [v for v in vals if v > 0]
                if vals:
                    avg[k] = round(sum(vals) / len(vals), 3)
            print("[probe] steady stage avg:", avg, flush=True)
        (out_dir / "chunks.json").write_text(json.dumps(
            [{"t": t, **d} for t, d in chunks], indent=1), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
