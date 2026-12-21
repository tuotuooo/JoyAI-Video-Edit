"""
本地实时换装 / 换形象服务

启动:
    python app.py --port 8080

访问:
    http://localhost:8080/

功能:
- 调用本地摄像头,实时人体关键点(姿态)+ 人脸检测
- 换装:基于姿态关键点把服装贴合到人体
- 换形象:从本地图片库选形象,仿射对齐贴合人脸
- MJPEG 视频流 + Web 控制台 + JSON 控制 API
"""
import os
import sys
import time
import argparse
import threading
import asyncio

import cv2
import numpy as np

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.pose import PoseDetector
from core import render as R

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(HERE, "web")

app = FastAPI(title="本地实时换装/换形象服务")

# ---------------- 全局状态 ----------------
class State:
    def __init__(self):
        self.detector = None
        self.cap = None
        self.camera_index = 0
        self.lock = threading.Lock()
        self.mode = "换装"          # 原图 / 换装 / 换形象 / 骨架
        self.garment = "休闲卫衣"
        # JoyAI 第 2 条:提示词工程里的范围控制规则,落到可配置状态
        self.lock_scope = True      # 只改当前服装,锁定范围外区域(脸/背景/其他衣物)
        self.deform = True          # 衣服随姿态关键点自然形变
        self.show_keys = False      # 默认不叠加关键点,保留源画面构图
        _looks = R.list_look_images()
        self.look = "img:" + _looks[0]["id"] if _looks else "原图"  # 默认第一张形象图,不用预设滤镜
        self.show_fps = True
        self.running = False
        self.fps = 0.0
        self.last_result = {"faces": [], "pose": None, "backend": "none"}
        self.width = 0
        self.height = 0
        self.error = ""
        # 性能优化:姿态检测隔帧执行,中间帧复用结果
        self.detect_every = 2          # 每 2 帧检测一次姿态
        self.frame_count = 0
        self.cached_pose = None
        self.cached_faces = []
        self.needs_pose = True         # 当前模式是否需要姿态
        self.needs_face = True         # 当前模式是否需要人脸

state = State()


def garment_label():
    """服装显示名:file:xxx 去掉前缀"""
    return state.garment[5:] if state.garment.startswith("file:") else state.garment


def constraints_payload():
    """把 JoyAI RV2V 的范围控制规则暴露给 UI"""
    target = garment_label()
    return {
        "target": target,
        "lock_scope": state.lock_scope,
        "deform": state.deform,
        "show_keys": state.show_keys,
        "preserve_identity": True,
        "keep": ["人物身份 / 脸", "身体比例 / 姿态", "背景 / 场景", "范围外衣物 / 鞋 / 配饰"],
        "clause": (
            f"仅将「{target}」替换为参考服装；保留人物身份、身体比例、姿态、背景、"
            f"范围外衣物 / 鞋 / 配饰；新衣服随关键点自然形变；颜色以参考图为准。"
        ),
    }


def init_camera(index):
    # Windows 上优先用 CAP_DSHOW 避免延迟
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, 0):
        cap = cv2.VideoCapture(index, backend) if backend != 0 else cv2.VideoCapture(index)
        if cap.isOpened():
            ok, f = cap.read()
            if ok and f is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                return cap
            cap.release()
    return None


def ensure_runtime():
    if state.detector is None:
        state.detector = PoseDetector()
        print(f"[init] 检测后端: {state.detector.backend_name()}")
    if state.cap is None or not state.cap.isOpened():
        cap = init_camera(state.camera_index)
        if cap is None:
            state.error = "无法打开摄像头,请检查设备或被占用情况"
            return False
        state.cap = cap
        state.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        state.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        state.running = True
        print(f"[init] 摄像头已打开 {state.width}x{state.height}")
    return True


def process_frame(frame, show_label=True):
    """按当前模式渲染一帧(检测按需 + 姿态隔帧复用,渲染异常回退原图)"""
    mode = state.mode
    # 各模式对检测结果的需求
    need_pose = mode in ("换装", "骨架")
    need_face = (mode == "换形象")
    result = {"faces": [], "pose": None, "backend": state.detector.backend_name()}

    if need_pose or need_face:
        state.frame_count += 1
        # 姿态隔帧:只在第 1 帧或每隔 N 帧重算;人脸每帧算(YuNet 很快)
        do_pose = need_pose and (state.frame_count == 1 or state.frame_count % state.detect_every == 0)
        if do_pose or need_face:
            det = state.detector.detect(frame, want_face=need_face, want_pose=do_pose)
            if do_pose:
                state.cached_pose = det["pose"]
            if need_face:
                state.cached_faces = det["faces"]
        result["pose"] = state.cached_pose if need_pose else None
        result["faces"] = state.cached_faces if need_face else []
    state.last_result = result

    try:
        if mode == "原图":
            out = frame
        elif mode == "骨架":
            out = R.draw_skeleton(frame, result)
        elif mode == "换装":
            out, _ = R.apply_outfit(frame, result, state.garment,
                                    lock_scope=state.lock_scope, deform=state.deform)
            if state.show_keys:
                out = R.draw_skeleton(out, result)
        elif mode == "换形象":
            out = R.apply_look(frame, result, state.look)
        else:
            out = frame
    except Exception as e:
        print(f"[render] 渲染异常,回退原图: {e}")
        out = frame.copy()

    if state.show_fps and show_label:
        # cv2.putText 不支持中文,用英文标签避免显示成 ??
        mode_en = {"原图": "RAW", "换装": "TRY-ON", "换形象": "AVATAR", "骨架": "SKELETON"}.get(mode, mode)
        cv2.putText(out, f"FPS {state.fps:.1f} | {mode_en} | {result['backend']}",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return out


def frame_generator():
    """MJPEG 视频流生成器"""
    last_print = time.time()
    frames = 0
    while True:
        if not ensure_runtime():
            time.sleep(1.0)
            continue
        with state.lock:
            ok, frame = state.cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue
            out = process_frame(frame)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 76])
        if not ok:
            continue
        frames += 1
        now = time.time()
        if now - last_print >= 1.0:
            state.fps = frames / (now - last_print)
            frames = 0
            last_print = now
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")


def compare_generator():
    """左右分屏流:左=原图, 右=当前模式处理结果。单帧读取+单次编码,性能与单流相同"""
    last_print = time.time()
    frames = 0
    mode_labels = {"原图": "ORIGINAL", "换装": "TRY-ON", "换形象": "AVATAR", "骨架": "SKELETON"}
    while True:
        if not ensure_runtime():
            time.sleep(1.0)
            continue
        with state.lock:
            ok, frame = state.cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue
            out = process_frame(frame, show_label=False)
        # 每侧缩放到 640x360,拼接成 1280x360,编码开销与原单帧相当
        left = cv2.resize(frame, (640, 360))
        right = cv2.resize(out, (640, 360))
        cv2.putText(left, "ORIGINAL", (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (255, 255, 255), 2, cv2.LINE_AA)
        label = mode_labels.get(state.mode, state.mode)
        cv2.putText(right, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (0, 255, 0), 2, cv2.LINE_AA)
        combined = np.hstack([left, right])
        cv2.line(combined, (639, 0), (639, 359), (0, 255, 255), 1)
        ok, buf = cv2.imencode(".jpg", combined, [cv2.IMWRITE_JPEG_QUALITY, 76])
        if not ok:
            continue
        frames += 1
        now = time.time()
        if now - last_print >= 1.0:
            state.fps = frames / (now - last_print)
            frames = 0
            last_print = now
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")


# ---------------- 路由 ----------------
@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(WEB_DIR, "index.html"), "r", encoding="utf-8") as f:
        return f.read()


@app.get("/video")
def video():
    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/video/compare")
def video_compare():
    return StreamingResponse(compare_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/status")
def api_status():
    return JSONResponse({
        "running": state.running,
        "error": state.error,
        "mode": state.mode,
        "garment": state.garment,
        "look": state.look,
        "backend": state.detector.backend_name() if state.detector else "none",
        "has_pose_model": state.detector.has_pose() if state.detector else False,
        "faces": len(state.last_result.get("faces", [])),
        "pose_detected": state.last_result.get("pose") is not None,
        "fps": round(state.fps, 1),
        "resolution": f"{state.width}x{state.height}",
        "constraints": constraints_payload(),
    })


@app.post("/api/mode/{mode}")
def api_set_mode(mode: str):
    allowed = {"原图", "换装", "换形象", "骨架"}
    if mode not in allowed:
        return JSONResponse({"ok": False, "error": "无效模式"}, status_code=400)
    state.mode = mode
    state.frame_count = 0   # 切换模式后立即重检测
    return JSONResponse({"ok": True, "mode": mode})


@app.post("/api/garment/{name:path}")
def api_set_garment(name: str):
    state.garment = name
    state.mode = "换装"
    return JSONResponse({"ok": True, "garment": name})


@app.post("/api/look/{name:path}")
def api_set_look(name: str):
    state.look = name
    state.mode = "换形象"
    return JSONResponse({"ok": True, "look": name})


@app.get("/api/garments")
def api_garments():
    return JSONResponse({"items": R.list_garments()})


@app.get("/api/constraints")
def api_get_constraints():
    return JSONResponse(constraints_payload())


@app.post("/api/constraints")
async def api_set_constraints(request: Request):
    """更新换装范围控制开关: lock_scope / deform / show_keys"""
    try:
        data = await request.json()
    except Exception:
        data = {}
    for key in ("lock_scope", "deform", "show_keys"):
        if key in data:
            setattr(state, key, bool(data[key]))
    state.frame_count = 0   # 规则变化后立即用新规则重绘
    return JSONResponse({"ok": True, **constraints_payload()})


@app.get("/api/looks")
def api_looks():
    # 只提供图片库形象,不再给预设风格滤镜
    return JSONResponse({
        "items": [],
        "styles": [],
        "images": R.list_look_images(),   # 图片库 [{id,label}]
    })


@app.get("/api/look-images/{look_id}/thumb")
def api_look_thumb(look_id: str):
    """返回形象图缩略图(供前端图片库展示)"""
    from fastapi.responses import FileResponse
    import os as _os
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        p = _os.path.join(R.LOOKS_DIR, look_id + ext)
        if _os.path.isfile(p):
            return FileResponse(p, media_type="image/png")
    return JSONResponse({"error": "not found"}, status_code=404)


@app.on_event("shutdown")
def shutdown():
    if state.cap is not None:
        state.cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    state.camera_index = args.camera
    if not ensure_runtime():
        print(f"[警告] {state.error}")

    import uvicorn
    print(f"\n服务已启动: http://{args.host}:{args.port}/\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
