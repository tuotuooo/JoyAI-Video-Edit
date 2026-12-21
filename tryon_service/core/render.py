"""
渲染模块:换装 / 换形象

- 换装:基于姿态关键点(左右肩、左右髋)构造躯干四边形,
        把服装贴图用透视变换贴合到人身上,并做颜色/风格匹配。
- 换形象:卡通化(双边滤波 + 边缘)、美颜、灰度/复古等风格,
         以及基于人脸框的贴纸(眼镜)。

全部用 OpenCV / NumPy,ARM64 原生可跑,无需 GPU。
"""
import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(ROOT, "assets")
GARMENTS_DIR = os.path.join(ASSETS, "garments")
LOOKS_DIR = os.path.join(ASSETS, "looks")

# 形象图片库的中文显示名(文件名为 ASCII,规避 OpenCV Windows 中文路径问题)
LOOK_LABELS = {
    "adventurer_1": "冒险家", "adventurer_2": "少女",
    "avataaars_1": "卡通风", "avataaars_2": "潮人",
    "lorelei_1": "插画风", "lorelei_2": "酷哥",
    "notionists_1": "简笔画", "bottts_1": "机器人",
    "bottts_2": "像素机", "micah_1": "涂鸦",
    "emoji_1": "表情", "peeps_1": "抽象派",
}
_LOOK_CACHE = {}   # 形象图缓存,避免每帧读盘


def list_look_images():
    """列出图片库形象(返回 [{id,label}],按 label 排序)"""
    items = []
    if os.path.isdir(LOOKS_DIR):
        for f in os.listdir(LOOKS_DIR):
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                key = os.path.splitext(f)[0]
                items.append({"id": key, "label": LOOK_LABELS.get(key, key)})
    items.sort(key=lambda x: x["label"])
    return items


def _load_look_image(look_id):
    """加载形象图 RGBA(带缓存)"""
    if look_id in _LOOK_CACHE:
        return _LOOK_CACHE[look_id]
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        p = os.path.join(LOOKS_DIR, look_id + ext)
        if os.path.isfile(p):
            img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if img is None:
                return None
            if img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            _LOOK_CACHE[look_id] = img
            return img
    return None


def apply_face_look(frame, result, look_id, blend=0.92):
    """把选中的卡通形象按人脸框贴合到画面(仿射缩放 + alpha 融合)。
    使用 YuNet 5 关键点做大致对齐:以双眼连线为准缩放/旋转形象图。"""
    faces = result.get("faces", [])
    if not faces:
        return frame, False
    tex = _load_look_image(look_id)
    if tex is None:
        return frame, False
    out = frame.copy()
    applied = False
    th, tw = tex.shape[:2]
    for face in faces:
        x, y, fw, fh = face[:4]
        if fw <= 0 or fh <= 0:
            continue
        kps = face[4] if len(face) > 4 else None
        # 目标区域:人脸框略向外扩(覆盖下巴/额头)
        pad_x, pad_y = int(fw * 0.12), int(fh * 0.12)
        dx0, dy0 = max(0, x - pad_x), max(0, y - pad_y)
        dx1, dy1 = min(out.shape[1], x + fw + pad_x), min(out.shape[0], y + fh + pad_y)
        dw, dh = dx1 - dx0, dy1 - dy0
        if dw < 10 or dh < 10:
            continue

        # 源四点(形象图整张)
        src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
        # 目标四点:默认按矩形;若有关键点则用双眼位置微调旋转
        if kps is not None and len(kps) >= 2:
            reye, leye = kps[0], kps[1]
            angle = np.degrees(np.arctan2(leye[1] - reye[1], leye[0] - reye[0]))
            # 源图眼睛大致在 y=42% 高度,x=30%/70%
            src_eye_l = np.float32([tw * 0.30, th * 0.42])
            src_eye_r = np.float32([tw * 0.70, th * 0.42])
            src_eyes = np.float32([src_eye_r, src_eye_l])
            dst_eyes = np.float32([reye, leye])
            M_eye = cv2.estimateAffinePartial2D(src_eyes, dst_eyes)
            if M_eye[0] is not None:
                # 用仿射矩阵把整图映到人脸位置,取四角作为 dst
                corners = cv2.transform(src.reshape(1, -1, 2), M_eye[0]).reshape(-1, 2)
                dst = corners.astype(np.float32)
            else:
                dst = np.float32([[dx0, dy0], [dx1, dy0], [dx1, dy1], [dx0, dy1]])
        else:
            dst = np.float32([[dx0, dy0], [dx1, dy0], [dx1, dy1], [dx0, dy1]])

        try:
            M = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(tex, M, (out.shape[1], out.shape[0]))
        except Exception:
            continue
        alpha = warped[:, :, 3:4].astype(np.float32) / 255.0 * blend
        # 椭圆柔化边缘,避免过度生硬的方角
        mask = np.zeros((dh, dw), np.float32)
        cv2.ellipse(mask, (dw // 2, dh // 2), (int(dw * 0.48), int(dh * 0.5)),
                    0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), max(2, dw // 30))
        region_alpha = alpha[dy0:dy1, dx0:dx1] * mask[:, :, None]
        base_region = out[dy0:dy1, dx0:dx1].astype(np.float32)
        fg_region = warped[dy0:dy1, dx0:dx1, :3].astype(np.float32)
        out[dy0:dy1, dx0:dx1] = (fg_region * region_alpha + base_region * (1 - region_alpha)).astype(np.uint8)
        applied = True
    return out, applied

# COCO 关键点索引
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_ELBOW, R_ELBOW = 7, 8
NOSE = 0

# 内置服装配色(无贴图时的程序化生成),RGB
OUTFIT_PALETTES = {
    "休闲卫衣": (36, 92, 168),
    "职场西装": (44, 48, 60),
    "活力运动": (214, 74, 52),
    "清新衬衫": (232, 232, 236),
    "国风改良": (138, 32, 44),
}


def list_garments():
    """列出可用服装(内置配色 + assets/garments 中的图片)"""
    names = list(OUTFIT_PALETTES.keys())
    if os.path.isdir(GARMENTS_DIR):
        for f in os.listdir(GARMENTS_DIR):
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                names.append(f"file:{f}")
    return names


def _make_garment_image(name, w=300, h=400):
    """根据名称生成程序化服装贴图(RGBA),或加载用户图片"""
    if name.startswith("file:"):
        path = os.path.join(GARMENTS_DIR, name[5:])
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        if img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        return cv2.resize(img, (w, h))

    color = OUTFIT_PALETTES.get(name, OUTFIT_PALETTES["休闲卫衣"])
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    b, g, r = color[2], color[1], color[0]
    # 躯干主体(梯形)
    pts = np.array([[w*0.22, h*0.06], [w*0.78, h*0.06],
                    [w*0.92, h*0.62], [w*0.08, h*0.62]], np.int32)
    cv2.fillConvexPoly(rgba, pts, (b, g, r, 255))
    # 领口
    cv2.ellipse(rgba, (w//2, int(h*0.07)), (int(w*0.16), int(h*0.06)),
                0, 0, 360, (0, 0, 0, 0), -1)
    # 袖子
    cv2.line(rgba, (int(w*0.22), int(h*0.1)), (int(w*0.02), int(h*0.45)),
             (b, g, r, 255), int(w*0.14))
    cv2.line(rgba, (int(w*0.78), int(h*0.1)), (int(w*0.98), int(h*0.45)),
             (b, g, r, 255), int(w*0.14))
    # 高光纹理
    for i in range(5):
        y = int(h*(0.2 + i*0.08))
        cv2.line(rgba, (int(w*0.2), y), (int(w*0.8), y),
                 (min(255,b+25), min(255,g+25), min(255,r+25), 60), 2)
    return rgba


def apply_outfit(frame, result, garment_name, lock_scope=True, deform=True):
    """基于姿态关键点把服装贴合到人体。

    JoyAI RV2V 范围控制:
    - lock_scope=True 只改指定服装区域,脸/背景/其他衣物/配饰保持原样
    - deform=True     衣服跟随肩髋关键点自然形变,不做静止贴图
    """
    pose = result.get("pose")
    out = frame.copy()
    if not pose or len(pose) < 17:
        return out, False

    try:
        ls = pose[L_SHOULDER]; rs = pose[R_SHOULDER]
        lh = pose[L_HIP]; rh = pose[R_HIP]
        # 肩部必须有信心;髋部不可见(半身/坐姿)时用肩宽+比例推断
        if min(ls[2], rs[2]) < 0.25:
            return out, False
        hip_ok = min(lh[2], rh[2]) >= 0.2

        tex = _make_garment_image(garment_name)
        if tex is None:
            return out, False
        th, tw = tex.shape[:2]

        shoulder_w = np.hypot(rs[0]-ls[0], rs[1]-ls[1])
        shoulder_cx = (ls[0]+rs[0]) / 2
        shoulder_cy = (ls[1]+rs[1]) / 2
        top_y = min(ls[1], rs[1])

        if hip_ok:
            hip_w = np.hypot(rh[0]-lh[0], rh[1]-lh[1])
            hip_w = max(hip_w, shoulder_w * 0.85)
            center_x = (shoulder_cx + (lh[0]+rh[0])/2) / 2
            hip_y = (lh[1]+rh[1]) / 2
            H = max(1, int((hip_y - top_y) * 1.35))
        else:
            # 用肩宽推断:躯干长度≈肩宽*1.5,髋宽≈肩宽*0.9
            center_x = shoulder_cx
            H = max(1, int(shoulder_w * 1.5))
            hip_w = shoulder_w * 0.9
            # 躯干略向右倾时按肩线斜率平移下沿
            dx = (rs[0]-ls[0]) * 0.12
            center_x += dx

        # 源四点
        src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
        if deform:
            # 目标四点(上宽=肩,下宽=髋):衣服随动作自然形变
            ex = max(20, int(shoulder_w*0.62))
            eh = max(20, int(hip_w*0.62))
            dst = np.float32([
                [center_x-ex, top_y],
                [center_x+ex, top_y],
                [center_x+eh, top_y+H],
                [center_x-eh, top_y+H],
            ])
        else:
            # 对照模式:固定矩形贴图,不跟随姿态(用于观察"形变"开关的作用)
            bw = max(30, int(shoulder_w * 1.25))
            dst = np.float32([
                [center_x-bw/2, top_y],
                [center_x+bw/2, top_y],
                [center_x+bw/2, top_y+H],
                [center_x-bw/2, top_y+H],
            ])
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(tex, M, (out.shape[1], out.shape[0]))

        # alpha 混合
        alpha = warped[:, :, 3:4].astype(np.float32) / 255.0
        if lock_scope:
            # 只改指定区域:用躯干四边形做柔和遮罩,范围外像素完全保留
            scope = np.zeros((out.shape[0], out.shape[1]), np.uint8)
            cv2.fillConvexPoly(scope, np.round(dst).astype(np.int32), 255)
            scope = cv2.GaussianBlur(scope, (0, 0), 3).astype(np.float32) / 255.0
            alpha = alpha * scope[:, :, None]
        base = out.astype(np.float32)
        fg = warped[:, :, :3].astype(np.float32)
        out = (fg*alpha + base*(1-alpha)).astype(np.uint8)
        return out, True
    except Exception as e:
        print(f"[render] 换装失败: {e}")
        return out, False


def apply_look(frame, result, look_name):
    """换形象:图片库形象贴图 / 风格化滤镜 + 人脸贴纸"""
    out = frame.copy()

    if look_name == "原图":
        return out

    # 图片库形象:look_name 形如 "img:adventurer_1"
    if look_name.startswith("img:"):
        look_id = look_name[4:]
        out, applied = apply_face_look(frame, result, look_id)
        return out

    if look_name == "卡通形象":
        # 双边滤波保留边缘 + 色彩量化
        smooth = cv2.bilateralFilter(out, 9, 60, 60)
        smooth = cv2.bilateralFilter(smooth, 9, 40, 40)
        edges = cv2.Canny(cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY), 60, 140)
        # bitwise_and 的 mask 必须是单通道 (CV_8U),不能转成 BGR 三通道
        out = cv2.bitwise_and(smooth, smooth, mask=cv2.bitwise_not(edges))
    elif look_name == "美颜形象":
        # 轻度磨皮 + 提亮
        blur = cv2.GaussianBlur(out, (0, 0), 6)
        out = cv2.addWeighted(out, 1.5, blur, -0.5, 0)
        out = cv2.convertScaleAbs(out, alpha=1.05, beta=8)
    elif look_name == "黑白胶片":
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif look_name == "复古暖调":
        b, g, r = cv2.split(out.astype(np.float32))
        r = np.clip(r*1.12, 0, 255); b = np.clip(b*0.9, 0, 255)
        out = cv2.merge([b, g, r]).astype(np.uint8)
    elif look_name == "赛博冷调":
        b, g, r = cv2.split(out.astype(np.float32))
        b = np.clip(b*1.2, 0, 255); r = np.clip(r*0.85, 0, 255)
        out = cv2.merge([b, g, r]).astype(np.uint8)
    elif look_name == "动漫描边":
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 9, 9)
        edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        color = cv2.bilateralFilter(out, 9, 50, 50)
        out = cv2.bitwise_and(color, edges)

    # 人脸贴纸(眼镜),基于检测到的人脸框(兼容 4 元/5 元组)
    if look_name in ("卡通形象", "动漫描边", "美颜形象"):
        for face in result.get("faces", []):
            x, y, w, h = face[:4]
            _draw_glasses(out, x, y, w, h)

    return out


def _draw_glasses(img, x, y, w, h):
    eye_y = y + int(h*0.42)
    ex = int(w*0.06)
    ey = int(h*0.12)
    c = (40, 40, 40)
    for cx in (x + int(w*0.28), x + int(w*0.72)):
        cv2.ellipse(img, (cx, eye_y), (ex, ey), 0, 0, 360, c, max(2, w//45))
    cv2.line(img, (x+int(w*0.34), eye_y), (x+int(w*0.66), eye_y), c, max(2, w//45))


def draw_skeleton(frame, result):
    """在画面上绘制姿态骨架(调试/展示用)"""
    pose = result.get("pose")
    out = frame.copy()
    if not pose:
        return out
    h, w = out.shape[:2]
    for a, b in SKELETON:
        if a < len(pose) and b < len(pose):
            p1, p2 = pose[a], pose[b]
            if p1[2] > 0.2 and p2[2] > 0.2:
                cv2.line(out, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])),
                         (0, 255, 0), 2)
    for i, (x, y, c) in enumerate(pose):
        if c > 0.2:
            cv2.circle(out, (int(x), int(y)), 3, (0, 0, 255), -1)
    return out
