"""
姿态 / 人脸关键点检测 (ARM64 原生,ONNX Runtime + OpenCV YuNet)

后端:
1) YOLOv8s-pose ONNX —— 17 点人体关键点(换装/骨架动捕)
2) OpenCV FaceDetectorYN (YuNet ONNX) —— 人脸检测(换形象贴纸)
   ※ opencv-python 5.1 ARM64 版没有 CascadeClassifier,用 YuNet 替代 Haar

统一输出:
{
  'faces': [(x, y, w, h), ...],
  'pose':  [(x, y, conf), ...] 或 None,   # 17 点 COCO 顺序
  'backend': 'onnx-pose' | 'yunet' | 'none'
}
"""
import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS_DIR = os.path.join(ROOT, "models")
CASCADE_DIR = os.path.join(ROOT, "assets", "cascades")

COCO_PARTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


class PoseDetector:
    def __init__(self, frame_size=(1280, 720)):
        self.pose_session = None
        self.pose_input = None
        self.pose_size = 640
        self.pose_model = None
        self.face_detector = None
        self.face_size = (640, 640)
        self.backend = "none"
        self._letterbox = True
        self._frame_size = frame_size
        self._init_pose()
        self._init_face()

    # ---------- ONNX 姿态 ----------
    def _init_pose(self):
        if not os.path.isdir(MODELS_DIR):
            return
        try:
            import onnxruntime as ort
        except Exception:
            return
        candidates = [os.path.join(MODELS_DIR, f) for f in os.listdir(MODELS_DIR)
                      if f.lower().endswith(".onnx") and "yunet" not in f.lower()]
        candidates.sort(key=lambda p: (
            0 if ("pose" in os.path.basename(p).lower() or "yolo" in os.path.basename(p).lower()) else 1, p))
        if not candidates:
            return
        try:
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # 多线程并行推理:实测 1线程329ms -> 8线程94ms(3.5x)
            opts.intra_op_num_threads = 8
            opts.inter_op_num_threads = 1
            available = ort.get_available_providers()
            providers = ["CPUExecutionProvider"]
            if "DmlExecutionProvider" in available:
                providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            self.pose_session = ort.InferenceSession(candidates[0], opts, providers=providers)
            inp = self.pose_session.get_inputs()[0]
            self.pose_input = inp.name
            shape = inp.shape
            if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
                self.pose_size = shape[2]
            self.pose_model = os.path.basename(candidates[0])
            if "yolo" in self.pose_model.lower():
                self._letterbox = True
            self.backend = "onnx-pose"
            print(f"[pose] ONNX 已加载: {self.pose_model}, 输入 {self.pose_size}, providers={providers}")
        except Exception as e:
            print(f"[pose] ONNX 加载失败: {e}")
            self.pose_session = None

    # ---------- YuNet 人脸(替代失效的 Haar) ----------
    def _init_face(self):
        yunet_path = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
        if not hasattr(cv2, "FaceDetectorYN") or not os.path.isfile(yunet_path):
            return
        try:
            fw, fh = self._frame_size
            # 用实际画面尺寸初始化,detect 时无需反复 setInputSize
            self.face_detector = cv2.FaceDetectorYN.create(
                yunet_path, "", (fw, fh), score_threshold=0.6,
                nms_threshold=0.3, top_k=5000)
            if self.backend == "none":
                self.backend = "yunet"
            print(f"[face] YuNet 已加载, size={fw}x{fh}")
        except Exception as e:
            print(f"[face] YuNet 加载失败: {e}")
            self.face_detector = None

    def set_frame_size(self, w, h):
        if self.face_detector is not None and (w, h) != self._frame_size:
            self._frame_size = (w, h)
            try:
                self.face_detector.setInputSize((w, h))
            except Exception:
                pass

    # ---------- 推理 ----------
    def detect(self, frame_bgr, want_face=True, want_pose=True):
        faces = []
        pose = None
        if want_face and self.face_detector is not None:
            try:
                h, w = frame_bgr.shape[:2]
                if (w, h) != self._frame_size:
                    self.set_frame_size(w, h)
                _, det = self.face_detector.detect(frame_bgr)
                if det is not None:
                    # YuNet 输出 15 维: x,y,w,h + 5关键点(右眼/左眼/鼻/右嘴角/左嘴角) + score
                    # 保留关键点供换形象仿射对齐,存为 (x,y,w,h,kps)
                    for row in det:
                        x, y, fw, fh = (int(v) for v in row[:4])
                        kps = np.array([[row[4], row[5]], [row[6], row[7]],
                                        [row[8], row[9]], [row[10], row[11]],
                                        [row[12], row[13]]], dtype=np.float32)
                        faces.append((x, y, fw, fh, kps))
            except Exception as e:
                pass
        if want_pose and self.pose_session is not None:
            pose = self._detect_pose_onnx(frame_bgr)
        return {"faces": faces, "pose": pose, "backend": self.backend}

    def _preprocess(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        s = self.pose_size
        if self._letterbox:
            scale = min(s / w, s / h)
            nw, nh = int(w * scale), int(h * scale)
            resized = cv2.resize(frame_bgr, (nw, nh))
            canvas = np.full((s, s, 3), 114, dtype=np.uint8)
            pad_x, pad_y = (s - nw) // 2, (s - nh) // 2
            canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
            img = canvas
        else:
            scale = s / w
            pad_x = pad_y = 0
            img = cv2.resize(frame_bgr, (s, s))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)
        return blob, scale, pad_x, pad_y

    def _detect_pose_onnx(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        blob, scale, pad_x, pad_y = self._preprocess(frame_bgr)
        try:
            outs = self.pose_session.run(None, {self.pose_input: blob})
        except Exception:
            return None
        out = np.array(outs[0])

        # YOLOv8-pose: [1, 56, 8400]
        if out.ndim == 3 and out.shape[1] >= 56 and out.shape[2] > 100:
            return self._decode_yolo_pose(out[0], scale, pad_x, pad_y)

        if out.ndim >= 3 and out.shape[-1] == 3:
            kp = out.reshape(-1, 3)[:17]
        elif out.ndim == 2 and out.shape[-1] >= 51:
            kp = out[0, :51].reshape(17, 3)
        else:
            return None
        pts = []
        for i in range(17):
            a, b = float(kp[i][0]), float(kp[i][1])
            c = float(kp[i][2]) if kp.shape[1] > 2 else 1.0
            if self._letterbox:
                a = (a - pad_x) / scale
                b = (b - pad_y) / scale
            pts.append((float(a), float(b), float(c)))
        return pts

    def _decode_yolo_pose(self, raw, scale, pad_x, pad_y):
        data = raw.T if raw.shape[0] == 56 else raw
        conf = data[:, 4]
        idx = int(np.argmax(conf))
        if conf[idx] < 0.25:
            return None
        row = data[idx]
        kps = row[5:56].reshape(17, 3)
        pts = []
        for i in range(17):
            kx, ky, kc = float(kps[i][0]), float(kps[i][1]), float(kps[i][2])
            kx = (kx - pad_x) / scale
            ky = (ky - pad_y) / scale
            pts.append((kx, ky, kc))
        return pts

    def has_pose(self):
        return self.pose_session is not None

    def backend_name(self):
        return self.backend
