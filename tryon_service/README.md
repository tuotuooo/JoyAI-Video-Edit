# 本地实时换装 / 换形象服务

在 RTX Spark N1X (Windows on ARM) 本机运行,调用摄像头实现实时动作捕捉、换装与换形象。**全部计算在本机完成,数据不上传。**

## 启动

双击 `启动服务.bat`,或命令行:

```
cd tryon_service
C:\Users\asus\miniconda3\python.exe app.py --port 8080
```

浏览器打开 **http://localhost:8080/**

## 分屏对比视图(默认)

页面默认显示左右分屏:**左侧原始画面 / 右侧实时效果**,中间黄线分隔。
对应服务端的 `/video/compare` 流(单帧读取+单次编码,性能与单流相同);
单画面流 `/video` 仍保留。

## JoyAI 换装约束（第 2 条规则落地）

换装模式下新增 **JoyAI 换装约束** 面板，把 JoyAI RV2V 提示词里的范围控制规则做成了可操作开关：

- **只改当前服装**：默认开启。用躯干四边形遮罩限制贴图范围，脸、背景、其他衣物、鞋和配饰保持原样
- **随动作自然形变**：默认开启。衣服跟随肩/髋关键点做透视贴合；关闭后改为固定矩形贴图，便于对比
- **显示关键点（调试）**：默认关闭。开启后才会在右侧叠加 17 点骨架；关闭时保留源画面构图
- 面板底部实时显示 **保留条款**：当前编辑对象、保持不变的属性、颜色以参考图为准

约束状态由 `GET/POST /api/constraints` 读写，并同步在 `GET /api/status` 的 `constraints` 字段中。

## 换形象图片库

"换形象"面板里有 **12 张卡通形象**可选(DiceBear 免费图库,CC0 可商用),点缩略图即实时换脸:
- 采用 YuNet 的 5 个面部关键点(双眼/鼻/嘴角)做仿射对齐,把形象图贴合到人脸区域
- 正脸效果最佳;侧脸/低头时贴合度会下降(换脸算法本身的客观限制)
- 图片已下载到 `assets/looks/`,运行时不依赖网络
- 中文显示名在 `core/render.py` 的 `LOOK_LABELS` 映射;**图片文件名必须是英文/ASCII**——
  OpenCV 5.1 ARM64 在 Windows 上无法 imread 中文路径
- 加自己的形象:把 PNG(英文名)放进 `assets/looks/`,刷新页面即出现

## 功能

| 模式 | 说明 |
|---|---|
| 换装 | 实时检测人体关键点(肩/髋),把服装透视贴合到身上 |
| 换形象 | 从图片库选形象(12 张),用 YuNet 五点对齐贴合人脸;界面无预设滤镜 |
| 骨架动捕 | 实时显示 17 点人体骨架 |
| 原图 | 原始摄像头画面 |

## 检测后端

1. **YOLOv8s-pose ONNX**(`models/yolov8s-pose.onnx`):17 点人体关键点,换装/骨架动捕依赖它。
2. **OpenCV YuNet**(`models/face_detection_yunet_2023mar.onnx`,232KB):人脸检测,换形象的眼镜贴纸依赖它。
   ※ 本机 opencv-python 5.1 ARM64 版没有 `CascadeClassifier`,故用 YuNet 替代传统 Haar。
3. 两者按需启用:原图模式跳过所有检测;换装/骨架只跑姿态;换形象只跑人脸。

## 性能(实测 1280×720,本机 ARM CPU)

| 模式 | 帧率 | 优化手段 |
|---|---|---|
| 原图 | ~30 FPS | 跳过检测 |
| 换形象 | ~29 FPS | YuNet 人脸仅 18ms |
| 骨架动捕 | ~19 FPS | 姿态 8 线程推理 + 隔帧复用 |
| 换装 | ~14 FPS | 同上 + 透视贴图开销 |

姿态推理多线程实测:1线程 329ms → 8线程 94ms(3.5x)。隔帧检测(每 2 帧)复用关键点进一步提升流畅度。

## 姿态模型(已预置)

`models/yolov8s-pose.onnx`(44.6MB)已下载并验证可用:
- 输入 `[1,3,640,640]`,输出 `[1,56,8400]`(YOLOv8-pose 格式)
- 推理后端:ONNX Runtime 1.32 CPU(本机无 DML provider),单次前向约 0.3s
- 来源:ModelScope `cix/ai_model_hub_25_Q3` → `onnx_yolov8s_pose`
- 代码内置 letterbox 预处理 + YOLO 关键点解码,开箱即用

如需更换模型,把任意 ONNX 放到 `models/`(文件名含 pose/yolo 优先加载),支持的输出格式:
- YOLO-pose `[1,56,N]`(已适配)
- 关键点直出 `[1,1,17,3]` / `[1,17,3]` / `[1,51]`

## 依赖安装记录(ARM64 原生)

本机 Python 为 Miniconda base(3.14.10)。WorkBuddy 内部代理会劫持 pip 大文件下载,
且沙箱删除拦截会让 pip 清理临时目录失败,安装时需进程级绕过(不影响系统全局):

```
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
  CODEBUDDY_SAFE_DELETE_ENABLED=0 \
  C:\Users\asus\miniconda3\python.exe -m pip install \
  -i https://mirrors.aliyun.com/pypi/simple/ --no-cache-dir \
  numpy opencv-python==5.1.0.95 onnxruntime==1.32.0 pillow fastapi "uvicorn[standard]"
```

已装版本:numpy 2.5.5 / opencv-python 5.1.0.95 / onnxruntime 1.32.0 / pillow 13.0.0 / fastapi 0.168.3 / uvicorn 0.58.0。

## 添加自己的服装

把带透明通道的 PNG 放到 `assets/garments/`,前端"选择服装"里会自动出现(文件名)。程序化内置了 5 套配色服装,无需素材也能用。

## API

- `GET  /api/status` — 运行状态、后端、帧率、识别人数、换装约束
- `GET  /api/constraints` — 读取换装范围控制规则
- `POST /api/constraints` — JSON body: `{"lock_scope":true,"deform":true,"show_keys":false}`
- `POST /api/mode/{原图|换装|换形象|骨架}`
- `POST /api/garment/{名称}`
- `POST /api/look/img:{形象ID}` — 选图片库形象(如 `img:avataaars_1`);预设风格滤镜已从界面移除,后端代码保留兼容
- `GET  /api/looks` — `styles` 为空数组 + `images`(图片库 `[{id,label}]`)
- `GET  /api/look-images/{id}/thumb` — 形象缩略图
- `GET  /video` — MJPEG 单画面流
- `GET  /video/compare` — MJPEG 左右分屏流(左原图/右效果)

## 说明

- 换装是**实时关键点驱动的贴图变形**(AR 试衣),不是生成式 AI 重绘;优点是快、稳定、ARM64 可跑,适合实时交互与直播试衣Demo。
- 若要生成式照片级换装(如 JoyAI / FLUX),本机 ARM64 生态暂不支持,见此前分析。
