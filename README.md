<p align="center">
  <img src="joyai-compat/assets/joyai_gradient_logo_64.png" alt="JoyAI-Video-Edit" width="96" />
</p>

# JoyAI-Video-Edit（v1.1-maxmax）

全 bf16、全输出、无量化、无虚影的实时视频角色替换服务。动态逐帧走无损调度，静止画面走帧缓存 + 渐进高保真，画质不降；离线成品再经三模型链路升至 1920×1080。

- **画质档位**：实时生成 624×360 / 2 步 / 全 bf16 DiT / 精确 KV store / 无 FP8 / 无局部合成 → 2× bicubic 至 1248×720，MJPEG q95；静态缓存命中后升级 fp32 bicubic + 限幅细节 + q98；**MP4 离线档 `JOYOMNI_OFFLINE_HQ=2`**（仅 `source=file`）：`4x-UltraSharp` 4× 超分 → 抗锯齿降采样 **1920×1080** → `GFPGAN v1.4` 人脸修复 → 原片高清帧差分回注（`JOYOMNI_HI_REF=1`），H.264 crf8 近无损输出；实时摄像头模式完全不变
- **实测帧率**：动态 **8.4–9.3 fps**（GPU 算力上限），静止 **约 25 fps**（上行 24 fps 封顶）
- **导入视频编辑**：支持上传 MP4 编辑并下载 MP4（`record_enabled: true`）
- **桌面一键启动**：渐变色 logo exe（`releases/JoyAI-Video-Edit.exe`）
- **简洁首页取代原界面（原页面完整保留）**：`/` 为默认简洁前置页，录制 / 导入 / 逐帧进度 / 自动下载 MP4 **全程留在简洁页**完成，不显示任何复杂设置；`/advanced` 为原完整实时编辑页面，通过前置页脚「⚙️ 进入高级实时编辑 →」进入、顶栏「🏠 前置页」返回（返回时自动释放摄像头）
  - 点击「录制 5 秒并换装」或「手动导入 MP4」自动完成换装并下载 MP4；换装设定仅保留「风格 · 3D」「白 T 恤」「特朗普」「外贸墨镜」四项且默认特朗普，另支持「🎲 随机玩法」/参考图/自定义指令；页面预留输入/输出双 16:9 播放位（原片回放 + 页内成品播放 + 下载按钮），文案与录制时长集中在 `static/index.html` 顶部的 `LANDING_CONFIG`
  - **双路摄像头录制**：浏览器允许摄像头时用 `getUserMedia` + `MediaRecorder` 本地录制；在内嵌预览面板/权限受限时自动回退到服务端 DirectShow 直采（`/api/camera/record`，PyAV libx264 MP4），无需浏览器授权；页脚「🌐 在系统浏览器中打开」可一键拉起 Chrome/Edge 用本地预览录制

---

## 快速部署手册

> 详细版与验收清单见 [DEPLOY.md](DEPLOY.md)；踩坑与一键回退见 [PITFALLS.md](PITFALLS.md)；已有 U 盘离线备份时按 [BACKUP.md](BACKUP.md) 还原，免重新下载权重。

### 前提（必须自备）

1. **等效 GPU**：NVIDIA RTX Spark N1X / `sm_121`、CUDA 13.4 可用，显存与算力接近量级（加显存不提帧率）
2. **ARM64 Python 环境**：win_arm64 的 `torch / torchvision / av / numpy / pillow` 不在 PyPI；推荐安装同版本 **ComfyUI Windows ARM64 portable**，直接复用其 `python_embeded\python.exe`（约 4.1 GB）；精确依赖见 [requirements.txt](requirements.txt)
3. **模型权重**：约 53.5 GB（`--skip-qwen`）或 73.5 GB（全量），由脚本从 hf-mirror 自动下载并校验；含 `4x-UltraSharp.pth`（67 MB）与 `GFPGANv1.4.pth`（332 MB）两个离线画质模型；YuNet 人脸模型 232 KB 已随仓库提供，不用下载

所有命令前请清空代理变量，否则 hf-mirror / localhost 会报 502：
`env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy`

### 四步启动

假设已解压发布包（`releases/JoyAI-Video-Edit-v1.1-maxmax.zip`）或 `git clone` 到 `<ROOT>`，且 `<PYTHON_EXE>` 指向你的 ARM64 embedded Python：

```bash
# 1) 环境自检（不下载；首次提示 DiT / VAE / MiMo MISSING 属正常）
"<PYTHON_EXE>" <ROOT>/joyai-compat/doctor.py

# 2) 自动拉取模型权重（断点续传 + 体积校验；--skip-qwen 省 20 GB）
"<PYTHON_EXE>" <ROOT>/joyai-compat/download_weights.py --skip-qwen

# 3) 再次自检，末尾应为 READY
"<PYTHON_EXE>" <ROOT>/joyai-compat/doctor.py

# 4) 启动服务（唯一入口，勿用上游 run_server.sh）
cd <ROOT>/joyai-compat
"<PYTHON_EXE>" run_joyai.py
```

或直接双击 `releases/JoyAI-Video-Edit.exe`。新机器路径不同时，在 exe 同目录放 `joyai.env`：

```ini
JOYAI_PROJECT_ROOT=D:\apps\JoyAI-Video-Edit-v1.1-maxmax
JOYAI_PYTHON=D:\apps\ComfyUI_windows_portable\python_embeded\python.exe
JOYOMNI_PROFILE=maxmax
```

启动器按「环境变量 > exe 同目录 `joyai.env` > 默认路径」读取，并自动查找 `joyai-compat/run_joyai.py`，无需重新打包。日志在 `joyai-compat/launcher_server.log`，异常在 `launcher_error.log`。

### 验收

```bash
curl -s http://127.0.0.1:8081/health                 # 200
curl -s http://127.0.0.1:8081/ | grep -o '"record_enabled": [a-z]*'   # true
python joyai-compat/bench_ws.py --fps 30 --seconds 20 --warmup 2 --jitter 2
```

日志 0 ERROR 且出现 `[STATIC-HIFI]` / `[FRAME-CACHE]` / `[REC]` 即为正常档位。导入一段视频编辑后应能通过 `/download_last` 得到 MP4。

---

## 我的运行环境

| 项 | 值 |
|---|---|
| OS | Windows 11 ARM64 |
| GPU | NVIDIA RTX Spark N1X（Blackwell，`sm_121`，6144 CUDA cores，48 SM） |
| 显存 / 统一内存 | `nvidia-smi` 报 64 GiB GPU 分区；CUDA 可见 109.73 GiB 统一内存 |
| Python | 3.14.8（ARM64），`C:\cuiarm\ComfyUI_windows_portable\python_embeded\python.exe` |
| PyTorch | `2.16.0.dev20261026+cu134`（ARM64 专用 wheel） |
| 核心依赖 | numpy 2.5.4、pillow 13.0.0、av 19.0.2、opencv 5.1.0、fastapi 0.117.1、uvicorn 0.37.0、websockets 16.0 |
| 服务地址 | `http://127.0.0.1:8081/` |
| 磁盘预算 | ARM64 Python 4.1 GB + 权重 DiT/VAE 32 GB + MiMo 16 GB + Qwen 21 GB（可省）+ 录制日志；约 73 GB / 跳过 Qwen 约 53 GB |

**模型权重清单**（均由 `download_weights.py` 从 hf-mirror 拉取到 `joyai-research/repo/deploy/deps/checkpoints/`，不入库）：

| 权重 | 来源 | 体积 | 说明 |
|---|---|---|---|
| DiT `dit/joyai_video_edit_dit_1101_face++.pth` | `jdopensource/JoyAI-Video-Edit` | ~32.5 GB | 16.26B 参数，2 步 SA-DMD 蒸馏 |
| VAE `vae/*` | `jdopensource/JoyAI-Video-Edit` | ~1.5 GB | — |
| MiMo-VL-7B-RL-2508 | `XiaomiMiMo/MiMo-VL-7B-RL-2508` | ~15 GB | 文本编码器，CPU offload |
| Qwen3.6-27B-GPTQ-4bit | `btbtyler09/Qwen3.6-27B-GPTQ-4bit` @ `bcfe8a7e` | ~20 GB | prompt enhancement；默认 `use_pe=false`，`--skip-qwen` 可省 |
| YuNet `face_detection_yunet_2023mar.onnx` | 已入库 | 232 KB | 人脸门禁与面部 ROI 必需 |

**性能基线（本机实测）**：动态全 DiT 8.4–9.3 fps（GPU 95–98% / 约 32–50 W，56 TFLOPS 接近上限）；静止缓存命中约 25 fps，零 DiT/VAE 重算；显存峰值 CUDA 视角 61.9 / 109.7 GiB，nvidia-smi 视角 46.8 / 64 GiB，瓶颈是算力而非显存。详见 [ENVIRONMENT.md](ENVIRONMENT.md)。

---

## 档位与一键回退

默认集中在 `joyai-compat/run_joyai.py` 的 `ENV` 字典，已有环境变量优先：

- `JOYOMNI_PROFILE=maxmax`（默认）| `exact` | `recompute`：仅改变帧缓存严格度，不改变画质
- 静态高保真：`JOYOMNI_STATIC_HIFI=1`、`STATIC_DETAIL=0.55`、`STATIC_JPEG_Q=98`
- MP4 离线高保真：`JOYOMNI_OFFLINE_HQ=2`（1=fp32 bicubic，2=再加限幅细节；0=关闭，仅 `source=file` 生效）
- 面部细节：全局限幅 USM `0.60/±3.5`，人脸 ROI `1.5/±6.5`（同输入 A/B：整体细节能量 +17.8%、人脸 +21.4%、平坦噪声 +0.005，零过冲）
- 切块自适应增强：`JOYOMNI_TILE_ADAPT=1`（12×7 块按局部纹理能量分配限幅增益并双线性平滑，人脸区 `1.10–2.40`，仍在 `±3.5/±6.5` clamp 内；A/B 再 +12% 细节、接缝比 1.172 与全局档持平、无光晕）
- 录制：`--record-dir joyai-compat/recordings`、`--record-codec libx264`、`--record-bitrate 16000000`

回退：切块自适应 `JOYOMNI_TILE_ADAPT=0`；增强前 `JOYOMNI_BOUNDED_SHARP=0 JOYOMNI_FACE_SHARP=0`；关 MP4 离线高保真 `JOYOMNI_OFFLINE_HQ=0`；关静态高保真 `JOYOMNI_STATIC_HIFI=0`；关帧缓存 `JOYOMNI_PROFILE=recompute`；关无损调度 `JOYOMNI_DIRECT_COMMIT=0 JOYOMNI_SKIP_STORE_TAIL=0 JOYOMNI_STREAM_PRIORITY=-1`。

---

## 交付物与文档

| 路径 | 说明 |
|---|---|
| `releases/JoyAI-Video-Edit.exe` | 渐变色 logo 桌面一键启动器（8,235,203 B，SHA256 `2b1cc95e4def8b9e0a497534e7f26c570aa7ace0a1ada6fb42acdbe10c20775b`） |
| `releases/JoyAI-Video-Edit-v1.1-maxmax.zip` | 完整源码 / 文档 / exe / 证据图归档（校验和见 `releases/SHA256SUMS.txt`） |
| `releases/SHA256SUMS.txt` | 以上成品校验和 |
| [BACKUP.md](BACKUP.md) | U 盘离线备份清单（权重/环境/成品路径、体积、拷贝与恢复步骤） |
| [DEPLOY.md](DEPLOY.md) | 从零复刻部署指南与验收清单 |
| [ENVIRONMENT.md](ENVIRONMENT.md) | 运行环境、权重、启动方式与性能基线 |
| [PITFALLS.md](PITFALLS.md) | 踩坑记录与一键回退 |
| [RELEASE_NOTES.md](RELEASE_NOTES.md) | 版本说明与 45+ 轮 A/B 结论 |
| [joyai-compat/README.md](joyai-compat/README.md) | 优化项与实验数据明细 |
