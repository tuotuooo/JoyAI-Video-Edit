# JoyAI-Video-Edit 运行环境与复用说明

## 硬件 / 系统

| 项 | 值 |
|---|---|
| OS | Windows 11 ARM64 |
| GPU | NVIDIA RTX Spark N1X（Blackwell，sm_121，6144 CUDA cores，48 SM） |
| 显存 / 统一内存 | nvidia-smi 报 64 GiB GPU 分区；CUDA 可见 109.73 GiB 统一内存 |
| Python | 3.14.8（ARM64），`C:\cuiarm\ComfyUI_windows_portable\python_embeded\python.exe` |
| PyTorch | `2.16.0.dev20261026+cu134`（ARM64 专用 wheel） |
| 核心依赖 | numpy 2.5.4、pillow 13.0.0、av 19.0.2、opencv 5.1.0、fastapi 0.117.1、uvicorn 0.37.0、websockets 16.0 |
| 推理服务端口 | `http://127.0.0.1:8081/` |

## 模型权重（不入库，用脚本下载）

运行 `joyai-compat/download_weights.py` 通过 hf-mirror 拉取到
`joyai-research/repo/deploy/deps/checkpoints/`：

- `jdopensource/JoyAI-Video-Edit` 的 `dit/joyai_video_edit_dit_1101_face++.pth`（约 32.5 GB，16.26B 参数，2 步 SA-DMD 蒸馏）与 `vae/*`（约 1.5 GB）
- `XiaomiMiMo/MiMo-VL-7B-RL-2508`（约 15 GB，文本编码器，CPU offload）
- `btbtyler09/Qwen3.6-27B-GPTQ-4bit` revision `bcfe8a7ec20eec6ce67ded4669819ae77e73af3a`（约 20 GB，prompt enhancement，当前 `use_pe=false` 可不用）
- `face_detection_yunet_2023mar.onnx`（YuNet 人脸检测，232 KB，**已入库随发布包提供**，不需下载）
- `lokCX/4x-Ultrasharp` 的 `4x-UltraSharp.pth`（约 67 MB，离线 MP4 专用 4× 超分模型，下载到 `deps/checkpoints/sr/`；缺失时自动回退到 2× bicubic 1248×720。环境自带 `spandrel 0.4.2` 加载，不需要 basicsr）
- `th3w33knd/GFPGANv1.4` 的 `GFPGANv1.4.pth`（约 332 MB，离线 MP4 专用人脸修复模型，下载到 `deps/checkpoints/sr/`；同样由 `spandrel 0.4.2` 的 GFPGAN 架构加载；缺失时自动跳过人脸修复、仅保留超分输出）

下载时务必清空代理变量（否则 localhost 与镜像请求会走代理）：
`env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy python download_weights.py --skip-qwen`
`--skip-qwen` 可省去 20 GB 的 Qwen 权重（默认 `use_pe=false` 用不到）；下载结束会自动按最小体积校验完整性。
从零复刻部署的完整步骤与验收清单见根目录 `DEPLOY.md`。

## 启动方式

1. **桌面一键启动（推荐）**：双击 `JoyAI-Video-Edit.exe`（渐变色 logo，7.9 MB）。
   它检测 `127.0.0.1:8081/health`，已运行则直接开浏览器，否则用上述 embedded Python
   后台拉起 `run_joyai.py`，渐变启动窗口显示进度，就绪后打开页面。
   服务日志：`joyai-compat/launcher_server.log`；异常：`launcher_error.log`。
2. **命令行**：
   ```
   cd joyai-compat
   env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
     "C:/cuiarm/ComfyUI_windows_portable/python_embeded/python.exe" run_joyai.py
   ```
   额外命令行参数追加在默认参数之后，可覆盖单项（如 `--width 816 --height 456`）。
3. **重新打包桌面 exe**：
   ```
   python -m PyInstaller --noconfirm --clean --onefile --noconsole \
     --icon "<abs>/joyai-compat/assets/joyai_gradient_logo.ico" \
     --name "JoyAI-Video-Edit" --distpath "C:/Users/asus/Desktop" \
     --workpath build_launcher --specpath build_launcher launcher.py
   ```
   图标由 `assets/make_logo.py` 生成（紫→蓝→青绿渐变 + 白色播放/视频帧符号）。

## 运行档位与关键开关

所有默认值集中在 `joyai-compat/run_joyai.py` 的 `ENV` 字典，已有环境变量优先（`os.environ.setdefault`）。

- `JOYOMNI_PROFILE=maxmax`（默认）| `exact` | `recompute`：只改变帧缓存严格度，不改变画质
- 全输出画质：624×360 / 2 步 / 全 bf16 DiT（无 FP8）/ 精确 KV store / `first` 静态文本 / VAE fp16 / 2× bicubic → 1248×720 / MJPEG q95 / 上行 q0.95
- 帧缓存与静态高保真：`JOYOMNI_FRAME_CACHE=1`、`TOL=0.6`、`JOYOMNI_STATIC_HIFI=1`、`STATIC_DETAIL=0.55`、`STATIC_JPEG_Q=98`
- MP4 离线高保真：`JOYOMNI_OFFLINE_HQ=2`（仅 `source=file` 会话，fp32 2× bicubic + 无光晕限幅细节 + 限幅 USM/人脸 ROI；实时摄像头不受影响）
- 面部细节：`JOYOMNI_BOUNDED_SHARP=0.60`、`BOUNDED_CAP=3.5`、`FACE_SHARP=1.5`、`FACE_CAP=6.5`（严格限幅，零光晕）
- 切块自适应：`JOYOMNI_TILE_ADAPT=1`、`TILE_BLOCKS=12`、`TILE_LO=0.50`、`TILE_HI=1.10`、`TILE_FACE_LO=1.10`、`TILE_FACE_HI=2.40`
- 服务端摄像头直采：`/api/camera/record` 640×480 / 24 fps / libx264 `superfast` `crf=12`
- 录制：`--record-dir joyai-compat/recordings`、`--record-codec libx264`、`--record-bitrate 16000000`；`source=file` 会话用 crf8 近无损 MP4

一键回退：`JOYOMNI_TILE_ADAPT=0`（切块自适应关）；`JOYOMNI_BOUNDED_SHARP=0 JOYOMNI_FACE_SHARP=0`（增强前）；`JOYOMNI_OFFLINE_HQ=0`（MP4 离线高保真关）；
`JOYOMNI_STATIC_HIFI=0`（静态高保真关）；`JOYOMNI_PROFILE=recompute`（帧缓存关）；
`JOYOMNI_DIRECT_COMMIT=0 JOYOMNI_SKIP_STORE_TAIL=0 JOYOMNI_STREAM_PRIORITY=-1`（无损调度回退）。

## 复现/验证工具

| 脚本 | 用途 |
|---|---|
| `joyai-compat/bench_ws.py` | WebSocket 端到端 fps / 缓存命中统计；支持 `--static`、`--jitter`、`--blink-every` |
| `joyai-compat/quality_steps_probe.py` | 重放录制会话输入，导出实际下载帧做 A/B |
| `joyai-compat/profile_ops.py` | eager 逐 kernel 归因与 CUDA trace |
| `joyai-compat/verify_opt.py` | 优化项逐位一致性核验 |
| `joyai-compat/doctor.py` | 环境与依赖自检 |

## 性能基线（本机实测）

- 动态逐帧全 DiT：**8.4–9.3 fps**（0 缓存命中），单 chunk GPU kernel 约 923 ms，DiT bf16 GEMM 551.5 ms（59.8%）、VAE conv3d 135 ms（14.6%），GPU 95–98% / 约 32–50 W，56 TFLOPS 已接近硬件上限
- 静止画面（帧缓存命中）：**约 25 fps**（上行 24 fps 封顶），静态高分升级用 fp32 bicubic + 限幅细节 + q98，零 DiT/VAE 重算
- 显存峰值：CUDA 视角 61.9 / 109.7 GiB；nvidia-smi 视角 46.8 / 64 GiB（约 71%）；无换页/溢出，瓶颈为算力而非显存容量
