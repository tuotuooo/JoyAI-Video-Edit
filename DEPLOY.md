# 从零复刻部署指南（v1.0-maxmax）

本文件回答「拿到发布包后，能否在真实机器上复刻出同一套服务」。结论先说在前面：

- **源码、画质档位、调度优化、启动器、A/B 结论：可以完整复刻**（全部在发布包内）。
- **开箱即用：不行**，必须自备 3 类外部依赖（ARM64 Python 环境、模型权重、等效 GPU）。原因见下。
- **跨机器逐帧完全一致：不保证**（cuDNN/线程调度本身存在非确定性；同配置跨进程实测约 23 dB 差异）。但画质档位、帧率区间与行为可以复现。

## 1. 复刻所需的外部前提

| 项 | 本机值 | 是否入库 | 说明 |
|---|---|---|---|
| GPU / 驱动 | RTX Spark N1X，sm_121，64 GiB 分区 / 109.73 GiB 统一内存 | — | 需要 CUDA 13.4 可用、算力与显存接近的量级；加显存不提帧率 |
| OS / Python | Windows 11 ARM64，Python 3.14.8 | 否 | 见下方「Python 环境」 |
| PyTorch | `2.16.0.dev20261026+cu134`（ARM64 专用 wheel） | 否 | ARM64 win 无 PyPI wheel |
| 模型权重 | DiT 31.0 GB + VAE 1.5 GB + MiMo 15 GB（+ 可选 Qwen 20 GB） | 否 | `download_weights.py` 从 hf-mirror 拉取，支持断点续传 |
| YuNet 人脸模型 | `face_detection_yunet_2023mar.onnx`（~0.23 MB） | **是** | 已入库并随发布包分发，人脸门禁与面部 ROI 必需 |

**实测磁盘预算**：embedded Python 环境 `4.1 GB`；权重目录 DiT+VAE `32 GB`、MiMo `16 GB`、Qwen `21 GB`（`--skip-qwen` 可省）、YuNet `~0.23 MB`。合计约 **73 GB**（`--skip-qwen` 约 **53 GB**），另留若干 GB 给录制与日志。

### Python 环境（最大的硬门槛）

`requirements.txt` 列出精确版本，但 **torch / torchvision / av / numpy / pillow 等 win_arm64 wheel 不在 PyPI**。
本机使用的是 `C:\cuiarm\ComfyUI_windows_portable\python_embeded\python.exe`（ComfyUI Windows ARM64 portable 自带环境）。
因此复刻时有两条路：

1. **推荐**：安装同版本 ComfyUI Windows ARM64 portable，直接复用其 `python_embeded`；
2. 自行准备满足 `requirements.txt` 的 win_arm64 Python 3.14 + CUDA 13.4 环境。

`pip install -r requirements.txt` **仅在已有 ARM64 wheel 源时可用**，不能直接在一台空的 x86 机器上跑出本档位。

## 2. 从零部署步骤

假设已解压到 `<ROOT>`（目录内含 `joyai-compat/`、`joyai-research/`、`DEPLOY.md` 等），且已备好上述 Python。

```bash
# 1) 环境自检：确认 import / shim / CUDA / 权重状态（不下载）
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
  "<PYTHON_EXE>" <ROOT>/joyai-compat/doctor.py
# 期望末尾输出: READY（首次会提示 DiT / VAE / MiMo MISSING，属正常）

# 2) 下载权重（默认全部 ~69 GB；use_pe=false 可省 20 GB）
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
  "<PYTHON_EXE>" <ROOT>/joyai-compat/download_weights.py --skip-qwen
# 下载结束会自动校验各权重体积，防止中断产生半截文件

# 3) 再跑一次自检，应为 READY
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
  "<PYTHON_EXE>" <ROOT>/joyai-compat/doctor.py

# 4) 启动服务（唯一入口，勿用上游 run_server.sh）
cd <ROOT>/joyai-compat
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
  "<PYTHON_EXE>" run_joyai.py
```

或双击 `releases/JoyAI-Video-Edit.exe`（本地也有 `dist/` 与桌面同名文件，可复制到 `<ROOT>` 旁）。若新机器上路径不同，在 exe 同目录放 `joyai.env`：

```ini
JOYAI_PROJECT_ROOT=D:\apps\JoyAI-Video-Edit-v1.0-maxmax
JOYAI_PYTHON=D:\apps\ComfyUI_windows_portable\python_embeded\python.exe
JOYOMNI_PROFILE=maxmax
```

启动器按「环境变量 > exe 同目录 joyai.env > 默认路径」读取，并自动在 exe 同级/上级查找 `joyai-compat/run_joyai.py`，无需重新打包。

## 3. 验收清单

```bash
# 服务健康
curl -s http://127.0.0.1:8081/health          # 200
curl -s http://127.0.0.1:8081/ | grep -o '"record_enabled": [a-z]*'
# 应为 "record_enabled": true（导入视频编辑后可下载 mp4）

# 端到端帧率 / 缓存命中
python joyai-compat/bench_ws.py --fps 30 --seconds 20 --warmup 2 --jitter 2
# 动态全 DiT: 8.4–9.3 fps；静止缓存命中: ~25 fps（上行 24 fps 封顶）

# 画质 A/B（需要一次真实录制会话目录）
python joyai-compat/quality_steps_probe.py --rec <recordings/<session>> --steps 2 --frames 45
```

日志：`joyai-compat/launcher_server.log`（exe 启动）或启动终端；异常：`launcher_error.log`。0 ERROR 且出现 `[STATIC-HIFI]` / `[FRAME-CACHE]` / `[REC]` 即为正常档位。

## 4. 需要注意的差异与不要踩的坑

1. **不要运行 `joyai-research/repo/deploy/run_server.sh`**：那是上游 840×480、FP8 开启、PE 开启的原始脚本，与本档完全不同。本项目唯一入口是 `joyai-compat/run_joyai.py`。
2. **代理**：系统代理会让 hf-mirror / localhost 请求 502，所有命令前清空 `HTTP(S)_PROXY`。
3. **端口**：8081 被占用时先 `netstat -ano | findstr "127.0.0.1:8081"` 再结束旧 PID；启动器会复用已健康的服务。
4. **画质不可逐像素保证**： cuDNN conv3d / 线程调度非确定；sm_121 不支持 rowwise/blockwise FP8；生成分辨率锁定 624×360（更高会角色崩坏），后处理 2× bicubic 到 1248×720。
5. **帧率预期**：动态 ~8.4–9.3 fps 是该 GPU 在 bf16 全输出下的算力上限，不是配置错误；加显存不会提升。
6. 详细踩坑与一键回退见 `PITFALLS.md`，45+ 轮 A/B 数据见 `joyai-compat/README.md`。

## 5. 一键核对清单

- [ ] `doctor.py` 输出 `READY`
- [ ] `face_detection_yunet_2023mar.onnx` 存在于 `deps/checkpoints/`
- [ ] `GET /health` = 200，`record_enabled: true`
- [ ] 导入一段视频并编辑，能 `/download_last` 得到 mp4
- [ ] 动态 fps 8.4–9.3，静止 ~25，日志 0 ERROR
