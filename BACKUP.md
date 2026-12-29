# 离线备份与恢复清单（U 盘存档用）

把下列文件拷到 U 盘后，在断网或 hf-mirror 不可用时也能复原整套服务，**无需重新下载约 70 GB 权重**。

**总量**：全量约 **71.6 GiB（77 GB）**；跳过 Qwen 约 **51.2 GiB（55 GB）**。

---

## 1. 必须备份（A 类）

| # | 内容 | 物理路径 | 体积 |
|---|---|---|---|
| A1 | 模型权重根目录 | `C:\Users\asus\WorkBuddy\2026-12-21-15-32-09\joyai-research\repo\deploy\deps\checkpoints\` | 67.78 GiB / 100 文件 |
| A2 | ARM64 Python 环境 | `C:\cuiarm\ComfyUI_windows_portable\python_embeded\` | 3.88 GiB / 70,063 文件 |
| A3 | 发布归档 + 启动器 + 校验和 | `C:\Users\asus\WorkBuddy\2026-12-21-15-32-09\releases\`（`JoyAI-Video-Edit-v1.0-maxmax.zip`、`JoyAI-Video-Edit.exe`、`SHA256SUMS.txt`） | 31.8 MB |

A1 明细（可按需只拷其中一部分）：

| 子目录 / 文件 | 体积 | 是否必需 |
|---|---|---|
| `JoyAI-Video-Edit\`（DiT + VAE） | 31.72 GiB / 9 文件 | **必需** |
| `MiMo-VL-7B-RL-2508\` | 15.50 GiB / 45 文件 | **必需**（文本编码器） |
| `Qwen3.6-27B-GPTQ-Int4-FOEM\` | 20.43 GiB / 43 文件 | 可选，默认 `use_pe=false`，省 20.43 GiB |
| `face_detection_yunet_2023mar.onnx` | 232 KB | 已在 A3 压缩包内，可不单独拷 |
| `sr\4x-UltraSharp.pth` | 64 MB | **必需**（离线 MP4 4× 超分 1920×1080）；缺失时自动回退 1248×720，也可用 `download_weights.py` 重新拉取 |
| `sr\GFPGANv1.4.pth` | 332 MB | **必需**（离线 MP4 GFPGAN 人脸修复，2026-12-29 新增）；缺失时自动跳过人脸修复，也可用 `download_weights.py` 重新拉取 |
| `sr\RealESRGAN_x4plus.pth` | 64 MB | 可选备选模型（`JOYOMNI_SR_MODEL=x4plus`，观感更自然、锐度略低） |

A2 明细：`Lib\` 3.85 GiB / 69,984 文件（含 ARM64 专用 `torch 2.16.0.dev+cu134`、`av`、`opencv`、`numpy`、`pillow` 等），`Scripts\` 40 文件，`share\` 1 文件。win_arm64 wheel 不在 PyPI，因此 **必须拷这个目录**，不能靠 `pip install -r requirements.txt` 替代。

## 2. 推荐备份（B / C 类）

| # | 内容 | 物理路径 | 体积 | 说明 |
|---|---|---|---|---|
| B | ComfyUI portable 其余部分 | `C:\cuiarm\ComfyUI_windows_portable\`（除 `python_embeded`） | 很小 | 若目标机也想跑 ComfyUI 本体可一并留底；本项目不需要 |
| C | 已编辑的视频录制会话 | `C:\Users\asus\WorkBuddy\2026-12-21-15-32-09\joyai-compat\recordings\` | 0.30 GiB / 47 文件 | 12 个会话的输入/录制/下载 MP4；用于画质 A/B 复盘，可省 |

## 3. 不需要备份

- `.git\`、`.workbuddy\`、日志（`launcher_server.log` / `launcher_error.log`）、探针输出、`__pycache__`：源码与文档都在 A3 压缩包内
- 系统 CUDA 13.4 驱动、显示驱动：随目标机硬件安装，不随 U 盘迁移
- 桌面上的 `JoyAI-Video-Edit.exe` 与 `JoyAI-Video-Edit-v1.0-maxmax.zip` 是 A3 的副本，不用重复拷

---

## 4. 拷到 U 盘（注意事项 + 命令）

1. **U 盘格式必须是 exFAT 或 NTFS**：DiT 单文件超过 4 GB，FAT32 会写入失败。
2. **小文件极多**（A2 有 7 万个文件），直接资源管理器拖拷会非常慢。两种方式任选：
   - 原样镜像（推荐，恢复最快），用 `robocopy` 多线程：
     ```cmd
     robocopy "C:\Users\asus\WorkBuddy\2026-12-21-15-32-09\joyai-research\repo\deploy\deps\checkpoints" "U:\JoyAI-backup\checkpoints" /E /MT:8 /R:1 /W:1
     robocopy "C:\cuiarm\ComfyUI_windows_portable\python_embeded" "U:\JoyAI-backup\python_embeded" /E /MT:8 /R:1 /W:1
     robocopy "C:\Users\asus\WorkBuddy\2026-12-21-15-32-09\releases" "U:\JoyAI-backup\releases" /E /R:1 /W:1
     ```
   - 或用 7-Zip 分卷压缩，减少小文件开销：
     ```cmd
     7z a -v10g -mx=1 "U:\JoyAI-backup\python_embeded.7z" "C:\cuiarm\ComfyUI_windows_portable\python_embeded"
     ```
     （权重本身已是压缩格式，不必再压，`-mx=1` 或存储即可。）
3. **完整性核对**：成品 zip / exe 用 `certutil -hashfile <file> SHA256` 对照 `releases\SHA256SUMS.txt`；权重与环境的完整性在恢复后用 `doctor.py` 校验（会按最小体积检查 DiT / VAE / MiMo 并输出 `READY`）。

---

## 5. 从 U 盘恢复（目标机：Windows 11 ARM64 + 等效 sm_121 GPU + CUDA 13.4）

**前提**：硬件与系统/驱动需与本机等效（RTX Spark N1X / `sm_121`、CUDA 13.4 可用；加显存不提帧率）。

1. **解压发布归档** A3 的 `JoyAI-Video-Edit-v1.0-maxmax.zip` 到目标目录 `<ROOT>`（内含 `joyai-compat\`、`joyai-research\`、`DEPLOY.md` 等），把 `JoyAI-Video-Edit.exe` 和 `SHA256SUMS.txt` 放在 `<ROOT>\releases\`。
2. **还原权重** A1 到：
   ```
   <ROOT>\joyai-research\repo\deploy\deps\checkpoints\
   ```
   保持 `JoyAI-Video-Edit\`、`MiMo-VL-7B-RL-2508\`、`Qwen3.6-27B-GPTQ-Int4-FOEM\` 三层子目录名不变，并保留 `face_detection_yunet_2023mar.onnx`。
3. **还原 Python 环境** A2 到原路径 `C:\cuiarm\ComfyUI_windows_portable\python_embeded\`。若放到别处（如 `D:\apps\python_embeded\`），在 exe 同目录建 `joyai.env`：
   ```ini
   JOYAI_PROJECT_ROOT=D:\apps\JoyAI-Video-Edit-v1.0-maxmax
   JOYAI_PYTHON=D:\apps\python_embeded\python.exe
   JOYOMNI_PROFILE=maxmax
   ```
   启动器按「环境变量 > exe 同目录 `joyai.env` > 默认路径」读取，无需重新打包 exe。
4. **（可选）还原录制会话** C 到 `<ROOT>\joyai-compat\recordings\`。
5. **环境自检**（清空代理，避免 localhost 走代理报 502）：
   ```cmd
   set HTTP_PROXY=
   set HTTPS_PROXY=
   "C:\cuiarm\ComfyUI_windows_portable\python_embeded\python.exe" "<ROOT>\joyai-compat\doctor.py"
   ```
   末尾应输出 `READY`；若提示 DiT / VAE / MiMo MISSING，说明权重目录放错了位置。
6. **启动**：双击 `<ROOT>\releases\JoyAI-Video-Edit.exe`（渐变启动窗口，就绪后自动开浏览器），或命令行：
   ```cmd
   cd <ROOT>\joyai-compat
   "C:\cuiarm\ComfyUI_windows_portable\python_embeded\python.exe" run_joyai.py
   ```
   不要运行上游 `joyai-research\repo\deploy\run_server.sh`（那是 840×480 + FP8 的原始档）。
7. **验收**：
   ```cmd
   curl -s http://127.0.0.1:8081/health
   curl -s http://127.0.0.1:8081/ | findstr "record_enabled"
   ```
   期望 `200` 与 `"record_enabled": true`；导入一段视频编辑后可 `/download_last` 得到 MP4。日志 `<ROOT>\joyai-compat\launcher_server.log` 出现 `[STATIC-HIFI]` / `[FRAME-CACHE]` / `[REC]` 且 0 ERROR 即正常 maxmax 档。

详细说明另见 [DEPLOY.md](DEPLOY.md) 与 [ENVIRONMENT.md](ENVIRONMENT.md)。
