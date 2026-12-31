# JoyAI-Video-Edit — v1.1-maxmax 发布说明

**一句话**：全 bf16、全输出、无量化、无虚影的实时视频角色替换服务，配渐变色 logo 桌面一键启动器；
动态靠无损调度与帧缓存，静态靠缓存命中 + 渐进高保真，离线成品经「4x-UltraSharp 超分 + GFPGAN 人脸修复 + 原片高清帧回注」三模型升至 1920×1080，简洁首页常驻输入/输出双视频位。

## 交付物清单

| 交付物 | 路径 | 说明 |
|---|---|---|
| 桌面启动器 | `releases/JoyAI-Video-Edit.exe`（亦在 `dist/` 与桌面） | 7.9 MB，PyInstaller onefile win_arm64，内嵌 7 尺寸渐变 ICO |
| 发布归档 | `releases/JoyAI-Video-Edit-v1.1-maxmax.zip` | 27.91 MB，200 项 + MANIFEST，含 HI-REF / GFPGAN / 超分对比图；SHA256 与 exe 见 `releases/SHA256SUMS.txt` |
| 渐变 logo | `joyai-compat/assets/joyai_gradient_logo.png` / `.ico` | 紫→蓝→青绿渐变 + 白色视频播放符号，网页 favicon 同款 |
| 启动入口 | `joyai-compat/run_joyai.py`、`launcher.py` | 默认 maxmax 档 + 环境变量覆盖 |
| 核心服务 | `joyai-research/repo/deploy/xvideo/serving/{serve_joyomni_streaming,joyomni_streaming,graph_runner}.py` | 流式会话、帧缓存、后处理、CUDA Graph |
| 前端页面 | `joyai-research/repo/deploy/static/index.html` | 上行 q0.95、下行 60/85/95 档、内嵌渐变 favicon |
| 加速内核 | `joyai-compat/{native_ops,fused_kernels,nvrtc_rt}.py`、`shim/` | 融合 ATen/NVRTC 内核、QKV scatter |
| 文档 | `README.md`、`ENVIRONMENT.md`、`PITFALLS.md`、`RELEASE_NOTES.md`、`DEPLOY.md` | 45+ 轮进度、环境清单、踩坑、从零复刻部署指南 |
| 工具 | `download_weights.py`、`bench_ws.py`、`quality_steps_probe.py`、`profile_ops.py`、`doctor.py` | 权重下载与校验、环境自检与剖析 |
| 人脸模型 | `joyai-research/repo/deploy/deps/checkpoints/face_detection_yunet_2023mar.onnx` | 232 KB，已入库；人脸门禁与面部 ROI 必需 |

模型权重（约 69 GB；`--skip-qwen` 时约 49 GB）不入库，由 `download_weights.py` 从 hf-mirror 下载并做体积校验。
真实部署复刻条件与验收清单见 `DEPLOY.md`：源码与配置可完整复刻，但 ARM64 embedded Python 与模型权重需自备。

## 当前画质与性能

- 生成 624×360，全 bf16 DiT，2 步，精确 KV store，`first` 静态文本，VAE fp16；2× bicubic → 1248×720，MJPEG q95
- 动态逐帧：**8.4–9.3 fps**（3D 引擎 95–98%，56 TFLOPS，已触硬件算力上限）
- 静止画面：**约 25 fps**（上行 24 fps 封顶），缓存命中后 fp32 bicubic + 限幅细节 + q98，**零 DiT/VAE 重算**
- 静态 + ±2/±4 摄像头噪点：24.82 / 24.04 fps；眨眼（局部动作）正确拒绝缓存
- 面部细节：BT.709 亮度 Y 单独增强（色度 Cb/Cr 不动）+ 12×7 切块自适应限幅 USM，全局 0.60–1.40(±4/255)、人脸 ROI 1.30–2.80(±7.5/255)；相比 RGB 空间增强整体 +8.9%、人脸 +12.0%、色边 −3.1%，无光晕。离线 MP4 导入与实时摄像头同样启用 YuNet 面部追踪（离线仅追踪 ROI、不做门禁拦截），静态高保真锚点同样走该增强，避免静止/运动切换时面部锐度跳变
- 显存：CUDA 视角 61.9 / 109.7 GiB，nvidia-smi 视角 46.8 / 64 GiB；容量有余量，瓶颈是算力

## 离线 MP4 高清超分（1920×1080，第二模型）

- **专用超分模型**：`4x-UltraSharp.pth`（ESRGAN 家族 RRDBNet 16.7M 参数，67 MB，`deps/checkpoints/sr/`，`spandrel` 加载），仅在离线会话（`source=file`：录制 10 秒或导入 MP4）生效，实时摄像头完全不占用、帧率不变
- **链路**：DiT 解码的干净 624×360 原始帧 → 4× 超分到 2496×1440 → 抗锯齿 bicubic 降采样到 **1920×1080** → 录制 H.264 crf8；超分后跳过旧的限幅 USM/人脸 ROI（实测叠加会把 face lap_var 227→428 过锐），可用 `JOYOMNI_SR_POST_SHARP=1` 恢复
- **实测（同一 DiT 原始帧）**：旧 2× bicubic+增强 1248×720 整体 lap_var 50.2 / 人脸 75.3；新 4× 超分 1080p 整体 170.1 / 人脸 227.3（分别 +239% / +202%），文字、眼镜、发丝、衣纹清晰度肉眼可见提升；端到端 17 帧短测输出 1920×1080 MP4，finalize 排空 22.9 s（channels_last 优化后单帧约 0.52 s，10 秒片约 3–4 分钟）
- **配置**：`JOYOMNI_SR_MODE=offline`（默认）/`off`/`all`，`JOYOMNI_SR_MODEL=ultrasharp|x4plus|x2`，`JOYOMNI_SR_OUT_W/H=1920/1080`，`JOYOMNI_SR_DOWNSCALE=antialias|area`，`JOYOMNI_SR_POST_SHARP=0`
- **配套**：`download_weights.py` 新增第 5 步下载超分权重；离线 finalize 排空超时由固定 20 s 改为按待处理帧数动态计算（超分开启时 2.5 s/帧），前端 finalize watchdog 同步放宽；简洁首页副标题标注 1920×1080

## 离线人脸修复（GFPGAN v1.4，第三模型，2026-12-29）
- **问题**：624×360 下 DiT 生成的人脸仅约 110×150 px，4× 超分只能放大现有边缘，脸仍是"油画平涂"，眼睛/眉毛/嘴唇缺少结构细节
- **方案**：离线 HD 链路在超分之后新增 `deps/checkpoints/sr/GFPGANv1.4.pth`（332 MB，`spandrel` 加载 GFPGAN 架构，fp32，确定式 `randomize_noise=False`）：YuNet 5 点关键点 → 512×512 FFHQ 对齐 → GFPGAN 修复 → 逆变换 + 羽化椭圆蒙版回贴；`face_restorer.py` 封装，`joyomni_streaming.py` 超分分支调用，仅离线（`source=file`）生效，实时摄像头与帧率完全不变
- **效果（同一 DiT 原始帧）**：修复前 1080p 人脸是色块状眼/眉/唇；修复后虹膜、高光、眉毛毛发、嘴唇纹理与皮肤过渡清晰可辨；对照图 `joyai-compat/hq_ab/face_restore/before_after_face.png`
- **耗时**：首帧约 1.1 s（含模型加载/预热），稳态约 0.25 s/帧（超分 0.52 s/帧之外）；端到端 17 帧短测 1920×1080 MP4，finalize 排空 23.1 s，17/17 帧完成人脸修复
- **配置**：`JOYOMNI_FACE_RESTORE=1`（默认开）/`0` 关闭；`JOYOMNI_FACE_RESTORE_MODEL=gfpgan`；`JOYOMNI_FACE_RESTORE_STRENGTH=1.0`（0–1 混合强度，蒙版回贴比例）；权重缺失或该帧未检测到人脸时自动原样透传
- **已知待调**：GFPGAN 皮肤偏细腻、局部边缘偶有轻微"换脸感"，下一步可按反馈调混合强度、色彩匹配与时序稳定

## 增加信息源：原片高清帧旁路（HI-REF，2026-12-30）

- **问题根因**：DiT 只看 624×360 缩略帧，前端在送帧前把原片（常为 1080p）直接缩掉；超分与 GFPGAN 再怎么强化，也只能在"已经丢失的背景与几何信息"上做补全，天花板受限于输入信息量，且 DiT 重绘背景时会出现天花板线条扭曲、灯具周围伪影
- **方案**：服务端在 `session_granted` 广播 `hi_source`；启用时前端对 `source=file` 每帧额外发送一路全分辨率 JPEG（最长边 ≤1920、q92），以 `hi_frame_meta`/二进制附加帧上行，按 `seq` 与低清帧严格对齐；后处理新增 `serving/hi_ref.py`，在超分 + GFPGAN 之后用「生成帧 vs 原片高清帧」的平滑差分掩膜，把未改动区域的**真实原片像素**直接回注，改动区域仍保留生成角色；另外强制保护 YuNet 人脸框，避免原人物面部渗漏造成重影
- **效果**：同一 17 帧端到端实测，背景扭曲线条与虚假暗斑被消除，角色与面部零变化、无虚影；输出 1920×1080 MP4，finalize 25.97 s（无 HI-REF 为 23.13 s，约 +0.16 s/帧）。真实 1080p 原片下背景细节也一并回到原始清晰度；对照图 `joyai-compat/hq_ab/hi_ref/before_after_half.png`、`joyai-compat/hq_ab/hi_ref_e2e/before_after_half.png`
- **配置**：`JOYOMNI_HI_REF=1`（默认开）/`0` 关闭；`JOYOMNI_HI_REF_STRENGTH=1.0`（0–1 回注强度）。仅离线 `source=file` 生效，实时摄像头不发送附加帧、帧率不受影响
- **后续可加的信息源**：多帧时序上下文（前后帧联合修复，抑制闪烁）、多张参考图（正视/侧视/表情，提高身份保真）、场景光照/色温统计（让人脸更贴合环境）

## 简洁首页（默认 `/`）与高级原页面（`/advanced`）

- **双视图路由**：`/` 为独立简洁首页，`body.landing-mode` 隐藏原页面所有顶层 UI（顶栏 / stage / cmdbar / lightbox），录制→逐帧进度→自动下载全程留在简洁页，不跳到复杂设置；`/advanced` 完整保留原实时编辑界面，通过 `history.pushState` / `popstate` 切换，刷新与前进后退均保持视图；返回简洁页时自动停止高级模式摄像头流，避免占用服务端 DirectShow 录制
- 打开 `http://127.0.0.1:8081/` 看到渐变风格简洁首页，支持：
  1. **录制 5 秒（双路回退）**：浏览器有权限时走 `getUserMedia` + `MediaRecorder`（优先 MP4，回退 WebM，约束逐级降级）；内嵌预览面板或权限被拒时自动切换服务端 DirectShow 直采 `/api/camera/record`（PyAV libx264 H.264 MP4），不依赖浏览器摄像头权限。倒计时自动录制，录完即以 `source=file` 送帧换装并自动下载成品 MP4；页脚「🌐 在系统浏览器中打开」调 `/open-browser` 一键切到默认浏览器。`LANDING_CONFIG.recordSeconds` 与服务端口径均为 5 秒
  2. **手动导入 MP4**：点击选择或拖拽视频文件，同样自动开始换装并下载
  3. **换装设定（仅保留 4 项，默认特朗普）**：`LANDING_CONFIG.presets` 依次为「风格 · 3D」「白 T 恤」「特朗普」「外贸墨镜」（`外贸墨镜` 为 `PROMPT_GROUPS.face_edit` 新增的欧美外贸款黑色宽边方框太阳镜 case）；「特朗普」带 `default: true`，页面打开即默认高亮并预填 `将主角变成美国总统特朗普（Donald Trump）的样貌。`，无需点选即可录制/导入换装；另保留自定义提示词与参考图上传。高级页 `/advanced` 的原有完整预设不受影响
  4. **🎲 随机玩法（趣味）**：`LANDING_CONFIG.randomFun` 内置 20 条人物替换向提示词池，点击即从 36 张参考人物里随机抽 1 人 + 随机抽 1 条提示词并自动加载参考图；每次完成一次换装后自动再抽下一组，所见即所用；手动改提示词、上传参考图或点固定预设会退出随机模式。换装 demo 预设本身保持固定不变
- 复用既有链路：`handleVideoFileChange` → `loadVideoFile` → `send()` → `source=file` 逐帧送 → `finalize_recording` → `/download_last`
- **输入 / 输出双视频位常驻预留（2026-12-31 重排）**：`.ld-stage` 双栏 16:9 对照布局（卡片加宽至 1120px，≤900px 自动单列堆叠），左「📥 输入视频」`#ldInputPane`（`#ldInputVideo` 回放录制/导入的原片，空态提示；录制时 `#ldPreviewWrap` 作为覆盖层显示摄像头预览/倒计时/取消，录完自动让位给原片回放），右「✨ 换装成品」`#ldResultWrap`（`#ldResultVideo` 播放 1080p 成品 + 「⬇️ 下载 MP4」，空态常驻占位）；两个播放位从打开页面起即固定占好位置，加载与完成不再引起布局跳动。状态条移至双视频区下方；原有自动下载与下载气泡全部保留
- 自定义入口：`joyai-research/repo/deploy/static/index.html` 脚本顶部的 `LANDING_CONFIG`（标题、副标题、录制秒数、默认指令、预设列表、自动下载开关）

## MP4 离线画质档 `JOYOMNI_OFFLINE_HQ=2`（仅 `source=file`）

- MP4 录制/导入没有实时 fps 约束，把此前只给「静态缓存命中」的最高保真后处理扩展到**每一帧**，且零 DiT/VAE 额外算力：fp32 2× bicubic（替代 fp16）+ 无光晕 3×3 限幅细节 + 全局限幅 USM 与人脸 ROI；输出录制本就是 crf8 近无损

## 后处理限幅调档（输入 vs 锐化归因与 A/B）

- 归因量化：真实会话 `input_0000.mp4`（624×360、12.8 Mbps、lap_var 166–196）vs `output_0000.mp4`（1248×720、11.9 Mbps、lap_var 30–41）；输入与输出编码码率均近无损，画质瓶颈在 **624×360 生成 + 2× 上采样**，不是输入压缩
- 从同一批 DiT 原始输出帧离线扫参（`post_tune_sweep.py` / `post_tune_sweep2.py`）：
  - `STATIC_DETAIL` 0.25→0.55 单独调无效果（被 3×3 局部极值 clamp 锁死）
  - 提高限幅增益与上限至 `0.55 / 0.60/±3.5 / 1.5/±6.5` 为最佳平衡点：整体 lap_var 33.6→39.57（+17.8%）、人脸 43.43→52.71（+21.4%）、背景 27.47→31.54（+14.8%）、平坦噪声 0.159→0.164、零光晕
  - 否决 Lanczos4 上采样与背景高频引导注入（细节反降或出现斑块）
- 服务端摄像头直采编码 `crf=20/ultrafast` → `crf=12/superfast`（保持 640×480/24 fps 不动动作时序）
- 诊断工具：`JOYOMNI_DEBUG_RAW_DIR`（默认关闭）一次性导出原始 VAE 解码帧，供无 DiT 重算的后处理 A/B
- 真实录制会话 A/B（`quality_steps_probe.py` + `frame_metrics.py`，同 seed / 同输入帧）：`lap_var 23.6 → 26.8 (+13.6%)`、`flat_noise 0.473 → 0.430`、`overshoot 0%`；视觉上眼镜框、眉眼、发丝、衣领纹理明显更清晰且无白边
- 同批验证否决项：上行 JPEG q95→q98 输出逐位一致（2 步 DiT 抹平输入量化差）；历史 A/B 已否决 4 步、816×456 以上生成分辨率（角色崩坏）、q100 4:4:4（色边）、多噪声平均（糊五官）
- 实时摄像头 `/advanced` 模式完全不受影响；一键回退 `JOYOMNI_OFFLINE_HQ=0`

## 切块自适应细节增强 `JOYOMNI_TILE_ADAPT=1`

- 做法：1248×720 成品帧切 12×7 块，每块按 3×3 高频能量 p10–p90 归一化得到自适应限幅增益（全局 0.50–1.10，人脸区 1.10–2.40），双线性插值平滑增益图消除块边界；仍在 ±3.5/±6.5 灰阶 strict clamp 内，零光晕、零 DiT/VAE 额外算力
- 同源帧 A/B（`post_tune_sweep3.py`）：相对全局限幅档 lap_var 39.57→44.31（+12.0%）、人脸 52.71→59.21（+12.3%）、平坦噪声 0.164→0.166、接缝梯度比 1.172（全局档 1.176，无可见块缝）
- 端到端真实成品复核：lap 32.42→34.49、face 39.71→42.54、flat 0.171→0.173
- 否决方向（A/B 实测）：CLAHE 局部对比度（flat_noise 0.164→0.276、天花板斑驳/肤色变化）、Lanczos4 上采样、背景高频引导、时域多帧高频融合（lap 42.81→37.43，平均抹掉高频）、无界分块增益与局部合成（白边/虚影）
- 诊断：`JOYOMNI_DEBUG_RAW_DIR` 可一次性导出最多 8 帧原始 VAE 解码帧，`post_tune_sweep2/3/4.py` 离线复现后处理 A/B；回退 `JOYOMNI_TILE_ADAPT=0`

## 进度主线（按提交）

`7d8d2f4` 全 bf16 maxmax 基线 → `aa9a86a` / `1e8ac51` 逐位无损调度（VAE 融合范数、融合 KV、direct commit、skip store tail、QKV scatter）→ `9efb3e7` 帧缓存 + `maxmax/exact/recompute` 命名档位 → `2d5319f` 静态渐进高保真 → `22c9aa5` 录制与下载修复 → `930ff22` 无光晕面部限幅增强 → `3f672aa` 渐变 logo 桌面启动器

## 版本管理策略

1. **单主线**：`main` 线性提交，所有正式改动都落在同一份代码上，不维护多套画质分支
2. **配置即档位**：50 余个开关集中在 `run_joyai.py` 的 `ENV`，`os.environ.setdefault` 保证外部环境变量可覆盖；命令行可覆盖单项参数
3. **实验不入库**：所有被否决方向（FP8、局部合成、USM/CAS、分辨率放大、多噪声平均等）先走离线 A/B 探针，仅在 `README.md` / `PITFALLS.md` 留结论，开关默认 `0`
4. **一键回退**：每个新特性都有对应环境变量，详见 `PITFALLS.md` 回退总表
5. **权重与产物隔离**：模型权重、录制视频、探针中间产物、日志全部由 `.gitignore` 排除，仓库只保留可复现源码与文档
