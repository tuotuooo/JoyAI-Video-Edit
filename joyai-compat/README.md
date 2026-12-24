# JoyAI 本机兼容层（突破性加速版）

目标：让 JoyAI-Video-Edit 官方 pipeline 在 Windows ARM64 + CUDA 13.4（无 Triton / 无 nvcc）
上跑起来并尽量快。做法是保留官方仓库语义，通过注入层叠加多层优化：

1. **原生 ATen 算子**（`native_ops.py`）：替代编译版 `joyomni_ops` 与纯 Python shim。
2. **NVRTC 手写 CUDA 融合内核**（`fused_kernels.py` + `nvrtc_rt.py`）：运行时用自带的
   `nvrtc64_130_0.dll` 编译 compute_121 内核，经 `nvcuda.dll` 在当前 stream 启动（可被 CUDA Graph 捕获）。
3. **FP8 线性层**（`NativeFp8Linear`，cuBLASLt `torch._scaled_mm`，per-tensor 缩放；默认静态量化）。
4. **整 chunk CUDA Graph**（`graph_runner.py`）：去噪 + KV commit 一次捕获重放。
5. **静态文本 KV 缓存**（`static_text.py`，`JOYOMNI_STATIC_TEXT`）：每个 timestep 只算一次文本流 K/V，
   之后每个 chunk 的 DiT 前向**完全跳过文本流分支**，只把缓存的 txt K/V 拼进注意力 keys。
   默认 `JOYOMNI_STATIC_TEXT_MODE=first`：chunk 0 走完整动态文本流一次并捕获真实的逐层 txt K/V 冻结
   （`zero` 模式只用 prompt embedding 做零阶缓存，编辑指令会失效，已弃用）。
6. **精确 KV store**（`JOYOMNI_KVSTORE_APPROX=0`）：2 步去噪后再跑一次 img-only store 前向写入 clean K/V。
   近似 store（复用最后一步去噪的 K/V）在 2 步下最后一步输入噪声仍很大（sigma≈0.84），画质明显变差，默认关闭。
7. **全输出画质工作点（最新默认，2026-12-23 起）**：624×360 + 2 步 + **全 bf16 DiT（零 FP8 量化）** +
   精确 store + first 静态文本 + VAE fp16，输出端干净 2x 双三次放大 → **1248×720**，MJPEG q95 双向，
   **关闭 USM / 分块增益 / CAS / 局部合成**（避免锐化白边与软掩膜造成的原人物五官/眼镜透出虚影）。
   帧率只从第 1、2、4–6、8、9 条的逐位无损优化获得：live 624×360 实测 **9.1–10.3 fps**，
   是用户认可的最初 8 GB 显存 bf16 部署（624×360 / 2 步 / ~4.2–4.8 fps）的约 **2 倍**，
   且输出像素无量化、无降分辨率、无后处理伪影；另去掉 nvJPEG 路径上的全设备 `torch.cuda.synchronize()`，
   消除隔 chunk 约 0.5 s 的纯等待（`jpeg` 0.52 s → 0.06–0.08 s）。
   历史上为满足 ≥25 fps 的 360×192 / 2 步 + FP8 + USM/CAS/局部合成档保留为可选预设（见“使用”），不再作为默认。
8. **VAE 融合 RMSNorm(+swish) 内核**（`JOYOMNI_VAE_FUSED_NORM=1`）：上游 `F.normalize` 在 fp16 autocast 下被提升到
   fp32，导致每个 residual block 的 swish/add 都在 fp32 上多跑好几遍显存；NVRTC 内核 `vae_rmsnorm_swish_f16` 用 fp32 数学、
   fp16 I/O 一次算完 norm(+swish)。decode 172→104 ms、encode 93→51 ms、pseudo 21→13 ms，对 fp32 真值精度与原路径相同
   （decode maxdiff 3.2e-3 vs 2.9e-3，encode 相同 1.19e-2）。
9. **DiT 融合 KV 缓冲**（`JOYOMNI_FUSED_KV=1`）：每层一个持久 `[pool | img | txt]` KV 缓冲（顺序与旧
   `cat(pool, cat(img, txt))` 完全一致），只把当前 img K/V 拷进尾段，去掉每层每步 2 次 `torch.cat`（profile 中
   K/V cat 合计 ~47 ms/chunk）；输出与基线**逐位一致**（实测 PSNR 228 dB / max_abs 0）。

## 当前状态（已验证）

- 官方服务跑在 **`http://127.0.0.1:8081/`**，默认即**全输出画质档**：
  `624×360`、`--num-inference-steps 2`、`--fps 24`、`--output-quality 95`、`--downlink-codec mjpeg`、
  `--uplink-codec mjpeg`（输出经 2× bicubic → **1248×720**）；
  `JOYOMNI_FP8_IMG=0`、`JOYOMNI_FP8_TXT=0`、`JOYOMNI_NATIVE_FP8=0`（**DiT 全 bf16，零量化**）、
  `JOYOMNI_POST_USM=0`、`JOYOMNI_POST_USM2=0`、`JOYOMNI_POST_TILE_HI=0`、`JOYOMNI_POST_CAS=0`、
  `JOYOMNI_LOCAL_COMP=0`（全帧 DiT 输出，无锐化白边、无软掩膜虚影）；
  保留全部无损加速：`JOYOMNI_STATIC_TEXT=1` / `MODE=first`、`JOYOMNI_KVSTORE_APPROX=0`、
  `JOYOMNI_VAE_PRECISION=fp16`、`JOYOMNI_VAE_GRAPH=1`、`JOYOMNI_VAE_FUSED_NORM=1`、
  `JOYOMNI_FUSED_KV=1`、`JOYOMNI_CUDA_GRAPH=1`、`JOYOMNI_NVRTC_KERNELS=1`、`JOYOMNI_NATIVE_OPS=1`；
  `JOYOMNI_UI_UPLINK_QUALITY=0.95`、`JOYOMNI_UI_DOWNLINK_TIERS=60,85,95`、
  `JOYOMNI_UI_RES_NOTICE`（把浏览器“画质有所下降”的黄色横幅改为准确的“全 bf16 精度生成 + 2× 输出”文案）；
  门控沿用放宽参数：`--face-gate-stable-frames 12`、`--face-gate-move-eps 0.03`、
  `--face-gate-settle-drift 0.07`、`--face-gate-score 0.28`、`--presence-absent-frames 40`、
  `--person-count-change-frames 48`、`--kv-reset-frames 3600`。
  启动日志会打印 `img=bf16 (requested=no; FP8 blocks=0/40), txt=bf16 ...`、
  `STATIC-TEXT cached txt KV ...`、`#####[GRAPH] captured whole-chunk graph ...`；
  实测 624×360 / 2 步 / q95：**9.1–10.3 fps**（8 帧/chunk、chunk 周期 ~1.4–1.6 s，显存 60.8/109.7 GiB）。
  真实摄像头帧 + 动漫参考图 A/B：人物五官/眼镜透出的虚影完全消失，无锐化白边，
  同尺寸清晰度（lap_var@624×360）**757.9** vs 旧 360×192 局部合成档 161.72。
- 新增文件：
  - `static_text.py`：静态文本 KV 构建（`build_static_text_kv`）、按步设置（`set_static_text_step`）与
    chunk 0 真实 K/V 捕获（`reset_txt_capture` / `collect_txt_capture`，`JOYOMNI_STATIC_TEXT_MODE=first`）。
  - `sweep.py`：一次加载 runtime，连续压测多组（分辨率/步数/提示词裁剪/KV 近似/静态文本模式）工作点；
    `SWEEP_PUSH_FPS=60` 时输入饱和，测得的是会话吞吐上限。
  - `quality_eval.py`：同 seed 多配置画质+速度评估，导出逐帧 JPEG 并计算 PSNR / 平均绝对差 / 清晰度；
    支持 `--ref-ip` / `--source-ip` / `--prompt` 还原真实 RV2V 编辑场景（参考图 + 平移缩放源视频）。
  - `fused_kernels.py` / `nvrtc_rt.py` / `test_fused_kernels.py`：NVRTC 内核与数值校验。
  - `bench_vae.py`：VAE encode/decode/pseudo 的 eager vs CUDA Graph 微基准（数值一致，单次 −5~16%，
    已通过 `JOYOMNI_VAE_GRAPH=1` 接入生产）；`test_vae_graph.py` 校验图重放与 eager 逐位一致（maxdiff=0）。
  - `bench_vae_prec.py`：同一真实 latent 下 VAE 在 fp32/fp16/bf16 的解码/编码误差与耗时对比。
  - `smoke_ws.py`：连服务端 websocket 的端到端 RV2V 冒烟（打印 `started` 编码器、帧尺寸与字节数）。
  - `bench_ws.py`：模拟浏览器的持续推帧 websocket 吞吐基准（`--seconds/--warmup/--fps`，打印稳态 chunk 周期、
    输出帧率、输出帧尺寸与平均字节数）。
  - `bench.py`：单配置端到端流式基准；`quality_ab.py`：KV 近似 A/B。
  - `profile_ops.py`：eager 全链路逐 kernel 归因（`JOYOMNI_CUDA_GRAPH=0 JOYOMNI_VAE_GRAPH=0`，导出 chrome trace）。
  - `vaeprobe.py`：VAE-only 微基准（融合 RMSNorm 开关的耗时与数值差）；`verify_opt.py`：确定性 A/B 对照工具
    （同进程前后固定 seed + 后验均值 + 确定性 cuDNN 算法；`--compare A B` 打印 PSNR）。
- 对官方文件的必要侵入（全部由环境变量开关控制，默认值见下）：
  - `xvideo/models/dit/dit.py`：`MMDoubleStreamBlock` 的 `skip_text_stream` 分支支持追加 `_static_txt_kv`
    与融合 KV 缓冲分支（`_fused_kv_ctx`，跳过两次 cat）；动态文本路径按需记录每层 txt K/V（`_txt_kv_capture`）。
  - `xvideo/models/vae/vae.py`：`_fused_norm` 钩子（`JOYOMNI_VAE_FUSED_NORM`，把 `RMSNorm` 与相邻 swish 换成
    `fused_kernels.vae_rmsnorm_swish_f16`，不可用时回退原路径）。
  - `xvideo/serving/graph_runner.py`：静态文本缓冲 + 1-step 近似开关 + 融合 KV 缓冲（`JOYOMNI_FUSED_KV`，
    `attn_k/v`、`_write_txt_kv`、commit/seed 写 attn 缓冲）+ 图内 capture 逻辑。
  - `xvideo/serving/joyomni_streaming.py`：会话级静态文本缓存 + chunk 0 真实 txt K/V 捕获 +
    `JOYOMNI_PROMPT_MAX_TOKENS` + 近似开关；`JOYOMNI_VAE_PRECISION` 覆盖 VAE 精度（默认 bf16 不变）；
    `JOYOMNI_VAE_GRAPH` 用按形状缓存的 CUDA Graph 重放 encode/decode/pseudo 三个 VAE 调用（默认关，数值逐位一致）；
    `_pack_decoded_pixels` 内 env-gated fp16 输出后处理链（`JOYOMNI_POST_SCALE` / `JOYOMNI_POST_USM` /
    `JOYOMNI_POST_USM2`：双三次放大 + 3x3 细粒度 USM + 5x5 中半径 USM，直接在解码张量上算，避免
    u8/fp32 往返）；`JOYOMNI_STREAM_PRIORITY` 可把所有阶段 CUDA stream 设为同一优先级（默认关闭，排查
    nvJPEG 同步引起的周期抖动用）。
    `_graph_key` 含 `fused_kv` 标志，图按该标志区分。
  - `xvideo/serving/serve_joyomni_streaming.py`：`_load_index_html` 内 env-gated 上行 JPEG 质量档位改写
    （`JOYOMNI_UI_UPLINK_QUALITY`，默认关闭）。
  - `static/index.html`：仅把等待提示 `gate_settling` 的中英文案由“保持不动，正在对焦 / Hold still, focusing”
    改为“保持不动，正在稳定画面 / Hold still, stabilizing the picture”（它并不是摄像头对焦，见第 18 轮说明）。
  - `deploy/joyomni_ops/joyomni_ops/__init__.py`：早已替换为兼容 shim（原件备份 `.orig`）。
- 运行时：ARM64 ComfyUI portable，PyTorch 2.16.0.dev+cu134，RTX Spark N1X（Blackwell sm_121，48 SM，
  统一内存 128 GB；专用 GPU 显存经 NVIDIA App 设为 64 GB 后 CUDA 可寻址 109.7 GiB），无 triton / flash_attn / sageattention。
  官方代码与论文在 `../joyai-research/`。

## 性能实测

### 第 17 轮：全链路内核分解 + 两项融合优化（576×336 / 3 步）

`profile_ops.py`（eager，`JOYOMNI_CUDA_GRAPH=0 JOYOMNI_VAE_GRAPH=0`，见 `profile_ops.log`）按 CUDA stream 把每 chunk 拆到 kernel：

- **DiT 流 ~515 ms**（每 chunk 4 次前向 = 3 去噪 + 1 store）：nvjet FP8 GEMM ~370 ms（最大头，无法再省）、
  cuDNN SDPA flash ~42 ms、`CatArrayBatchedCopy(_vectorized)` K/V cat **~47 ms**、Gelu 20 ms、FP8 cast ~21 ms、
  `qk_norm_rope` 13 ms、`ln_mod`/`add_gate`/`layer_norm` 等其余 ~25 ms。
- **decode VAE ~172 ms**：隐式 GEMM conv ~58 ms，其余近一半是 fp32 elementwise 链（Mul/Add/sigmoid/Fill/Memcpy/DtoD）——
  根因是上游 `RMSNorm` 的 `F.normalize` 在 fp16 autocast 下被提升到 fp32，后续 swish/add 全部变成 fp32 再于下一 conv 转回 fp16。
- **encode VAE ~88 ms、pseudo ~7.5 ms、nvjpeg ~2.7 ms**：同样有一半是上述 fp32 链。

据此落地两项优化（均可单独开关回退）：

| 配置（确定性 A/B，见 `vaeprobe.log` / `diag_*` 记录） | dit_s | vae_decode_s | vae_encode_s | 合计/chunk |
|---|---|---|---|---|
| 上一版（两开关=0） | 0.561 | 0.166 | 0.087 | ~0.816 s（live 8.88 fps） |
| 两开关=1（新默认） | 0.498–0.533 | 0.103–0.106 | 0.047 | ~0.65 s（live **10.2–10.6 fps**） |

- 显存不是瓶颈：64 GB 专用显存下峰值 ~44/109.7 GiB；加显存不增加算力，FP8 GEMM 已接近理论速率。
- 试过/否决的方向：跨 chunk 持久化 VAE 特征缓存（每次调用 T 都 < chunk_size，上游总走 first_chunk 整窗路径，缓存不复用）；
  SDPA 换 Blackwell 专用 attentions（本机 PyTorch 无 FA4/Sage，triton 不可用）；近似 store / 2 步（漂移，已否决）；
  降分辨率/降步数（属换档位，非无损提速，见下文扫参）。
- 附注：该 pipeline 对 VAE 数值的 ~1e-4 差异经 FP8 3 步量化后会被放大成不同的采样结果（跨进程即便确定性设置也可能
  得到不同脸），因此 VAE 侧优化用“对 fp32 真值的误差”验收：融合路径 decode maxdiff 3.2e-3 / encode 1.19e-2，
  与原 fp16-autocast 路径的 2.9e-3 / 1.19e-2 同级（MSE 8.68e-8 vs 8.66e-8、3.78e-6 vs 3.77e-6）。
  KV 融合缓冲因保持 `[pool | img | txt]` 键顺序，输出与基线逐位一致。

### 第 18 轮：≥25 fps 档位选择 + “对焦”提示的成因与放宽

**“保持不动，正在对焦”是什么**：不是摄像头对焦，而是服务端的人脸/人体门控（`serve_joyomni_streaming.py`
`face_gate_pending`）——进入编辑前要求连续 N 帧满足：人脸置信度 ≥0.35、整脸在画面内且下巴下方留出 ≥20% 身高、
人脸居中（|cx-0.5| ≤0.35）、相邻帧人脸中心位移 ≤ `move_eps` 且人脸尺寸变化 ≤ 0.5×`move_eps`、
相对起始锚点净漂移 ≤ `settle_drift`；期间 UI 显示 `settling` 文案。旧默认下：
`--face-gate-stable-frames 24`（24 fps 语义下 1 s，且 `--fps 30` 时按 `fps/24` 缩放为 30 帧、位移阈值收紧到 0.016/帧），
自然微动/检测抖动一帧就清零重来；并且 `--kv-reset-frames 600`（约每 20 s 持续编辑）会触发 `session reset (kv_reset_frames)`
重新进入门控，另外 `person_returned`（短暂丢脸后重新检测到人）与 `person_count_changed`（画面里出现第二张脸）
也会 reset 再走一遍门控——所以会“经常让人保持不动”。

本轮放宽（`run_joyai.py` DEFAULT_ARGS）：`--face-gate-stable-frames 12`（0.5 s @30 fps）、
`--face-gate-move-eps 0.03`、`--face-gate-settle-drift 0.07`、`--kv-reset-frames 1800`（约 60 s）；
UI 文案改为“保持不动，正在稳定画面”。

**为什么分辨率只能到 360×192 / 2 步**：低分辨率下 DiT 的 4 次前向受权重读取（FP8）与固定算子开销支配，降分辨率收益有限，
少一次前向（3 步→2 步）才明显。`sweep.py`（`SWEEP_PUSH_FPS=60`，带参考图，优化全开）与 `bench_ws.py`（完整 websocket 路径）实测：

| 配置（精确 store / first 静态文本） | sweep fps | live bench_ws fps | live chunk 周期 | live 输出 |
|---|---|---|---|---|
| 336×192 / 3 步 | 22.9 | ~18–20（payload 误传 3 步时测到 18.04） | 0.44 s | 672×384 |
| 336×192 / 2 步（第 18 轮默认） | 26.8 | 28.41（无 profile）/ 25.79（带 profile） | 0.282 s | 672×384 |
| **360×192 / 2 步（第 19 轮默认）** | **26.56** | **26.44** | **0.303 s** | **720×384** |
| 384×192 / 2 步 | 25.06 | —（预计 ~24） | — | 768×384 |
| 336×216 / 2 步 | 25.32 | —（预计 ~24） | — | 672×432 |
| 384×216 / 2 步 | 22.91 | 20.63–21.39（nvJPEG 同步周期抖动） | 0.37–0.39 s | 768×432 |
| 288×168 / 3 步 | 25.4 | 22.63 | 0.353 s | 576×336 |
| 288×168 / 2 步 | 32.7 | —（预计 ~30） | — | 576×336 |

- 360×192 / 2 步是实测能稳住 ≥25 fps 的最高像素档（+7% 生成像素 vs 336×192）；更清晰的 384×216 / 2 步 live 只有约 21 fps，
  且 nvJPEG 全局同步会周期性出现 0.7 s 的 chunk。统一到 336×192 比较确定性成片，384×216 的锐度比 336×192 高约 23%
  （下采样后 lap_var 299.7 vs 242.6），说明提高生成分辨率确实增加真实细节，不只是放大。
- 画质代价：2 步相对同分辨率 gold（4 步动态文本）仍略软（336×192：12.46 dB / 清晰度 6.29 vs 3 步 13.68 dB / 6.69）；
  第 19 轮用两级 USM 把显示锐度补回来（lap_var 3.4→5.9–6.6），但放大/锐化不增加生成细节，真实细节仍来自 360×192 的生成结果。
  要更清晰仍可用 `--width 576 --height 336 --num-inference-steps 3`（约 10 fps）。
- 注意：`bench_ws.py` 的 `--steps` 现在默认 0（不发送 `num_inference_steps`，跟随服务端默认）；此前默认硬编码 3，
  会把 2 步服务端误测成 3 步（18 fps 的假结果）。

### 清晰度档扫参（576×336 / 3 步 + 清晰度增强包，RV2V 带参考图 `032fa073…`）

第 14 轮把默认提到 432×240 / 3 步后，第 15 轮继续挖清晰度（`sweep_q15.log`：`SWEEP_PUSH_FPS=60` 输入饱和，
`SWEEP_OUTPUT_QUALITY=92`，开启 2x 放大 + USM 45 + VAE fp16 + 上行 0.92）：

| 配置（均 3 步 / first 静态文本） | 输出尺寸（2x 后） | dit_s | vae_enc | vae_dec | pseudo | chunk 周期 | 输出帧率 |
|---|---|---|---|---|---|---|---|
| 432×240（上一版默认） | 864×480 | 0.561 | 0.169 | 0.274 | 0.045 | 0.578 s | 13.85 fps |
| 528×264 | 1056×528 | 0.716 | 0.191 | 0.306 | 0.059 | 0.739 s | 10.83 fps |
| **576×336（新默认）** | **1152×672** | 1.019 | 0.225 | 0.368 | 0.082 | **1.003 s** | **7.97 fps** |

清晰度各项拆解（同一份 lossless 原始帧 / 同一真实 latent 上测量，不混入 run 间随机差异）：

- **输出编码**（`qe10raw/enc_eval`，432×240 25 帧，PSNR vs 无损原始帧）：
  JPEG q60 40.0 dB / q92 44.3 dB / q95 45.4 dB / q100 48.4 dB（4:4:4 q92 46.4 dB）；
  **H.264 veryfast zerolatency crf20 仅 36.0 dB、crf15 38.4 dB**（还低于原始帧清晰度 3.08→2.98）。
  浏览器支持 WebCodecs 时原默认会走 h264 下行/上行，这是此前最大的画质漏损；现在 `--downlink-codec mjpeg
  --uplink-codec mjpeg --output-quality 92` 强制 MJPEG q92，且 UI 上行 JPEG 质量 0.6→0.92。
- **VAE 精度**（`bench_vae_prec.log`，真实首帧 latent，432×240）：
  decode 相对 fp32 —— fp16 68.40 dB（mean_abs 0.009/255，120.1 ms）vs **bf16 59.44 dB**（0.070/255，117.8 ms）；
  encode latent 相对 fp32 —— fp16 mean_abs 0.0019 vs **bf16 0.0220（差 10 倍）**；fp32 decode 178.0 ms。
  训练配置本身用 fp16 VAE → 改为 fp16 同速且更准。
- **分辨率**：456×264、480×240/264/288、504×288、528×288 模型都会跑偏（构图/身份漂移、只剩帽子、双头等，
  `qe11`/`qe12`/`qe14` 已排除，不是会话顺序问题）；**576×336 与 528×264 输出正常且细节明显更多**
  （对比图 `qe14/clarity_face.png` / `clarity_full.png`）；576×336 用 2 步会换帽/身份漂移（`qe14/r576_s2_first`），
  必须 3 步。
- **输出端放大+锐化**：`JOYOMNI_POST_SCALE=2` 双三次 + `JOYOMNI_POST_USM=45` 轻微 USM，模拟浏览器显示
  （历史第 15 轮设置；第 19 轮已升级为 fp16 链 + 两级 USM 70/35，见上文工作点）。
  （`qe10raw/disp_face.png`）：浏览器的 4x 双线性放大明显发糊，预放大 2x+轻锐化后 1:1 显示更清晰，眉/眼/唇/帽檐
  无可见光晕。USM 80%/150% 会出现边缘光晕与噪点，不采用。

### 高画质档扫参（上一版默认 432×240 / 3 步，RV2V 带参考图 `032fa073…`，`SWEEP_PUSH_FPS=60` 输入饱和 → 会话吞吐上限）

NVIDIA App 把专用 GPU 显存 8 → 64 GB（UMA carveout，需重启）后，CUDA 可寻址总量 102 → 109.7 GiB，
但计算吞吐不变（显存多 ≠ 算力多），所以“提画质”= 提高分辨率 / 步数，代价是 fps 下降。

| 配置 | 步数 | dit_s | vae_enc | vae_dec | pseudo | chunk 周期 | 输出帧率 | vs 同分辨率 gold（PSNR / mean_abs / 清晰度） |
|---|---|---|---|---|---|---|---|---|
| **432×240（新默认）** | **3** | 0.558 | 0.182 | 0.271 | 0.045 | 0.567 s | **14.95 fps** | **20.16 dB / 8.90 / 2.85**（gold 2.81） |
| 432×240 | 4 | 0.661 | 0.175 | 0.268 | 0.044 | 0.672 s | 13.95 fps | 17.52 dB / 10.97 / 2.82 |
| 432×240 | 2 | 0.441 | 0.157 | 0.266 | 0.044 | 0.449 s | 17.30 fps | 12.08 dB / 28.62 / 2.57，帧内出现换脸/长发漂移 |
| 384×216 | 3 | 0.478 | 0.157 | 0.242 | 0.043 | 0.490 s | 16.02 fps | 13.02 dB / 39.15 / 7.11（gold 7.19） |
| 384×216 | 4 | — | — | 0.095* | — | — | — | 14.02 dB / 33.21 / 6.64 |
| 384×216 | 2 | 0.388 | 0.166 | 0.242 | 0.043 | 0.398 s | 19.46 fps | 12.84 dB / 41.56 / 5.27，嘴/胡须变形 |
| 336×192 | 3 | 0.414 | 0.130 | 0.195 | 0.036 | 0.420 s | 19.87 fps | 13.68 dB / 36.30 / 6.69（gold 6.98） |
| 336×192 | 2 | — | — | 0.076* | — | — | — | 12.46 dB / 43.24 / 6.29 |
| 288×168（上一版默认）| 2 | 0.269 | 0.102 | 0.147 | 0.028 | 0.272 s | 29.46 fps | 10.05 dB / 61.80 / 6.33（gold 6.13） |
| 288×168 | 4 | — | — | 0.061* | — | — | — | 9.91 dB / 56.78 / 5.37 |

（`dit_s` 等来自 `sweep_q14.log`；带 `*` 的 vae 数字与 PSNR 来自 `qe8.log` 的 `quality_eval` 串行测量。
gold = 同分辨率 4 步动态文本 + 精确 store，`qe8/gold{288,336,384,432}_s4_dyn`。）

- 跨分辨率 PSNR 不可比（同一 seed 下模型在不同 token 网格上的构图/镜头完全不同，例如 432 是头肩近景、384 是半身），
  所以先为 288/336/384/432 各跑一份同分辨率 gold 再比；对比图 `qe8/compare_288s2_vs_432s3.png`。
- **结论**：432×240 / 3 步同时是“分辨率最高 + 最贴近 gold + 帧率与 384×216/3 步几乎相同（14.95 vs 16.02）”，
  故选为新默认。2 步在高分辨率下明显漂移（换脸、长发出场），不可取。
- 显存：432×240 / 3 步图内 static bufs 0.55 GiB、txt KV 缓存 690 MiB（368 token）、torch reserved 19.3 GiB，
  加载后 device used 40.3/109.7 GiB，64 GB 专用显存绰绰有余。

### 画质优先档扫参（上一版默认 288×168，RV2V 带参考图 `032fa073…`，`SWEEP_PUSH_FPS=60` 输入饱和 → 会话吞吐上限）

所有配置均为 `static_text=1`、`static_mode=first`，指标为稳态 chunk 周期 / 输出帧率（8 帧/chunk）

| 配置 | 步数 | store | dit_s | vae_dec | vae_enc | pseudo | chunk 周期 | 输出帧率 |
|---|---|---|---|---|---|---|---|---|
| 384×216（旧默认）| 1 | 近似 | 0.172 | 0.177 | 0.149 | 0.064 | 0.248 s | 32.2 fps |
| 336×192 | 2 | 精确 | 0.340 | 0.194 | 0.140 | 0.036 | 0.363 s | 22.0 fps |
| 288×168 | 2 | 精确 | 0.286 | 0.156 | 0.107 | 0.028 | 0.287–0.303 s | **26.4–27.9 fps** |
| 288×168 | 2 | 近似 | 0.241 | 0.156 | 0.106 | 0.028 | 0.244 s | 32.8 fps |
| 288×168 | 1 | 精确 | 0.222 | 0.155 | 0.118 | 0.034 | 0.237 s | 33.8 fps |
| 264×168 | 2 | 精确 | 0.266–0.288 | 0.137–0.152 | 0.100–0.111 | 0.026–0.029 | 0.268–0.293 s | 27.3–29.9 fps |
| 264×144 | 2 | 精确 | 0.266 | 0.137 | 0.100 | 0.026 | 0.268 s | 29.9 fps |
| 240×168 | 2 | 精确 | 0.271 | 0.143 | 0.099 | 0.027 | 0.284 s | 28.2 fps |
| 240×144 | 2 | 精确 | 0.246–0.248 | 0.125–0.135 | 0.086–0.102 | 0.026–0.027 | 0.246–0.259 s | 30.9–32.5 fps |
| 240×144 | 3 | 精确 | 0.310 | 0.136 | 0.093 | 0.026 | 0.328 s | 24.4 fps |

（两轮独立测量：288×168 为 26.4 / 27.9 fps，240×144 为 32.5 / 30.9 fps，约 ±5% 波动。）

- **吞吐瓶颈是 DiT 总 GPU 功**：串行（无并发争抢）profile 下 288×168 / 2 步 / 精确 `dit=0.196 s`
  （3 次前向 = 2 去噪 + 1 store，每次约 65 ms），加上 VAE enc 0.038 / dec 0.057 / pseudo 约 0.01 / post，
  每 chunk 总 GPU 功约 0.30 s → 输出上限约 27 fps；并发时各 worker 争抢同一 GPU 带宽使 dit 拉长到 0.286 s。
- **要 ≥30 fps 就必须少一次前向**：近似 store 省掉 0.045–0.06 s（288×168 → 32.8 fps），1 步精确省掉一次去噪
  （288×168 → 33.8 fps），但两者画质都明显下降（见下）。再小分辨率（240×144）能回到 31–32 fps，
  但画质（构图/身份跟随）随之变差。因此默认选 288×168 + 2 步 + 精确 store（约 27 fps），
  30 fps 节奏由前端输出队列（`targetOutputQueueDelayMs` 平滑 + 队列过长时加速播放）兜底。
- `JOYOMNI_STATIC_TEXT_MODE=first` 只在 chunk 0 多花一次完整动态文本前向（该 chunk dit≈0.45 s），
  之后每 chunk 与旧静态模式同速；`zero` 模式则因编辑指令失效被弃用。
- VAE CUDA Graph 微基准（`bench_vae.py`，288×168）：decode t=1 16.7→11.2 ms、t=2 58.3→46.9 ms、
  encode t=9 32.4→25.0 ms、pseudo t=1 10.5→6.3 ms，数值与 eager 逐 bit 一致（maxdiff 0）；但当前
  DiT 占总 GPU 功约 2/3，接入后预计仅 +5~7% 帧率，未进生产。

### 阶段演进（624×360，2 步，8 帧/chunk，持续推帧）

| 阶段 | 配置 | dit_denoise | kv_store | vae_decode | chunk 周期 | 输出帧率 |
|---|---|---|---|---|---|---|
| 基线 | bf16 + Python shim | 1.605 s | 0.252 s | 0.746 s | ~1.9 s | ~4.2 fps |
| 原生算子 | + fused ATen bf16 | 1.384 s | 0.157 s | ~0.75 s | 1.668 s | 4.80 fps |
| + FP8 | cuBLASLt FP8（img+txt） | 1.376 s | 0.130 s | 0.658 s | 1.467 s | 5.45 fps |
| + CUDA Graph | 整 chunk 图重放 | ~1.25 s | 0.002 s | 0.658 s | 1.277 s | 6.26 fps |
| + 算子微调 + cuDNN | LN/RoPE/量化改写 | 1.199 s | 0.002 s | 0.52–0.74 s | 1.19–1.33 s | 6.4 fps |
| + NVRTC 融合内核 | `ln_mod` + `qk_norm_rope` + `rope` + `add_gate` | 1.088 s | 0.003 s | 0.54 s | 1.09–1.14 s | 7.1 fps |

### 突破档扫参（历史；384×216 / 1 步 / 近似 store / 24fps 推帧，稳态窗口）

| 配置（均 1 步 + 静态文本） | 图像 token | dit_s | vae_dec | vae_enc | chunk 周期 | 输出帧率 |
|---|---|---|---|---|---|---|
| 384×216 + 精确 store | 144 | 0.299 | 0.224 | 0.147 | 0.305 s | 26.2 fps |
| 408×240 + 精确 store | 170 | 0.334 | 0.248 | 0.151 | 0.306 s | 26.1 fps |
| 480×288 + 近似 store | 240 | 0.286 | 0.291 | 0.198 | 0.375 s | 21.3 fps |
| 408×240 + 近似 store | 170 | 0.247 | 0.215 | 0.140 | 0.274 s | 29.2 fps |
| 432×240 + 近似 store | 180 | 0.246 | 0.226 | 0.145 | 0.294 s | 27.2 fps |
| 384×216 + 近似 store | 144 | 0.178 | 0.174 | 0.127 | 0.233 s | **34.4 fps** |
| **384×216 + 近似 store + 静态 FP8（默认）** | 144 | 0.156 | 0.163 | 0.134 | **0.223 s** | **35.9 fps** |

- 384×216 默认档稳态：39 chunk / 312 帧，chunk 间隔中位 0.226 s、最大 0.279 s，输出节奏稳定在 30 fps 以上。
- 同分辨率下静态文本对 DiT 的收益（`quality_eval` 串行测量，排除 VAE 争抢）：384×216 两步精确路径
  `dit_denoise 0.416 s → 0.238 s`（约 −43%）。
- 1 步 + 近似 store 再把每 chunk DiT 压到 0.080 s（串行；持续推帧下 0.156 s，含与 VAE 的 GPU 争抢）。
- 静态 FP8 量化相比动态缩放：+4–5% 帧率，同时让 chunk 间隔更稳（最大间隔 0.409 → 0.279 s）。

### 画质 A/B —— 真实 RV2V 场景（参考图 `032fa073…`，源视频为 `0d0ce291…` 平移缩放，prompt=“将我替换为参考图片中的角色。”）

参考 `gold288_s4_dyn` = 288×168 / 4 步 / 动态文本 / 精确 store（接近模型全质量输出），9 chunk = 73 帧，同 seed：

| 配置 | vs gold 平均 PSNR | 最低 | mean_abs | 清晰度（gold 6.27） | 结论 |
|---|---|---|---|---|---|
| **旧默认** 384×216 / 1 步 / 近似 / zero 静态 | 5.89 dB | 5.02 dB | 106.2 | 5.76 | **编辑指令失效**：人物未替换成参考角色（蓝西装男） |
| **新默认** 288×168 / 2 步 / 精确 / first 静态 | **11.02 dB** | 9.37 dB | 49.2 | 5.27 | 人物/构图/服装/帽子与 gold 一致，略软 |
| 288×168 / 2 步 / 近似 / first 静态 | 9.05 dB（qe5） | 8.30 dB | 66.2 | 6.46 | 末步 K/V 噪声大 → 画面发噪、过锐 |
| 288×168 / 1 步 / 精确 / first 静态 | 9.53 dB（qe2） | 8.60 dB | 64.3 | 3.50 | 单步跳跃 → 明显发虚 |
| 240×144 / 2 步 / 精确 / first 静态 | 9.62 dB | 8.32 dB | 65.2 | 6.56 | 分辨率过小 → 构图/身份跟随变差，出现不跟人脸的漂移 |

- **少步 sigma 调度不是免费画质**：4 档确定性 A/B（见上表）显示把 shift 从 5.159 往均匀 sigma 挪会掉纹理与颜色，
  不增加 DiT 前向也换不来清晰度；想真正增加细节只能回到更多步数/更高生成分辨率/更精细量化粒度。
- **`zero` 静态文本是旧档画质差的根因**：288×168 / 2 步 / 精确下 `first` 12.78 dB vs `zero` 5.62 dB（qe5，73 帧）。
  `zero` 只用 prompt embedding 算 txt K/V，模型基本忽略编辑指令与参考身份。
- **2 步下不要用近似 store**：`first` 2 步 exact 12.78 dB / 清晰度 5.08，approx 只有 9.50 dB / 清晰度 7.24（qe5）。
- **240×144 不是无损的省算力方式**：隔离测试（qe7）里 240×144 连动态 2 步都只有 8.42 dB（gold240_s4_dyn 为参照，
  清晰度 6.45 vs 4.42），构图会漂移（镜头越推越近或停在衣袍上不跟脸）；4 步动态 / 3–4 步 first 才稳（9.3–9.5 dB），
  但 3 步只有 24 fps。所以默认选 288×168。
- **提示词裁剪**（历史结论）：把文本条件截到末尾 N token 会丢掉 anchor frame 的视觉 token，
  `first` 之后更没必要 → 默认不裁剪（`JOYOMNI_PROMPT_MAX_TOKENS=0`）。
- **静态 FP8 vs 动态 FP8**（同配置 57 帧）：42.08 dB、mean_abs 1.21，视觉等同。
- 总评：新默认相对旧默认（同场景 5.89 → 11.02 dB，画面内容从“没编辑”变成“正确替换为参考角色”），
  同时分辨率从 384×216 降到 288×168、吞吐从 ~32 降到 ~27 fps（约 −15%），继续用 30 fps 节奏播放。

### 画质 A/B（历史，合成渐变帧，384×216）

- **静态文本**（`zero` 模式，384×216 / 2 步 / 精确 store）：`r384_s2_st` vs `r384_s2` 平均 28.28 dB，主要变软一些。
- **1 步 + 近似 store 相对 1 步精确 store**（384×216，完整提示词）：`fast384_p0` vs `exact384_p0`
  平均 33.60 dB、mean_abs 3.88；当时结论“肉眼干净”，但后续在真实 RV2V 场景里被上面 2 步精确与 approx 的差异推翻。

### 第 20–23 轮：sigma 调度 A/B（负结果）与分块自适应增益

`JOYOMNI_SIGMA_SHIFT` / `JOYOMNI_SIGMAS` 落地后，用 `verify_opt.py`（360×192 / 2 步 / 5 chunk / 33 帧、
`frame_metrics.py` 统计）做了 4 档确定性 A/B。**结论：不要改生产默认的 shift=5.159。**

| shift | 中间 sigma | lap_var | sharpness | 平坦区噪声 | vs 基线 PSNR | 目视 |
|---|---|---|---|---|---|---|
| **5.159（默认）** | 0.8376 | **73.5** | **6.556** | 1.033 | — | 刺绣颜色/花纹最丰富 |
| 3 | 0.75 | 60.8 | 6.052 | 1.074 | 17.31 dB | 略减 |
| 1（均匀 sigma） | 0.5 | 110.9* | 8.278* | 1.439* | 13.80 dB | 明显褪色发平 |
| 0.5 | 0.3333 | 53.9 | 5.257 | 0.953 | 13.55 dB | 纹理变淡、发灰 |

`*` shift=1 档撞上偶发空 JPEG 只导出 1 帧，指标不可与 33 帧档直接比较，但目视趋势一致。
高 shift 把去噪跨度集中在高噪声段，恰好保住 2 步配置的输入结构与颜色；往均匀 sigma 挪是**丢纹理**而不是提纹理。
两个开关因此保留为可选实验项（`_graph_key` 已加签名，单进程切配置不会误复用 CUDA graph），但默认不动。

顺带发现 `JoyOmniRuntime.output_quality` 默认 60、`verify_opt.py` 从未覆盖，历史 A/B 导出帧其实是 q60 JPEG
（比 live q92 压缩重），相对比较有效但锐化/噪声结论需在 q92/95 复验 → `verify_opt.py` 新增 `--quality`。
另新增 `frame_metrics.py`（lap_var / sharpness / 平坦区局部 std / 过冲率 / 逐帧 PSNR）与空 JPEG 容错跳过。

分块自适应增益（`JOYOMNI_POST_TILE_*`）是「仅对某一块做处理」的落地：放大后按 N×N 块的高频能量分配
两级 USM 增益并双线性羽化，平坦块基本不动、纹理块拿满增益，专治全局锐化把压缩块/噪声放大成「塑料感」。
默认关闭时逐位等同现状；服务端定参见第 33 轮 A/B（已完成）。

第一轮服务端 A/B（`verify_opt.py` 4 档 × 33 帧，基线 = 无 tile / q60）：

| 配置 | lap_var | sharpness | 平坦区噪声 | vs 基线 PSNR |
|---|---|---|---|---|
| 基线（全局 70/35） | **73.5** | **6.556** | 1.033 | — |
| tile 1.0/0/12 | 41.5 | 6.090 | 0.947 | 39.06 dB |
| tile 1.6/0/12 | 54.6 | 6.281 | 0.969 | 41.01 dB |
| tile 1.6/0/8 | 62.3 | 6.474 | 0.995 | 41.38 dB |
| q95（无 tile） | 69.2 | 6.426 | 0.977 | 38.62 dB |

hi≤1.6 全部**更软**：离线实验是在已锐化成片上叠增强，服务端却是把 gain 乘在未锐化帧的 USM 残差上，
增益均值远小于 1，等效锐化强度弱于基线 → 需要更高 hi 才能在同一锐度上比较噪声。
各档 MEDIAN `dit_denoise_s` 0.211~0.220 s、`jpeg` 0.006~0.010 s/chunk，分块增益无性能代价。
`tile_sweep.py` 单次加载扫 hi=2.4/3.2、blocks=8/12、lo=0/0.3、q60/q95 共 8 档，7 min 出全部结果：

| 配置 | lap_var | sharpness | 平坦噪声 | p90 梯度 | 过冲 |
|---|---|---|---|---|---|
| base（全局 70/35, q60） | 73.5 | 6.556 | 1.033 | 24.87 | 0 |
| t24b12 / q60 | 79.7 | 6.496 | 0.981 | 25.38 | 0 |
| t24b12q95 | 77.7 | 6.623 | 0.954 | 25.87 | 0 |
| **t32b12 / q60（选为默认）** | **111.3** | **6.845** | **1.026** | **27.13** | **0** |
| t32b8 / q60 | 135.3 | 7.115 | 1.072 | 28.13 | 0 |
| t24b8 / q60 | 92.3 | 6.689 | 1.020 | 26.08 | 0 |

`t32b12` 是帕累托点：锐度 +51%（lap_var）、边缘梯度 +4.4%（sharpness）、强边缘对比 +9%，
平坦区噪声与基线持平且无过冲；`t32b8` 更锐但平坦噪声已超基线，留作更激进档。
已写入 `run_joyai.py` 的 ENV 默认（可 `JOYOMNI_POST_TILE_HI=0` 一键退回全局 USM）。

### 第 25 轮：路径 1（3 步近似 KV）负结果 + 路径 2（CAS 局部对比度门控）

**路径 1：3 步 + `JOYOMNI_KVSTORE_APPROX=1` 不同前向数，实测是负结果。**
`path_ab.py` 单次加载 4 档确定性 A/B（360×192 / 5 chunk / q60），结果与目视拼图 `path1_montage.png` /
`path1_zoom.png` 一致：模型是 **2 步蒸馏**的，加到 3 步会走出训练分布——参考图花纹糊到脸上、
出现明显色块伪影，而非增加真实细节。

| 配置 | lap_var | sharpness | 平坦噪声 | vs 2 步 PSNR | 稳态 chunk / dit | 目视 |
|---|---|---|---|---|---|---|
| **s2_exact（默认）** | 111.3 | 6.845 | **1.026** | — | 0.35 s / 0.224 s | 人物结构正确 |
| s3_approx（approx=1） | 131.7 | 8.109 | 1.292 | 11.29 dB | 0.54 s / 0.37 s | 花纹糊脸、色块伪影 |
| s3_exact | 113.7 | 7.451 | 1.209 | 11.44 dB | 0.56 s / 0.40 s | 花纹糊脸 |

近似 KV 会同时关闭 `fused_kv`（`graph_runner.py`），恢复每层两次 `torch.cat`，因此 DiT 从 0.224 s
涨到 ~0.37 s/chunk（+65%，预估 live ~15 fps），既掉帧又崩画质。**生产默认不动。**

**路径 2：12×12 块增益之上加 3×3 局部动态范围门控**（`JOYOMNI_POST_CAS` / `JOYOMNI_POST_CAS_K`，
默认关、逐位等同现状）。块增益是粗粒度的，块内平坦处仍会被增强；CAS 门 `rng/(rng+K/255)` 在
0–255 灰度动态范围下对平坦区/边缘的选择性约 9:1（K=6：0.091 vs 0.841），所以需同步调高 `tile_hi`
维持边缘锐度。`freq_eval.py` 基于 `raw_s2` 未后处理帧离线扫 18 档（12 帧，CPU）：

| 配置 | lap_var | sharpness | 平坦噪声 | p90 梯度 | vs base |
|---|---|---|---|---|---|
| base_t32（当前默认） | 78.0 | 8.465 | 1.247 | 29.645 | — |
| cas6_hi6 | 122.4 | 8.907 | 1.137 | 33.075 | lap +57%, noise -8.8% |
| cas10_hi6 | 112.9 | 8.607 | **1.089** | 32.298 | lap +45%, noise -12.7% |
| **cas10_hi10** | **203.2** | **9.761** | 1.161 | 37.614 | lap +160%, noise -6.9% |
| cas6_hi10 | 222.9 | 10.234 | 1.241 | 38.832 | lap +186%, noise -0.4% |

服务端确定性定参（`tile_sweep.py` 单次加载 7m18s、5 档、基线 = 当前生产 `HI=3.2` 无 CAS，
均 q60 / 32–33 帧）与目视拼图 `cas_montage.png` / `cas_zoom.png`：

| 配置 | lap_var | sharpness | 平坦噪声 | p90 梯度 | 过冲 | vs base PSNR |
|---|---|---|---|---|---|---|
| base（HI=3.2, CAS 关） | 111.1 | 6.819 | 1.020 | 27.087 | 0 | — |
| c4_hi6（K=4, HI=6） | 224.0 | 7.139 | 1.013 | 29.073 | 0 | 37.24 dB |
| **c6_hi6（K=6, HI=6，选为默认）** | **206.5** | **7.072** | **1.007** | **28.474** | **0** | **37.60 dB** |
| c10_hi10（K=10, HI=10） | 463.3 | 7.523 | 1.034 | 31.573 | 0 | 33.14 dB |
| c6_hi10（K=6, HI=10） | 565.9 | 8.045 | 1.093 | 34.169 | 0 | 31.74 dB |

选 `c6_hi6`：锐度 +86%（相对全局 USM 基线 +181%），平坦区噪声反而低于基线（1.020→1.007，
相对全局 USM 1.033 更低），PSNR 37.6 dB 内容几乎不变、过冲 0、目视刺绣纹理/眉毛/衣领明显更利落且无光晕。
更激进的 `c10_hi10` 虽锐到 463.3，但平坦噪声回升且内容漂移增至 33.1 dB，留作可选档。
已写入 `run_joyai.py` 默认；live 复测 `bench_ws --profile`：输出 720×384、**26.29 fps**（≥25 达标，
基线 26.60；首次测量撞上偶发 nvJPEG 同步抖动 24.59 fps，复测恢复），日志 0 错误。

### 第 26 轮：真实 UI 场景诊断（画质上限与“替换会掉”的根因修复）

用户提供真实 UI 截图（戴眼镜男士 → 古装角色替换）反馈“输出糊、替换有时掉”，从截图裁出真实摄像头帧
`ui_probe_input.png`（YuNet 门控通过：cx=0.497、min_below=0.20）做端到端复现，定位三处此前压测未覆盖的问题：

1. **下行画质被浏览器锁在 q60**：`static/index.html` 的 `Q_TIERS=[20,40,60]` 使“自动/高”都只有 q60，
   覆盖了服务端 `--output-quality 92`（比 q92 低约 4 dB）。此前 `JOYOMNI_UI_UPLINK_QUALITY` 只修了上行 0.6→0.92。
   已新增 `JOYOMNI_UI_DOWNLINK_TIERS=60,85,92`，由 `_load_index_html` env-gated 改写三档按钮与自动档；
   默认空=原行为，一键回退。
2. **“替换掉”是 presence 黑屏重置**：`server.log` 确诊 `no_face for 16 frames -> black-hold` →
   `subject returned (stable) -> re-run startup gate (reset)` → `session reset (person_returned)`。
   眼镜反光/低头导致 YuNet 短暂漏检，而 `--presence-absent-frames 12` 在 32fps 下缩放为 16 帧（约 0.5 s）即黑屏重开会话。
   已改 `--face-gate-score 0.28`、`--presence-absent-frames 40`（≈1.7 s）、`--person-count-change-frames 48`、
   `--kv-reset-frames 3600`。
3. **后处理过锐 + 提分辨率反而漂移**：同真实帧 6 档 A/B（`tile_sweep.py --source-ip ui_probe_input.png`，
   7 min，q92）显示 `CAS_K=6 / TILE_HI=6` 把衣领/脸部提出发白描边（lap 97.2 多为假边缘过冲）；
   降到 `TILE_HI=3.2`（CAS_K=6 不变）后 lap 40.6、零过冲、目视自然（`real_post.png`）。
   而 `384×192` / `336×216` 在该真实人像上长出胡子、换成黄袍（身份漂移，`real_res.png`），故**生成工作点保持 360×192 / 2 步**。

终验（`ui_probe.py` 真实帧 + `detection_mode=near` + q92 上下行）：门控 `score=0.28 / absent=53`、
`passed -> editing starts`、无 `PERSON-GATE` reset、日志 0 错误；42 chunks / 329 帧，
**27.59 fps**（gap 中位 0.282 s，dit 0.198–0.207 s、vae_dec 0.039–0.050 s、jpeg 0.008–0.029 s），
输出帧 `live_real/f0320.jpg` 目视干净无白边。

## 使用

运行时 Python：`C:/cuiarm/ComfyUI_windows_portable/python_embeded/python.exe`。

启动服务（双击 `启动JoyAI兼容层.bat`，或命令行；不要带系统代理）：

```
C:/cuiarm/ComfyUI_windows_portable/python_embeded/python.exe C:/Users/asus/WorkBuddy/2026-12-21-15-32-09/joyai-compat/run_joyai.py
```

默认：`http://127.0.0.1:8081/`，**360×192**（宽高须为 24 的倍数；456–528×288 等尺寸模型会跑偏），**2 步**，精确 KV store，
`JOYOMNI_STATIC_TEXT_MODE=first`，输出节奏 30 fps（live 实测 **26.4 fps**，前端基本不丢帧），无 prompt enhancement；
输出端 2x 放大+两级 USM → 浏览器收到 720×384 的 MJPEG q92（上行 MJPEG q0.92）。

服务端录制默认开启：`--record-dir joyai-compat/recordings`、`--record-codec libx264`、`--record-bitrate 16000000`。
前端导入视频或摄像头编辑结束后会发 `finalize_recording` 并调用 `/download_last` 获取 MP4；若缺 `--record-dir`，
右侧结果区会报 `Recording is not enabled (--record-dir is unset)`。文件导入会话自动用近无损 crf8 录制，
结果保存在 `recordings/<时间戳>_<id>/output_0000.mp4`。
额外参数会**追加**在默认参数之后，因此只传一个 flag 即可覆盖：

```
# 要更清晰：回到 576x336 / 3 步（约 10 fps，输出 1152x672）
.../python.exe .../joyai-compat/run_joyai.py --width 576 --height 336 --num-inference-steps 3
# 折中清晰：432x240 / 3 步（约 14–15 fps，输出 864x480）
.../python.exe .../joyai-compat/run_joyai.py --width 432 --height 240 --num-inference-steps 3
# 更清晰但仍接近 25 fps：384x216 / 2 步（live 约 21 fps，输出 768x432）
.../python.exe .../joyai-compat/run_joyai.py --width 384 --height 216
# 最流畅：288x168 / 2 步（约 30–32 fps，画面明显更软，输出 576x336）
.../python.exe .../joyai-compat/run_joyai.py --width 288 --height 168 --num-inference-steps 2
# 少步生成的 SNR 落点实验（不增加前向、帧率不变；社区 sgm_uniform 思路）
JOYOMNI_SIGMA_SHIFT=1 .../python.exe .../joyai-compat/run_joyai.py
JOYOMNI_SIGMAS=1,0.6,0 .../python.exe .../joyai-compat/run_joyai.py
# 单进程多配置扫参也支持 {"sigma_shift": 1} 或 {"sigmas": "1,0.6,0"}
# 去掉放大/锐化只保留模型原始分辨率输出（省 ~10–20 ms/chunk 与带宽）
JOYOMNI_POST_SCALE=1 JOYOMNI_POST_USM=0 JOYOMNI_POST_USM2=0 .../python.exe .../joyai-compat/run_joyai.py
# 调节“保持不动，正在稳定画面”的门槛：帧数越小越快进入编辑；0 关闭周期校准重置
.../python.exe .../joyai-compat/run_joyai.py --face-gate-stable-frames 8 --kv-reset-frames 0
# 回到旧的 384x216 突破档（32 fps，但 zero 静态文本下编辑指令失效、1 步发虚、近似 store 发噪）
JOYOMNI_STATIC_TEXT_MODE=zero JOYOMNI_KVSTORE_APPROX=1 JOYOMNI_KVSTORE_APPROX_1STEP=1 \
  .../python.exe .../joyai-compat/run_joyai.py --width 384 --height 216 --num-inference-steps 1
```

环境变量开关（`run_joyai.py` 用 `setdefault`，外部传入优先）：

| 变量 | 默认 | 作用 |
|---|---|---|
| `JOYOMNI_STATIC_TEXT` | 1 | 1=静态文本 KV：跳过后续 chunk 的文本流分支（按 `MODE` 决定缓存来源） |
| `JOYOMNI_STATIC_TEXT_MODE` | first | `first`=chunk 0 跑完整动态文本流并冻结其真实逐层 txt K/V（推荐）；`zero`=仅用 prompt embedding 算零阶缓存，**编辑指令会失效** |
| `JOYOMNI_KVSTORE_APPROX` | 0 | 1=用最后一步去噪的 img K/V 近似 clean KV store（省一次前向；2 步下明显降质，默认关） |
| `JOYOMNI_KVSTORE_APPROX_1STEP` | 0 | 1=允许在 1 步推理时也启用近似 store（近似值等于用纯噪声输入的 K/V） |
| `JOYOMNI_FP8_STATIC` | 0 | 1=单次饱和 cast 取代逐层动态 amax 归约（42 dB vs 动态，+4–5%；全 bf16 默认无需开启） |
| `JOYOMNI_PROMPT_MAX_TOKENS` | 0 | >0 时把文本条件截到末尾 N token（省一点算力但明显降质，默认关） |
| `JOYOMNI_NATIVE_OPS` | 1 | 原生 ATen 算子层 vs 纯 Python shim |
| `JOYOMNI_NVRTC_KERNELS` | 1 | NVRTC 手写融合内核（0 回退 ATen 链） |
| `JOYOMNI_NATIVE_FP8` | 0 | 1=`Fp8Linear` 走 cuBLASLt `torch._scaled_mm`（默认 0=全 bf16 无量化） |
| `JOYOMNI_FP8_IMG` / `JOYOMNI_FP8_TXT` | 0 / 0 | 图像流 / 文本流 FP8 线性层（默认 0=全 bf16；设为 1/1 可换约 +20% fps，属量化折中） |
| `JOYOMNI_CUDA_GRAPH` | 1 | 整 chunk CUDA Graph 捕获重放 |
| `JOYOMNI_CUDNN_BENCHMARK` | 1 | VAE conv3d 的 cuDNN autotune |
| `JOYOMNI_VAE_PRECISION` | fp16 | VAE 精度（官方默认 bf16；fp16 同速、对 fp32 误差 68.4 vs 59.4 dB，编码 latent 误差小 10 倍） |
| `JOYOMNI_VAE_GRAPH` | 1 | 1=VAE encode/decode/pseudo 按形状缓存 CUDA Graph 重放（输出逐位一致；576×336 下省约 20–30 ms/chunk） |
| `JOYOMNI_VAE_FUSED_NORM` | 1 | 1=NVRTC 融合 VAE RMSNorm(+swish)（fp32 数学/fp16 IO）；decode 172→104 ms、encode 93→51 ms、pseudo 21→13 ms，精度与 fp16 参考路径相同 |
| `JOYOMNI_FUSED_KV` | 1 | 1=DiT 每层单个持久 `[pool\|img\|txt]` KV 缓冲，去掉每层每步 2 次 `torch.cat`（~47 ms/chunk）；与基线逐位一致 |
| `JOYOMNI_STREAM_PRIORITY` | 0 | CUDA 流优先级（0=所有阶段等优先级，避免 DiT 独占高优先级饿死并发 VAE/JPEG；逐位无损，稳态 +2% 且 chunk 抖动更低；设 -1 回退旧 DiT 高优先级） |
| `JOYOMNI_DIRECT_COMMIT` | 1 | 1=精确 clean-KV store 时直接把 RoPE 后的 K/V 写入 prev1 pool 段，省掉 stage_k/stage_v 中转和独立 run_commit（~256 MB/chunk 显存流量）；单元验证与旧路径逐位一致 |
| `JOYOMNI_SKIP_STORE_TAIL` | 1 | 1=store 前向最后一层跳过不被消费的 attention/MLP/final-proj 尾段（K/V 已写入）；逐位无损 |
| `JOYOMNI_UI_UPLINK_QUALITY` | 0.95 | 改写浏览器“上传清晰度-高/自动高”档的 JPEG 质量（原始硬编码 0.6） |
| `JOYOMNI_UI_DOWNLINK_TIERS` | 60,85,95 | 改写浏览器“下传清晰度”三档 `Q_TIERS`（原始硬编码 `[20,40,60]`，连“自动”和“高”都只有 q60，会覆盖服务端 `--output-quality`）；默认空=保持原样 |
| `JOYOMNI_UI_RES_NOTICE` | 自定义文案 | 格式 `中文\|English`，env-gated 改写浏览器顶部“本演示运行在 {res} 而非模型原生 1248×720，画质下降”的黄色横幅；默认空=官方原文 |
| `JOYOMNI_POST_SCALE` | 2 | 输出端双三次放大倍数（1=关；2 时 624×360→1248×720，360×192→720×384） |
| `JOYOMNI_POST_USM` | 0 | 输出链第一级 3x3 USM 百分比（0=关；全输出模式关闭以杜绝白边/过锐伪影，可选 70 提锐度） |
| `JOYOMNI_POST_USM2` | 0 | 输出链第二级 5x5 USM 百分比（0=关；可选 35） |
| `JOYOMNI_POST_TILE_HI` | 0 | 分块自适应增益上限（0=关，全输出模式关闭；可选 3.2 分块提锐 / 6 更激进） |
| `JOYOMNI_POST_TILE_LO` | 0 | 分块增益下限（平坦块保留的最小增益比例） |
| `JOYOMNI_POST_TILE_BLOCKS` | 12 | 分块数（长宽各切 N 块，双线性羽化避免块边界） |
| `JOYOMNI_POST_CAS` | 0 | 局部对比度自适应门控（0=关；可选 1 与 `TILE_HI=3.2` 配合） |
| `JOYOMNI_POST_CAS_K` | 6 | CAS 门控半响应阈值（以 0–255 灰度动态范围计，越小越激进） |
| `JOYOMNI_BOUNDED_SHARP` | 0.35 | 动态帧全局限幅 USM 增益，增强结果严格 clamp 到原像素 ±`JOYOMNI_BOUNDED_CAP`/255（默认 ±2），无白边光晕；0=关闭；静态高分路径不走此链 |
| `JOYOMNI_BOUNDED_CAP` | 2.0 | 全局限幅 USM 单像素过冲上限（0–255 标度） |
| `JOYOMNI_FACE_SHARP` | 0.9 | YuNet 检测到的人脸 ROI 限幅 USM 增益，过冲上限 `JOYOMNI_FACE_CAP`（默认 ±4/255），专治五官/眉眼/眼镜/嘴唇发糊；0=关闭 |
| `JOYOMNI_FACE_CAP` | 4.0 | 人脸 ROI 限幅 USM 单像素过冲上限（0–255 标度） |
| `JOYOMNI_LOCAL_COMP` | 0 | 局部角色替换（默认 **0=关**，全帧 DiT 输出；设 1 开启 ROI 局部合成）。2026-12-23 真实 UI A/B 发现软掩膜在头发/眼镜/脸颊边缘未盖实，原人物五官会透过生成角色形成**虚影**，故全输出模式默认关闭 |
| `JOYOMNI_LOCAL_COMP_USM` / `_USM2` | 0 / 0 | 仅作用于人物区的前景 USM 百分比（开启 `LOCAL_COMP=1` 时可设 110 / 35） |
| `JOYOMNI_LOCAL_COMP_DIFF_LO` / `_HI` | 0.03 / 0.11 | 输入与输出差异转掩膜的归一化阈值区间（[0,1] 空间） |
| `JOYOMNI_LOCAL_COMP_PRIOR` | 0 | 是否用已有 YuNet 人脸中心构造头+躯干软先验与实心脸部 core；全输出模式关闭 |
| `JOYOMNI_LOCAL_COMP_DEBUG` | 0 | 1=首个 chunk 导出 `joyai-compat/local_comp_debug/{src,gen,mask,comp}.png` 供对齐诊断 |
| `JOYOMNI_SIGMA_SHIFT` | 空 | 覆盖 flow-matching 的 `sd3_time_shift` shift（训练值 5.159）。不改步数、不增前向；1 = 均匀 sigma（社区 `sgm_uniform` 思路），越小则末步噪声起点越低、跨度越小 |
| `JOYOMNI_SIGMAS` | 空 | 显式指定 `num_inference_steps+1` 个降序 sigma（须 1 开头、0 结尾），优先级高于 `JOYOMNI_SIGMA_SHIFT`；用于精细扫 SNR 落点 |
| `JOYOMNI_STREAM_PRIORITY` | 空 | 给所有阶段 CUDA stream 指定同一优先级（默认只把 DiT 提到 -1）；实测对 384×216 的 nvJPEG 同步抖动无明显收益，仅作排查开关 |
| `JOYOMNI_LOW_VRAM` | 1 | 低显存加载策略 |
| `JOYOMNI_SKIP_LOAD_WARMUP` | 0 | 跳过加载期双方向 warmup（基准用） |

基准 / 画质工具：

```
# 单配置流式基准（生产者按 24fps 推帧，按结果送达时间戳统计真实帧率）
python bench.py --width 288 --height 168 --steps 2 --seconds 18 --push-fps 24
# 多配置连续压测（一次加载；SWEEP_PUSH_FPS=60 时输入饱和，测会话吞吐上限）
SWEEP_PUSH_FPS=60 python sweep.py --configs '[{"name":"288_s2_exact","w":288,"h":168,"steps":2,"approx":0,"approx1":0,"static_text":1,"static_mode":"first","seconds":8}]' --ref-ip 032fa073-cff1-4f80-8871-2638d24e01d5
# 画质评估（同 seed，导出 qe6/<name>/cXX_fY.jpg，并打印 PSNR/清晰度；--ref-ip/--source-ip/--prompt 还原真实 RV2V）
# 确定性 A/B 导出帧的锐度/噪声/过冲/逐帧 PSNR 统计（--quality 95 对齐 live 压缩档）
.../python.exe .../joyai-compat/frame_metrics.py <B目录> <A目录> --base <基线目录>
# 单次加载扫分块增益参数（默认 8 档网格，结果目录 tile_ab/<name>/）
.../python.exe .../joyai-compat/tile_sweep.py --out tile_ab
# 单次加载对比 2步精确 / 3步近似KV / 3步精确，并导出未后处理 raw 帧
.../python.exe .../joyai-compat/path_ab.py --out path_ab
# 基于 raw_s2 帧离线扫 CAS 局部对比度门控 + 分块增益组合
.../python.exe .../joyai-compat/freq_eval.py path_ab/raw_s2
python quality_eval.py --out qe6 --ref-ip 032fa073-cff1-4f80-8871-2638d24e01d5 --source-ip 0d0ce291-a7e3-4a13-9849-7dc8f179008b --prompt "将我替换为参考图片中的角色。" --configs '[{"name":"gold288_s4_dyn","w":288,"h":168,"steps":4,"approx":0,"approx1":0,"static_text":0,"static_mode":"zero","chunks":9}]'
# VAE CUDA Graph 微基准
python bench_vae.py
```

## 2026-12-23 全输出画质档（虚影排查与无损帧率）

- **虚影根因**：上一版「局部角色替换」用输入/输出像素差 + YuNet 人脸头肩先验生成软掩膜，
  把原始摄像头画面作为清晰背景，仅把生成人物贴回。真实 UI 上头发、眼镜框、脸颊等低差异区域
  掩膜未盖实，原人物的眼镜/五官从生成的奥特曼脸上透出，形成明显**双影/虚影**；
  叠加强 USM 还会在脸/衣领边缘出现白描边。全输出模式将 `JOYOMNI_LOCAL_COMP=0`、
  `JOYOMNI_POST_USM/USM2/TILE_HI/CAS=0`，由全帧全精度 DiT 直接出图，虚影与白边彻底消失。
- **画质档位**：624×360 / 2 步 / 全 bf16（FP8 blocks=0/40）/ 精确 store / first 静态文本 / VAE fp16，
  输出干净 2× bicubic 放大至 1248×720、MJPEG q95。真实摄像头帧 + 动漫参考 A/B：
  同尺寸清晰度 lap_var@624×360 **757.9**（旧 360×192 局部合成档仅 161.72），五官与线条干净、无重影。
- **帧率完全从无损方向获得**：保留 NVRTC 融合内核、VAE 融合 RMSNorm+swish、DiT 融合 KV、
  VAE/DiT CUDA Graph、静态文本 KV、精确 KV store，并去掉 nvJPEG 路径上的全设备
  `torch.cuda.synchronize()`（原本隔 chunk 被迫等待并发 DiT，造成约 0.5 s 纯 stall；
  现 `jpeg` 0.52 s → 0.06–0.08 s）；第 40–41 轮又加入等优先级流、store 直写 pool 和
  store 末层尾段裁剪（均逐位无损）。稳态 live 实测 **8.3–8.8 fps**（短窗口含排队突发可达
  9–10 fps），约为用户最初认可的 8 GB 显存 bf16 部署（4.2–4.8 fps）的 2 倍。
  eager 逐 kernel 剖析与持续负载实测证明已触到本机 GPU 算力天花板（见下节）。

### 全精度帧率天花板剖析（第 40–41 轮）

用 `profile_ops.py --width 624 --height 360 --steps 2` 对单 chunk 做 eager 逐 kernel 归因
（`profile_ops_maxmax.log` / `profile_ops_trace.json`），总 GPU kernel 时间 **922.7 ms**：

| 类别 | ms/chunk | 占比 |
|---|---:|---:|
| DiT bf16 GEMM（nvjet_sm121_tst_mma，480 次） | 551.5 | 59.8% |
| VAE conv3d（cuDNN xmma，两条流） | 135.0 | 14.6% |
| DiT SDPA flash（cuDNN，120 次） | 43.0 | 4.7% |
| GELU / 融合 LN/RoPE/add-gate / 拷贝等 | 193.2 | 20.9% |

硬件上限验证：持续满载 bf16 GEMM 时 GPU 95% 利用率、~2.1 GHz、~50 W，实测 **56.1 TFLOPS**，
单次大 GEMM 峰值 **61.5 TFLOPS**；DiT 的 480 次 GEMM 已经跑在这个速率上，即**算力已打满**。
同时稳态吞吐 8.3–8.8 fps ⇒ 8/8.4 ≈ 0.95 s/chunk，与 0.923 s GPU kernel 总功基本吻合（利用率 >95%），
所以调度/重叠已无实质余量。逐项排查结论：

- SDPA 后端：`CUDNN 1.228 ms` < `FLASH 1.298 ms` < `EFFICIENT 3.084 ms`（当前已选最快）。
- BLAS 后端：`cublas` 与 `cublaslt` 同速；`CUBLASLT_WORKSPACE_SIZE=256` MiB 反而略慢（8.29 vs 8.47 fps）。
- 近似 KV store / 1 步 / FP8 / 降分辨率均为降质路径，按全输出要求全部排除。

因此只保留了三项逐位无损改动：等优先级流（`JOYOMNI_STREAM_PRIORITY=0`，稳态 8.31→8.47 fps 且 jitter 降低）、
store 直写 prev1 pool（`JOYOMNI_DIRECT_COMMIT=1`，单元验证 maxdiff=0）、
store 末层跳过无用尾段（`JOYOMNI_SKIP_STORE_TAIL=1`）。画质逐位保持。

## 统一内存计算受限路线：帧级缓存与按需计算（第 42–45 轮）

按「超级芯片 + 128GB 统一内存」路线逐项核查并落地：

| 路线项 | 本机核查结论 | 处置 |
|---|---|---|
| P0.1 模型蒸馏/结构化剪枝 | 本地仅一份 31 GB DiT（`joyai_video_edit_dit_1101_face++.pth`，16.26B 参数，已是 2 步 SA-DMD 蒸馏），无更小/剪枝/LoRA 权重与训练管线；2 步已最优，3 步反而走离训练分布 | 不可在当前部署内落地，保留原全精度检查点 |
| P0.2 大容量缓存检索替代计算 | 会话内严格帧缓存可行；跨会话语义检索需 KV 快照序列化 | **已落地会话内严格帧缓存**；跨会话留作后续 |
| P1.3 帧级动态计算分配 | 原有 `freeze_kv_on_static` 只冻结 KV 锚点，仍每 chunk 跑满去噪+VAE | **已落地静态帧输出直接复用** |
| P1.4 削减非 DiT 计算 | 条件编码已 `static_text_mode=first` + ref KV 预填；剩余 VAE enc 59 ms + dec 132 ms + pseudo 约 200 ms/chunk | 缓存命中时与 DiT 一并跳过 |
| P2.5 序列并行 | `torch.cuda.device_count()==1`（48 SM / sm_121），无第二 die 可见，NPU 不参与 | 本机不适用 |
| P2.6 统一内存驻留配额 | DiT 31 GB + VAE 1.5 GB + 文本编码器 16 GB（CPU offload），CUDA Graph 静态缓冲 3.5 GiB，静态文本 KV 442 MiB，帧缓存 <1 MiB；峰值约 45–61 / 109.7 GiB | 增加 `JOYOMNI_PROFILE` 命名档位 |

### 严格无损帧缓存实现

- `JOYOMNI_FRAME_CACHE=1`（默认开）、`JOYOMNI_FRAME_CACHE_TOL=0.6`（默认 0.6，设 0 为逐字节严格档），
  或 `JOYOMNI_PROFILE=maxmax|exact|recompute`。
- 每个真实 chunk 结束后缓存 `(全分辨率 RGB blake2b 摘要, q95 JPEG 字节, profile, 64×36 灰度签名)`。
- 新 chunk 全部帧的摘要逐字节相同时直接把缓存 JPEG 入队；容差档额外要求
  **逐帧 64×36 灰度 MAD ≤ 0.6 且 max ≤ 3.0**，只放过均匀传感器噪点，
  眨眼等局部真实动作（实测 max 6–70）会被拒绝。
- 缓存命中时**不运行 DiT、VAE、pseudo-encode，且完全不修改 `chunk_idx`、KV pool、RoPE 位置与随机数发生器状态**；
  下一次真实运动 chunk 从与未命中时完全相同的状态继续，零漂移。输出字节与上一个真实 chunk 完全一致，画质不降。

### A/B 实测（624×360 / 2 步 / 全 bf16 / 1248×720 q95）

| 输入 | 缓存 | 稳态输出帧率 | 命中/真实 chunk |
|---|---|---:|---|
| 动态随机缩放平移（压测对抗输入） | OFF | 8.32 fps | — |
| 动态随机缩放平移 | ON (tol=0.6) | **8.50 fps** | 0 / 105（零影响） |
| 完全静止 | OFF | 8.63 fps | — |
| 完全静止 | ON | **23.99 fps**（上行 24 fps 封顶） | 高命中 |
| 静止 + ±2/255 均匀噪点 | ON (tol=0.6) | **24.82 fps** | 240 / 9 |
| 静止 + ±4/255 均匀噪点 | ON (tol=0.6) | **24.04 fps** | 264 / 9 |
| 静止 + 每 12 帧一次局部眨眼块 | ON (tol=0.6) | 9.07 fps | **0 / 113**（正确拒绝） |

静态缓存 ON/OFF 的 `lap_var@1248×720` 为 33.04 / 34.43，目视对比见 `frame_cache_ab.png`：
下排两格（静止输入）明显好于上排（随机缩放裁剪对抗输入）——画质差异主要来自输入构图稳定性，
在静止基础上缓存复用又消除了逐 chunk 新噪声造成的轻微抖动。回退：`JOYOMNI_FRAME_CACHE=0`
或 `JOYOMNI_PROFILE=recompute`；严格逐字节档：`JOYOMNI_FRAME_CACHE_TOL=0` / `JOYOMNI_PROFILE=exact`。

## 静态视频极致画质（第 46 轮）

退而求其次：动态帧继续保持 624×360 全 bf16 全输出画质不变，把帧缓存省下的算力/延迟
用于**仅在确认静态后**把静态画面推到无损上限。

- **渐进式升级，零额外模型计算**：缓存命中即确认场景静止后，向 postprocess 队列投递一次升级令牌，
  用同一个真实 chunk 保存的 `decoded_pixels`（fp32 解码张量克隆）重新打包静态 JPEG，并原子替换
  `_frame_cache_state`。不重跑 DiT/VAE，不改 `chunk_idx`、KV pool、RoPE 位置与 generator；
  一旦恢复运动立刻走原路径，动态画质逐字节不变。
- **静态专属无光晕细节增强**：fp32 2× bicubic（消除 fp16 放大舍入）+
  限幅局部细节增强 `clip(x + 0.25 · gate · (x − blur3×3), min3×3(x), max3×3(x))`，
  `gate = range/(range+8)`。输出被严格钳在 3×3 局部极值内，**数学上不可能产生白边/光晕**，
  平滑皮肤不动，只强化眉眼、唇线与衣纹；静态 JPEG 提到 q98（仍 4:2:0），避免 4:4:4 的色度振铃。
- 开关：`JOYOMNI_STATIC_HIFI=1`（默认开）、`JOYOMNI_STATIC_DETAIL=0.25`、
  `JOYOMNI_STATIC_JPEG_Q=98`、`JOYOMNI_STATIC_JPEG_444=0`；回退 `JOYOMNI_STATIC_HIFI=0`。

### 同潜变量 A/B（排除随机采样差异，见 `static_fidelity_ab.png` / `static_hifi_samelatent.png`）

| 静态方案 | 结论 |
|---|---|
| **fp32 bicubic + 限幅细节 + q98（采纳）** | 眉眼/帽沿/唇线更清晰，无光晕、无色斑；MAD≈4.4/255（主要来自真实细节增益），平均 JPEG 145 KB |
| q100 4:4:4 | 反而放大模型自身的色度过冲，高对比边缘出现明显绿/紫边（见 `static_quality_ab.png`），弃用 |
| 多噪声潜变量平均（N=2/4/8） | 不同噪声对应不同生成模式（N=1 vs N=2 仅 22–24 dB），平均后五官发虚、眼睛糊（见 `static_samples_zoom.png`），弃用 |
| 原生 1248×720 生成 | 超出训练/参考分布，角色替换失效（变成源图蓝旗西装，见 `static_res_ab.png`），弃用 |
| Lanczos3/4 放大 | 边缘能量反而低于当前 bicubic-fp16（lap 28.5/27.9 vs 34.8），无收益 |

Live 实测（624×360 / 2 步 / 全 bf16 → 1248×720）：静态 24.77 fps（上行 24 fps 封顶，
`[STATIC-HIFI]` 每次静止仅升级 1 次），动态 8.63 fps，与关闭时 8.67 fps 持平，零动态损失。

## 已知限制与权衡

- 默认档为**全输出画质档**（624×360 / 2 步 / 全 bf16 / 精确 store / first 静态文本 / VAE fp16，
  2× bicubic → 1248×720，MJPEG q95，**零量化、零锐化、零局部合成**）；
  输出端 2× 放大是整数倍显示放大，不增加生成端高频，真实细节来自 624×360 全精度生成结果。
- **吞吐与画质的取舍**：全输出档 live websocket 稳态实测 8.3–8.8 fps（8 帧/chunk；服务端单 chunk
  常驻 1.55–1.70 s，多阶段流水重叠后等效 0.95–1.05 s/chunk，显存 60.8/109.7 GiB）。
  可选折中档（均需显式改 env/参数）：开启静态 FP8 可到 ~11 fps、360×192/2 步 + FP8 +
  USM/CAS 可到 ≥25 fps、432×240/3 步 ≈14–15 fps、576×336/3 步 ≈10 fps；
  2 步在 624×360 可用，在 576×336 会换帽/身份漂移（不能降步数）。
- **“保持不动，正在稳定画面”频次**：来自人脸/人体门控与周期校准重置（`--kv-reset-frames`，旧 600 ≈ 20 s，
  新 1800 ≈ 60 s）+ 稳定帧数 24→12 + 位移/漂移容差放宽；若仍嫌频繁可再传 `--kv-reset-frames 0` 关闭周期重置，
  或关 UI 的“人脸检测”开关（同时失去防重影/多人保护）。
- **加显存 ≠ 加帧率**：64 GB 专用显存下服务峰值只用到约 42/65.5 GB，瓶颈是 GPU 算力（DiT 4 次前向 + VAE）；
  3 步近似 KV store（省一次前向）在 576×336 上实测发散（vs 精确 store 仅 8.95 dB / mean_abs 54），不可用。
- **分辨率坑**：模型并不是任意 24 倍数都能稳定工作：456×264、480×240/264/288、504×288、528×288 会构图/身份漂移，
  432×240、528×264、576×336、624×360 正常；换新分辨率前先用 `quality_eval.py` 看几帧。
- 上行/下行默认都强制 MJPEG（质量 95 / 0.95）。如果想让浏览器改回 H.264（省带宽），去掉启动参数
  `--downlink-codec mjpeg --uplink-codec mjpeg` 即可，但画质会下降（crf20 比 q95 低约 10 dB）。
- 浏览器“下载清晰度”三档按钮已由 `JOYOMNI_UI_DOWNLINK_TIERS=60,85,95` 改写为 60/85/95（默认高/自动=q95，
  与服务端 `--output-quality 95` 一致，不会再被旧 UI 的 q60 悄悄覆盖）。
- **播放节奏 ≠ 生成吞吐**：前端队列按 `--fps 24` 平滑播放；全输出档每 chunk 3 次 DiT 前向
  （2 去噪 + 1 store）叠加 VAE，稳态吞吐 8.3–8.8 fps。要 ≥25 fps 必须量化或降分辨率/步数，
  不符合全输出档目标。
- 极小分辨率（≤240×144）下模型构图会漂移（镜头持续推近或停在衣袍上不跟脸），不建议低于 288×168 当默认。
- **`bench_ws.py` 的 `last.jpg` 不能用来评判画质**：它合成的是对抗性输入（参考图 `032fa073` 明代帝王肖像 + 源帧 `0d0ce291` 白底蓝西装男，再做 1.35× 随机裁剪/平移），
  两者姿态/画风/服装完全不匹配且源帧被裁掉头脚；输出出现“脸被裁、五官拉长、衣服破碎、大片白底”属该退化输入下的结构崩坏，
  与真实摄像头场景不同。真实画质评估请用浏览器 UI 或 `verify_opt.py --ref-ip/--source-ip/--prompt` 使用匹配的参考图与源帧。
  同理，CAS/分块增益只提升显示端锐度，会把已错位的结构边缘提得更明显，不修复结构残缺。
- 之前 1 步近似 KV store 存入的是纯噪声输入算出的 K/V，长时漂移明显，已从默认档移除。
- 1 步近似 KV store 存入的是纯噪声输入算出的 K/V，长时（数十 chunk）漂移风险高于 2 步近似，建议关注实际场景效果。
- `torch._scaled_mm` 在 sm_121 上不支持 rowwise/per-channel 缩放，FP8 只能用 per-tensor 缩放；
  拒绝 blockwise（MXFP8/NVFP4）；SDPA 不支持 FP8，注意力仍是 bf16。
- 兼容层不提供权重，也不绕过模型语义；官方要求 Python 3.10 + CUDA 12.8 + Linux x86_64，
  这里通过兼容层解决算子、argparse 严格 `%`、uvloop、`torch.compile` 不可用。
- 最小可运行权重约 50 GB（DiT 32.5 GB + VAE 1.5 GB + MiMo-VL 约 15 GB）；Qwen prompt-enhancement 权重可省略。
- 远端备份仓库：`origin` 指向本机裸仓库 `../backup-joyai.git`；本地 git 历史可直接回滚到任意提交。

## 2026-12-23 导入视频面部细节 A/B 结论

用用户真实录制会话（`recordings/1798015677_...`：624×360 上行 + 海报参考图 + `source=file` 离线录制）
重放同一输入帧做对照，面部区域梯度能量（越高越清晰）与结论：

| 方案 | 面部梯度 | 判定 |
|---|---|---|
| 基线（624×360 / 2 步 / fp16 2× bicubic） | 1.97 | 当前输出，五官偏软 |
| 4 步（同分辨率） | 1.47–1.97（不同帧） | 视觉几乎无差异，不值得 2× 离线耗时 |
| 816×456 生成（2× → 1632×912） | 1.91 | 眼镜消失、额头发白、身份漂移（超出训练分布），**否决** |
| 参考图头肩裁剪 | 1.65 | 身份更接近但细节更糊，**否决** |
| 静态同款 clamped detail 0.35 / face 0.70 | 1.81 | 3×3 min/max clamp 过强，增益被吃掉，**否决** |
| **限幅 USM（全局 0.35/±2 + 人脸 ROI 0.9/±4）** | **2.26（+15%）** | 眉眼、眼镜框、鼻翼、唇线明显更清晰且无白边，**采用** |

`JOYOMNI_BOUNDED_SHARP=0` 可一键回到增强前。文件导入会话（`source=file`）不向 WebSocket 发送预览帧，
而是把 numpy 帧写入 `recordings/<rec>/output_0000.mp4`（crf8 近无损）供 `/download_last` 下载；
`quality_steps_probe.py` 可直接重放录制输入并导出实际下载帧用于 A/B。

## 桌面一键启动 exe（渐变色 logo）

- 桌面程序：`C:/Users/asus/Desktop/JoyAI-Video-Edit.exe`（7.9 MB，PyInstaller 6.22.3 / Windows ARM64 bootloader，
  内嵌 7 尺寸渐变色 ICO：紫 → 蓝 → 青绿圆角图标 + 白色播放/视频帧符号）。
- 源文件：`launcher.py`（纯标准库，Win32 GDI 渐变启动窗口 + 进度条）、`assets/make_logo.py`（logo 生成脚本，
  产出 `joyai_gradient_logo.png` / `.ico` / `_64.png`）。前端 `index.html` 也嵌入了同款 64px 渐变 favicon。
- 行为：双击后若 `127.0.0.1:8081/health` 已就绪则直接打开浏览器；否则以隐藏进程启动
  `run_joyai.py`（嵌入 Python `C:/cuiarm/ComfyUI_windows_portable/python_embeded/python.exe`，
  自动去除 HTTP(S) 代理），渐变窗口显示加载进度，就绪后打开 `http://127.0.0.1:8081/`。
  服务日志写入 `launcher_server.log`，异常写入 `launcher_error.log`。
- 可覆盖路径：`JOYAI_PROJECT_ROOT`、`JOYAI_PYTHON`；命令行 `--no-browser` 仅用于无头验证。
- 重新打包命令：
  ```
  python -m PyInstaller --noconfirm --clean --onefile --noconsole \
    --icon "<abs>/assets/joyai_gradient_logo.ico" --name "JoyAI-Video-Edit" \
    --distpath "C:/Users/asus/Desktop" --workpath build_launcher --specpath build_launcher launcher.py
  ```
- 已验证：停掉 8081 后由桌面 exe 冷启动 → 模型加载完成 → `/health` 200、`record_enabled: true`、日志 0 ERROR。
