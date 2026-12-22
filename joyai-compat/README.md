# JoyAI 本机兼容层（突破性加速版）

目标：让 JoyAI-Video-Edit 官方 pipeline 在 Windows ARM64 + CUDA 13.4（无 Triton / 无 nvcc）
上跑起来并尽量快。做法是保留官方仓库语义，通过注入层叠加多层优化：

1. **原生 ATen 算子**（`native_ops.py`）：替代编译版 `joyomni_ops` 与纯 Python shim。
2. **NVRTC 手写 CUDA 融合内核**（`fused_kernels.py` + `nvrtc_rt.py`）：运行时用自带的
   `nvrtc64_130_0.dll` 编译 compute_121 内核，经 `nvcuda.dll` 在当前 stream 启动（可被 CUDA Graph 捕获）。
3. **FP8 线性层**（`NativeFp8Linear`，cuBLASLt `torch._scaled_mm`，per-tensor 缩放；默认静态量化）。
4. **整 chunk CUDA Graph**（`graph_runner.py`）：去噪 + KV commit 一次捕获重放。
5. **静态文本 KV 缓存**（`static_text.py`，`JOYOMNI_STATIC_TEXT`）：每个 (timestep, prompt) 只算一次
   文本流 K/V，之后每个 chunk 的 DiT 前向**完全跳过文本流分支**，只把缓存的 txt K/V 拼进注意力 keys。
6. **1 步推理 + 近似 KV store**（`JOYOMNI_KVSTORE_APPROX[_1STEP]`）：唯一一步去噪直接写出 clean KV，
   省掉单独的 img-only `run_store` 前向。
7. **激进工作点**：默认 384×216（16:9，144 个图像 token）+ 1 步 + 30 fps 输出节奏。

## 当前状态（已验证）

- 官方服务跑在 **`http://127.0.0.1:8081/`**，默认即 30fps 突破档：
  `384×216`、`--num-inference-steps 1`、`--fps 30`；启动日志会打印
  `img=fp8 (40/40), txt=fp8 (40/40)`、`STATIC-TEXT cached txt KV ...`、
  `#####[GRAPH] captured whole-chunk graph ... (approx_kvstore=1)`。
- 新增文件：
  - `static_text.py`：静态文本 KV 构建（`build_static_text_kv`）与按步设置（`set_static_text_step`）。
  - `sweep.py`：一次加载 runtime，连续压测多组（分辨率/步数/提示词裁剪/KV 近似/静态文本）工作点。
  - `quality_eval.py`：同 seed 多配置画质+速度评估，导出逐帧 JPEG 并计算 PSNR / 平均绝对差 / 清晰度。
  - `fused_kernels.py` / `nvrtc_rt.py` / `test_fused_kernels.py`：NVRTC 内核与数值校验。
  - `bench.py`：单配置端到端流式基准；`quality_ab.py`：KV 近似 A/B。
- 对官方文件的必要侵入（全部由环境变量开关控制，默认值见下）：
  - `xvideo/models/dit/dit.py`：`MMDoubleStreamBlock` 的 `skip_text_stream` 分支支持追加 `_static_txt_kv`。
  - `xvideo/serving/graph_runner.py`：静态文本缓冲 + 1-step 近似开关 + 图内 capture 逻辑。
  - `xvideo/serving/joyomni_streaming.py`：会话级静态文本缓存 + `JOYOMNI_PROMPT_MAX_TOKENS` + 近似开关。
  - `deploy/joyomni_ops/joyomni_ops/__init__.py`：早已替换为兼容 shim（原件备份 `.orig`）。
- 运行时：ARM64 ComfyUI portable，PyTorch 2.16.0.dev+cu134，RTX Spark N1X（Blackwell sm_121，48 SM，
  102 GiB 统一内存），无 triton / flash_attn / sageattention。官方代码与论文在 `../joyai-research/`。

## 性能实测

### 阶段演进（624×360，2 步，8 帧/chunk，持续推帧）

| 阶段 | 配置 | dit_denoise | kv_store | vae_decode | chunk 周期 | 输出帧率 |
|---|---|---|---|---|---|---|
| 基线 | bf16 + Python shim | 1.605 s | 0.252 s | 0.746 s | ~1.9 s | ~4.2 fps |
| 原生算子 | + fused ATen bf16 | 1.384 s | 0.157 s | ~0.75 s | 1.668 s | 4.80 fps |
| + FP8 | cuBLASLt FP8（img+txt） | 1.376 s | 0.130 s | 0.658 s | 1.467 s | 5.45 fps |
| + CUDA Graph | 整 chunk 图重放 | ~1.25 s | 0.002 s | 0.658 s | 1.277 s | 6.26 fps |
| + 算子微调 + cuDNN | LN/RoPE/量化改写 | 1.199 s | 0.002 s | 0.52–0.74 s | 1.19–1.33 s | 6.4 fps |
| + NVRTC 融合内核 | `ln_mod` + `qk_norm_rope` + `rope` + `add_gate` | 1.088 s | 0.003 s | 0.54 s | 1.09–1.14 s | 7.1 fps |

### 突破档扫参（持续流式压测，`sweep.py`，24fps 推帧，稳态窗口）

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

### 画质 A/B（同 seed、同输入帧、8 chunk = 57 帧 JPEG）

- **静态文本**（384×216 / 2 步 / 精确 store，同一分辨率对照）：`r384_s2_st` vs `r384_s2`
  平均 28.28 dB、mean_abs 8.18、清晰度 0.92→0.88。视觉上主要变软一些，构图/颜色一致。
- **提示词裁剪**（把文本条件截到末尾 N token）：会丢掉 anchor frame 的视觉 token，
  `p64` 相对完整提示词再降 25.65 dB → **默认不裁剪**（`JOYOMNI_PROMPT_MAX_TOKENS=0`）；
  且开启静态文本后裁剪对速度几乎无收益（34.35 vs 34.14 fps）。
- **1 步 + 近似 store 相对 1 步精确 store**（384×216，完整提示词，静态文本）：`fast384_p0` vs `exact384_p0`
  平均 33.60 dB、mean_abs 3.88、最低 29.50 dB；肉眼 chunk 5–7 的帧干净、无明显爆点，但长时漂移风险仍高于精确 store。
- **静态 FP8 vs 动态 FP8**（同配置 57 帧）：42.08 dB、mean_abs 1.21、最低 39.54 dB，视觉等同。
- 总评：384×216 / 1 步 / 静态文本 / 近似 store 相比 624×360 / 2 步基线会明显更软、细节与几何保真下降，
  但换来 7.1 → 35.9 fps（约 5 倍）。需要更高画质时可用上表中 408×240 / 432×240（约 28–30 fps），
  或关掉近似/静态文本回到精确路径（见下）。

## 使用

运行时 Python：`C:/cuiarm/ComfyUI_windows_portable/python_embeded/python.exe`。

启动服务（双击 `启动JoyAI兼容层.bat`，或命令行；不要带系统代理）：

```
C:/cuiarm/ComfyUI_windows_portable/python_embeded/python.exe C:/Users/asus/WorkBuddy/2026-12-21-15-32-09/joyai-compat/run_joyai.py
```

默认：`http://127.0.0.1:8081/`，384×216（宽高须为 24 的倍数），1 步，输出节奏 30 fps，无 prompt enhancement。
额外参数会**追加**在默认参数之后，因此只传一个 flag 即可覆盖，例如切到 408×240 画质折中档：

```
.../python.exe .../joyai-compat/run_joyai.py --width 408 --height 240
```

要质量优先（2 步 + 精确 store + 完整文本，放弃近似），在启动前设置环境变量：

```
JOYOMNI_STATIC_TEXT=0 JOYOMNI_KVSTORE_APPROX=0 JOYOMNI_FP8_STATIC=0 .../python.exe .../run_joyai.py --width 480 --height 288 --num-inference-steps 2
```

环境变量开关（`run_joyai.py` 用 `setdefault`，外部传入优先）：

| 变量 | 默认 | 作用 |
|---|---|---|
| `JOYOMNI_STATIC_TEXT` | 1 | 1=静态文本 KV：每步只算一次 txt K/V 并跳过后续文本流（画质有损，约 −43% DiT） |
| `JOYOMNI_KVSTORE_APPROX` | 1 | 1=用最后一步去噪的 img K/V 近似 clean KV store，跳过独立 store 前向 |
| `JOYOMNI_KVSTORE_APPROX_1STEP` | 1 | 1=允许在 1 步推理时也启用上述近似（默认 0 时 1 步仍跑精确 store） |
| `JOYOMNI_FP8_STATIC` | 1 | 1=单次饱和 cast 取代逐层动态 amax 归约（42 dB vs 动态，+4–5%） |
| `JOYOMNI_PROMPT_MAX_TOKENS` | 0 | >0 时把文本条件截到末尾 N token（省一点算力但明显降质，默认关） |
| `JOYOMNI_NATIVE_OPS` | 1 | 原生 ATen 算子层 vs 纯 Python shim |
| `JOYOMNI_NVRTC_KERNELS` | 1 | NVRTC 手写融合内核（0 回退 ATen 链） |
| `JOYOMNI_NATIVE_FP8` | 1 | `Fp8Linear` 走 cuBLASLt `torch._scaled_mm` |
| `JOYOMNI_FP8_IMG` / `JOYOMNI_FP8_TXT` | 1 / 1 | 图像流 / 文本流 FP8 线性层 |
| `JOYOMNI_CUDA_GRAPH` | 1 | 整 chunk CUDA Graph 捕获重放 |
| `JOYOMNI_CUDNN_BENCHMARK` | 1 | VAE conv3d 的 cuDNN autotune |
| `JOYOMNI_LOW_VRAM` | 1 | 低显存加载策略 |
| `JOYOMNI_SKIP_LOAD_WARMUP` | 0 | 跳过加载期双方向 warmup（基准用） |

基准 / 画质工具：

```
# 单配置流式基准（生产者按 24fps 推帧，按结果送达时间戳统计真实帧率）
python bench.py --width 384 --height 216 --steps 1 --seconds 18 --push-fps 24
# 多配置连续压测（一次加载）
python sweep.py --configs '[{"name":"408","w":408,"h":240,"steps":1,"approx":1,"approx1":1,"seconds":8}]'
# 画质评估（同 seed，导出 qe_out/<name>/cXX_fY.jpg，并打印 PSNR/清晰度）
python quality_eval.py --configs '[{"name":"fast384","w":384,"h":216,"steps":1,"approx":1,"approx1":1,"static_text":1,"chunks":8}]'
```

## 已知限制与权衡

- 这不是无损加速：默认档同时用了 静态文本 KV、1 步推理、1 步近似 KV store、静态 FP8、384×216 低分辨率。
  画质明显软于 624×360 / 2 步；需要保真时按上表调高分辨率或关闭近似项。
- 30 fps 的达成前提是 384×216 + 上述近似；624×360 / 2 步精确路径在本机带宽下仍只有约 7 fps
  （FP8 权重 ~16 GB，多前向流式读取 + VAE 争抢；精确 2 步 30fps 在本机不可达）。
- 1 步近似 KV store 存入的是纯噪声输入算出的 K/V，长时（数十 chunk）漂移风险高于 2 步近似，建议关注实际场景效果。
- `torch._scaled_mm` 在 sm_121 上不支持 rowwise/per-channel 缩放，FP8 只能用 per-tensor 缩放；
  拒绝 blockwise（MXFP8/NVFP4）；SDPA 不支持 FP8，注意力仍是 bf16。
- 兼容层不提供权重，也不绕过模型语义；官方要求 Python 3.10 + CUDA 12.8 + Linux x86_64，
  这里通过兼容层解决算子、argparse 严格 `%`、uvloop、`torch.compile` 不可用。
- 最小可运行权重约 50 GB（DiT 32.5 GB + VAE 1.5 GB + MiMo-VL 约 15 GB）；Qwen prompt-enhancement 权重可省略。
- 远端备份仓库：`origin` 指向本机裸仓库 `../backup-joyai.git`；本地 git 历史可直接回滚到任意提交。
