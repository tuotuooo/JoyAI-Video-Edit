# JoyAI 本机兼容层（性能优化版）

目标：让 JoyAI-Video-Edit 官方 pipeline 在 Windows ARM64 + CUDA 13.4（无 Triton / 无 nvcc）
上跑起来，并尽量逼近本机硬件极限。
做法是保留官方仓库不动，通过注入层提供三样东西：原生 ATen 算子（替代编译版 `joyomni_ops` 与纯 Python shim）、
基于 cuBLASLt `torch._scaled_mm` 的 FP8 线性层、整 chunk CUDA Graph 重放。

## 当前状态（已验证）

- `native_ops.py`：原生算子层。把官方 `joyomni_ops` 的 `rmsnorm`、`fused_norm_scale_shift`、
  `fused_qk_norm_rope_3d_paired` 以及 `rope.py` 的 `apply_rotary_emb` 换成融合 ATen 内核
  （`F.layer_norm`/`F.rms_norm` + `addcmul` + 预分配旋转写出，去掉 `torch.stack`），
  并提供 `NativeFp8Linear`（cuBLASLt FP8，per-tensor 缩放，权重列主序）。
- `shim/joyomni_ops/__init__.py`：仍保留为兜底（`JOYOMNI_NATIVE_OPS=0` 时使用纯 PyTorch 版本）。
- `run_joyai.py`：以调优后的默认配置启动官方服务（`JOYOMNI_FP8_IMG/TXT=1`、`JOYOMNI_CUDA_GRAPH=1`、
  `JOYOMNI_NATIVE_OPS=1`、`JOYOMNI_NATIVE_FP8=1`、`JOYOMNI_CUDNN_BENCHMARK=1`），
  并兼容 Python 3.14 的 argparse 严格百分号检查、Windows 无 uvloop、`torch.compile` 不可用的问题。
- `bench.py`：端到端流式基准。生产者线程持续 `push_frame`，消费者 `wait_async_result` 按送达时间戳统计
  **真实送达帧率**，并打印每个 stage 的 profile。
- 运行时：ARM64 ComfyUI portable，PyTorch 2.16.0.dev+cu134，GPU 为 RTX Spark N1X（Blackwell sm_121，
  48 SM，102 GiB 统一内存），无 triton / flash_attn / sageattention。
- **JoyAI 官方服务运行在 `http://127.0.0.1:8081/`**，完整管线 warmup 通过。
- 官方代码与论文在 `../joyai-research/`。

## 性能实测（624×360，2 步推理，8 帧/chunk）

| 阶段 | 配置 | dit_denoise | kv_store | vae_decode | chunk 周期 | 输出帧率 |
|---|---|---|---|---|---|---|
| 基线 | bf16 + Python shim | 1.605 s | 0.252 s | 0.746 s | ~1.9 s | ~4.2 fps |
| 原生算子 | + fused ATen bf16 | 1.384 s | 0.157 s | ~0.75 s | 1.668 s | 4.80 fps |
| + FP8 | + cuBLASLt FP8（img+txt） | 1.376 s | 0.130 s | 0.658 s | 1.467 s | 5.45 fps |
| + CUDA Graph | 整 chunk 图重放 | ~1.25 s | 0.002 s | 0.658 s | 1.277 s | 6.26 fps |
| + 算子微调 | LN 调制/RoPE/量化改写 | 1.199 s | 0.002 s | 0.740 s | 1.188 s | 6.74 fps |
| **最终（持续流式压测）** | + cuDNN benchmark | 1.30 s | 0.002 s | 0.52 s | **1.24–1.33 s** | **6.4 fps** |

- 最终帧率来自 `bench.py` 的 20 chunk 稳态窗口（136 帧 / 21.15 s = 6.43 fps）；尾部 chunk 间隔 1.31–1.34 s ≈ 6.0 fps。
  持续压测下 VAE encode/decode/pseudo 与 DiT 争抢同一块 GPU，所以单看 DiT 的 0.93 s 偏乐观，1.25–1.33 s 才是可持续周期。
- 显存：GPU 占用从基线 53.5 GiB 降到 37.8 GiB（torch allocated 16.7 GiB），CUDA Graph 静态缓冲 1.19 GiB。
- 单 chunk 剖析（图捕获前）：elementwise 557.8 ms（10593 次调用）、GEMM 455.2 ms（897 次）、
  memcpy 52.5 ms、attention 45.6 ms、norm 42.5 ms —— 瓶颈是大量小 elementwise 内核的显存带宽，而不是 tensor core 算力。

### 进一步提速的杠杆（2026-12-21 晚实测/验证）

- `--num-inference-steps 1`：端到端实测 **9.5 fps**（chunk 周期 0.84–0.96 s，dit 0.93 s）；质量未做主观评估。
- `JOYOMNI_FP8_STATIC=1`（去掉每层动态量化归约）：A/B 6.42 vs 6.84 fps，无收益，默认关闭。
- 运行时可编译自定义 CUDA 内核：torch/lib 自带 `nvrtc64_130_0.dll`，`nvrtc_rt.py` 已验证可用
  compute_121 编译、通过 nvcuda 驱动 API 在 PyTorch 当前 stream 上启动，结果与 torch 位级一致。
  后续可把 `fused_qk_norm_rope_3d`、`fused_layernorm_modulate` 等 10 余个小内核融合成 1 个，预计再省 10–25% DiT 时间。
- `torch._scaled_mm` 在本机拒绝 blockwise（MXFP8/NVFP4）缩放；SDPA 不支持 FP8；官方已把 DiT stream 设为最高优先级。
- 基准方法注意：生产者需按真实采集节奏（`--push-fps 24`）推帧；无节流推帧会因 GIL 争用把结果送达时间戳打乱，虚高帧率。

### 为什么到不了 30 FPS

- 30 FPS × 8 帧/chunk → 每个 chunk 只有 0.267 s，其中 DiT 两步前向 + KV store 必须 ≤ 0.267 s，即单步 ≤ 0.13 s。
- DiT 16.26 B 参数，FP8 线性层权重约 16 GB，每步至少完整读一遍；0.13 s 读完就需要 ≥ 123 GB/s 的**有效**权重带宽，
  再加上 bf16 残留算子、KV cache 读写和激活，每步实际流量超过 40 GB，需要 > 300 GB/s，而本机实测有效内存带宽约 170 GB/s，
  bf16 GEMM 实测 70–81 TFLOPS、cuDNN SDPA 约 81 TFLOPS。
- 此外每个 chunk 还要付 VAE encode（~0.34 s）+ decode（~0.4–0.5 s）+ pseudo encode，和 DiT 共用同一块 GPU。
- 结论：30 FPS 在本机硬件上不可达（推理吞吐上限约 6–7 fps @ 624×360 / 2 步）；服务端 `--fps` 只是输出节奏与时间戳元数据，
  不改变模型吞吐。想再快只能降分辨率/步数，或换更小的模型。

## 使用

运行时 Python 在 `C:/cuiarm/ComfyUI_windows_portable/python_embeded/python.exe`。

体检：

```
C:/cuiarm/ComfyUI_windows_portable/python_embeded/python.exe C:/Users/asus/WorkBuddy/2026-12-21-15-32-09/joyai-compat/doctor.py
```

启动服务（双击 `启动JoyAI兼容层.bat`，或命令行；不要带系统代理）：

```
C:/cuiarm/ComfyUI_windows_portable/python_embeded/python.exe C:/Users/asus/WorkBuddy/2026-12-21-15-32-09/joyai-compat/run_joyai.py
```

默认监听 `http://127.0.0.1:8081/`，624×360（宽高均为 24 的倍数）、2 步推理、输出节奏 24 FPS、无 prompt enhancement。

流式基准：

```
JOYOMNI_CUDNN_BENCHMARK=1 C:/cuiarm/ComfyUI_windows_portable/python_embeded/python.exe \
  C:/Users/asus/WorkBuddy/2026-12-21-15-32-09/joyai-compat/bench.py --seconds 20 --warmup-chunks 3
```

环境变量开关（`run_joyai.py` 里用 `setdefault`，外部传入优先）：

| 变量 | 默认 | 作用 |
|---|---|---|
| `JOYOMNI_NATIVE_OPS` | 1 | 原生 ATen 算子层 vs 纯 Python shim |
| `JOYOMNI_NATIVE_FP8` | 1 | `Fp8Linear` 走 cuBLASLt `torch._scaled_mm` |
| `JOYOMNI_FP8_STATIC` | 0 | 1=跳过逐层动态量化/反量化缩放（实测无收益，默认关） |
| `JOYOMNI_FP8_IMG` / `JOYOMNI_FP8_TXT` | 1 / 1 | 图像流 / 文本流 FP8 线性层 |
| `JOYOMNI_CUDA_GRAPH` | 1 | 整 chunk CUDA Graph 捕获重放 |
| `JOYOMNI_CUDNN_BENCHMARK` | 1 | VAE conv3d 的 cuDNN autotune |
| `JOYOMNI_LOW_VRAM` | 1 | 低显存加载策略 |
| `JOYOMNI_SKIP_LOAD_WARMUP` | 0 | 跳过加载期双方向 warmup（基准用） |

权重下载（走 hf-mirror 进程级直连，不启用 Clash）与说明见上一版记录；权重已全部落地在
`../joyai-research/repo/deploy/deps/checkpoints/`。

## 已知限制

- 这不是 GGUF / ComfyUI 节点方案。官方维护者明确表示没有 GGUF，也没有官方 ComfyUI 集成。
- 兼容层绕过了编译版 `joyomni_ops`，但不会凭空提供权重；无 Triton，因此 `torch.compile` 被替换为恒等。
- 官方要求 Python 3.10 + CUDA 12.8 + Linux x86_64；这里改用 Windows ARM64 + Python 3.14 + CUDA 13.4，
  通过兼容层解决算子、argparse、uvloop 三处不兼容。
- `torch._scaled_mm` 在 sm_121 上不支持 rowwise/per-channel 缩放，FP8 只能用 per-tensor 缩放；
  SDPA 不支持 FP8 输入，所以注意力仍是 bf16。
- 最小可运行权重约 50 GB（DiT 32.5 GB + VAE 1.5 GB + MiMo-VL 约 15 GB）；Qwen prompt-enhancement 权重可省略。
