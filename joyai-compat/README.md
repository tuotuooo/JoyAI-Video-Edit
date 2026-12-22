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
7. **画质优先工作点**：默认 288×168（旧 384×216 面积的 56%）+ 2 步 + 精确 store + first 捕获静态文本，
   输出节奏 30 fps（实测吞吐约 27 fps，前端队列自适应播放）。

## 当前状态（已验证）

- 官方服务跑在 **`http://127.0.0.1:8081/`**，默认即画质优先档：
  `288×168`、`--num-inference-steps 2`、`--fps 30`、`JOYOMNI_STATIC_TEXT_MODE=first`、
  `JOYOMNI_KVSTORE_APPROX=0`；启动日志会打印
  `img=fp8 (40/40), txt=fp8 (40/40)`、`STATIC-TEXT cached txt KV ...`（chunk 0 结束后还有
  `STATIC-TEXT captured real txt KV from chunk0`）、`#####[GRAPH] captured whole-chunk graph ... (approx_kvstore=0)`。
- 新增文件：
  - `static_text.py`：静态文本 KV 构建（`build_static_text_kv`）、按步设置（`set_static_text_step`）与
    chunk 0 真实 K/V 捕获（`reset_txt_capture` / `collect_txt_capture`，`JOYOMNI_STATIC_TEXT_MODE=first`）。
  - `sweep.py`：一次加载 runtime，连续压测多组（分辨率/步数/提示词裁剪/KV 近似/静态文本模式）工作点；
    `SWEEP_PUSH_FPS=60` 时输入饱和，测得的是会话吞吐上限。
  - `quality_eval.py`：同 seed 多配置画质+速度评估，导出逐帧 JPEG 并计算 PSNR / 平均绝对差 / 清晰度；
    支持 `--ref-ip` / `--source-ip` / `--prompt` 还原真实 RV2V 编辑场景（参考图 + 平移缩放源视频）。
  - `fused_kernels.py` / `nvrtc_rt.py` / `test_fused_kernels.py`：NVRTC 内核与数值校验。
  - `bench_vae.py`：VAE encode/decode/pseudo 的 eager vs CUDA Graph 微基准（数值一致，单次 −20~40%，
    但当前瓶颈在 DiT 总 GPU 功，未接入生产）。
  - `bench.py`：单配置端到端流式基准；`quality_ab.py`：KV 近似 A/B。
- 对官方文件的必要侵入（全部由环境变量开关控制，默认值见下）：
  - `xvideo/models/dit/dit.py`：`MMDoubleStreamBlock` 的 `skip_text_stream` 分支支持追加 `_static_txt_kv`；
    动态文本路径按需记录每层 txt K/V（`_txt_kv_capture`）。
  - `xvideo/serving/graph_runner.py`：静态文本缓冲 + 1-step 近似开关 + 图内 capture 逻辑。
  - `xvideo/serving/joyomni_streaming.py`：会话级静态文本缓存 + chunk 0 真实 txt K/V 捕获 +
    `JOYOMNI_PROMPT_MAX_TOKENS` + 近似开关。
  - `deploy/joyomni_ops/joyomni_ops/__init__.py`：早已替换为兼容 shim（原件备份 `.orig`）。
- 运行时：ARM64 ComfyUI portable，PyTorch 2.16.0.dev+cu134，RTX Spark N1X（Blackwell sm_121，48 SM，
  102 GiB 统一内存），无 triton / flash_attn / sageattention。官方代码与论文在 `../joyai-research/`。

## 性能实测

### 画质优先档扫参（当前默认，RV2V 带参考图 `032fa073…`，`SWEEP_PUSH_FPS=60` 输入饱和 → 会话吞吐上限）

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

## 使用

运行时 Python：`C:/cuiarm/ComfyUI_windows_portable/python_embeded/python.exe`。

启动服务（双击 `启动JoyAI兼容层.bat`，或命令行；不要带系统代理）：

```
C:/cuiarm/ComfyUI_windows_portable/python_embeded/python.exe C:/Users/asus/WorkBuddy/2026-12-21-15-32-09/joyai-compat/run_joyai.py
```

默认：`http://127.0.0.1:8081/`，**288×168**（宽高须为 24 的倍数），**2 步**，精确 KV store，
`JOYOMNI_STATIC_TEXT_MODE=first`，输出节奏 30 fps，无 prompt enhancement。
额外参数会**追加**在默认参数之后，因此只传一个 flag 即可覆盖：

```
# 更接近 30fps 的档（288x168 不变，2 步 + 近似 store → 约 33 fps，画质下降）
JOYOMNI_KVSTORE_APPROX=1 .../python.exe .../joyai-compat/run_joyai.py
# 只想改分辨率（例如 336x192：约 22 fps；240x144 约 31 fps 但画质明显变差）
.../python.exe .../joyai-compat/run_joyai.py --width 240 --height 144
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
python bench.py --width 288 --height 168 --steps 2 --seconds 18 --push-fps 24
# 多配置连续压测（一次加载；SWEEP_PUSH_FPS=60 时输入饱和，测会话吞吐上限）
SWEEP_PUSH_FPS=60 python sweep.py --configs '[{"name":"288_s2_exact","w":288,"h":168,"steps":2,"approx":0,"approx1":0,"static_text":1,"static_mode":"first","seconds":8}]' --ref-ip 032fa073-cff1-4f80-8871-2638d24e01d5
# 画质评估（同 seed，导出 qe6/<name>/cXX_fY.jpg，并打印 PSNR/清晰度；--ref-ip/--source-ip/--prompt 还原真实 RV2V）
python quality_eval.py --out qe6 --ref-ip 032fa073-cff1-4f80-8871-2638d24e01d5 --source-ip 0d0ce291-a7e3-4a13-9849-7dc8f179008b --prompt "将我替换为参考图片中的角色。" --configs '[{"name":"gold288_s4_dyn","w":288,"h":168,"steps":4,"approx":0,"approx1":0,"static_text":0,"static_mode":"zero","chunks":9}]'
# VAE CUDA Graph 微基准
python bench_vae.py
```

## 已知限制与权衡

- 默认档仍有损：288×168 + 2 步 + 精确 store + `first` 静态文本 + 静态 FP8。`first` 冻结的是 chunk 0 的真实 txt K/V，
  省掉每步的文本流前向（约 −45% DiT），长视频里 txt 不再随画面自适应；`zero` 则完全不可用。
- **30 fps 节奏 ≠ 30 fps 吞吐**：288×168 下 2 步精确每 chunk 要做 3 次 DiT 前向（2 去噪 + 1 store），
  本机总 GPU 功约 0.30 s → 上限约 27 fps；要 ≥30 fps 得少一次前向（近似 store 或 1 步），都会明显降质。
  实测 2 步精确 30 fps 在 288×168 不可达；240×144 能到 31 fps 但画质/构图稳定性变差（见上表）。
- 624×360 / 2 步精确路径在本机仍只有约 7 fps（FP8 权重流式读取 + VAE 争抢）。
- 极小分辨率（≤240×144）下模型构图会漂移（镜头持续推近或停在衣袍上不跟脸），不建议低于 288×168 当默认。
- 之前 1 步近似 KV store 存入的是纯噪声输入算出的 K/V，长时漂移明显，已从默认档移除。
- 1 步近似 KV store 存入的是纯噪声输入算出的 K/V，长时（数十 chunk）漂移风险高于 2 步近似，建议关注实际场景效果。
- `torch._scaled_mm` 在 sm_121 上不支持 rowwise/per-channel 缩放，FP8 只能用 per-tensor 缩放；
  拒绝 blockwise（MXFP8/NVFP4）；SDPA 不支持 FP8，注意力仍是 bf16。
- 兼容层不提供权重，也不绕过模型语义；官方要求 Python 3.10 + CUDA 12.8 + Linux x86_64，
  这里通过兼容层解决算子、argparse 严格 `%`、uvloop、`torch.compile` 不可用。
- 最小可运行权重约 50 GB（DiT 32.5 GB + VAE 1.5 GB + MiMo-VL 约 15 GB）；Qwen prompt-enhancement 权重可省略。
- 远端备份仓库：`origin` 指向本机裸仓库 `../backup-joyai.git`；本地 git 历史可直接回滚到任意提交。
