# JoyAI-Video-Edit 换装实现研究笔记

> 研究目标：搞清楚京东 JoyAI-Video-Edit 的"参考图换装"是怎么做到的，哪些思路能借鉴到本机 `tryon_service`。
> 范围：**只下载代码和论文**，不下载 131 GB 权重。代码来自 GitHub API，论文来自 arXiv/cspaper。
> 日期：2026-12-21

---

## 一、先给结论

| 问题 | 结论 |
|---|---|
| 权重能否下载学习 | 能，Apache-2.0，ModelScope 国内源约 131 GB，但纯学习用不上 |
| 能否移植到本机实时跑 | **不能**。预编译包全是 `linux_x86_64/cp310`；自定义算子要 nvcc 12.8 + CUTLASS 现场编译；官方只验证 B200 / 5090 |
| 换装效果的核心秘密 | 一半在模型（16B 自回归扩散 + 参考图 KV cache），**一半在提示词工程**（一份极其细致的 RV2V system prompt） |
| 能借鉴什么 | 提示词的"范围控制"思路、参考图"一次注入持续关注"的架构思路、流式一致性约束 |

---

## 二、JoyAI 换装的技术原理

### 2.1 整体架构（论文 + README）

JoyAI 是一个**实时指令引导的视频编辑系统**：输入实时摄像头流或上传视频 + 自然语言指令，逐帧因果编辑，不等待完整视频、不预定义长度、不回看未来帧。

三个核心组件：

1. **MLLM 条件编码器（MiMo-VL-7B）** —— 读懂用户的文字指令和参考图
2. **因果视频 VAE** —— 把视频帧编解码到 latent 空间
3. **16B 多模态扩散 Transformer（DiT）** —— 真正的生成器，做去噪生成

加速手段：自回归分布匹配蒸馏（DMD）、长时序优化、**有界 KV 状态推理**、面向部署的调度。官方数据：单张 B200 上 720×1280 达 30.19 FPS；RTX 5090 上 840×480 @ 24 FPS。

### 2.2 流式是怎么做到"边看边改"的（论文 §5）

- 视频流切成**连续的 8 帧 chunk**
- 每个 chunk：VAE 编码 → 少步 DiT 去噪（带当前条件 + 缓存历史）→ 立即 VAE 解码输出
- **不等待未来帧**，生成后把干净的 KV 状态缓存给后续 chunk
- KV cache 结构：保留第一个 chunk 作为 **global sink**，加上一个**滑动窗口**的最近 chunks —— 因此内存和单 chunk 计算量都是有界的，可以无限长流式

B200 上单 chunk 各阶段耗时：VAE 编码 22ms / DiT 去噪 185ms / VAE 解码 19ms / KV 构建 31ms / pseudo 编码 9ms，合计 266ms ≈ 30.1 FPS。

### 2.3 RV2V（参考图换装）的核心机制 —— 本次研究的重点

在 `deploy/xvideo/models/pipeline.py` 的 `_prefill_static_reference_kv_cache()` 里：

```python
# 参考图经 VAE 编码成 latent 后，预填充进一个固定的 KV cache 槽位
_KV_CACHE_ID_REF_IMAGE = -1   # 专用槽位 id

ref_img = reference_image_latents.to(model_device, transformer_dtype)
with model.cache_context("cond"):
    model(
        hidden_states=ref_img,
        timestep=zeros,
        encoder_hidden_states=prompt_embeds,
        kv_cache_mode="store",
        kv_cache_scope="cond",
        kv_cache_chunk_id=-1,                    # ← 固定槽位
        self_attn_input_mode=REF_IMAGE_CACHE,
        skip_text_stream=True,
    )
```

**关键点**：参考衣服图只编码一次，固化进 id=-1 的 KV cache 槽位。后续每个 chunk 生成时都持续关注这个槽位，所以"这件衣服"的特征贯穿整个视频流，不会因为逐帧生成而漂移或丢失。这是JoyAI 1.1 相比 1.0 大幅改进"参考图引导角色替换"的核心。

前端交互（`serve_joyomni_streaming.py`）：
- `reference_images.py` 提供参考图库 API，内置 hat / scarf / pink_tee / orange_glasses 等示例
- WebSocket 会话里 `reference_image_id` 或 base64 `ref_image` 传入参考图
- 有参考图时 `task_type` 自动判定为 `rv2v`，走专用的提示词增强分支

### 2.4 提示词工程 —— 最值得抄的部分

`deploy/xvideo/serving/pe.py` 里的 `RV2V_SYSTEM_PROMPT` / `RV2V_TEMPLATE` 是一份极细致的指令，规定了换装时模型**必须遵守的边界**。摘录核心规则：

- **总纲**：源视频提供动作、构图和场景；参考图只提供"要求的属性"。用户明确指令优先，但不能突破 edit-type 硬性规则。
- **服装类编辑**：
  - 只改指定的那一件；上衣未限定时连遮挡它的外套、披肩一起换
  - 保留范围外的衣服、鞋、配饰，**保留源人物身份和身体比例**
  - 用参考图的剪裁/形状/颜色/材质/图案替换，明确写"the reference image"
  - 新衣服要自然贴合、显瘦，但保留参考衣服的宽松或修身版型
  - 袖长、裤脚宽度要靠服装结构描述，不要靠叠加图层
  - 颜色用用户指定的，否则用参考图实际颜色；"杏色"必须写成 "white"
- **保留 clause**：结尾必须加一句保留未编辑属性的简短说明（含未编辑时的背景）
- **视频一致性**：从第一帧就应用编辑；跟随每帧动作和人物位置，绝不冻结姿态或复制参考图站姿；保持跟踪、遮挡、衣物形变、自然叠放接触、阴影反射；不因为没有显示就编造身体或衣服细节

**这一半才是"换装效果像不像"的关键**——它把一个笼统的"换成这件衣服"，翻译成几十条精确的生成约束。

---

## 三、能借鉴到本机 tryon_service 什么

### 立刻可用（不依赖大模型）

1. **提示词结构移植**：我们现在的服装选择只是"选一张 PNG 贴图"。可以升级为"参考图 + 结构化文字指令"的表达方式，把上面那套范围控制规则（只改指定件、保留身份/比例/其他衣物、随动作形变）写进我们的处理逻辑说明和未来的 AI 接口 prompt 里。
2. **"一次注入、持续关注"的架构思路**：JoyAI 用固定 KV 槽位让参考特征贯穿全流。我们虽然不能用它的 KV cache，但可以在换装时**缓存服装特征图**，逐帧复用而不是每帧重新加载，既提速又保持一致性。
3. **流式一致性约束清单**：把"不冻结姿态、保留动作、保留遮挡关系"这些约束，作为换装效果的验收标准。

### 借鉴不了（必须放弃）

- 16B DiT 的生成能力、FP8 GEMM / 融合算子、CUDA graph、SageAttention/flash-attn-4 编译栈 —— 全部依赖 Linux x86_64 + CUDA 12.8，本机 aarch64 无路径。
- 131 GB 权重的离线推理即便在 ARM 板上也要 9.4 分钟/81 帧，与实时无关。

---

## 四、下载清单（本地路径）

```
joyai-research/
├── JoyAI换装实现研究笔记.md          ← 本文件
├── tree.json                          ← 仓库完整文件树
├── joyai-paper-cspaper.pdf            ← 论文 PDF（13.4 MB，arXiv 2605.04128）
├── code/                              ← 研究用核心代码（扁平命名，纯文本）
│   ├── README.md / DEPLOYMENT.md
│   ├── deploy__xvideo__config.py
│   ├── deploy__xvideo__models__pipeline.py       ← 参考图 KV cache 机制
│   ├── deploy__xvideo__serving__pe.py            ← RV2V 提示词工程（重点）
│   ├── deploy__xvideo__serving__reference_images.py
│   └── serve_joyomni_streaming.py                ← WebSocket 换装会话主流程
└── repo/                              ← 全量代码/文档（保持原目录结构，纯文本，无权重）
```

代码里**没有任何模型权重**——JoyAI 的权重全部在 HuggingFace / ModelScope 仓库，需要单独 `hf download`。

---

## 五、下一步建议

如果目标是"在本机做出更接近 JoyAI 的换装效果"，现实路径有两条：

1. **轻量升级（本机可做）**：把上面第 2.4 节的范围控制规则，落实到本地换装的处理逻辑和 UI 说明里；把服装做成本地"参考图库"，选图即应用。这是当前架构能承载的。
2. **生成式升级（需另配机器）**：等有一台 Ubuntu + RTX 4090/5090 时，直接用 JoyAI 官方部署（本机研究的代码和权重可以直接搬过去），或用 FASHN/FitDiT 这类轻量虚拟试衣模型。

本机这条路的上限，取决于"ARM64 Windows 能否装上 CUDA 版 PyTorch"——这一步尚未验证，也是生成式升级的命门。
