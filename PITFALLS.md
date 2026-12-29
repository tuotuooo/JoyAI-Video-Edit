# 踩坑记录与规避方法

按「现象 → 根因 → 处置」整理，便于复用与避免重复试错。详细的 45+ 轮 A/B 数据见 `joyai-compat/README.md`。

## 画质类

| 坑 | 根因 | 处置 |
|---|---|---|
| 局部角色替换出现双影/虚影 | 输入/输出像素差 + 人脸先验生成的软掩膜没盖实头发、眼镜框、脸颊，原五官透出 | 关闭局部合成 `JOYOMNI_LOCAL_COMP=0`，全帧 DiT 输出，无拼接缝 |
| 全局 USM / 分块增益 / CAS 出现白描边光晕 | 无界锐化过冲 | 全部关闭；改用严格限幅 USM（全局 0.60/±3.5 灰阶，人脸 ROI 1.5/±6.5），数学上杜绝光晕 |
| 836×456 以上生成分辨率角色崩坏（眼镜消失、额头发白、身份漂移） | 超出训练分布 | 锁定 624×360 生成 + 2× bicubic 到 1248×720 |
| q100 4:4:4 JPEG 出现绿/紫边 | 色度子采样与高量化组合的色边 | 保持 4:2:0，静态升级用 q98 |
| 上行 JPEG q95→q98 对输出逐位无差异 | 2 步 DiT 抹平微小输入量化差 | 不折腾上行质量；离线收益改从后处理精度取：`JOYOMNI_OFFLINE_HQ=2` + 加强限幅（A/B 累计 lap_var +17.8%、人脸 +21.4%、flat_noise ≈ 不变、零过冲） |
| Lanczos4 上采样 / 背景高频引导注入反而变糊或有斑块 | Lanczos 负瓣被局部极值 clamp 削平；背景引导受人物/光照差异门控误伤 | 否决，维持 fp32 bicubic + 纯限幅细节后处理 |
| CLAHE 局部对比度拉爆 flat_noise（0.164→0.276+） | 分块直方图均衡放大天花板斑驳与平坦噪点、改动肤色光照 | 否决；改用平滑增益的切块自适应限幅 `JOYOMNI_TILE_ADAPT=1` |
| 时域多帧高频融合反而抹掉细节（lap 42.8→37.4） | 帧间平均与局部极值 clamp 叠加削平高频 | 否决，与多噪声潜变量平均结论一致 |
| 多噪声潜变量平均（N=2/4/8）五官糊、仅 22–24 dB | 平均抹掉高频 | 否决；静态改走缓存后 fp32 bicubic + 限幅细节 |
| 静态文本 KV 用零阶缓存后编辑指令失效 | 纯 prompt-only 缓存未含真实文本 KV | `JOYOMNI_STATIC_TEXT_MODE=first`，chunk0 抓一次真实 txt K/V 后冻结 |
| 3 步推理 / 近似 KV store / FP8 / 1 步 | 走离 2 步 SA-DMD 蒸馏分布或降精度 | 全部否决；sm_121 也不支持 rowwise/blockwise FP8 |
| 参考图裁成头肩或放大图 | 身份略近但细节更糊 | 否决，维持原参考图 |
| 浏览器实际只收到 q60 | 前端 `Q_TIERS=[20,40,60]` 硬限，覆盖了 `--output-quality` | 改为 `60,85,95`；上行 q0.95 |

## 性能与调度类

| 坑 | 根因 | 处置 |
|---|---|---|
| nvJPEG 路径每隔 chunk 约 0.5 s 纯 stall | 全设备 `torch.cuda.synchronize()` 强制等待并发 DiT | 改为当前流同步，jpeg 0.52 s → 0.06–0.08 s |
| 专用高优先级 DiT 流饿死 VAE/JPEG | 流优先级 -1 造成周期性同步停顿 | `JOYOMNI_STREAM_PRIORITY=0` 等优先级（逐位无损，稳态 +2%） |
| cuDNN `benchmark_limit=0` 启动慢 4+ 分钟仅约 3% 收益 | 穷举 conv3d 算法 | 默认保留 cap=10 |
| `CUBLASLT_WORKSPACE_SIZE=256MiB` 反而略慢 | workspace 争抢 | 不设置 |
| GPU 3D 引擎长期 95–98% | Windows 把 WDDM 下的 CUDA 计算计入 3D，Spark N1X 无独立 Compute 引擎计数 | 属正常算力满载，非图形渲染；加显存无法提帧率 |
| 跨进程 A/B 同配置仍有约 23 dB 差异 | cuDNN/线程调度非确定性 | 逐位一致性改在内核级用 `torch.equal` 验证 |
| 实时画面面部比离线 MP4 更清晰 | 前端 `sourceDetectionModes={camera:"near", file:"off"}` 且服务端对 file 输入把默认 `near` 降为 `off`，导致 `session.face_prior` 恒为 `None`，`_apply_bounded_sharpness` 跳过人脸 ROI（1.30–2.80×、±7.5/255），离线只剩全局 0.60–1.40×；同时 static-HIFI 路径也跳过了 bounded USM | 离线 file 会话增加非门禁的 YuNet 面部 ROI 追踪（每 4 帧，不拦截/不延迟编辑），门禁开启时也持续更新 `face_prior`；static-HIFI 同样应用 Y-only 限幅 USM 并传入 `face_prior` |

## Windows / 部署类

| 坑 | 根因 | 处置 |
|---|---|---|
| 导入视频编辑后报 `Recording is not enabled (--record-dir is unset)` | 启动未传 `--record-dir` | 默认加 `--record-dir joyai-compat/recordings`、`libx264`、16 Mbps |
| torch.compile / uvloop 在 ARM64 Windows 不可用 | 无 Triton wheel、无 uvloop wheel | `torch.compile` monkeypatch 为恒等；uvicorn 强制 `loop="asyncio"` |
| PyInstaller 打包报 `Icon input file ... not found` | `--icon` 相对路径按 spec 所在目录解析 | 传绝对 ICO 路径；用 `win_arm64` bootloader |
| 启动器报 `[WinError 87] 参数错误` | 误把 `CREATE_NEW_CONSOLE(0x10)` 当作 `CREATE_NO_WINDOW(0x08000000)`，与 `DETACHED_PROCESS` 互斥 | 正确 flags = `0x00000008 | 0x00000200 | 0x08000000` |
| 多轮重启出现 8081 端口冲突 / 旧后台任务 failed | 旧进程仍监听 8081 | 启动前按 netstat 找到 PID 并 `taskkill //PID <pid> //F`；任务通知多为旧残留，以 `/health` 为准 |
| 本地代理导致镜像或 localhost 请求 502 | 系统代理拦截 | 命令前加 `env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy`；权重走 `hf-mirror.com` |
| 桌面 exe 启动的服务在自动化任务结束后被清理 | 后台任务进程树回收 | 由用户双击桌面图标启动最稳定；或保持启动它的 shell 存活 |
| 换机/换目录后桌面 exe 找不到项目和 Python | `launcher.py` 默认路径写死在本机 | 在 exe 同目录放 `joyai.env` 写 `JOYAI_PROJECT_ROOT` / `JOYAI_PYTHON`，启动器会自动发现，无需重打包 |
| 照 `run_server.sh` 部署结果和本档完全不同 | 上游脚本默认 840×480 + FP8 + Qwen PE | 唯一入口是 `joyai-compat/run_joyai.py`；见 `DEPLOY.md` |
| 在 x86 空白机器上 `pip install -r requirements.txt` 失败 | torch/av/numpy 等 win_arm64 wheel 不在 PyPI | 使用 ComfyUI Windows ARM64 portable 的 `python_embeded` 环境 |

## 回退总表

- 切块自适应：`JOYOMNI_TILE_ADAPT=0`
- 面部增强：`JOYOMNI_BOUNDED_SHARP=0 JOYOMNI_FACE_SHARP=0`
- 亮度优先增强：`JOYOMNI_LUMA_ONLY_SHARP=0`（回到 RGB 空间增强）或 `JOYOMNI_LUMA_STRONG=0`（温和 Y-only）
- 静态高保真：`JOYOMNI_STATIC_HIFI=0`
- 帧缓存：`JOYOMNI_PROFILE=recompute`（或 `JOYOMNI_FRAME_CACHE=0`）
- 无损调度：`JOYOMNI_DIRECT_COMMIT=0 JOYOMNI_SKIP_STORE_TAIL=0 JOYOMNI_STREAM_PRIORITY=-1`
- 画质主档：所有 FP8 / CAS / USM / LOCAL_COMP / KVSTORE_APPROX 开关默认均为 `0`
