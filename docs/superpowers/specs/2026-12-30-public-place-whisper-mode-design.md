# VIM2 公共场所模式（Whisper Mode）音频前端设计

日期：2026-12-30
分支：`master`
状态：设计已确认，待审阅后进入实现计划

---

## 1. 背景与目标

在办公室、咖啡馆、会议室等公共场所使用 VIM2 语音输入时，用户常需要凑近麦克风轻声或气声口述，同时面临两类干扰：
1. **环境背景杂音**：空调、键盘敲击、器皿碰撞、人群底噪等平稳与非平稳噪声；
2. **旁人比本人更响的说话声**：周围有人正常音量或大声讲话，响度高于用户的轻声/气声。

在当前的默认链路中，未处理过的原始 16kHz PCM 直接进入 Pass-1（Silero VAD + Zipformer 实时预览）和 Pass-2（CPU `Qwen3-ASR 0.6B INT8` / GPU `Fun-ASR-Nano 2512`）。轻声/气声容易被当成静音漏检或吞掉尾音，而更响的旁人声音与环境杂音却更容易触发 VAD 并被误识别成最终文本。

本设计的目标是新增一个**零配置、一键开启的「公共场所模式（Whisper mode）」**：
- **同时覆盖 CPU 与 GPU 模式**：复用统一两阶段管线的单一音频前端，两种模式共享同一套降噪与响度过滤能力；
- **轻声/气声优先，响亮声屏蔽**：压制背景杂音与超过轻声上限的响亮干扰声，并将轻声/气声平滑抬升到 ASR 最佳响度区间；
- **普通模式零回归**：通过系统托盘菜单由人工显式开关；关闭时完全直通原始音频，不影响安静环境下的正常音量输入；
- **明确边界**：首版坚持零配置、不引入声纹录入流程；若未来在“旁人与本人完全重叠且音量接近”场景下仍需进一步分离，可在同一前端管线后平滑叠加段级声纹校验。

---

## 2. 总体架构与数据流

VIM2 的 CPU 与 GPU 模式已统一运行在 [VoiceSession](../../../app/vim2/session.py) 的两阶段流式管线上。为避免在 PortAudio 实时音频回调中执行 ONNX 推理引起录音丢帧，本设计将音频预处理放在 **Pass-1 消费入口**，通过 1:1 帧对齐的线程安全缓冲同时供给 Pass-1 与 Pass-2：

```text
麦克风 (16kHz mono float32)
   │
   ▼
AudioRecorder（PortAudio 回调仅做最小锁拷贝，零推理开销）
   │  增量读取 raw frames [pass1_cursor, end_frame)
   ▼
VoiceSession 两阶段消费入口（_step_two_pass_preview / _stop_two_pass）
   │
   ├─► 普通模式（public_place_mode = False）
   │       └─ 原样直通，Pass-1 / Pass-2 直接读 AudioRecorder（零开销、零回归）
   │
   └─► 公共场所模式（public_place_mode = True）
           ├─► PublicPlaceAudioProcessor.process(raw_chunk)   [严格 1:1 帧长]
           │       1. 去直流 + 100Hz 高通滤波（IIR Biquad）
           │       2. 反向响度门控（Loud-Voice Ceiling Gate，在增益前测原始响度）
           │       3. 轻度前置增益 + GTCRN 在线神经降噪（sherpa-onnx，缺模型自动降级 DSP）
           │       4. 轻声自适应增益（Whisper AGC）+ 软限幅 [-0.95, 0.95]
           │
           ├─► ProcessedAudioBuffer（线程安全，支持 read_range & release_before）
           │       └─► Pass-2 Worker（CPU Qwen3-ASR / GPU Fun-ASR-Nano）及失败重试
           │
           └─► Pass-1（StreamingPreviewEngine：Silero VAD 阈值放宽至 0.15 + Zipformer）
                   └─► UtteranceSegmenter（输出闭合 SegmentSpan）
```

### 架构不变量
1. **严格 1:1 帧对齐**：`PublicPlaceAudioProcessor.process(chunk)` 输出的采样点数必须与输入完全一致（`len(out) == len(in)`），确保 `SegmentSpan` 的 `[start_frame, end_frame)` 在 `ProcessedAudioBuffer`、`AudioRecorder` 与 `SegmentStateStore` 之间完全一致。
2. **内存有界**：`ProcessedAudioBuffer` 响应 `safe_release_frame` 调用 `release_before(frame_index)` 丢弃已定稿片段前的音频块，长录音 RAM 占用与普通模式一致。
3. **非两阶段兜底路径**：若会话回退到非两阶段整段路径，同样在送入识别前复用 `PublicPlaceAudioProcessor` 离线处理整段样本，保证行为一致。

---

## 3. 核心音频前端设计（`app/vim2/audio_frontend.py`）

新增独立模块 `app/vim2/audio_frontend.py`，包含三个职责单一的组件：
- `PublicPlaceConfig`：不可变配置数据类，集中定义四级处理参数与默认值；
- `PublicPlaceAudioProcessor`：有状态的 16kHz 流式音频处理器；
- `ProcessedAudioBuffer`：线程安全的 1:1 帧对齐分段缓冲（提供 `append`、`read_range`、`release_before`、`reset`）。

### 3.1 四级信号处理链

所有处理均在 `16,000 Hz` 单声道 `float32` 上完成，每级维护跨块连续状态，避免 64ms/150ms 分块边界产生爆音或相位跳变。

#### 第 1 级：去直流 + 100Hz 二阶高通滤波（IIR Biquad）
- **目的**：消除凑近麦克风轻声说话时的低频喷麦、桌面振动及空调低频嗡鸣。
- **实现**：纯 NumPy 二阶 Butterworth 高通滤波器（截止频率 `100 Hz`，Direct Form II Transposed，保存 `z1, z2` 状态跨块延续）。

#### 第 2 级：反向响度门控（Loud-Voice Ceiling Gate）
- **放置顺序**：**必须在降噪与轻声 AGC 之前**，基于第 1 级高通后的原始信号能量做判断，避免轻声放大后与旁人大声混淆。
- **帧级检测**：按 `20 ms`（320 采样点）子帧计算短时 RMS，并维护平滑包络：
  - 当帧 RMS 超过 `loud_rms_threshold`（初始默认值 `0.045`，约 `-27 dBFS`，将在实现阶段使用本地真实轻声样本实测校准）时，判定为**响亮干扰声**；
  - 门控增益状态机采用：
    - **Attack**：`5 ms`（快速压制突发大声）；
    - **Hold**：`120 ms`（防止旁人语流音节间隙反复“抽吸”放行）；
    - **Release**：`80 ms`（干扰结束后平滑恢复轻声拾取）；
    - **衰减深度**：`loud_attenuation_gain = 0.015`（约 `-36 dB`，将旁人大声压至远低于 VAD 门限，且无硬切零造成的点击噪声）。
- **统计记录**：累加被门控压制的帧数与总帧数，供结束录音时输出诊断日志。

#### 第 3 级：轻度前置增益 + GTCRN 在线神经降噪
- **目的**：压制公共场所平稳与非平稳杂音（人群、键盘、空调、街道），同时保留轻声/气声中的高频清辅音（s/sh/x/f/h）。
- **模型**：`.models/gtcrn_simple.onnx`（`sherpa-onnx` 官方 GTCRN 模型，约 523 KB），通过已安装的 `sherpa_onnx.OnlineSpeechDenoiser`（单线程 CPU，`provider="cpu"`）加载。
- **气声防过度压制保护**：
  1. 进入 GTCRN 前对通过第 2 级的信号施加温和前置增益（如 `pre_denoise_gain = 2.5`，软限幅在 `[-0.95, 0.95]`），避免极微弱气声在神经网络内部被当成静音底噪吞掉；
  2. 降噪输出与前置信号按干湿比混合（默认 `denoise_wet_mix = 0.85`），在强压底噪的同时保留少量原始高频气声纹理；
  3. 严格保持帧数一致：内部维护不足一帧的尾部状态或按 `OnlineSpeechDenoiser.frame_shift_in_samples` 对齐输出，确保任意长度块返回等长样本。
- **降级策略**：若 `.models/gtcrn_simple.onnx` 不存在或初始化抛异常，自动切换为 `dsp_fallback` 模式（跳过 GTCRN 推理，直接进入第 4 级），记录一条 `WARNING` 日志，绝不中断录音。

#### 第 4 级：轻声优先自适应增益（Whisper AGC）+ 软限幅
- **目的**：将经过降噪的微弱轻声/气声抬升到 Qwen3-ASR 和 Fun-ASR-Nano 最敏感的响度带，同时不把纯静音底噪拉高。
- **机制**：
  - 仅在帧 RMS 高于静音底噪门限 `agc_noise_floor_rms`（初始默认值 `0.0012`）且未处于响亮门控压制态时，计算目标增益 `target_gain = clip(target_rms / rms, 1.0, max_agc_gain)`，其中 `target_rms = 0.06`、`max_agc_gain = 8.0`；
  - 静音帧平滑衰减回 `1.0` 倍增益，避免无声期底噪抬头；
  - 增益包络使用平滑 Attack（`30 ms`）/ Release（`200 ms`）；
  - 最终输出经 `np.nan_to_num` 清洗并通过平滑软限幅 `tanh` 限制在 `[-0.95, 0.95]`。

### 3.2 Pass-1 VAD 协同适配（[streaming_preview.py](../../../app/vim2/streaming_preview.py)）
- [StreamingPreviewEngine](../../../app/vim2/streaming_preview.py:19) 支持按模式切换 Silero VAD 阈值：
  - 普通模式：`threshold = 0.25`（保持现状）；
  - 公共场所模式：`threshold = 0.15`（更灵敏地捕获轻声起音与气声尾音）。
- 由于响亮干扰声在第 2 级已被压至 `-36 dB` 附近，降低 VAD 阈值不会导致旁人大声误触发分段。
- 为避免频繁重建 ONNX 会话，可在 `StreamingPreviewEngine` 中按需缓存或重建对应阈值的 `VoiceActivityDetector`（仅在用户切换公共场所模式时触发一次，耗时极短）。

---

## 4. 配置、模型路径与托盘交互

### 4.1 配置持久化（[config.py](../../../app/vim2/config.py)）
- [Settings](../../../app/vim2/config.py:39) 新增字段：`public_place_mode: bool = False`。
- [SettingsRepository.load](../../../app/vim2/config.py:59) 校验 `public_place_mode` 必须为布尔值，缺失时默认为 `False`（向后兼容旧配置文件）。
- [SettingsRepository](../../../app/vim2/config.py:53) 新增 `save_public_place_mode(enabled: bool) -> None`，复用 `_update_settings` 原子写入。

### 4.2 模型路径管理（[paths.py](../../../app/vim2/paths.py)）
- [AppPaths](../../../app/vim2/paths.py) 新增属性 `denoiser_model_path -> Path`，指向 `.models/gtcrn_simple.onnx`。
- [PreflightChecker](../../../app/vim2/preflight.py) **不将** `gtcrn_simple.onnx` 列为启动阻塞项，确保未下载该文件的用户仍可正常启动并使用纯 DSP 降级版公共场所模式。
- 同步更新 [INSTALLATION.md](../../../INSTALLATION.md) 说明该可选模型文件的放置位置与来源。

### 4.3 托盘菜单与状态反馈（[ui.py](../../../app/vim2/ui.py) & [controller.py](../../../app/vim2/controller.py)）
- **托盘菜单**：在右键菜单「文字润色」下方、「打开热词文件」上方新增可勾选操作：
  - 文案：`公共场所模式（轻声优先）`（`QAction`，`setCheckable(True)`）。
  - 仅在 `AppState.READY` 时启用；录音、转写、加载或切换模型期间置灰，与现有模型/润色切换的状态守卫保持一致。
- **控制器联动**：[AppController](../../../app/vim2/controller.py:92) 新增 `set_public_place_mode(enabled: bool)`：
  1. 校验当前处于 `READY` 且非关闭中；
  2. 更新内存 `Settings` 并调用 `settings_repository.save_public_place_mode(enabled)`；
  3. 通知 `VoiceSession` 与 `StreamingPreviewEngine` 切换公共场所模式状态；
  4. 刷新托盘勾选状态与 Tooltip，并在悬浮条展示约 1 秒短暂反馈（`已开启公共场所模式` / `已关闭公共场所模式`）。
- **防遗忘提示**：
  - 录音悬浮条（[VoiceOverlay](../../../app/vim2/ui.py:130)）：开启公共场所模式录音时，状态文案显示 **`轻声录音`**（普通模式保持 **`正在录音`**）；
  - 托盘 Tooltip：开启时在状态文本后追加 `（公共场所模式）`，如 `VIM2 - Ready（公共场所模式）`。

---

## 5. 错误处理、会话隔离与可观测性

1. **会话重置**：每次 `VoiceSession.start()` 与 `cancel()` 时调用 `processor.reset()` 与 `processed_buffer.reset()`，清除滤波器、门控包络、AGC 状态与 GTCRN 流式内部状态，确保各次录音完全隔离。
2. **全段响亮静音兜底**：若用户误在开启公共场所模式时全程大声说话或环境持续爆发强噪声，所有帧被响亮门控压制后 VAD 不触发，停录时平稳结束并返回空文本，不弹出错误提示。
3. **GTCRN 运行时容错**：若单块调用 `OnlineSpeechDenoiser` 抛出异常，记录一次 `WARNING` 日志并自动切到 `dsp_fallback` 完成当前及后续音频块处理，保证本次录音不中断。
4. **会话级诊断日志**：公共场所模式录音结束时记录一条 `INFO` 日志：
   `Public-place frontend summary: backend=<gtcrn|dsp_fallback> total_frames=<n> loud_gated_ratio=<p> raw_rms_p50=<x> out_rms_p50=<y>`
   便于实际使用中快速排查门控阈值或降噪效果。

---

## 6. 测试与实测校准计划

### 6.1 自动化单元测试
- `tests/test_audio_frontend.py`（新增）：
  - 高通滤波去除直流偏移与低频正弦、跨分块连续性测试；
  - 反向响度门控：轻声正弦/噪声段正常通过、高于阈值的响亮突发段平滑衰减至预期深度、Attack/Hold/Release 状态机边界；
  - 轻声 AGC：低幅轻声有效抬升至目标区间、纯静音底噪不被误放大、软限幅输出严格在 `[-0.95, 0.95]` 且无 `NaN/Inf`；
  - GTCRN 加载与缺失/异常降级（使用 fake `sherpa_onnx` 注入）；
  - `ProcessedAudioBuffer` 的 `append`、`read_range`、`release_before` 与线程安全行为。
- 既有测试文件补充聚焦用例：
  - `tests/test_config.py`：`public_place_mode` 默认值、校验与原子持久化；
  - `tests/test_ui.py` & `tests/test_controller.py`：托盘菜单项勾选、非 `READY` 状态禁用、悬浮条 `轻声录音` 文案与 Tooltip 提示；
  - `tests/test_session.py`：公共场所模式下两阶段管线 1:1 帧对齐、Pass-2 读取处理后缓冲、取消/重启状态重置、普通模式直通零变化。

### 6.2 真实音频离线对比与阈值校准
实现阶段利用本地真实轻声、带杂音及多说话人混合样本，在 CPU（Qwen3-ASR 0.6B INT8）与 GPU（Fun-ASR-Nano 2512）两种模式下做 A/B 对比，验证并校准通用信号处理参数。

---

## 7. 验收标准（Acceptance Criteria）

### 7.1 核心识别质量目标
1. **第一阶段（Pass-1）灵敏性与准确性（强约束：Pass-1 与 Pass-2 高度一致）**：
   - 开口起显灵敏（拦截态下 `0.25s` 轮询、`0.80s` 窗口），正常语流停顿/换气不清空已有预览；
   - 已录声纹时，无论本人先说还是后说，旁人插话不刷屏实时预览；
   - **强约束**：调试模式下记录的阶段一 `ref` 与阶段二 `raw` 必须尽可能一致；若二者出现严重不一致（如 `ref` 残缺/乱码而 `raw` 正常，或相反），即视为架构或管线缺陷，必须排查修复。
2. **第二阶段（Pass-2）准确性：不漏字、不多字**：
   - **不多字**：纯旁人段及长段中穿插的旁人语音（开头、停顿期、结尾）全部过滤，极短残留（`< 0.35s`）不产生幻觉乱码；
   - **不漏字**：短句（`< 3.5s`）整段通过不做滑窗削边；长段内采用双阈值迟滞扩展（Seed + 相邻窗口 Extend）保住起音与轻微重叠字；保留岛屿采用 `±0.15s` 外扩 + `0.20s` 短停顿紧凑拼接，避免大段纯零导致提前结束解码。

### 7.2 通用性与工程设计原则
3. **关闭公共场所模式零额外开销原则（核心设计原则）**：
   - 当「公共场所模式」处于关闭状态时，必须尽可能节约显存与内存，走最快的代码、最短的路径，最大化执行效率；
   - 所有公共场所专属模型（GTCRN 降噪、3D-Speaker 声纹、以及后续 GPU 双人语音分离模型）一律**按需懒加载**——仅在开启公共场所模式时加载，**关闭公共场所模式时立即卸载释放全部内存/显存**；普通模式 100% 直通原始音频，零回归、零额外开销。
4. **跨麦克风自适应（零硬件特化）**：不依赖特定麦克风的绝对能量阈值，高增益无线麦与低增益笔记本麦均可自适应工作且不误杀本人语音。
5. **隐私与仓库零残留**：代码与 Git 仓库不含任何个人录音、个人路径或写死声纹；个人声纹与调试录音仅存于用户目录 `~/.vim2/`；`vim2.log` 不记录任何识别文本；关闭调试模式立即清空全部缓存录音，`debug_mode` 仅写入 `~/.vim2/settings.local.json`。
6. **降级韧性与线程安全**：缺失可选 ONNX 模型（GTCRN / 3D-Speaker）时平滑降级不阻塞启动或录音；Pass-1 / Pass-2 并发访问声纹引擎线程安全，5 秒校准期间退出程序可立即取消且不落盘。

