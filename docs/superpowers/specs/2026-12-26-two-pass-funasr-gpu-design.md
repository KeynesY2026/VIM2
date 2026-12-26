# VIM2 两阶段流式 GPU 架构设计（Fun-ASR-Nano-2512 + CPU 流式预览）

日期：2026-12-26
分支：`poc-streaming-tail-20261226`
状态：设计已确认，待审阅与分阶段实施

---

## 1. 背景与目标

现有 VIM2 GPU 模式（`Qwen3-ASR 0.6B FP16` / `1.7B INT8`）采用“说话期间定时重算预览、停录后整段重新识别”的机制，存在三个核心问题：
1. 录音越长，停录后收尾耗时越长（80 秒收尾需 4–5 秒，120 秒触及 512-token 上限失败）；
2. 录音期间 GPU 反复重算大窗口，显卡和 CPU 长期高负载；
3. 300 秒硬定时器与全量内存 PCM 缓冲限制了超长录音场景。

本设计的目标是：**在 4GB 显存纯离线 Windows 环境下，复刻接近豆包输入法的“实时流式预览 + 句末自动修正 + 停录秒出全文 + 无时长上限”体验**，同时保持高准确率（尤其是中英混说场景）并彻底消除依赖冲突。

### 决策基线（来自本轮隔离实测）
- 在 14 个独立候选的 ASCEND 中英混说实测（50 条，含 30 条句内混说）中，`Fun-ASR-Nano-2512 (GPU BF16)` 综合表现最优：混说 MER **11.44%**（显著优于原 Qwen 0.6B GPU 的 16.35%），RTF **0.1022**（10 秒单句 1.11s），磁盘权重 **1.56 GiB**，常驻显存 **1.55 GiB**，内存 **1.90 GiB**。
- `Fun-ASR-Nano-2512` 的两个硬约束已明确：原生只适用于 **≤25–30 秒**的短句（超长整段会输出空文本），且需要 `transformers>=5.17`（与原 `qwen-asr==0.0.6` 所需的 `transformers==4.57.6` 冲突）。
- 因此产品决定：**移除两套 Qwen GPU 模式，精简为“CPU 模式 + 唯一 GPU 两阶段流式模式”**，统一升级 GPU 环境到 `transformers>=5.17` + `torchaudio`，零版本冲突、零子进程隔离复杂度。

---

## 2. 模式精简与配置兼容

### 2.1 保留的两种模式

| `ModelId` | 值 | 显示名称 | 后端 | 300s 限制 | PCM 释放 |
|---|---|---|---|---|---|
| `ModelId.CPU` | `qwen3-asr-0.6b-int8-cpu` | Qwen3-ASR 0.6B INT8 (CPU) | `sherpa-onnx`（原样保留） | 保持默认（受限于 `max_total_len=4096`） | 不变 |
| `ModelId.GPU` | `fun-asr-nano-2512-gpu` | Fun-ASR-Nano 2512 (GPU 两阶段流式) | Pass 1: `sherpa-onnx` CPU 流式<br>Pass 2: `Fun-ASR-Nano-2512` GPU BF16 | **无上限（不启动硬定时器）** | **已定稿句子即释放内存 PCM** |

### 2.2 旧配置平滑迁移
- 若 `config/settings.json` 或 `~/.vim2/settings.local.json` 中存在已移除的 `qwen3-asr-0.6b-fp16` 或 `qwen3-asr-1.7b-int8`，`SettingsRepository.load()` 自动将其映射为 `ModelId.GPU` 并记录一条 INFO 日志，不抛配置校验异常。
- `config.py` 中 `max_recording_seconds` 允许 `0`（表示无上限）或 `1..300`；在 `ModelId.GPU` 模式下，即使配置文件仍为 `300`，也按无上限处理（仅 CPU 模式遵守该上限）。

### 2.3 模型目录与依赖布局
- `.models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/`（CPU 模式，不变）
- `.models/Fun-ASR-Nano-2512-hf/`（GPU Pass 2 主模型，1.56 GiB，BF16 safetensors）
- `.models/streaming-preview-zh-en/`（GPU Pass 1 轻量流式预览模型，如 `X-ASR-zh-en` 480ms INT8，~169 MB，复用 `sherpa-onnx`）
- `.models/silero_vad.onnx`（柔和分句主 VAD，~2 MB，复用 `sherpa-onnx` 内置 Silero VAD 接口）
- `requirements-gpu-cu128.lock`：移除 `qwen-asr`、`bitsandbytes`、`webrtcvad-wheels`，升级 `transformers>=5.17` 并加入与 `torch` 匹配的 `torchaudio`。GPU 加载时显式传 `use_kernels=False` 与离线环境变量，兼容 Windows 无 Triton 环境。

---

## 3. 双引擎架构与数据流（GPU 模式）

```text
麦克风 (16kHz float32)
   │
   ▼
AudioRecorder（增量环形/分段缓冲，支持 release_before(frame)）
   │
   ├──► [线程 A：Pass 1 CPU 流式消费器，1-2 线程，0 VRAM]
   │       ├─ sherpa-onnx Silero VAD（主停顿检测）
   │       ├─ sherpa-onnx OnlineRecognizer（实时逐字预览 + 标点/端点信号）
   │       └─ UtteranceSegmenter（生成闭合音频片段 Segment）
   │
   └──► [线程 B：Pass 2 GPU 单一串行精修 Worker]
           └─ Fun-ASR-Nano-2512 (GPU BF16，独立实例，不与 Pass 1 共享锁)
                   │
                   ▼
             SegmentStateStore（按 (session_id, segment_id, revision) 管理）
                   ├─ 替换 UI 中对应片段的预览文本
                   └─ 触发 AudioRecorder.release_before(segment.end_frame)
```

### 3.1 彻底拆锁
- Pass 1（CPU 流式 + VAD）与 Pass 2（GPU `Fun-ASR-Nano-2512`）为**两个完全独立的引擎对象**，不共享 `RLock`。GPU 精修上一句时，CPU 实时预览继续以 100ms 步长流畅吐字。

### 3.2 柔和分句状态机（`UtteranceSegmenter`）
确保送入 `Fun-ASR-Nano-2512` 的单句始终落在 **3–18 秒**安全区（远低于 30 秒空输出边界）：
1. **自然静音闭合（主信号）**：Silero VAD 检测到连续 `350–450ms` 静音且当前有效语音长度 `>= 1.0s`，带 `pre_roll=250ms` 与 `post_roll=150ms` 闭合当前段。
2. **流式标点/端点辅助闭合**：当前段已持续 `>= 8s` 且未出现自然静音时，若 Pass 1 流式预览在句末输出标点（`。！？，,?!`）或触发 `is_endpoint`，在最近 `300ms` 窗口内寻找 RMS 最低谷底闭合当前段。
3. **硬时长安全兜底**：当前段达到 `15s` 进入低能量谷底搜索窗口（15–18s），在最弱能量处切分；满 `18s` 强制切分。
4. **短语音保护**：**绝不丢弃 `<800ms` 的有效语音**（如“不”“对”“OK”）；短片段暂缓独立入队，若后续很快有语音则合并，若紧接停录则照常送入 Pass 2 精修。

### 3.3 片段状态机与并发安全
每个片段由三元组 `(session_id, segment_id, revision)` 唯一标识，避免 Esc 取消后旧结果串入新会话：
- 状态流转：`ACTIVE → SEALED → QUEUED → REFINING → FINALIZED | FAILED | CANCELLED | SUPERSEDED`
- **有界防积压队列**：Pass 2 后台队列默认 `maxsize=4`；绝不阻塞录音回调。若队列已满，自动将队列中尚未开始执行的相邻 `QUEUED` 片段合并为一个待精修帧区间（总长仍受 20s 保护，超限则保留在缓冲中按序排入），并递增 `revision` 将旧任务标记为 `SUPERSEDED`。
- **绝不把 Pass 1 文本静默冒充定稿**：若某片段在 Pass 2 失败，状态标为 `FAILED`，UI 明确提示，并保留该段未释放音频供重试，不静默拼接残缺结果。

---

## 4. 无上限录音、内存 PCM 释放与防丢草稿

### 4.1 解除 300 秒定时器
- `AppController._start_recording()` 在统一两阶段流式模式（CPU 与 GPU 均启用）下传入 `max_recording_seconds=0`，`ui.py` 不启动停录倒计时定时器。

### 4.2 `AudioRecorder` 按帧裁剪释放内存 PCM
- 现有 `AudioRecorder` 将所有 chunk 持续追加在 `self._chunks` 中，新增内部基线 `self._base_frame: int = 0` 与方法 `release_before(frame_index: int) -> None`：
  - 只有当 `[0, frame_index)` 内的全部片段均已 `FINALIZED`（或已安全落盘），才释放完整落在该帧之前的早期 chunk，推进 `self._base_frame`；
  - 任何 `snapshot_since(frame)` / `slice_range(start_frame, end_frame)` 均基于逻辑全局帧号减去 `_base_frame` 索引，支持任意长时间录音而内存只常驻最近未定稿的几十秒 PCM（< 5 MB）。
- **修复停录丢尾字**：`seal()` 后新增只读访问最后未消费尾帧的能力（例如 `read_range(start_frame, end_frame)` 在 sealed 后仍允许读已采集帧），保证 Stop 时消费完最后几十毫秒再闭合尾句，彻底避免 `RecordingSealedError` 丢失尾字。

### 4.3 隐私与内存驻留（不落盘）
- 根据用户要求，**录音音频与已定稿文字均全程留在内存中，不自动写入磁盘**（`qt_runtime.py` 不传入 `draft_dir`）；仅 `runtime/vim2.log` 持续记录状态、帧数、字数与异常。
- 若整段录音因音量极轻未触发 VAD 分段，停录时自动检查非零信号并按 18 秒切块送入 Pass 2 兜底识别，避免静默丢失语音；纯零静音则跳过。
- GPU 热词通过 `Fun-ASR-Nano-2512` 原生中文上下文 Prompt 格式注入 `config/hotwords.txt` 词条。

---

## 5. 三层悬浮预览 UI 与停录/取消生命周期

### 5.1 三层预览展示
悬浮预览条新增结构化渲染方法 `set_two_pass_preview(finalized: str, pending: str, active: str)`：
- **已定稿（`finalized`）**：正常高对比度文字；
- **已闭合待精修（`pending`）**：中等透明度过渡文字（防止句末重置 Pass 1 时刚才说的话瞬间闪没）；
- **当前句实时预览（`active`）**：浅色/斜体实时流式文字；
- 超长文本仍自动截断显示尾部约 72–96 字，确保悬浮条高度稳定不挡屏。

### 5.2 停录（Stop）与取消（Esc）
- **Stop 流程**：
  1. 立即 `seal()` 停止继续录新音，获取最终 `end_frame`；
  2. Pass 1 消费完剩余尾帧并 flush，若存在未闭合有效音频则立即生成最后一段 `Segment` 入队；
  3. 等待 Pass 2 worker 完成所有未决片段（通常仅剩最后 1 个 3–12 秒尾句）；
  4. 按 `segment_id` 顺序合并全部 `FINALIZED` 文本 → 统一走 `TextPostProcessingPipeline`（数字规范化、中英空格）→ 一次性粘贴到目标窗口（绝不盲发退格）；
  5. 重置状态至 `READY`（音频与定稿文本均不落盘）。
- **Esc 取消流程**：
  1. 递增 `session_id`，置位 `cancel_event`；
  2. 清空未执行的 Pass 2 队列、重置 Pass 1 流式解码器与 VAD；
  3. 丢弃当前会话全部内存缓冲与临时草稿，立即返回 `READY`；晚到的旧 `session_id` 回调被直接忽略。

---

## 6. 验收与风控标准

正式合入 `master` 前，必须在**目标 4GB 显存 Windows 机器**上通过以下硬门：
1. **准确性**：在用户本人真实中英混说短/长录音（带人工 gold）上，新 GPU 模式相对旧 `Qwen3-ASR 0.6B GPU FP16` 准确率不降（容差 ≤ 0.3 个百分点），且无边界吞字、短否定词丢失或严重语义反转。
2. **收尾速度与长度解耦**：40s / 80s / 120s / 300s+ 真实录音，停录到上屏耗时全部 **≤ 1.5 秒**，且 120s 与 40s 差距 **< 20%**。
3. **资源上限**：4GB 显卡整卡峰值留 10% 余量（PyTorch allocated/reserved 与整卡占用均达标，无 WDDM 分页卡顿）；连续录音 15 分钟以上，进程内存 RSS 保持平稳不线性增长。
4. **生命周期回归**：CPU 模式全部现有单测与功能零回归；GPU 模式连续多轮录音、中途 Esc 取消、热词加载、模型切换（CPU ↔ GPU）无泄漏与崩溃。
