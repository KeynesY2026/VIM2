# VIM2 统一两阶段流式架构实施计划（已完成归档）

> **状态：** CPU（`Qwen3-ASR 0.6B INT8`）与 GPU（`Fun-ASR-Nano-2512 BF16`）已统一至同一套模块化两阶段流式管线，全部 413 项单测与真实 1x E2E 验证通过；音频与定稿文字均不落盘。

**Goal:** 精简为 `CPU (Qwen3-ASR 0.6B INT8)` 与 `GPU (Fun-ASR-Nano 2512)` 两种模式并统一核心逻辑：共用 Pass 1 轻量流式预览 + Silero VAD 柔和分句、Pass 2 后台句末精修、无 300 秒上限、已定稿释放内存 PCM 与三层悬浮预览 UI。

**Architecture:** Pass 1（`StreamingPreviewEngine`，`sherpa-onnx` 流式预览 + Silero VAD）与 Pass 2（`SegmentRefinementEngine` 接口：`SherpaCpuQwenEngine` / `FunAsrGpuEngine`）独立无共享锁运行；`UtteranceSegmenter` 以 64ms 子块推进（550ms 自然停顿、600ms 段首预留与首句帧 0 锚定、仅强句末标点辅助）切分短句并交由后台串行 Worker 精修；每句定稿后按 `(session_id, segment_id, revision)` 原地替换预览并释放早期内存 PCM（不落盘）。

**Tech Stack:** Python 3.13, PySide6, PyTorch + CUDA, `transformers>=5.17`, `torchaudio`, `sherpa-onnx==1.13.8`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-26-two-pass-funasr-gpu-design.md`

## Global Constraints

- 保留 `ModelId.CPU`（`qwen3-asr-0.6b-int8-cpu`）现有行为与单测零回归；不改动 `.models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25`。
- GPU 模型加载必须显式设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`use_kernels=False`、`local_files_only=True`（兼容纯离线 Windows 无 Triton 环境）。
- 4GB 显存硬约束：静态常驻 ≤ 2.0 GiB，整卡峰值需留 10% 余量（目标 4GB 实机验收通过前不得合并至 `master`）。
- 任何阶段不得向第三方目标窗口盲发退格键；最终上屏统一在 Stop 后一次性安全粘贴。
- 所有改动留在独立分支，未经用户明确许可不得 `git commit`、合并或 `push`。

---

## File Structure Map

| 文件 | 变更类型 | 职责 |
|---|---|---|
| `app/vim2/models.py` | Modify | 精简 `ModelId` 为 `CPU` / `GPU`；定义 `Fun-ASR-Nano-2512` 及流式预览/VAD 模型目录校验 |
| `app/vim2/config.py` | Modify | 旧 GPU `ModelId` 自动迁移至 `ModelId.GPU`；允许 `max_recording_seconds == 0` |
| `app/vim2/audio.py` | Modify | 支持逻辑 `_base_frame`、`release_before(frame)` 释放内存 PCM、`read_range()` 在 `seal()` 后安全读尾帧 |
| `app/vim2/two_pass.py` | Create | `UtteranceSegmenter`（VAD+标点+兜底分句）、`SegmentStateStore`（三元组状态机、防积压合并、实时草稿） |
| `app/vim2/streaming_preview.py` | Create | 独立 CPU Pass 1 引擎（`sherpa-onnx` 流式识别 + Silero VAD 封装，无 GPU 依赖） |
| `app/vim2/funasr_engine.py` | Create | 独立 GPU Pass 2 引擎（`FunAsrNanoForConditionalGeneration` BF16 单句精修，含取消检查） |
| `app/vim2/recognizer.py` | Modify | 移除 `qwen-asr` GPU 路径与 `GpuDraftDecoder`；路由 `CPU` → `sherpa-onnx`、`GPU` → Two-Pass 引擎 |
| `app/vim2/session.py` | Modify | 接入 GPU Two-Pass 生命周期（边说边精修、定稿释放 PCM、Stop 消费尾帧、Esc 递增 `session_id`） |
| `app/vim2/controller.py` | Modify | GPU 模式解除 300s 定时器，连接三层预览信号与异步精修回调 |
| `app/vim2/ui.py` | Modify | `start_recording_timers` 支持 `max_seconds=0` 不启动定时器；新增 `set_two_pass_preview(finalized, pending, active)` |
| `requirements-gpu-cu128.lock` / `INSTALLATION.md` | Modify | 更新 GPU 依赖为 `transformers>=5.17` + `torchaudio`，记录新模型目录说明 |

---

### Task 1: 精简 `ModelId` 与配置平滑迁移

**Files:**
- Modify: `app/vim2/models.py`
- Modify: `app/vim2/config.py`
- Test: `tests/test_models.py`, `tests/test_config.py`

**Interfaces:**
- Produces:
  - `ModelId.CPU = "qwen3-asr-0.6b-int8-cpu"`
  - `ModelId.GPU = "fun-asr-nano-2512-gpu"`
  - `ModelBackend.FUNASR_TWO_PASS_CUDA = "funasr-two-pass-cuda"`
  - `Settings.max_recording_seconds: int`（允许 `0` 或 `1..300`）
  - `SettingsRepository.load()` 自动将 `"qwen3-asr-0.6b-fp16"` / `"qwen3-asr-1.7b-int8"` 迁移为 `ModelId.GPU`

- [ ] **Step 1: 编写失败单测**

在 `tests/test_config.py` 新增：
```python
def test_legacy_gpu_model_ids_migrate_to_unified_gpu(tmp_path):
    for legacy in ("qwen3-asr-0.6b-fp16", "qwen3-asr-1.7b-int8"):
        (tmp_path / "settings.json").write_text(
            json.dumps({"selected_model": legacy, "max_recording_seconds": 0}),
            encoding="utf-8",
        )
        settings = SettingsRepository(tmp_path).load()
        assert settings.selected_model is ModelId.GPU
        assert settings.max_recording_seconds == 0
```

- [ ] **Step 2: 运行单测确认失败**

Run: `python -m pytest tests/test_config.py -k legacy_gpu -v`
Expected: FAIL (`AttributeError: GPU` / `Invalid selected_model` / `max_recording_seconds must be an integer from 1 through 300`).

- [ ] **Step 3: 实现精简 `ModelId` 与配置迁移**

在 `app/vim2/models.py` 更新 `ModelId`、`ModelBackend` 与 `MODEL_SPECS`（含 `Fun-ASR-Nano-2512-hf` 必要文件校验）；在 `app/vim2/config.py` 添加 `_LEGACY_MODEL_MAP = {"qwen3-asr-0.6b-fp16": ModelId.GPU, "qwen3-asr-1.7b-int8": ModelId.GPU}`，并将校验改为 `isinstance(max_seconds, int) and not isinstance(max_seconds, bool) and (max_seconds == 0 or 1 <= max_seconds <= 300)`。

- [ ] **Step 4: 更新受影响的旧模型枚举单测并验证通过**

Run: `python -m pytest tests/test_models.py tests/test_config.py -q`
Expected: PASS.

---

### Task 2: `AudioRecorder` 支持按帧释放内存 PCM 与 `seal()` 后读尾帧

**Files:**
- Modify: `app/vim2/audio.py`
- Test: `tests/test_audio.py`

**Interfaces:**
- Produces:
  - `AudioRecorder.release_before(frame_index: int) -> int`（返回更新后的逻辑 `_base_frame`）
  - `AudioRecorder.read_range(start_frame: int, end_frame: int) -> AudioArtifact`（支持在 `sealed=True` 后读取尚未释放的逻辑帧区间）
  - `AudioRecorder.captured_frames -> int`（返回当前总逻辑帧数）

- [ ] **Step 1: 编写失败单测**

在 `tests/test_audio.py` 新增：
```python
def test_audio_recorder_releases_finalized_frames_and_reads_tail_after_seal():
    recorder = AudioRecorder(sounddevice=FakeSoundDevice(), sample_rate=16_000)
    recorder.start()
    recorder._append_samples(np.ones(16_000, dtype=np.float32))
    recorder._append_samples(np.full(16_000, 2.0, dtype=np.float32))
    new_base = recorder.release_before(16_000)
    assert new_base == 16_000
    recorder.seal()
    tail = recorder.read_range(16_000, 32_000)
    assert tail.start_frame == 16_000
    assert tail.frame_count == 16_000
    assert float(tail.samples[0]) == 2.0
```

- [ ] **Step 2: 运行单测确认失败**

Run: `python -m pytest tests/test_audio.py -k releases_finalized_frames -v`
Expected: FAIL (`AttributeError: 'AudioRecorder' object has no attribute 'release_before'`).

- [ ] **Step 3: 实现逻辑帧基线与裁剪释放**

在 `app/vim2/audio.py` 中维护 `self._base_frame = 0`，`release_before(frame_index)` 在锁内从队头弹出 `self._base_frame + len(chunk) <= frame_index` 的完整 chunk 并累加 `self._base_frame`；`read_range(start_frame, end_frame)` 在锁内按相对 `_base_frame` 切片返回 `AudioArtifact(..., start_frame=start_frame)`，即使 `self._sealed` 为 True 也不抛 `RecordingSealedError`。

- [ ] **Step 4: 验证通过**

Run: `python -m pytest tests/test_audio.py -q`
Expected: PASS.

---

### Task 3: 柔和分句状态机与片段状态存储（`app/vim2/two_pass.py`）

**Files:**
- Create: `app/vim2/two_pass.py`
- Test: `tests/test_two_pass.py`

**Interfaces:**
- Consumes: `AudioArtifact` from `vim2.audio`
- Produces:
  - `SegmentKey(session_id: int, segment_id: int, revision: int)`
  - `SegmentStatus(StrEnum): ACTIVE, SEALED, QUEUED, REFINING, FINALIZED, FAILED, CANCELLED, SUPERSEDED`
  - `UtteranceSegmenter.feed(samples: np.ndarray, *, speech_prob: float, preview_text: str, is_endpoint: bool) -> list[SegmentSpan]`
  - `UtteranceSegmenter.flush(final_frame: int) -> SegmentSpan | None`
  - `SegmentStateStore`（管理三层预览视图 `render_layers() -> tuple[str, str, str]`、计算安全释放帧 `safe_release_frame() -> int`、队列满时合并相邻未执行片段、原子写 `runtime/live-draft.txt`）

- [ ] **Step 1: 编写失败单测**

在 `tests/test_two_pass.py` 覆盖：
1. 自然静音 ≥400ms 正常闭合片段；
2. 连续语音 ≥8s 且预览出现句号时在低能量谷底闭合；
3. 连续语音达 18s 强制在谷底切分；
4. `<800ms` 短有效语音（如 400ms “不”）绝不丢弃，`flush()` 时正常输出；
5. 旧 `session_id` 晚到精修结果被 `SegmentStateStore` 忽略，不污染新会话；
6. 连续 `FINALIZED` 片段推进 `safe_release_frame()` 并更新临时草稿文件。

- [ ] **Step 2: 运行单测确认失败**

Run: `python -m pytest tests/test_two_pass.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'vim2.two_pass'`).

- [ ] **Step 3: 实现 `app/vim2/two_pass.py`**

按上述接口实现无外部模型依赖的纯状态机与草稿持久化逻辑（草稿使用同目录临时文件 + `os.replace` 原子写入）。

- [ ] **Step 4: 验证通过**

Run: `python -m pytest tests/test_two_pass.py -q`
Expected: PASS.

---

### Task 4: 独立 Pass 1（CPU 流式 + Silero VAD）与 Pass 2（`Fun-ASR-Nano-2512` GPU BF16）引擎

**Files:**
- Create: `app/vim2/streaming_preview.py`
- Create: `app/vim2/funasr_engine.py`
- Modify: `app/vim2/recognizer.py`
- Test: `tests/test_recognizer.py`

**Interfaces:**
- Produces:
  - `StreamingPreviewEngine(preview_model_dir: Path, vad_model_path: Path, num_threads: int = 2)`：提供 `reset()`、`accept_chunk(samples: np.ndarray) -> PreviewStep(text: str, is_endpoint: bool, speech_prob: float)`、`flush() -> str`
  - `FunAsrGpuEngine(model_dir: Path)`：提供 `load()`、`unload()`、`transcribe_segment(samples: np.ndarray, sample_rate: int = 16_000, *, cancel_event: threading.Event | None = None) -> str`（内部强制 `use_kernels=False`, `dtype=torch.bfloat16`, `local_files_only=True`）
  - `QwenRecognizer`（或统一 `Recognizer` 入口）在加载 `ModelId.GPU` 时实例化上述两个**无共享锁**引擎，加载 `ModelId.CPU` 时保持原有 `sherpa-onnx` 路径不变。

- [ ] **Step 1: 编写失败单测**

在 `tests/test_recognizer.py` 使用注入的假后端验证：
- 加载 `ModelId.GPU` 时传参包含 `use_kernels=False` 与 `local_files_only=True`；
- Pass 1 与 Pass 2 并发调用时互不阻塞（不共用同一把锁）；
- `ModelId.CPU` 加载与转写路径完全不受影响。

- [ ] **Step 2: 运行单测确认失败**

Run: `python -m pytest tests/test_recognizer.py -k two_pass -v`
Expected: FAIL.

- [ ] **Step 3: 实现 `streaming_preview.py`、`funasr_engine.py` 并更新 `recognizer.py`**

移除不再使用的 `qwen-asr` GPU 路径与 `GpuDraftDecoder` 调用；确保 `unload()` 释放两个引擎并执行 `gc.collect()` + `torch.cuda.empty_cache()`。

- [ ] **Step 4: 验证通过**

Run: `python -m pytest tests/test_recognizer.py -q`
Expected: PASS.

---

### Task 5: 集成 `VoiceSession`、`AppController` 与三层悬浮预览 UI

**Files:**
- Modify: `app/vim2/session.py`
- Modify: `app/vim2/controller.py`
- Modify: `app/vim2/ui.py`
- Test: `tests/test_session.py`, `tests/test_controller.py`, `tests/test_ui.py`

**Interfaces:**
- Consumes: `AudioRecorder.release_before/read_range`, `UtteranceSegmenter`, `SegmentStateStore`, `StreamingPreviewEngine`, `FunAsrGpuEngine`
- Produces:
  - `FloatingOverlay.set_two_pass_preview(finalized: str, pending: str, active: str) -> None`
  - `start_recording_timers(max_recording_seconds: int, target_window: int, preview_interval_ms: int)` 当 `max_recording_seconds <= 0` 时不启动停录超时定时器

- [ ] **Step 1: 编写失败单测**

1. `tests/test_ui.py`：`start_recording_timers(0, ...)` 不启动超停定时器；`set_two_pass_preview("第一句。", "第二句", "正在说")` 正确渲染三层文本。
2. `tests/test_session.py`：GPU 模式下定稿第一句后自动调用 `recorder.release_before(...)`；Stop 时消费剩余尾帧并拼合所有 `FINALIZED` 片段后一次调用 `paster.paste(...)`；Esc 取消递增 `session_id` 并丢弃晚到精修结果。
3. `tests/test_controller.py`：切换至 `ModelId.GPU` 开始录音时传入 `max_recording_seconds=0`；`ModelId.CPU` 仍传入配置中的 `300`。

- [ ] **Step 2: 运行单测确认失败**

Run: `python -m pytest tests/test_ui.py tests/test_session.py tests/test_controller.py -k "two_pass or unlimited" -v`
Expected: FAIL.

- [ ] **Step 3: 实现 Session / Controller / UI 集成**

在 `VoiceSession` 中为 `ModelId.GPU` 挂载后台 Pass 1 消费线程 + Pass 2 串行精修线程，通过回调向 `AppController` 推送三层预览文本；Stop 时 `seal()` → 消费尾帧 → 等待 Pass 2 清空 → 合并 `FINALIZED` → 后处理 → 一次粘贴 → 删草稿。

- [ ] **Step 4: 验证通过**

Run: `python -m pytest tests/test_ui.py tests/test_session.py tests/test_controller.py -q`
Expected: PASS.

---

### Task 6: 依赖锁文件、文档更新与 4GB 实机硬门验收

**Files:**
- Modify: `requirements-gpu-cu128.lock`
- Modify: `INSTALLATION.md`
- Modify: `config/settings.json`（确认默认配置与新模式兼容）

- [ ] **Step 1: 更新 GPU 依赖清单与安装说明**

移除 `qwen-asr`、`bitsandbytes`、`webrtcvad-wheels`，锁定 `transformers>=5.17` 与匹配 `torch` 的 `torchaudio`；在 `INSTALLATION.md` 中补充 `.models/Fun-ASR-Nano-2512-hf`、`.models/streaming-preview-zh-en` 与 `.models/silero_vad.onnx` 的下载与目录校验说明。

- [ ] **Step 2: 运行全量回归与静态检查**

Run:
```powershell
python -m pytest tests -q
python -m compileall -q app tools tests
git --no-pager diff --check
```
Expected: 全部测试通过，零语法错误、零空白符告警。

- [ ] **Step 3: 目标 4GB 显存 Windows 实机硬门验收（合入 `master` 前必过）**

在目标 4GB 显卡机器上执行：
1. 40s / 80s / 120s / 300s+ 真实中英混说录音，验证停录到粘贴 ≤ 1.5s 且 120s 与 40s 差距 < 20%；
2. 人工 gold 核对 CER / WER / MER 与关键语义错误，相对原 Qwen 0.6B GPU 不降；
3. 连续录音 15 分钟以上，验证 4GB 整卡留 10% 余量且进程 RSS 保持平稳不线性增长；
4. 验证 CPU 模式全部功能、Esc 取消、模型切换（CPU ↔ GPU）均正常。
