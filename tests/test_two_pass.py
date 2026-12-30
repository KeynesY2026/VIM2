from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from vim2.audio import AudioArtifact, AudioRecorder
from vim2.config import SettingsRepository
from vim2.models import ModelId
from vim2.recognizer import TranscriptionCancelled
from vim2.session import FinalRecognitionError, VoiceSession
from vim2.state import AppState, StateMachine
from vim2.streaming_preview import PreviewStep
from vim2.two_pass import (
    SegmentKey,
    SegmentStateStore,
    SegmentStatus,
    UtteranceSegmenter,
)


class _FakeStream:
    def __init__(self, callback):
        self.callback = callback
        self.stopped = False
        self.closed = False

    def start(self):
        return None

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


class _FakeSoundDevice:
    def __init__(self):
        self.last_stream = None

    def query_devices(self):
        return [{"name": "Mic", "hostapi": 0, "max_input_channels": 1}]

    def query_hostapis(self):
        return [{"name": "Windows WASAPI", "default_input_device": 0}]

    class WasapiSettings:
        def __init__(self, auto_convert=True):
            self.auto_convert = auto_convert

    def InputStream(self, *, callback, **kwargs):
        del kwargs
        self.last_stream = _FakeStream(callback)
        return self.last_stream


def test_legacy_gpu_settings_migrate_to_unified_gpu_and_allow_unlimited(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    for legacy in ("qwen3-asr-0.6b-fp16", "qwen3-asr-1.7b-int8"):
        (config_dir / "settings.json").write_text(
            json.dumps({"selected_model": legacy, "max_recording_seconds": 0}),
            encoding="utf-8",
        )
        settings = SettingsRepository(config_dir).load()
        assert settings.selected_model is ModelId.GPU
        assert settings.max_recording_seconds == 0


def test_audio_recorder_release_before_and_read_range_after_seal():
    sd = _FakeSoundDevice()
    recorder = AudioRecorder(sounddevice=sd, sample_rate=16_000)
    recorder.start()
    cb = sd.last_stream.callback
    cb(np.ones((8_000, 1), dtype=np.float32), 8_000, None, None)
    cb(np.full((8_000, 1), 2.0, dtype=np.float32), 8_000, None, None)
    cb(np.full((8_000, 1), 3.0, dtype=np.float32), 8_000, None, None)

    assert recorder.captured_frames == 24_000
    assert recorder.release_before(12_000) == 8_000
    with pytest.raises(ValueError, match="already released"):
        recorder.read_range(0, 8_000)

    recorder.seal()
    tail = recorder.read_range(10_000, 24_000)
    assert tail.start_frame == 10_000
    assert tail.frame_count == 14_000
    assert float(tail.samples[0]) == 2.0
    assert float(tail.samples[-1]) == 3.0


def test_utterance_segmenter_natural_pause_punctuation_cap_and_short_speech():
    seg = UtteranceSegmenter(sample_rate=16_000)
    loud = np.full(3_200, 0.1, dtype=np.float32)  # 200ms
    quiet = np.zeros(3_200, dtype=np.float32)

    # 1. Short breath (200ms) must NOT split; 600ms silence commits cleanly
    cursor = 0
    for _ in range(3):
        assert seg.feed(loud, start_frame=cursor, is_speech=True, preview_text="你好") is None
        cursor += len(loud)
    assert seg.feed(quiet, start_frame=cursor, is_speech=False, preview_text="你好") is None
    cursor += len(quiet)
    # Resume speech after 200ms breath -> still same utterance
    assert seg.feed(loud, start_frame=cursor, is_speech=True, preview_text="你好世界") is None
    cursor += len(loud)
    # Now 1000ms silence -> emits natural pause segment starting at frame 0 (never clips start)
    span = None
    for _ in range(5):
        span = seg.feed(quiet, start_frame=cursor, is_speech=False, preview_text="你好世界")
        cursor += len(quiet)
        if span is not None:
            break
    assert span is not None and not span.forced_split
    assert span.start_frame == 0

    # 2. Short 400ms utterance ("不") with late VAD trigger still anchors to frame 0 and is never dropped
    seg.reset()
    seg.feed(quiet, start_frame=0, is_speech=False, preview_text="")
    seg.feed(quiet, start_frame=3_200, is_speech=False, preview_text="")
    seg.feed(loud, start_frame=6_400, is_speech=True, preview_text="不")
    seg.feed(loud, start_frame=9_600, is_speech=True, preview_text="不")
    flushed = seg.flush(12_800)
    assert flushed is not None
    assert flushed.start_frame == 0 and flushed.end_frame == 12_800

    # 2b. Quiet-mic late VAD trigger (e.g. at 7s) still anchors first segment to frame 0
    seg.reset()
    late_start = 16_000 * 7
    seg.feed(loud, start_frame=late_start, is_speech=True, preview_text="菜单项")
    flushed_late = seg.flush(late_start + len(loud))
    assert flushed_late is not None
    assert flushed_late.start_frame == 0 and flushed_late.end_frame == late_start + len(loud)

    # 2c. Inter-segment gap within seamless_gap_ms (e.g. 2s quiet pause) bridges seamlessly
    seg.reset()
    cursor = 0
    for _ in range(5):
        seg.feed(loud, start_frame=cursor, is_speech=True, preview_text="第一段")
        cursor += len(loud)
    span_a = None
    for _ in range(5):
        span_a = seg.feed(quiet, start_frame=cursor, is_speech=False, preview_text="第一段")
        cursor += len(quiet)
        if span_a is not None:
            break
    assert span_a is not None
    # 2 seconds of silence where VAD stays False before next speech
    for _ in range(10):
        assert seg.feed(quiet, start_frame=cursor, is_speech=False, preview_text="") is None
        cursor += len(quiet)
    seg.feed(loud, start_frame=cursor, is_speech=True, preview_text="第二段")
    cursor += len(loud)
    span_b = seg.flush(cursor)
    assert span_b is not None
    assert span_b.start_frame == span_a.end_frame

    # 2d. Quiet mic speech (rms=0.008) at 15s must NOT be sliced mid-word by a fixed 0.015 threshold
    seg.reset()
    quiet_speech = np.full(3_200, 0.008, dtype=np.float32)
    cursor = 0
    for _ in range(76):  # 15.2s continuous quiet speech
        emitted = seg.feed(quiet_speech, start_frame=cursor, is_speech=True, preview_text="连续轻声说话")
        cursor += len(quiet_speech)
        assert emitted is None

    # 3. Comma/semicolon must NEVER split even after 8s; strong period splits only on brief pause
    seg.reset()
    cursor = 0
    for _ in range(42):
        assert (
            seg.feed(loud, start_frame=cursor, is_speech=True, preview_text="测试一个词组，")
            is None
        )
        cursor += len(loud)
    # Period while still actively speaking (no pause) does NOT split mid-word
    assert seg.feed(loud, start_frame=cursor, is_speech=True, preview_text="测试一句话。") is None
    cursor += len(loud)
    # Brief 200ms pause after strong period -> cleanly commits
    emitted = seg.feed(quiet, start_frame=cursor, is_speech=False, preview_text="测试一句话。")
    assert emitted is not None and not emitted.forced_split


def test_silero_vad_closing_segment_does_not_smear_silence_as_speech():
    from vim2.streaming_preview import StreamingPreviewEngine

    class _FakeVad:
        def __init__(self):
            self.calls = 0
            self.items = [1]

        def accept_waveform(self, frame):
            del frame
            self.calls += 1

        def empty(self):
            return not self.items

        def pop(self):
            return self.items.pop()

        def is_speech_detected(self):
            return False

    engine = StreamingPreviewEngine(preview_model_dir=None, vad_model_path=None)
    engine._vad = _FakeVad()
    # Even though _vad.empty() was False (a finished segment popped), is_speech_detected() is False
    assert engine._detect_speech(np.zeros(1024, dtype=np.float32)) is False

    # Remainder chunk smaller than 512 samples must preserve active speech state
    class _ActiveVad(_FakeVad):
        def is_speech_detected(self):
            return True

    engine._vad = _ActiveVad()
    engine._vad_pending = np.empty(0, dtype=np.float32)
    assert engine._detect_speech(np.ones(352, dtype=np.float32)) is True


def test_continuous_multi_sentence_and_short_punctuation_pause_guards():
    seg = UtteranceSegmenter(sample_rate=16_000)
    loud = np.full(1_024, 0.1, dtype=np.float32)  # 64ms
    quiet = np.zeros(1_024, dtype=np.float32)
    cursor = 0
    # First sentence: 10 * 64ms loud + 16 * 64ms quiet -> emits span 1
    span1 = None
    for _ in range(10):
        assert seg.feed(loud, start_frame=cursor, is_speech=True, preview_text="第一句") is None
        cursor += len(loud)
    for _ in range(16):
        span1 = seg.feed(quiet, start_frame=cursor, is_speech=False, preview_text="第一句")
        cursor += len(quiet)
        if span1 is not None:
            break
    assert span1 is not None and span1.start_frame == 0

    # Immediately start sentence 2 without reset(): start_frame must not overlap span1
    for _ in range(130):  # ~8.3s continuous speech
        assert seg.feed(loud, start_frame=cursor, is_speech=True, preview_text="第二句。") is None
        cursor += len(loud)
    # Only 128ms pause (< 160ms guard) after period must NOT split yet
    assert seg.feed(quiet, start_frame=cursor, is_speech=False, preview_text="第二句。") is None
    cursor += len(quiet)
    assert seg.feed(quiet, start_frame=cursor, is_speech=False, preview_text="第二句。") is None
    cursor += len(quiet)
    # 192ms pause (>= 160ms guard) cleanly emits span 2 with start >= span1.end_frame
    span2 = seg.feed(quiet, start_frame=cursor, is_speech=False, preview_text="第二句。")
    assert span2 is not None
    assert span2.start_frame >= span1.end_frame


def test_stop_skips_trailing_room_noise_after_natural_pause():
    sd = _FakeSoundDevice()
    recorder = AudioRecorder(sounddevice=sd, sample_rate=16_000)

    class _Preview:
        def reset_session(self): pass
        def reset_utterance(self): pass
        def flush(self): return ""
        def accept_chunk(self, samples):
            rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
            return PreviewStep(text="一句", is_endpoint=False, is_speech=rms > 0.05)

    class _Recognizer:
        supports_live_draft = False
        supports_two_pass = True
        preview_engine = _Preview()
        def __init__(self): self.calls = 0
        def debug_context(self): return {}
        def reset_live_draft(self): pass
        def transcribe_segment(self, audio, model_id, *, cancel_event=None):
            del audio, model_id, cancel_event
            self.calls += 1
            return "一句。"
        def transcribe(self, audio, model_id, *, cancel_event=None):
            return self.transcribe_segment(audio, model_id, cancel_event=cancel_event)

    class _Paster:
        def __init__(self): self.pasted = []
        def paste(self, text, target): self.pasted.append((text, target))

    machine = StateMachine()
    machine.transition_to(AppState.MODEL_LOADING)
    machine.transition_to(AppState.READY)
    rec = _Recognizer()
    session = VoiceSession(machine, recorder, rec, _Paster())
    session.start(target_window=1, model_id=ModelId.CPU)
    cb = sd.last_stream.callback
    # Loud sentence followed by 800ms of realistic low room noise (rms ~0.001)
    for _ in range(4):
        cb(np.full((3_200, 1), 0.1, dtype=np.float32), 3_200, None, None)
        session.preview()
    for _ in range(4):
        cb(np.full((3_200, 1), 0.001, dtype=np.float32), 3_200, None, None)
        session.preview()
    text = session.stop()
    assert text == "一句。"
    assert rec.calls == 1


def test_stop_recovers_uncovered_trailing_quiet_speech_after_finalized_segment(tmp_path):
    sd = _FakeSoundDevice()
    recorder = AudioRecorder(sounddevice=sd, sample_rate=16_000)

    class _SelectivePreview:
        def reset_session(self): pass
        def reset_utterance(self): pass
        def flush(self): return ""

        def accept_chunk(self, samples):
            rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
            # Misses quiet trailing speech (rms=0.02) after loud first sentence (rms=0.1)
            return PreviewStep(text="预览", is_endpoint=False, is_speech=rms > 0.05)

    class _FakeRecognizer:
        supports_live_draft = False
        supports_two_pass = True
        preview_engine = _SelectivePreview()

        def __init__(self):
            self.calls = 0

        def debug_context(self): return {}
        def reset_live_draft(self): pass

        def transcribe_segment(self, audio, model_id, *, cancel_event=None):
            del audio, model_id, cancel_event
            self.calls += 1
            return f"第{self.calls}句。"

        def transcribe(self, audio, model_id, *, cancel_event=None):
            return self.transcribe_segment(audio, model_id, cancel_event=cancel_event)

    class _FakePaster:
        def __init__(self): self.pasted = []
        def paste(self, text, target): self.pasted.append((text, target))

    machine = StateMachine()
    machine.transition_to(AppState.MODEL_LOADING)
    machine.transition_to(AppState.READY)
    paster = _FakePaster()
    session = VoiceSession(machine, recorder, _FakeRecognizer(), paster)
    session.start(target_window=1, model_id=ModelId.CPU)
    cb = sd.last_stream.callback
    # First loud sentence + 1000ms silence -> finalized
    for _ in range(4):
        cb(np.full((3_200, 1), 0.1, dtype=np.float32), 3_200, None, None)
        session.preview()
    for _ in range(5):
        cb(np.zeros((3_200, 1), dtype=np.float32), 3_200, None, None)
        session.preview()
    # Trailing quiet short sentence (rms=0.02, missed by VAD)
    for _ in range(3):
        cb(np.full((3_200, 1), 0.02, dtype=np.float32), 3_200, None, None)
        session.preview()
    text = session.stop()
    assert text == "第1句。第2句。"
    assert paster.pasted == [("第1句。第2句。", 1)]


def test_segment_store_session_isolation_safe_release_and_atomic_draft(tmp_path):
    store = SegmentStateStore(draft_dir=tmp_path)
    sid = store.start_session()
    seg1 = store.add_segment(sid, UtteranceSegmenter()._emit(16_000, forced=False) if False else type("S", (), {"start_frame": 0, "end_frame": 16_000, "preview_text": "p1", "forced_split": False})())
    assert seg1 is not None
    assert store.mark_refining(seg1.key)
    assert store.mark_finalized(seg1.key, "第一句。")
    assert store.draft_path is not None
    assert store.draft_path.read_text(encoding="utf-8") == "第一句。"

    # Safe release must preserve pre_roll (4000 frames)
    safe = store.safe_release_frame(
        pass1_cursor=24_000, pre_roll_frames=4_000, active_start_frame=18_000
    )
    assert safe == 12_000

    # Cancel bumps session and ignores late results from old session
    new_sid = store.cancel_session()
    assert new_sid > sid
    assert not store.mark_finalized(SegmentKey(sid, 1, 1), "stale")


def test_voice_session_two_pass_releases_pcm_and_blocks_paste_on_failed_segment(tmp_path):
    sd = _FakeSoundDevice()
    recorder = AudioRecorder(sounddevice=sd, sample_rate=16_000)

    class _FakePreview:
        def reset_session(self):
            pass

        def reset_utterance(self):
            pass

        def accept_chunk(self, samples):
            rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
            return PreviewStep(text="预览", is_endpoint=False, is_speech=rms > 0.05)

        def flush(self):
            return ""

    class _FakeRecognizer:
        supports_live_draft = False
        supports_two_pass = True
        preview_engine = _FakePreview()

        def __init__(self, fail_second=False):
            self.calls = 0
            self.fail_second = fail_second

        def debug_context(self):
            return {}

        def reset_live_draft(self):
            pass

        def transcribe_segment(self, audio, model_id, *, cancel_event=None):
            del audio, model_id, cancel_event
            self.calls += 1
            if self.fail_second and self.calls == 2:
                raise RuntimeError("GPU refinement boom")
            return f"第{self.calls}句。"

        def transcribe(self, audio, model_id, *, cancel_event=None):
            return self.transcribe_segment(audio, model_id, cancel_event=cancel_event)

    class _FakePaster:
        def __init__(self):
            self.pasted = []

        def paste(self, text, target_window):
            self.pasted.append((text, target_window))

    # Case 1: Happy path with PCM release + final merge
    machine = StateMachine()
    machine.transition_to(AppState.MODEL_LOADING)
    machine.transition_to(AppState.READY)
    paster = _FakePaster()
    recognizer = _FakeRecognizer()
    session = VoiceSession(
        machine, recorder, recognizer, paster, draft_dir=tmp_path
    )
    session.start(target_window=99, model_id=ModelId.GPU)
    cb = sd.last_stream.callback
    # First sentence: 1.2s loud + 1.0s silence
    for _ in range(6):
        cb(np.full((3_200, 1), 0.1, dtype=np.float32), 3_200, None, None)
        session.preview()
    for _ in range(5):
        cb(np.zeros((3_200, 1), dtype=np.float32), 3_200, None, None)
        session.preview()
    # Second sentence (tail)
    for _ in range(4):
        cb(np.full((3_200, 1), 0.1, dtype=np.float32), 3_200, None, None)
    text = session.stop()
    assert text == "第1句。第2句。"
    assert paster.pasted == [("第1句。第2句。", 99)]
    assert session.state is AppState.READY

    # Case 2: Failed segment must NOT paste partial text
    paster2 = _FakePaster()
    session2 = VoiceSession(
        machine, recorder, _FakeRecognizer(fail_second=True), paster2, draft_dir=tmp_path
    )
    session2.start(target_window=99, model_id=ModelId.GPU)
    cb2 = sd.last_stream.callback
    for _ in range(6):
        cb2(np.full((3_200, 1), 0.1, dtype=np.float32), 3_200, None, None)
        session2.preview()
    for _ in range(5):
        cb2(np.zeros((3_200, 1), dtype=np.float32), 3_200, None, None)
        session2.preview()
    for _ in range(4):
        cb2(np.full((3_200, 1), 0.1, dtype=np.float32), 3_200, None, None)
    with pytest.raises(FinalRecognitionError, match="GPU refinement boom"):
        session2.stop()
    assert paster2.pasted == []
    assert session2.state is AppState.RETRY_PENDING

    # Export and retry must succeed while preserving already-finalized prefix
    export_wav = tmp_path / "failed.wav"
    session2.export_failed_recording(export_wav, audio_only=True)
    assert export_wav.is_file()
    recovered = session2.retry()
    assert recovered == "第1句。第3句。"
    assert paster2.pasted == [("第1句。第3句。", 99)]
    assert session2.state is AppState.READY


def test_merge_oldest_queued_preserves_order_and_pcm_release_safety():
    store = SegmentStateStore()
    sid = store.start_session()
    spans = [
        type("S", (), {"start_frame": i * 16_000, "end_frame": (i + 1) * 16_000, "preview_text": f"p{i}", "forced_split": False})()
        for i in range(5)
    ]
    recs = [store.add_segment(sid, s) for s in spans]
    assert store.mark_refining(recs[0].key)
    merged = store.merge_oldest_queued(sid, max_frames=64_000)
    assert merged is not None
    assert merged.key.segment_id == recs[1].key.segment_id
    assert merged.key.revision == 2

    # Finalizing seg 0 and seg 3 must NOT advance safe release past merged seg 1
    assert store.mark_finalized(recs[0].key, "一")
    assert store.mark_refining(recs[3].key)
    assert store.mark_finalized(recs[3].key, "四")
    safe = store.safe_release_frame(
        pass1_cursor=96_000, pre_roll_frames=4_000, active_start_frame=None
    )
    assert safe <= merged.start_frame

    assert store.mark_refining(merged.key)
    assert store.mark_finalized(merged.key, "二三")
    assert store.mark_refining(recs[4].key)
    assert store.mark_finalized(recs[4].key, "五")
    assert store.finalized_text() == "一二三四五"


def test_join_segment_texts_cleans_boundary_periods_without_dropping_words():
    from vim2.two_pass import _join_segment_texts

    assert (
        _join_segment_texts(
            [
                "需要清理掉，然后。",
                "把所有的信息都。",
                "移动到。",
                "同目录下面。",
            ]
        )
        == "需要清理掉，然后，把所有的信息都移动到同目录下面。"
    )
    assert (
        _join_segment_texts(["无文字。", "字可提取。"])
        == "无文字。字可提取。"
    )
    assert (
        _join_segment_texts(["给我一个。", "一个详细的汇总。"])
        == "给我一个一个详细的汇总。"
    )
    assert (
        _join_segment_texts(["如果原文件存在，也可以。", "可以删除。"])
        == "如果原文件存在，也可以。可以删除。"
    )
    assert (
        _join_segment_texts(["第一句完了。", "第二句开始。"])
        == "第一句完了。第二句开始。"
    )
    assert (
        _join_segment_texts(["睡眠的话，一般都是", "是过去都是十二点以后睡。"])
        == "睡眠的话，一般都是过去都是十二点以后睡。"
    )


def test_streaming_preview_engine_switches_vad_threshold_for_public_place_mode(
    tmp_path,
) -> None:
    from types import SimpleNamespace

    from vim2.streaming_preview import (
        NORMAL_VAD_THRESHOLD,
        PUBLIC_PLACE_VAD_THRESHOLD,
        StreamingPreviewEngine,
    )

    vad_file = tmp_path / "silero_vad.onnx"
    vad_file.write_bytes(b"fake")
    created_thresholds: list[float] = []

    class _FakeVadConfig:
        def __init__(self) -> None:
            self.silero_vad = SimpleNamespace(
                model="",
                threshold=0.0,
                min_silence_duration=0.0,
                min_speech_duration=0.0,
                window_size=0,
                max_speech_duration=0.0,
            )
            self.sample_rate = 16_000
            self.num_threads = 1
            self.provider = "cpu"

    class _FakeVad:
        def reset(self) -> None:
            pass

    def _create_vad(cfg, buffer_size_in_seconds=60):
        del buffer_size_in_seconds
        created_thresholds.append(cfg.silero_vad.threshold)
        return _FakeVad()

    fake_sherpa = SimpleNamespace(
        VadModelConfig=_FakeVadConfig,
        VoiceActivityDetector=_create_vad,
    )
    engine = StreamingPreviewEngine(
        preview_model_dir=None,
        vad_model_path=vad_file,
        sherpa_module=fake_sherpa,
    )
    engine.load()
    assert engine.vad_threshold == NORMAL_VAD_THRESHOLD
    assert created_thresholds == [NORMAL_VAD_THRESHOLD]

    engine.set_public_place_mode(True)
    assert engine.vad_threshold == PUBLIC_PLACE_VAD_THRESHOLD
    assert created_thresholds == [NORMAL_VAD_THRESHOLD, PUBLIC_PLACE_VAD_THRESHOLD]

    engine.set_public_place_mode(True)
    assert len(created_thresholds) == 2

    engine.set_public_place_mode(False)
    assert engine.vad_threshold == NORMAL_VAD_THRESHOLD
    assert created_thresholds[-1] == NORMAL_VAD_THRESHOLD



def test_finalized_segments_preserve_legitimate_repeated_words():
    from vim2.two_pass import SegmentSpan

    store = SegmentStateStore()
    sid = store.start_session()
    first = store.add_segment(sid, SegmentSpan(0, 16_000, "", False))
    second = store.add_segment(sid, SegmentSpan(16_000, 32_000, "", False))
    assert first is not None and second is not None
    store.mark_finalized(first.key, "我喜欢北京。")
    store.mark_finalized(second.key, "北京很美。")

    assert store.finalized_text() == "我喜欢北京。北京很美。"


@pytest.mark.parametrize("cancel_retry", [True, False])
def test_expanded_context_retry_handles_cancellation_and_logs_failure(
    cancel_retry, caplog
):
    from vim2.two_pass import SegmentSpan

    cancel_event = threading.Event()

    class _Recognizer:
        def __init__(self):
            self.calls = 0

        def transcribe(self, audio, model_id, *, cancel_event=None):
            self.calls += 1
            if self.calls == 1:
                return "短"
            if cancel_retry:
                cancel_event.set()
                raise TranscriptionCancelled()
            raise RuntimeError("expanded recognition failed")

    sounddevice = _FakeSoundDevice()
    recorder = AudioRecorder(sounddevice=sounddevice, tail_drain_seconds=0)
    recorder.start()
    sounddevice.last_stream.callback(
        np.full((24_000, 1), 0.1, dtype=np.float32), 24_000, None, None
    )
    session = VoiceSession(StateMachine(), recorder, _Recognizer(), None)
    sid = session._segment_store.start_session()
    record = session._segment_store.add_segment(
        sid, SegmentSpan(8_000, 16_000, "这是完整的预览", False)
    )
    work_queue = queue.Queue()
    work_queue.put(record)
    work_queue.put(None)
    try:
        session._run_two_pass_worker(sid, work_queue, cancel_event)
        if cancel_retry:
            assert cancel_event.is_set()
            assert session._segment_store.finalized_text() == ""
        else:
            assert session._segment_store.finalized_text() == "短"
            assert "expanded recognition failed" in caplog.text
    finally:
        recorder.cancel()
