from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
import pytest

from vim2.config import Settings, SettingsRepository
from vim2.models import ModelId
from vim2.paths import AppPaths
from vim2.polish import (
    POLISH_MODEL_SPECS,
    LlamaServerManager,
    LocalLlmPolisher,
    PolishDevice,
    PolishModelId,
    PolishOutcome,
    PolishUnavailableError,
    _extract_reference_candidates,
    has_llama_cuda_backend,
    load_polish_prompt,
    validate_polish_setup,
)
from vim2.postprocessing import create_text_postprocessor
from vim2.state import AppState
from vim2.ui import DesktopView


class _FakeProcess:
    def __init__(self, *, exit_code: int | None = None) -> None:
        self._exit_code = exit_code
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self._exit_code

    def terminate(self) -> None:
        self.terminated = True
        self._exit_code = 0

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        if self._exit_code is None:
            self._exit_code = 0
        return self._exit_code

    def kill(self) -> None:
        self.killed = True
        self._exit_code = -9


class _FakePolishServer:
    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.device = PolishDevice.OFF
        self.model_id = PolishModelId.QWEN3_1_7B
        self.is_running = False
        self.base_url: str | None = None
        self.fail_with = fail_with
        self.configure_calls: list[tuple[PolishDevice, PolishModelId]] = []
        self.stopped = 0

    def configure(
        self,
        device: PolishDevice,
        model_id: PolishModelId,
    ) -> None:
        self.configure_calls.append((device, model_id))
        if self.fail_with is not None and device is not PolishDevice.OFF:
            raise self.fail_with
        self.device = device
        self.model_id = model_id
        self.is_running = device is not PolishDevice.OFF
        self.base_url = "http://127.0.0.1:18080" if self.is_running else None

    def stop(self) -> None:
        self.stopped += 1
        self.device = PolishDevice.OFF
        self.is_running = False
        self.base_url = None


def _setup_polish_files(
    tmp_path: Path,
    *,
    models: tuple[PolishModelId, ...] = (PolishModelId.QWEN3_1_7B,),
    with_cuda: bool = False,
) -> AppPaths:
    paths = AppPaths.from_root(tmp_path)
    paths.llama_runtime_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    (paths.llama_runtime_dir / exe_name).write_bytes(b"stub")
    if with_cuda:
        (paths.llama_runtime_dir / "ggml-cuda.dll").write_bytes(b"stub")
    paths.polish_models_dir.mkdir(parents=True, exist_ok=True)
    for model_id in models:
        spec = POLISH_MODEL_SPECS[model_id]
        (paths.polish_models_dir / spec.filename).write_bytes(b"gguf")
    return paths


def test_validate_polish_setup_uses_single_shared_gguf_for_cpu_and_gpu(
    tmp_path: Path,
) -> None:
    paths = _setup_polish_files(
        tmp_path,
        models=(PolishModelId.QWEN3_1_7B,),
        with_cuda=False,
    )

    assert validate_polish_setup(paths, PolishDevice.OFF, PolishModelId.QWEN3_1_7B) == []
    assert validate_polish_setup(paths, PolishDevice.CPU, PolishModelId.QWEN3_1_7B) == []
    assert not has_llama_cuda_backend(paths)
    gpu_errors = validate_polish_setup(
        paths, PolishDevice.GPU, PolishModelId.QWEN3_1_7B
    )
    assert any("CUDA" in error for error in gpu_errors)

    (paths.llama_runtime_dir / "ggml-cuda.dll").write_bytes(b"stub")
    assert has_llama_cuda_backend(paths)
    assert validate_polish_setup(paths, PolishDevice.GPU, PolishModelId.QWEN3_1_7B) == []


def test_llama_server_command_respects_cpu_and_4gb_gpu_layer_budget(
    tmp_path: Path,
) -> None:
    paths = _setup_polish_files(
        tmp_path,
        models=(PolishModelId.QWEN3_1_7B,),
        with_cuda=True,
    )
    launched_commands: list[list[str]] = []
    processes: list[_FakeProcess] = []

    def fake_start(command: list[str], *, cwd: Path):
        del cwd
        launched_commands.append(command)
        proc = _FakeProcess()
        processes.append(proc)
        return proc

    manager_4gb = LlamaServerManager(
        paths,
        process_starter=fake_start,
        health_checker=lambda _url: True,
        vram_gb_provider=lambda: 4.0,
    )

    manager_4gb.configure(PolishDevice.CPU, PolishModelId.QWEN3_1_7B)
    assert "-ngl" in launched_commands[-1]
    assert launched_commands[-1][launched_commands[-1].index("-ngl") + 1] == "0"
    assert "--log-disable" in launched_commands[-1]

    manager_4gb.configure(PolishDevice.GPU, PolishModelId.QWEN3_1_7B)
    assert processes[0].terminated
    assert launched_commands[-1][launched_commands[-1].index("-ngl") + 1] == "22"

    manager_4gb.stop()
    assert not manager_4gb.is_running
    assert processes[-1].terminated


def test_llama_server_raises_unavailable_when_model_missing(
    tmp_path: Path,
) -> None:
    paths = _setup_polish_files(tmp_path, models=(), with_cuda=False)
    manager = LlamaServerManager(paths, health_checker=lambda _url: True)

    with pytest.raises(PolishUnavailableError, match="缺少润色模型文件"):
        manager.configure(PolishDevice.CPU, PolishModelId.QWEN3_1_7B)


def test_local_polisher_preserves_structured_output_and_injects_hotwords() -> None:
    server = _FakePolishServer()
    server.configure(PolishDevice.CPU, PolishModelId.QWEN3_1_7B)
    captured_payloads: list[dict[str, object]] = []
    polishing_notified = []

    def fake_post(
        url: str,
        payload: dict[str, object],
        timeout_seconds: float,
    ) -> dict[str, object]:
        assert url.endswith("/v1/chat/completions")
        assert timeout_seconds == pytest.approx(10.0)
        captured_payloads.append(payload)
        structured = "今天安排：\n1. 完成VIM2语音润色功能\n2. 运行三项回归测试"
        return {
            "choices": [
                {
                    "message": {
                        "content": f"<think>internal</think>{json.dumps({'text': structured}, ensure_ascii=False)}"
                    }
                }
            ]
        }

    polisher = LocalLlmPolisher(
        server,  # type: ignore[arg-type]
        hotwords_provider=lambda: ("VIM2", "Fun-ASR"),
        on_polishing=lambda device: polishing_notified.append(device),
        http_requester=fake_post,
    )
    pipeline = create_text_postprocessor(
        normalize_numbers=True,
        polisher=polisher,
    )

    result = pipeline.process(
        "今天安排第一完成维爱木二语音润色功能第二运行三项回归测试",
        reference_text="今天安排第一完成VIM2语音润色功能第二运行三项回归测试",
    )

    assert polishing_notified == [PolishDevice.CPU]
    assert result == "今天安排：\n1. 完成 VIM2语音润色功能\n2. 运行3项回归测试"
    system_message = captured_payloads[0]["messages"][0]["content"]  # type: ignore[index]
    user_message = captured_payloads[0]["messages"][1]["content"]  # type: ignore[index]
    assert "VIM2" in system_message
    assert "Fun-ASR" in system_message
    assert "候选用词：" in user_message
    assert "“成维爱木二语”或“成VIM2语”" in user_message
    assert captured_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured_payloads[0]["temperature"] == 0.0


def test_local_polisher_skips_short_text_and_fails_open_on_error_or_hallucination() -> None:
    server = _FakePolishServer()
    server.configure(PolishDevice.CPU, PolishModelId.QWEN3_1_7B)
    called = []

    def failing_post(url, payload, timeout):
        del url, payload, timeout
        called.append(True)
        raise TimeoutError("timed out")

    polisher = LocalLlmPolisher(
        server,  # type: ignore[arg-type]
        http_requester=failing_post,
    )
    assert polisher.process("好的") == "好的"
    assert called == []

    raw = "请帮我检查这段语音识别的错别字"
    assert polisher.process(raw) == raw
    assert len(called) == 1

    hallucinating_polisher = LocalLlmPolisher(
        server,  # type: ignore[arg-type]
        http_requester=lambda _u, _p, _t: {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"text": "当然可以，这里是一篇很长很长的回答" * 10},
                            ensure_ascii=False,
                        )
                    }
                }
            ]
        },
    )
    assert hallucinating_polisher.process(raw) == raw

    over_deleting_polisher = LocalLlmPolisher(
        server,  # type: ignore[arg-type]
        http_requester=lambda _u, _p, _t: {
            "choices": [{"message": {"content": "13800138000"}}]
        },
    )
    phone_raw = "我现在来测试一下，13800138000"
    assert over_deleting_polisher.process(phone_raw) == phone_raw

    tail_drop_polisher = LocalLlmPolisher(
        server,  # type: ignore[arg-type]
        http_requester=lambda _u, _p, _t: {
            "choices": [{"message": {"content": "我刚才说了这个可以吗？最后没有。"}}]
        },
    )
    tail_raw = "我刚才说了这个可以吗？最后没有。输出任何一个字。"
    assert tail_drop_polisher.process(tail_raw) == tail_raw

    answering_polisher = LocalLlmPolisher(
        server,  # type: ignore[arg-type]
        http_requester=lambda _u, _p, _t: {
            "choices": [{"message": {"content": "好的，代码位于 polish.py 模块中。"}}]
        },
    )
    question_raw = "在哪个文件里面提供了大模型润色的能力？"
    assert answering_polisher.process(question_raw) == question_raw

    off_topic_polisher = LocalLlmPolisher(
        server,  # type: ignore[arg-type]
        http_requester=lambda _u, _p, _t: {
            "choices": [{"message": {"content": "明天北京天气晴朗气温二十度适合出行。"}}]
        },
    )
    assert off_topic_polisher.process(question_raw) == question_raw

    negation_flip_polisher = LocalLlmPolisher(
        server,  # type: ignore[arg-type]
        http_requester=lambda _u, _p, _t: {
            "choices": [{"message": {"content": "现在发送密码呀"}}]
        },
    )
    assert negation_flip_polisher.process("现在不要发送密码") == "现在不要发送密码"

    digit_corrupt_polisher = LocalLlmPolisher(
        server,  # type: ignore[arg-type]
        http_requester=lambda _u, _p, _t: {
            "choices": [{"message": {"content": "请拨打 13800138999"}}]
        },
    )
    assert digit_corrupt_polisher.process("请拨打 13800138000") == "请拨打 13800138000"

    qmark_drop_polisher = LocalLlmPolisher(
        server,  # type: ignore[arg-type]
        http_requester=lambda _u, _p, _t: {
            "choices": [{"message": {"content": "当前这个模型有没有可以进一步提高中英文输入的问题"}}]
        },
    )
    assert (
        qmark_drop_polisher.process("当前这个模型有没有可以进一步提高中英文输入的问题？")
        == "当前这个模型有没有可以进一步提高中英文输入的问题？"
    )

    subject_drop_polisher = LocalLlmPolisher(
        server,  # type: ignore[arg-type]
        http_requester=lambda _u, _p, _t: {
            "choices": [{"message": {"content": "已经找不到了。"}}]
        },
    )
    assert subject_drop_polisher.process("我已经找不到了。") == "我已经找不到了。"


def test_local_polisher_chunks_long_text_to_avoid_context_overflow() -> None:
    server = _FakePolishServer()
    server.configure(PolishDevice.CPU, PolishModelId.QWEN3_1_7B)
    seen_chunks: list[str] = []

    def echo_post(_url, payload, _timeout):
        user_msg = payload["messages"][1]["content"]
        chunk = user_msg.split("原文：", 1)[1].rsplit("\n润色：", 1)[0]
        seen_chunks.append(chunk)
        return {"choices": [{"message": {"content": chunk}}]}

    polisher = LocalLlmPolisher(
        server,  # type: ignore[arg-type]
        http_requester=echo_post,
    )
    long_text = "这是一个很长的测试句子用于验证自动分段润色功能。" * 18
    result = polisher.process(long_text)
    assert len(seen_chunks) >= 2
    assert result == long_text


def test_extract_reference_candidates_preserves_full_english_words() -> None:
    pairs = _extract_reference_candidates(
        "请做一个 cimmit 并检查 Left Alt",
        "请做一个 commit 并检查 Left Alt",
    )
    assert ("cimmit", "commit") in pairs

    mixed = _extract_reference_candidates(
        "当前这个模型有没有可以进一步提高中频文和输入的问题。",
        "当前这个模型有没有可以进一步提高中英文",
    )
    assert ("中频文", "中英文") in mixed

    prefix_missing = _extract_reference_candidates(
        "放在单独的down里面",
        "放在单独的 markdown",
    )
    assert any("down" in a and "markdown" in b for a, b in prefix_missing)


def test_load_polish_prompt_reads_custom_file_and_ignores_comments(
    tmp_path: Path,
) -> None:
    prompt_file = tmp_path / "polish_prompt.txt"
    prompt_file.write_text(
        "# comment line\n自定义中英文润色提示词\n",
        encoding="utf-8",
    )
    assert load_polish_prompt(prompt_file) == "自定义中英文润色提示词"
    assert "中英文混合" in load_polish_prompt(tmp_path / "missing.txt")


def test_load_polish_prompt_falls_back_on_invalid_encoding(tmp_path, caplog) -> None:
    prompt_file = tmp_path / "polish_prompt.txt"
    prompt_file.write_bytes(b"\xff")

    assert "中英文混合" in load_polish_prompt(prompt_file)
    assert "Failed to read polish prompt file" in caplog.text


@pytest.mark.parametrize(
    ("original", "output"),
    [
        ("不要发送密码，也不能删除文件", "发送密码，也不能删除文件"),
        ("不要发送密码，不要删除文件", "发送密码，不要删除文件"),
    ],
)
def test_local_polisher_rejects_loss_of_individual_negations(original, output) -> None:
    server = _FakePolishServer()
    server.configure(PolishDevice.CPU, PolishModelId.QWEN3_1_7B)
    polisher = LocalLlmPolisher(
        server,  # type: ignore[arg-type]
        http_requester=lambda _u, _p, _t: {
            "choices": [{"message": {"content": output}}]
        },
    )

    assert polisher.process(original) == original


@pytest.mark.parametrize("punctuation", ["!", "！"])
def test_local_polisher_restores_question_from_exclamation(punctuation) -> None:
    server = _FakePolishServer()
    server.configure(PolishDevice.CPU, PolishModelId.QWEN3_1_7B)
    polisher = LocalLlmPolisher(
        server,  # type: ignore[arg-type]
        http_requester=lambda _u, _p, _t: {
            "choices": [{"message": {"content": "现在可以开始吗" + punctuation}}]
        },
    )

    assert polisher.process("现在可以开始吗？") == "现在可以开始吗？"


def test_controller_switches_polish_device_and_model_without_restarting(
    tmp_path: Path,
) -> None:
    from test_controller import _controller

    controller, _, _, _, notifications, _ = _controller(tmp_path, [])
    polish_server = _FakePolishServer()
    controller._polish_server = polish_server
    controller.start()
    assert controller.state is AppState.READY

    controller.set_polish_device(PolishDevice.CPU)
    assert controller.polish_device is PolishDevice.CPU
    assert polish_server.configure_calls[-1] == (
        PolishDevice.CPU,
        PolishModelId.QWEN3_1_7B,
    )

    controller.set_polish_device(PolishDevice.GPU)
    assert controller.polish_device is PolishDevice.GPU
    assert polish_server.configure_calls[-1] == (
        PolishDevice.GPU,
        PolishModelId.QWEN3_1_7B,
    )

    controller.set_polish_device(PolishDevice.OFF)
    assert controller.polish_device is PolishDevice.OFF
    assert not polish_server.is_running
    assert notifications.errors == []

    controller.shutdown()
    assert polish_server.stopped == 1


def test_controller_startup_polish_failure_degrades_to_off_without_blocking_asr(
    tmp_path: Path,
) -> None:
    from test_controller import _controller

    controller, _, _, _, notifications, _ = _controller(tmp_path, [])
    controller._settings = Settings(
        selected_model=ModelId.CPU,
        polish_device=PolishDevice.CPU,
        polish_model=PolishModelId.QWEN3_1_7B,
    )
    controller._polish_server = _FakePolishServer(
        fail_with=PolishUnavailableError("缺少润色模型文件")
    )

    controller.start()

    assert controller.state is AppState.READY
    assert controller.polish_device is PolishDevice.OFF
    assert any("缺少润色模型文件" in msg for msg in notifications.warnings)


def test_desktop_view_polish_menu_reflects_availability_and_selection() -> None:
    from vim2.polish import PolishMode

    _app = QApplication.instance() or QApplication([])
    view = DesktopView()
    try:
        view.bind_polish_availability(lambda: False)
        view.render_state(AppState.READY, ModelId.CPU)
        view.render_polish(PolishDevice.CPU, PolishModelId.QWEN3_1_7B)

        assert view.polish_menu.title() == "文字润色：CPU · Qwen3-1.7B · 保守润色"
        assert view.polish_cpu_action.isChecked()
        assert view.polish_mode_faithful_action.isChecked()
        assert not view.polish_gpu_action.isEnabled()
        assert "未检测到 CUDA" in view.polish_gpu_action.text()

        view.render_polish(
            PolishDevice.CPU,
            PolishModelId.QWEN3_1_7B,
            mode=PolishMode.AI_PROMPT,
        )
        assert (
            view.polish_menu.title()
            == "文字润色：CPU · Qwen3-1.7B · AI 提示词润色"
        )
        assert view.polish_mode_ai_prompt_action.isChecked()
        assert view.polish_mode_ai_prompt_action.text() == "模式：AI 提示词润色"

        view.render_polish(
            PolishDevice.CPU,
            PolishModelId.QWEN3_1_7B,
            mode=PolishMode.READABLE,
        )
        assert (
            view.polish_menu.title()
            == "文字润色：CPU · Qwen3-1.7B · 流畅润色"
        )
        assert view.polish_mode_readable_action.isChecked()
        assert view.polish_mode_readable_action.text() == "模式：流畅润色"

        mode_texts = [
            a.text() for a in view.polish_menu.actions() if a.text().startswith("模式：")
        ]
        assert mode_texts == [
            "模式：保守润色（默认）",
            "模式：流畅润色",
            "模式：AI 提示词润色",
        ]
    finally:
        view.overlay.close()


def test_select_gpu_layers_adapts_to_live_free_vram() -> None:
    from vim2.polish import (
        DEFAULT_VRAM_RESERVE_GB,
        POLISH_MODEL_SPECS,
        PolishModelId,
        _select_gpu_layers,
    )

    spec_1_7b = POLISH_MODEL_SPECS[PolishModelId.QWEN3_1_7B]
    spec_4b = POLISH_MODEL_SPECS[PolishModelId.QWEN3_4B]
    # Plenty of free VRAM -> full GPU (no CPU offload)
    assert _select_gpu_layers(spec_4b, free_vram_gb=8.0) == 99
    # 4GB GPU after Fun-ASR-Nano (~2.04 GiB physical free):
    # Qwen3-1.7B fits completely on GPU, Qwen3-4B gets ~22/36 layers.
    assert (
        _select_gpu_layers(
            spec_1_7b,
            free_vram_gb=2.04,
            reserve_vram_gb=DEFAULT_VRAM_RESERVE_GB,
        )
        == 99
    )
    layers_4b = _select_gpu_layers(
        spec_4b,
        free_vram_gb=2.04,
        reserve_vram_gb=DEFAULT_VRAM_RESERVE_GB,
    )
    assert 20 <= layers_4b <= 24
    # Tight free VRAM -> partial hybrid offload
    hybrid_layers = _select_gpu_layers(spec_4b, free_vram_gb=1.1)
    assert 1 <= hybrid_layers < spec_4b.total_layers
    # Almost no free VRAM -> 0 layers on GPU
    assert _select_gpu_layers(spec_4b, free_vram_gb=0.2) == 0


def test_detect_free_gpu_vram_prefers_nvidia_smi_physical_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    from vim2 import polish as polish_mod

    def fake_run(cmd, **kwargs):
        del kwargs
        assert "nvidia-smi" in cmd[0]
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout="2096\n", stderr=""
        )

    monkeypatch.setattr(polish_mod.subprocess, "run", fake_run)
    assert polish_mod._detect_free_gpu_vram_gb() == pytest.approx(2096 / 1024.0)


def test_settings_repository_saves_polish_settings_and_migrates_legacy_0_6b(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home_dir))

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    settings_path = config_dir / "settings.json"
    settings_path.write_text(
        json.dumps(
            {
                "selected_model": ModelId.CPU.value,
                "polish_device": "cpu",
                "polish_model": "qwen3-0.6b-q4",
            }
        ),
        encoding="utf-8",
    )

    repo = SettingsRepository(config_dir)
    migrated = repo.load()
    assert migrated.polish_model is PolishModelId.QWEN3_1_7B

    repo.save_polish_settings(PolishDevice.GPU, PolishModelId.QWEN3_1_7B)
    loaded = repo.load()
    assert loaded.polish_device is PolishDevice.GPU
    assert loaded.polish_model is PolishModelId.QWEN3_1_7B
    assert loaded.selected_model is ModelId.CPU


def test_desktop_view_shows_brief_polish_feedback_and_interrupts_on_new_recording() -> None:
    _app = QApplication.instance() or QApplication([])
    view = DesktopView()
    try:
        view.render_state(AppState.FINALIZING, ModelId.GPU)
        view.show_polishing(PolishDevice.GPU)
        assert view.overlay.status_text == "GPU 润色中…"

        view.show_polish_result(
            PolishOutcome(
                status="modified",
                elapsed_seconds=0.13,
                original_length=39,
                output_length=32,
                device=PolishDevice.GPU,
            )
        )
        assert view.overlay.status_text == "GPU 已润色"
        assert "0.13s（39→32字）" in view.overlay.displayed_text
        assert view._polish_feedback_timer.interval() == 1000
        assert view._polish_feedback_timer.isActive()

        view.render_state(AppState.READY, ModelId.GPU)
        view.hide_overlay()
        assert view._polish_feedback_pending is True
        assert view._polish_feedback_timer.isActive()

        view.start_recording_timers(0, 0, 150)
        assert view._polish_feedback_pending is False
        assert not view._polish_feedback_timer.isActive()

        view.show_polish_loading(
            PolishDevice.GPU, PolishModelId.QWEN3_1_7B, switching=True
        )
        assert view.overlay.status_text == "正在切换润色模型"
        assert view.overlay.displayed_text == "GPU · Qwen3-1.7B"
        view.show_polish_ready(PolishDevice.GPU, PolishModelId.QWEN3_1_7B)
        assert view.overlay.status_text == "润色模型已就绪"
        assert view._polish_feedback_timer.isActive()
    finally:
        view.overlay.close()


def test_load_polish_prompt_hot_reloads_per_mode(tmp_path: Path) -> None:
    from vim2.polish import PolishMode, load_polish_prompt

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    base_file = config_dir / "polish_prompt.txt"
    ai_file = config_dir / "polish_prompt_ai_prompt.txt"
    readable_file = config_dir / "polish_prompt_readable.txt"

    base_file.write_text("# comment\n保守提示词A\n", encoding="utf-8")
    ai_file.write_text("# comment\nAI提示词B\n", encoding="utf-8")
    readable_file.write_text("# comment\n可读提示词C\n", encoding="utf-8")

    assert load_polish_prompt(base_file, mode=PolishMode.FAITHFUL) == "保守提示词A"
    assert load_polish_prompt(base_file, mode=PolishMode.AI_PROMPT) == "AI提示词B"
    assert load_polish_prompt(base_file, mode=PolishMode.READABLE) == "可读提示词C"

    # Hot reload after editing file
    ai_file.write_text("AI提示词B2\n", encoding="utf-8")
    assert load_polish_prompt(base_file, mode=PolishMode.AI_PROMPT) == "AI提示词B2"


def test_mode_aware_guardrails_allow_dedup_in_ai_prompt_but_block_corruption() -> None:
    from vim2.polish import PolishMode, _validate_polish_output

    repeated_neg = (
        "请帮我检查 app/vim2/polish.py，不要修改主目录，绝对不要修改主目录，也不要 push 到远程。"
    )
    deduped = "请检查 app/vim2/polish.py，不要修改主目录，也不要 push 到远程。"
    # Faithful rejects merged negation count; ai_prompt allows deduplicating repeated negations
    assert _validate_polish_output(repeated_neg, deduped, mode=PolishMode.FAITHFUL) == "negation_dropped"
    assert _validate_polish_output(repeated_neg, deduped, mode=PolishMode.AI_PROMPT) is None

    # Dropping ALL negations is still strictly blocked in ai_prompt mode
    dropped_all = "请检查 app/vim2/polish.py，修改主目录并 push 到远程。"
    assert _validate_polish_output(repeated_neg, dropped_all, mode=PolishMode.AI_PROMPT) == "negation_dropped"

    # Compound words containing 别 (like 识别/特别) must not trigger false negation_dropped,
    # and 未 counts as a valid negation preservation when rephrasing 还没有
    assert _validate_polish_output(
        "请定期扫描 debugging 目录下面的识别情况，分析各阶段优化点。",
        "请定期扫描 debugging 目录下的 ASR 结果，分析各阶段优化点。",
        mode=PolishMode.AI_PROMPT,
    ) is None
    assert _validate_polish_output(
        "标记当前正在进行中的、员工还没有参加的福利活动。",
        "标记当前进行中且员工未参加的福利活动。",
        mode=PolishMode.AI_PROMPT,
    ) is None

    # Repeated digits can be deduplicated in ai_prompt, but changing digits is blocked
    orig_num = "我需要 3 个模式，对，就是 3 个模式，分别处理不同场景。"
    assert _validate_polish_output(orig_num, "需要 3 个模式分别处理不同场景。", mode=PolishMode.AI_PROMPT) is None
    assert _validate_polish_output(orig_num, "需要 4 个模式分别处理不同场景。", mode=PolishMode.AI_PROMPT) == "digit_changed"

    # Assistant reply prefix and leaked reference hints remain blocked in all modes
    assert _validate_polish_output(orig_num, "好的，我来帮你实现 3 个模式。", mode=PolishMode.AI_PROMPT) == "assistant_prefix"
    assert _validate_polish_output(orig_num, "需要 3 个模式。候选用词：“模式”或“模版”", mode=PolishMode.READABLE) == "prompt_leak"


def test_chunked_polish_preserves_reference_candidates_and_reports_partial_fallback() -> None:
    from vim2.polish import PolishMode

    server = _FakePolishServer()
    server.configure(PolishDevice.GPU, PolishModelId.QWEN3_1_7B)

    chunk1 = "第一段在流逝分析的时候经常出现漏字，并且我们要持续观察长文本的分段处理效果。" + ("测试背景说明。" * 45)
    chunk2 = "第二段请帮我把这次改动做一个 cimmit，并检查一下 api 的日志输出是否正常。" + ("补充验证细节。" * 45)
    full_raw = chunk1 + chunk2
    full_ref = full_raw.replace("流逝分析", "流式分析").replace("cimmit", "commit")

    captured_prompts: list[str] = []
    outcomes: list[PolishOutcome] = []

    def fake_http(url: str, payload: dict[str, object], timeout: float) -> dict[str, object]:
        del url, timeout
        user_msg = payload["messages"][1]["content"]  # type: ignore[index]
        captured_prompts.append(str(user_msg))
        if len(captured_prompts) == 1:
            # First chunk succeeds
            return {"choices": [{"message": {"content": chunk1.replace("流逝分析", "流式分析")}}]}
        # Second chunk returns an assistant reply -> triggers fallback on chunk 2 only
        return {"choices": [{"message": {"content": "好的，我来帮你做 commit。"}}]}

    polisher = LocalLlmPolisher(
        server,
        mode=PolishMode.FAITHFUL,
        on_polished=outcomes.append,
        http_requester=fake_http,
    )
    out = polisher.process_with_reference(full_raw, reference_text=full_ref)

    assert len(captured_prompts) == 2
    assert "候选用词" in captured_prompts[0] and "流式" in captured_prompts[0]
    assert "候选用词" in captured_prompts[1] and "commit" in captured_prompts[1]
    assert "流式分析" in out
    assert "cimmit" in out  # chunk 2 fell back cleanly
    assert len(outcomes) == 1
    assert outcomes[0].status == "partial_fallback"
    assert outcomes[0].chunk_count == 2
    assert outcomes[0].fallback_chunks == 1


def test_controller_set_polish_mode_persists_and_notifies_callback(
    tmp_path: Path,
) -> None:
    from test_controller import _controller
    from vim2.polish import PolishMode

    controller, _, _, _, _, _ = _controller(tmp_path, [])
    seen_modes: list[PolishMode] = []
    controller._on_polish_mode_changed = seen_modes.append  # type: ignore[attr-defined]
    controller.start()

    controller.set_polish_mode(PolishMode.AI_PROMPT)
    assert controller.polish_mode is PolishMode.AI_PROMPT
    assert seen_modes == [PolishMode.AI_PROMPT]

    controller.set_polish_mode(PolishMode.READABLE)
    assert controller.polish_mode is PolishMode.READABLE
    assert seen_modes == [PolishMode.AI_PROMPT, PolishMode.READABLE]

