from __future__ import annotations

import logging

from vim2.hallucination import (
    RepetitionHallucinationSuppressor,
    suppress_repetition_hallucinations,
)
from vim2.postprocessing import create_text_postprocessor


def test_suppresses_extreme_filler_repetition_loop() -> None:
    raw = "如果我现在开启降噪的模式，这是为什么呢？" + ("那个" * 120)
    result = suppress_repetition_hallucinations(raw, log_event=False)

    assert result.detected is True
    assert result.text == "如果我现在开启降噪的模式，这是为什么呢？"
    assert result.suppressed_chars == 240
    assert len(result.spans) == 1
    assert result.spans[0].unit_length == 2
    assert result.spans[0].repeat_count == 120


def test_suppresses_phrase_repetition_loop_and_truncated_tail() -> None:
    prefix = "人讲话的时候会有很多重复的信息。"
    suffix = "甚至否定前面说过的一些话。"
    hallucination = ("包括示例词，" * 80) + "包括示"
    raw = prefix + hallucination + suffix

    result = suppress_repetition_hallucinations(raw, log_event=False)

    assert result.detected is True
    assert result.text == prefix + suffix
    assert result.suppressed_chars == len(hallucination)
    assert "示例词" not in result.text


def test_preserves_legitimate_short_repetitions_and_numbers() -> None:
    samples = [
        "对对对，我我我想说的是这个意思。",
        "哈哈哈哈，今天天气真不错。",
        "我们要一个一个排查，不要着急……",
        "预算大概是 100000000000000 元，请核对。",
    ]
    for sample in samples:
        result = suppress_repetition_hallucinations(sample, log_event=False)
        assert result.detected is False
        assert result.text == sample


def test_logging_records_metrics_without_leaking_user_text(caplog) -> None:
    secret_phrase = "绝密项目代号Alpha"
    raw = secret_phrase + ("那个" * 50)
    with caplog.at_level(logging.WARNING, logger="vim2.hallucination"):
        result = suppress_repetition_hallucinations(raw, log_event=True)

    assert result.detected is True
    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert "ASR repetition hallucination suppressed" in msg
    assert "suppressed_chars=100" in msg
    assert secret_phrase not in msg
    assert "那个" not in msg


def test_postprocessing_pipeline_suppresses_hallucination_before_polisher() -> None:
    seen_inputs: list[str] = []

    class _SpyPolisher:
        def process(self, text: str) -> str:
            seen_inputs.append(text)
            return text

    pipeline = create_text_postprocessor(
        normalize_numbers=False,
        polisher=_SpyPolisher(),
    )
    raw = "请检查一下日志。" + ("包括示例词，" * 40) + "包括示"
    output = pipeline.process(raw)

    assert seen_inputs == ["请检查一下日志。"]
    assert output == "请检查一下日志。"
    assert isinstance(pipeline._processors[0], RepetitionHallucinationSuppressor)
