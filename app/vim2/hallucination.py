from __future__ import annotations

from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

_MAX_UNIT_LENGTH = 24
_MIN_REPEATS_LEN1 = 12
_MIN_REPEATS_LEN2 = 6
_MIN_REPEATS_MULTI = 5
_MIN_SPAN_CHARS_MULTI = 15


@dataclass(frozen=True, slots=True)
class RepetitionSpan:
    start: int
    end: int
    unit_length: int
    repeat_count: int
    suppressed_chars: int


@dataclass(frozen=True, slots=True)
class HallucinationSuppressionResult:
    text: str
    detected: bool
    original_length: int
    output_length: int
    suppressed_chars: int
    spans: tuple[RepetitionSpan, ...] = ()


def _is_digits_only(unit: str) -> bool:
    return all(ch.isdigit() or ch in ",._ " for ch in unit) and any(
        ch.isdigit() for ch in unit
    )


def _match_extreme_repetition(
    text: str,
    start: int,
) -> tuple[int, int, int] | None:
    """Return (end, unit_length, repeat_count) if an extreme loop starts at `start`."""
    n = len(text)
    remaining = n - start
    if remaining < _MIN_REPEATS_LEN1:
        return None

    max_unit = min(_MAX_UNIT_LENGTH, remaining // _MIN_REPEATS_MULTI)
    if max_unit < 1:
        max_unit = 1

    for unit_len in range(1, max_unit + 1):
        unit = text[start : start + unit_len]
        if not unit.strip() or _is_digits_only(unit):
            continue

        min_repeats = (
            _MIN_REPEATS_LEN1
            if unit_len == 1
            else (_MIN_REPEATS_LEN2 if unit_len == 2 else _MIN_REPEATS_MULTI)
        )
        if start + unit_len * min_repeats > n:
            continue
        # Fast pre-check before looping.
        if text[start + unit_len : start + unit_len * 2] != unit:
            continue

        pos = start + unit_len
        count = 1
        while pos + unit_len <= n and text[pos : pos + unit_len] == unit:
            pos += unit_len
            count += 1

        span_chars = pos - start
        if count < min_repeats:
            continue
        if unit_len >= 3 and span_chars < _MIN_SPAN_CHARS_MULTI:
            continue
        # Pure punctuation loops must be genuinely long (avoid touching "..." / "……").
        if not any(ch.isalnum() for ch in unit) and span_chars < 24:
            continue

        # Trim a trailing truncated prefix of the repeated unit (e.g. "包括示" after "包括示例词，"×102).
        end = pos
        if unit_len >= 4 and pos < n:
            prefix_len = 0
            max_prefix = min(unit_len - 1, n - pos)
            while (
                prefix_len < max_prefix
                and text[pos + prefix_len] == unit[prefix_len]
            ):
                prefix_len += 1
            if prefix_len >= 3 or (prefix_len >= 2 and pos + prefix_len == n):
                end = pos + prefix_len
        elif unit_len >= 2 and pos < n:
            prefix_len = 0
            max_prefix = min(unit_len - 1, n - pos)
            while (
                prefix_len < max_prefix
                and text[pos + prefix_len] == unit[prefix_len]
            ):
                prefix_len += 1
            if prefix_len >= 2 and pos + prefix_len == n:
                end = pos + prefix_len

        return end, unit_len, count

    return None


def suppress_repetition_hallucinations(
    text: str,
    *,
    log_event: bool = True,
) -> HallucinationSuppressionResult:
    """Detect and suppress extreme consecutive n-gram ASR repetition hallucinations."""
    if len(text) < _MIN_REPEATS_LEN1:
        return HallucinationSuppressionResult(
            text=text,
            detected=False,
            original_length=len(text),
            output_length=len(text),
            suppressed_chars=0,
        )

    out_parts: list[str] = []
    spans: list[RepetitionSpan] = []
    i = 0
    n = len(text)

    while i < n:
        match = _match_extreme_repetition(text, i)
        if match is not None:
            end, unit_len, count = match
            spans.append(
                RepetitionSpan(
                    start=i,
                    end=end,
                    unit_length=unit_len,
                    repeat_count=count,
                    suppressed_chars=end - i,
                )
            )
            i = end
            continue
        out_parts.append(text[i])
        i += 1

    if not spans:
        return HallucinationSuppressionResult(
            text=text,
            detected=False,
            original_length=n,
            output_length=n,
            suppressed_chars=0,
        )

    cleaned = "".join(out_parts).strip()
    suppressed_chars = sum(span.suppressed_chars for span in spans)
    result = HallucinationSuppressionResult(
        text=cleaned,
        detected=True,
        original_length=n,
        output_length=len(cleaned),
        suppressed_chars=suppressed_chars,
        spans=tuple(spans),
    )
    if log_event:
        logger.warning(
            "ASR repetition hallucination suppressed: spans=%d orig_len=%d "
            "out_len=%d suppressed_chars=%d max_repeats=%d unit_lengths=%s",
            len(result.spans),
            result.original_length,
            result.output_length,
            result.suppressed_chars,
            max(span.repeat_count for span in result.spans),
            [span.unit_length for span in result.spans],
        )
    return result


class RepetitionHallucinationSuppressor:
    """Stage 2 post-ASR processor that strips extreme n-gram repetition loops."""

    def __init__(self) -> None:
        self._last_result: HallucinationSuppressionResult | None = None

    @property
    def last_result(self) -> HallucinationSuppressionResult | None:
        return self._last_result

    def process(self, text: str) -> str:
        result = suppress_repetition_hallucinations(text)
        self._last_result = result
        return result.text
