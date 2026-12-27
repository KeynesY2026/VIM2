from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_PUNCTUATION_BREAKS = frozenset("。！？.!?")
_JOIN_STRIP_PERIOD_SUFFIXES = (
    "都",
    "把",
    "在",
    "到",
    "和",
    "与",
    "及",
    "以及",
    "关于",
    "一个",
    "这个",
    "那个",
    "所有",
    "全部",
)
_JOIN_COMMA_PERIOD_SUFFIXES = (
    "的",
    "然后",
    "但是",
    "所以",
    "因为",
    "如果",
    "或者",
    "而且",
    "并且",
    "第一",
    "第二",
    "第三",
    "首先",
    "其次",
    "最后",
    "比如",
    "例如",
    "另外",
)


def _dedup_boundary_overlap(stem: str, seg: str) -> str | None:
    """Deduplicate 1-3 char CJK stutter overlaps across segment boundaries."""
    for overlap_len in (3, 2, 1):
        if (
            len(stem) >= overlap_len
            and len(seg) > overlap_len
            and stem.endswith(seg[:overlap_len])
            and all(ch.isalnum() and not ch.isascii() for ch in seg[:overlap_len])
        ):
            if overlap_len == 1 and (
                (len(seg) >= 2 and seg[0] == seg[1])
                or (len(stem) >= 2 and stem[-1] == stem[-2])
            ):
                continue
            return stem + seg[overlap_len:]
    return None


def _join_segment_texts(segments: list[str]) -> str:
    """Merge Pass-2 outputs while cleaning incomplete phrase boundary periods and no-period stutters."""
    merged = ""
    for raw_seg in segments:
        seg = raw_seg.strip()
        if not seg:
            continue
        if not merged:
            merged = seg
            continue

        if merged.endswith(("。", ".")):
            stem = merged[:-1]
            if any(stem.endswith(suffix) for suffix in _JOIN_STRIP_PERIOD_SUFFIXES):
                merged = stem + seg
                continue
            if any(stem.endswith(suffix) for suffix in _JOIN_COMMA_PERIOD_SUFFIXES):
                merged = f"{stem}，{seg}"
                continue
        else:
            deduped = _dedup_boundary_overlap(merged, seg)
            if deduped is not None:
                merged = deduped
                continue

        merged += seg
    return merged


class SegmentStatus(StrEnum):
    ACTIVE = "active"
    SEALED = "sealed"
    QUEUED = "queued"
    REFINING = "refining"
    FINALIZED = "finalized"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SUPERSEDED = "superseded"


@dataclass(frozen=True, slots=True)
class SegmentKey:
    session_id: int
    segment_id: int
    revision: int = 1


@dataclass(frozen=True, slots=True)
class SegmentSpan:
    start_frame: int
    end_frame: int
    preview_text: str
    forced_split: bool = False


@dataclass(slots=True)
class SegmentRecord:
    key: SegmentKey
    start_frame: int
    end_frame: int
    preview_text: str
    final_text: str = ""
    status: SegmentStatus = SegmentStatus.QUEUED
    forced_split: bool = False
    error: str | None = None


class UtteranceSegmenter:
    """Soft sentence segmenter combining VAD silence, streaming punctuation, and max duration."""

    def __init__(
        self,
        *,
        sample_rate: int = 16_000,
        pre_roll_ms: int = 600,
        post_roll_ms: int = 200,
        silence_commit_ms: int = 950,
        min_commit_speech_ms: int = 300,
        punctuation_commit_ms: int = 8_000,
        punctuation_pause_ms: int = 160,
        soft_max_ms: int = 15_000,
        hard_max_ms: int = 18_000,
        seamless_gap_ms: int = 6_000,
    ) -> None:
        self._sample_rate = sample_rate
        self._pre_roll_frames = int(sample_rate * pre_roll_ms / 1000)
        self._post_roll_frames = int(sample_rate * post_roll_ms / 1000)
        self._silence_commit_frames = int(sample_rate * silence_commit_ms / 1000)
        self._min_commit_speech_frames = int(sample_rate * min_commit_speech_ms / 1000)
        self._punctuation_commit_frames = int(sample_rate * punctuation_commit_ms / 1000)
        self._punctuation_pause_frames = int(sample_rate * punctuation_pause_ms / 1000)
        self._soft_max_frames = int(sample_rate * soft_max_ms / 1000)
        self._hard_max_frames = int(sample_rate * hard_max_ms / 1000)
        self._seamless_gap_frames = int(sample_rate * seamless_gap_ms / 1000)
        self.reset()

    @property
    def pre_roll_frames(self) -> int:
        return self._pre_roll_frames

    @property
    def active_start_frame(self) -> int | None:
        return self._seg_start_frame

    def reset(self) -> None:
        self._seg_start_frame: int | None = None
        self._speech_frames = 0
        self._trailing_silence_frames = 0
        self._last_end_frame = 0
        self._last_emitted_end_frame = 0
        self._last_preview = ""
        self._has_any_speech = False
        self._seg_peak_rms = 0.0

    def feed(
        self,
        samples: np.ndarray,
        *,
        start_frame: int,
        is_speech: bool,
        preview_text: str,
        is_endpoint: bool = False,
    ) -> SegmentSpan | None:
        frame_count = len(samples)
        if frame_count == 0:
            return None
        end_frame = start_frame + frame_count
        self._last_end_frame = end_frame
        cleaned_preview = preview_text.strip()
        if cleaned_preview:
            self._last_preview = cleaned_preview

        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        if is_speech:
            self._has_any_speech = True
            if self._seg_start_frame is None:
                if (
                    self._last_emitted_end_frame == 0
                    and start_frame <= self._soft_max_frames
                ):
                    # Never drop opening speech when VAD triggers late on quiet mics.
                    self._seg_start_frame = 0
                elif (
                    self._last_emitted_end_frame > 0
                    and start_frame - self._last_emitted_end_frame
                    <= self._seamless_gap_frames
                ):
                    # Bridge normal inter-segment pauses seamlessly so quiet mid-utterance
                    # words missed by VAD never fall into an uncovered gap.
                    self._seg_start_frame = self._last_emitted_end_frame
                else:
                    self._seg_start_frame = max(
                        self._last_emitted_end_frame,
                        start_frame - self._pre_roll_frames,
                    )
            if rms > self._seg_peak_rms:
                self._seg_peak_rms = rms
            self._speech_frames += frame_count
            self._trailing_silence_frames = 0
        else:
            if self._seg_start_frame is None:
                return None
            self._trailing_silence_frames += frame_count

        seg_duration = end_frame - self._seg_start_frame

        # 1. Natural pause closure via VAD silence (single silence timer, no double-counting)
        if (
            self._trailing_silence_frames >= self._silence_commit_frames
            and self._speech_frames >= self._min_commit_speech_frames
        ):
            cut_frame = min(
                end_frame,
                end_frame - self._trailing_silence_frames + self._post_roll_frames,
            )
            return self._emit(max(self._seg_start_frame + 1, cut_frame), forced=False)

        # 2. Strong sentence-ending punctuation assistance only during a brief pause
        if (
            seg_duration >= self._punctuation_commit_frames
            and self._trailing_silence_frames >= self._punctuation_pause_frames
            and (
                is_endpoint
                or (
                    self._last_preview
                    and self._last_preview[-1] in _PUNCTUATION_BREAKS
                )
            )
        ):
            return self._emit(end_frame, forced=False)

        # 3. Soft valley cut (15-18s) using relative energy valley so quiet mics are
        # not sliced mid-word by a fixed RMS threshold, plus hard cap (18s).
        if seg_duration >= self._soft_max_frames:
            valley_threshold = max(0.001, self._seg_peak_rms * 0.25)
            if (
                not is_speech
                or rms <= valley_threshold
                or seg_duration >= self._hard_max_frames
            ):
                return self._emit(end_frame, forced=True)

        return None

    def flush(self, final_frame: int) -> SegmentSpan | None:
        """Unconditionally close any remaining active speech on Stop (never drops short words)."""
        if self._seg_start_frame is None:
            return None
        end_frame = max(final_frame, self._last_end_frame)
        if end_frame <= self._seg_start_frame or not self._has_any_speech:
            self.reset()
            return None
        return self._emit(end_frame, forced=False)

    def _emit(self, end_frame: int, *, forced: bool) -> SegmentSpan:
        assert self._seg_start_frame is not None
        span = SegmentSpan(
            start_frame=self._seg_start_frame,
            end_frame=end_frame,
            preview_text=self._last_preview,
            forced_split=forced,
        )
        self._last_emitted_end_frame = end_frame
        self._seg_start_frame = None
        self._speech_frames = 0
        self._trailing_silence_frames = 0
        self._last_preview = ""
        self._has_any_speech = False
        self._seg_peak_rms = 0.0
        return span


class SegmentStateStore:
    """Thread-safe segment ledger with session isolation, safe PCM release, and atomic live draft."""

    def __init__(self, *, draft_dir: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._draft_dir = draft_dir
        self._session_id = 0
        self._next_segment_id = 1
        self._records: dict[int, SegmentRecord] = {}
        self._active_preview = ""
        self._draft_path: Path | None = None

    @property
    def session_id(self) -> int:
        with self._lock:
            return self._session_id

    @property
    def draft_path(self) -> Path | None:
        with self._lock:
            return self._draft_path

    def start_session(self) -> int:
        with self._lock:
            self._session_id += 1
            self._next_segment_id = 1
            self._records.clear()
            self._active_preview = ""
            if self._draft_dir is not None:
                self._draft_dir.mkdir(parents=True, exist_ok=True)
                self._draft_path = self._draft_dir / f"live-draft-{self._session_id}.txt"
            else:
                self._draft_path = None
            return self._session_id

    def cancel_session(self) -> int:
        with self._lock:
            old_draft = self._draft_path
            for record in self._records.values():
                if record.status not in (SegmentStatus.FINALIZED, SegmentStatus.SUPERSEDED):
                    record.status = SegmentStatus.CANCELLED
            self._session_id += 1
            self._records.clear()
            self._active_preview = ""
            self._draft_path = None
        self._unlink_quietly(old_draft)
        return self._session_id

    def set_active_preview(self, session_id: int, text: str) -> bool:
        with self._lock:
            if session_id != self._session_id:
                return False
            self._active_preview = text.strip()
            return True

    def add_segment(self, session_id: int, span: SegmentSpan) -> SegmentRecord | None:
        with self._lock:
            if session_id != self._session_id:
                return None
            seg_id = self._next_segment_id
            self._next_segment_id += 1
            record = SegmentRecord(
                key=SegmentKey(session_id=session_id, segment_id=seg_id, revision=1),
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                preview_text=span.preview_text,
                status=SegmentStatus.QUEUED,
                forced_split=span.forced_split,
            )
            self._records[seg_id] = record
            self._active_preview = ""
            return record

    def mark_refining(self, key: SegmentKey) -> bool:
        with self._lock:
            record = self._matching_record(key)
            if record is None or record.status is not SegmentStatus.QUEUED:
                return False
            record.status = SegmentStatus.REFINING
            return True

    def mark_finalized(self, key: SegmentKey, text: str) -> bool:
        draft_to_write: tuple[Path, str] | None = None
        with self._lock:
            record = self._matching_record(key)
            if record is None or record.status not in (
                SegmentStatus.QUEUED,
                SegmentStatus.REFINING,
            ):
                return False
            record.final_text = text.strip()
            record.status = SegmentStatus.FINALIZED
            record.error = None
            if self._draft_path is not None:
                draft_to_write = (self._draft_path, self._contiguous_finalized_text())
        if draft_to_write is not None:
            self._write_draft_atomic(draft_to_write[0], draft_to_write[1], key.session_id)
        return True

    def mark_failed(self, key: SegmentKey, error: str) -> bool:
        with self._lock:
            record = self._matching_record(key)
            if record is None:
                return False
            record.status = SegmentStatus.FAILED
            record.error = error
            return True

    def queued_count(self) -> int:
        with self._lock:
            return sum(
                1
                for rec in self._records.values()
                if rec.status is SegmentStatus.QUEUED
            )

    def merge_oldest_queued(self, session_id: int, *, max_frames: int) -> SegmentRecord | None:
        """Merge two oldest unstarted QUEUED segments in place to preserve ordering and PCM safety."""
        with self._lock:
            if session_id != self._session_id:
                return None
            queued = [
                self._records[sid]
                for sid in sorted(self._records)
                if self._records[sid].status is SegmentStatus.QUEUED
            ]
            if len(queued) < 2:
                return None
            first, second = queued[0], queued[1]
            if second.end_frame - first.start_frame > max_frames:
                return None
            second.status = SegmentStatus.SUPERSEDED
            merged = SegmentRecord(
                key=SegmentKey(
                    session_id=session_id,
                    segment_id=first.key.segment_id,
                    revision=first.key.revision + 1,
                ),
                start_frame=first.start_frame,
                end_frame=second.end_frame,
                preview_text=f"{first.preview_text}{second.preview_text}".strip(),
                status=SegmentStatus.QUEUED,
                forced_split=second.forced_split,
            )
            self._records[first.key.segment_id] = merged
            return merged

    def render_layers(self) -> tuple[str, str, str]:
        """Return (finalized_text, pending_text, active_preview_text)."""
        with self._lock:
            finalized_parts: list[str] = []
            pending_parts: list[str] = []
            for sid in sorted(self._records):
                rec = self._records[sid]
                if rec.status is SegmentStatus.SUPERSEDED:
                    continue
                if rec.status is SegmentStatus.FINALIZED:
                    if rec.final_text:
                        finalized_parts.append(rec.final_text)
                elif rec.status in (
                    SegmentStatus.QUEUED,
                    SegmentStatus.REFINING,
                    SegmentStatus.FAILED,
                ):
                    if rec.preview_text:
                        pending_parts.append(rec.preview_text)
            return (
                "".join(finalized_parts),
                "".join(pending_parts),
                self._active_preview,
            )

    def safe_release_frame(
        self,
        *,
        pass1_cursor: int,
        pre_roll_frames: int,
        active_start_frame: int | None,
    ) -> int:
        """Compute highest global frame strictly safe to drop from RAM."""
        with self._lock:
            candidates = [max(0, pass1_cursor - pre_roll_frames)]
            if active_start_frame is not None:
                candidates.append(max(0, active_start_frame))
            contiguous_end = 0
            for sid in sorted(self._records):
                rec = self._records[sid]
                if rec.status is SegmentStatus.SUPERSEDED:
                    continue
                if rec.status is SegmentStatus.FINALIZED:
                    contiguous_end = max(contiguous_end, rec.end_frame)
                else:
                    candidates.append(max(0, rec.start_frame))
                    break
            candidates.append(max(0, contiguous_end - pre_roll_frames))
            return min(candidates) if candidates else 0

    def failed_records(self) -> list[SegmentRecord]:
        with self._lock:
            return [
                self._records[sid]
                for sid in sorted(self._records)
                if self._records[sid].status is SegmentStatus.FAILED
            ]

    def has_any_segments(self) -> bool:
        with self._lock:
            return bool(self._records)

    def last_covered_frame(self) -> int:
        with self._lock:
            if not self._records:
                return 0
            return max(
                rec.end_frame
                for rec in self._records.values()
                if rec.status is not SegmentStatus.SUPERSEDED
            )

    def has_incomplete(self) -> bool:
        with self._lock:
            return any(
                rec.status in (SegmentStatus.QUEUED, SegmentStatus.REFINING, SegmentStatus.FAILED)
                for rec in self._records.values()
            )

    def neighbor_bounds(
        self,
        segment_id: int,
    ) -> tuple[int, int | None]:
        with self._lock:
            prev_end = 0
            next_start: int | None = None
            for sid in sorted(self._records):
                rec = self._records[sid]
                if rec.status is SegmentStatus.SUPERSEDED:
                    continue
                if sid < segment_id:
                    prev_end = max(prev_end, rec.end_frame)
                elif sid > segment_id:
                    next_start = rec.start_frame
                    break
            return prev_end, next_start

    def finalized_text(self) -> str:
        with self._lock:
            segments = [
                self._records[sid].final_text
                for sid in sorted(self._records)
                if self._records[sid].status is SegmentStatus.FINALIZED
                and self._records[sid].final_text
            ]
            return _join_segment_texts(segments)

    def preview_reference_text(self) -> str:
        with self._lock:
            return "".join(
                self._records[sid].preview_text.strip()
                for sid in sorted(self._records)
                if self._records[sid].status is SegmentStatus.FINALIZED
                and self._records[sid].preview_text.strip()
            )

    def cleanup_draft(self, session_id: int) -> None:
        with self._lock:
            if session_id != self._session_id:
                return
            path = self._draft_path
            self._draft_path = None
        self._unlink_quietly(path)

    def _matching_record(self, key: SegmentKey) -> SegmentRecord | None:
        if key.session_id != self._session_id:
            return None
        record = self._records.get(key.segment_id)
        if record is None or record.key.revision != key.revision:
            return None
        return record

    def _contiguous_finalized_text(self) -> str:
        parts: list[str] = []
        for sid in sorted(self._records):
            rec = self._records[sid]
            if rec.status is SegmentStatus.SUPERSEDED:
                continue
            if rec.status is not SegmentStatus.FINALIZED:
                break
            if rec.final_text:
                parts.append(rec.final_text)
        return "".join(parts)

    def _write_draft_atomic(self, path: Path, text: str, expected_session: int) -> None:
        tmp = path.with_suffix(".tmp")
        try:
            tmp.write_text(text, encoding="utf-8")
            with self._lock:
                if expected_session != self._session_id or self._draft_path != path:
                    self._unlink_quietly(tmp)
                    return
                os.replace(tmp, path)
        except OSError:
            logger.warning("Failed to persist live draft %s", path, exc_info=True)
            self._unlink_quietly(tmp)

    @staticmethod
    def _unlink_quietly(path: Path | None) -> None:
        if path is None:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
