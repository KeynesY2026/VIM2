from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from vim2.audio import AudioArtifact
from vim2.mossformer_engine import MossFormerGpuSeparator
from vim2.speaker_guard import SpeakerGuard

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PreparedSegment:
    audio: AudioArtifact
    accepted: bool
    modified: bool
    similarity: float | None
    source: str
    kept_ratio: float = 1.0


class SegmentAudioPreparer(Protocol):
    def prepare(
        self,
        audio: AudioArtifact,
        *,
        raw_audio: AudioArtifact | None = None,
        cancel_event: threading.Event | None = None,
    ) -> PreparedSegment: ...

    def reset_session(self) -> None: ...

    def ensure_loaded(self) -> None: ...

    def unload(self) -> None: ...


class PublicPlaceSegmentPreparer:
    """Unified Pass-2 segment audio preparer for both CPU and GPU Public-Place Mode.

    - CPU mode: constructed with `separator=None` (uses SpeakerGuard masking only).
    - GPU mode: constructed with `separator=MossFormerGpuSeparator`; separates
      overlapping 2-speaker mixtures on CUDA and selects the primary speaker track
      via read-only `SpeakerGuard.score_track()`. Falls back transparently to
      SpeakerGuard masking whenever the separator is unavailable, OOMs, or no
      speaker reference is established yet.
    """

    def __init__(
        self,
        speaker_guard: SpeakerGuard,
        *,
        separator: MossFormerGpuSeparator | None = None,
        separation_enabled: bool = True,
    ) -> None:
        self._speaker_guard = speaker_guard
        self._separator = separator
        self._separation_enabled = separation_enabled

    @property
    def speaker_guard(self) -> SpeakerGuard:
        return self._speaker_guard

    @property
    def has_gpu_separator(self) -> bool:
        return self._separator is not None and self._separator.is_available

    @property
    def separation_unavailable_reason(self) -> str | None:
        if self._separator is None:
            return "仅 GPU 可用"
        return getattr(self._separator, "unavailable_reason", None)

    def load_separator(self, *, retry: bool = True) -> tuple[bool, str]:
        if self._separator is None:
            return False, "当前为 CPU 模式，强力分离仅 GPU 可用"
        self._speaker_guard.ensure_loaded()
        try:
            ok = bool(self._separator.ensure_loaded(retry=retry))
        except TypeError:
            ok = bool(self._separator.ensure_loaded())
        if ok:
            return True, ""
        reason = (
            getattr(self._separator, "last_error", None)
            or getattr(self._separator, "unavailable_reason", None)
            or "未知错误"
        )
        return False, str(reason)

    @property
    def can_separate_live(self) -> bool:
        return (
            self._separation_enabled
            and self._separator is not None
            and self._separator.is_available
            and self._speaker_guard.has_reference
        )

    def set_separation_enabled(self, enabled: bool) -> None:
        self._separation_enabled = bool(enabled)
        if not self._separation_enabled and self._separator is not None:
            self._separator.unload()

    def separate_block_for_preview(
        self,
        samples: np.ndarray,
        sample_rate: int = 16_000,
    ) -> tuple[np.ndarray, bool] | None:
        """Separate a ~1.5s live block on GPU for Pass-1 preview & VAD.

        Returns `(primary_track, has_primary)` when GPU separation succeeded, or
        `None` when unavailable (caller falls back to mixed-audio Pass-1).
        """
        if not self.can_separate_live or self._separator is None:
            return None
        pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
        if pcm.size / max(1, sample_rate) < 0.6:
            return None
        separated = self._separator.separate(pcm, sample_rate)
        if separated is None:
            return None
        spk0, spk1 = separated
        s0 = self._speaker_guard.score_track(spk0, sample_rate)
        s1 = self._speaker_guard.score_track(spk1, sample_rate)
        candidates: list[tuple[float, np.ndarray]] = []
        if s0 is not None:
            candidates.append((s0, spk0))
        if s1 is not None:
            candidates.append((s1, spk1))
        if not candidates:
            return np.zeros_like(pcm), False
        best_sim, best_track = max(candidates, key=lambda item: item[0])
        if best_sim < self._speaker_guard.similarity_threshold:
            return np.zeros_like(pcm), False
        return best_track, True

    def reset_session(self) -> None:
        self._speaker_guard.reset_session()

    def ensure_loaded(self) -> None:
        self._speaker_guard.ensure_loaded()
        if (
            self._separation_enabled
            and self._separator is not None
            and self._separator.is_available
        ):
            self._separator.ensure_loaded()

    def unload(self) -> None:
        self._speaker_guard.unload()
        if self._separator is not None:
            self._separator.unload()

    def prepare(
        self,
        audio: AudioArtifact,
        *,
        raw_audio: AudioArtifact | None = None,
        cancel_event: threading.Event | None = None,
    ) -> PreparedSegment:
        if cancel_event is not None and cancel_event.is_set():
            return PreparedSegment(audio, False, False, None, "cancelled", 0.0)

        # GPU 2-speaker separation path (only when enabled, available & voiceprint exists)
        if (
            self._separation_enabled
            and self._separator is not None
            and self._separator.is_available
            and self._speaker_guard.has_reference
            and audio.duration_seconds >= 0.8
        ):
            separated = self._separator.separate(audio.samples, audio.sample_rate)
            if separated is not None:
                return self._select_separated_track(audio, separated[0], separated[1])

        # Shared CPU / fallback lightweight path
        masked = self._speaker_guard.mask_non_primary_audio(
            audio.samples,
            audio.sample_rate,
            guide_samples=raw_audio.samples if raw_audio is not None else None,
        )
        if not masked.accepted:
            return PreparedSegment(
                audio=AudioArtifact(
                    np.empty(0, dtype=np.float32),
                    audio.sample_rate,
                    audio.warnings,
                    start_frame=audio.start_frame,
                ),
                accepted=False,
                modified=True,
                similarity=masked.similarity,
                source=masked.source,
                kept_ratio=0.0,
            )
        was_modified = masked.kept_ratio < 0.999
        out_audio = (
            AudioArtifact(
                masked.samples,
                audio.sample_rate,
                audio.warnings,
                start_frame=audio.start_frame,
            )
            if was_modified
            else audio
        )
        return PreparedSegment(
            audio=out_audio,
            accepted=True,
            modified=was_modified,
            similarity=masked.similarity,
            source=masked.source,
            kept_ratio=masked.kept_ratio,
        )

    def _select_separated_track(
        self,
        original: AudioArtifact,
        spk0: np.ndarray,
        spk1: np.ndarray,
    ) -> PreparedSegment:
        s0 = self._speaker_guard.score_track(spk0, original.sample_rate)
        s1 = self._speaker_guard.score_track(spk1, original.sample_rate)
        candidates: list[tuple[float, np.ndarray, int]] = []
        if s0 is not None:
            candidates.append((s0, spk0, 0))
        if s1 is not None:
            candidates.append((s1, spk1, 1))

        if not candidates:
            # Neither track produced a valid embedding; reject silent/unusable clip.
            return PreparedSegment(
                audio=AudioArtifact(
                    np.empty(0, dtype=np.float32),
                    original.sample_rate,
                    original.warnings,
                    start_frame=original.start_frame,
                ),
                accepted=False,
                modified=True,
                similarity=None,
                source="mossformer_empty",
                kept_ratio=0.0,
            )

        best_sim, best_track, track_idx = max(candidates, key=lambda item: item[0])
        if best_sim < self._speaker_guard.similarity_threshold:
            return PreparedSegment(
                audio=AudioArtifact(
                    np.empty(0, dtype=np.float32),
                    original.sample_rate,
                    original.warnings,
                    start_frame=original.start_frame,
                ),
                accepted=False,
                modified=True,
                similarity=best_sim,
                source="mossformer_rejected",
                kept_ratio=0.0,
            )

        out_audio = AudioArtifact(
            best_track,
            original.sample_rate,
            original.warnings,
            start_frame=original.start_frame,
        )
        return PreparedSegment(
            audio=out_audio,
            accepted=True,
            modified=True,
            similarity=best_sim,
            source=f"mossformer_spk{track_idx}",
            kept_ratio=1.0,
        )
