from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from vim2.audio import AudioArtifact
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
    """Pass-2 segment audio preparer for Public-Place Mode (SpeakerGuard masking)."""

    def __init__(
        self,
        speaker_guard: SpeakerGuard,
    ) -> None:
        self._speaker_guard = speaker_guard

    @property
    def speaker_guard(self) -> SpeakerGuard:
        return self._speaker_guard

    def reset_session(self) -> None:
        self._speaker_guard.reset_session()

    def ensure_loaded(self) -> None:
        self._speaker_guard.ensure_loaded()

    def unload(self) -> None:
        self._speaker_guard.unload()

    def prepare(
        self,
        audio: AudioArtifact,
        *,
        raw_audio: AudioArtifact | None = None,
        cancel_event: threading.Event | None = None,
    ) -> PreparedSegment:
        if cancel_event is not None and cancel_event.is_set():
            return PreparedSegment(audio, False, False, None, "cancelled", 0.0)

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
