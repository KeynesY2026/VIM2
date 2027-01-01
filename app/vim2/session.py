from __future__ import annotations

import logging
import queue
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import Protocol

from vim2.audio import AudioArtifact, RecordingSealedError
from vim2.audio_frontend import (
    ProcessedAudioBuffer,
    PublicPlaceAudioProcessor,
)
from vim2.config import PublicPlaceLevel
from vim2.speaker_guard import SpeakerGuard
from vim2.diagnostics import (
    save_debug_recording,
    write_failure_audio,
    write_failure_case,
)
from vim2.draft import GpuGenerationLimitError
from vim2.hallucination import suppress_repetition_hallucinations
from vim2.models import ModelId
from vim2.postprocessing import (
    TextPostProcessor,
    TextPostProcessingPipeline,
)
from vim2.preview import CpuPreviewPolicy, DraftPreviewPolicy
from vim2.recognizer import TranscriptionCancelled
from vim2.segment_audio import (
    PublicPlaceSegmentPreparer,
    SegmentAudioPreparer,
)
from vim2.state import AppState, StateMachine
from vim2.transcript import (
    StableCheckpoint,
    StablePrefixTracker,
    merge_stable_tail,
)
from vim2.two_pass import (
    SegmentRecord,
    SegmentStateStore,
    UtteranceSegmenter,
)

MAX_TAIL_RATIO = 0.70
MAX_PREVIEW_SECONDS = 8
MAX_DRAFT_PREVIEW_SECONDS = 60
RECOGNITION_ERRORS = (OSError, RuntimeError, ValueError, MemoryError)


class Recorder(Protocol):
    def start(self) -> None: ...

    def seal(self) -> None: ...

    def stop(self) -> AudioArtifact: ...

    def snapshot(
        self, max_seconds: int | None = None
    ) -> AudioArtifact: ...

    def slice_from(
        self, artifact: AudioArtifact, start_frame: int
    ) -> AudioArtifact: ...

    def cancel(self) -> None: ...

    def discard(self, artifact: AudioArtifact) -> None: ...


class Recognizer(Protocol):
    def debug_context(self) -> dict[str, object]: ...

    @property
    def supports_live_draft(self) -> bool: ...

    def reset_live_draft(self) -> None: ...

    def transcribe_preview(
        self, artifact: AudioArtifact, model_id: ModelId,
        *, cancel_event: threading.Event | None = None,
    ) -> str: ...

    def transcribe_final(self, artifact: AudioArtifact, model_id: ModelId) -> str: ...

    def transcribe(
        self,
        artifact: AudioArtifact,
        model_id: ModelId,
        *,
        cancel_event: threading.Event | None = None,
    ) -> str: ...


class Paster(Protocol):
    def paste(self, text: str, target_window: int) -> None: ...


class FinalRecognitionError(RuntimeError):
    pass


class VoiceSession:
    def __init__(
        self,
        state_machine: StateMachine,
        recorder: Recorder,
        recognizer: Recognizer,
        paster: Paster,
        *,
        tail_overlap_seconds: int = 5,
        preview_window_seconds: int | None = None,
        text_postprocessor: TextPostProcessor | None = None,
        draft_dir: Path | None = None,
        public_place_mode: bool = False,
        public_place_level: PublicPlaceLevel | None = None,
        audio_processor: PublicPlaceAudioProcessor | None = None,
        speaker_guard: SpeakerGuard | None = None,
        segment_preparer: SegmentAudioPreparer | None = None,
        defer_component_load: bool = False,
        debug_mode: bool = False,
        debug_recordings_dir: Path | None = None,
    ) -> None:
        self._machine = state_machine
        self._recorder = recorder
        self._recognizer = recognizer
        self._paster = paster
        self._target_window: int | None = None
        self._model_id: ModelId | None = None
        self._pending_audio: AudioArtifact | None = None
        self._failure_details: dict[str, object] | None = None
        self._warnings: tuple[str, ...] = ()
        self._shutting_down = False
        self._stable_prefix = StablePrefixTracker()
        self._capture_sealed = False
        self._preview_policy: DraftPreviewPolicy | None = None
        self._preview_policy_approved = False
        self._tail_overlap_seconds = tail_overlap_seconds
        self._preview_window_seconds = (
            MAX_PREVIEW_SECONDS
            if preview_window_seconds is None
            else preview_window_seconds
        )
        self._text_postprocessor = (
            text_postprocessor or TextPostProcessingPipeline()
        )
        self._segmenter = UtteranceSegmenter()
        self._segment_store = SegmentStateStore(draft_dir=draft_dir)
        self._two_pass_session_id = 0
        self._pass1_cursor = 0
        self._pass1_speaker_blocked = False
        self._pass1_speaker_reject_streak = 0
        self._pass1_last_speaker_check_frame = 0
        self._pass1_frozen_prefix = ""
        self._two_pass_queue: queue.Queue[SegmentRecord | None] | None = None
        self._two_pass_worker: threading.Thread | None = None
        self._two_pass_cancel = threading.Event()
        self._final_cancel = threading.Event()
        self._two_pass_active = False
        self._two_pass_retry_pending = False
        if public_place_level is not None:
            self._public_place_level = public_place_level
        else:
            self._public_place_level = (
                PublicPlaceLevel.VOICEPRINT
                if public_place_mode
                else PublicPlaceLevel.OFF
            )
        self._public_place_mode = (
            self._public_place_level is not PublicPlaceLevel.OFF
        )
        self._audio_processor = audio_processor
        self._speaker_guard = speaker_guard
        self._segment_preparer: SegmentAudioPreparer | None = (
            segment_preparer
            if segment_preparer is not None
            else (
                PublicPlaceSegmentPreparer(speaker_guard)
                if speaker_guard is not None
                and hasattr(speaker_guard, "mask_non_primary_audio")
                else None
            )
        )
        if not defer_component_load:
            self._sync_public_place_level_components()
        self._debug_mode = debug_mode
        self._debug_recordings_dir = debug_recordings_dir
        self._processed_buffer = ProcessedAudioBuffer()

    @property
    def state(self) -> AppState:
        return self._machine.current

    @property
    def public_place_mode(self) -> bool:
        return self._public_place_mode

    @property
    def public_place_level(self) -> PublicPlaceLevel:
        return self._public_place_level

    @property
    def _voiceprint_active(self) -> bool:
        return self._public_place_level is PublicPlaceLevel.VOICEPRINT

    def set_public_place_mode(self, enabled: bool) -> None:
        self.set_public_place_level(
            PublicPlaceLevel.VOICEPRINT if enabled else PublicPlaceLevel.OFF
        )

    def set_public_place_level(self, level: PublicPlaceLevel) -> None:
        self._public_place_level = level
        self._public_place_mode = level is not PublicPlaceLevel.OFF
        self._sync_public_place_level_components()
        preview_engine = getattr(self._recognizer, "preview_engine", None)
        set_mode = getattr(preview_engine, "set_public_place_mode", None)
        if callable(set_mode):
            set_mode(self._public_place_mode)

    def warmup_public_place_components(self) -> None:
        self._sync_public_place_level_components()

    def _sync_public_place_level_components(self) -> None:
        level = self._public_place_level
        # 1. Denoiser (GTCRN): active in DENOISE / VOICEPRINT; unloaded in OFF
        if self._audio_processor is not None:
            if level is PublicPlaceLevel.OFF:
                unload = getattr(self._audio_processor, "unload", None)
                if callable(unload):
                    unload()
            else:
                ensure = getattr(self._audio_processor, "ensure_loaded", None)
                if callable(ensure):
                    ensure()

        # 2. SpeakerGuard: active in VOICEPRINT; unloaded in OFF / DENOISE
        if self._segment_preparer is not None:
            if level in (PublicPlaceLevel.OFF, PublicPlaceLevel.DENOISE):
                self._segment_preparer.unload()
            else:
                self._segment_preparer.ensure_loaded()
        elif self._speaker_guard is not None:
            if level in (PublicPlaceLevel.OFF, PublicPlaceLevel.DENOISE):
                unload_sg = getattr(self._speaker_guard, "unload", None)
                if callable(unload_sg):
                    unload_sg()
            else:
                ensure_sg = getattr(self._speaker_guard, "ensure_loaded", None)
                if callable(ensure_sg):
                    ensure_sg()

    @property
    def debug_mode(self) -> bool:
        return self._debug_mode

    def set_debug_mode(self, enabled: bool) -> None:
        self._debug_mode = bool(enabled)

    def _use_public_place_frontend(self) -> bool:
        return self._public_place_mode and self._audio_processor is not None

    @property
    def warnings(self) -> tuple[str, ...]:
        return self._warnings

    @property
    def uses_live_draft(self) -> bool:
        return getattr(self._recognizer, "supports_live_draft", False)

    @property
    def uses_two_pass(self) -> bool:
        return bool(getattr(self._recognizer, "supports_two_pass", False))

    @property
    def latest_two_pass_layers(self) -> tuple[str, str, str]:
        return self._segment_store.render_layers()

    def _reset_live_draft(self) -> None:
        if self.uses_live_draft:
            self._recognizer.reset_live_draft()

    def start(self, *, target_window: int, model_id: ModelId) -> None:
        if self.state is not AppState.READY:
            raise RuntimeError(f"Cannot start recording while {self.state.value}")
        self._final_cancel.clear()
        two_pass = self.uses_two_pass
        if two_pass:
            policy: DraftPreviewPolicy | None = None
        elif self.uses_live_draft:
            policy = DraftPreviewPolicy()
        elif callable(getattr(self._recorder, "snapshot_since", None)):
            policy = CpuPreviewPolicy()
        else:
            policy = None
        self._recorder.start()
        self._failure_details = None
        self._reset_live_draft()
        self._preview_policy = policy
        self._preview_policy_approved = False
        self._stable_prefix.reset()
        self._capture_sealed = False
        self._target_window = target_window
        self._model_id = model_id
        self._warnings = ()
        self._two_pass_retry_pending = False
        self._two_pass_active = two_pass
        if two_pass:
            self._start_two_pass_pipeline()
        elif policy is not None:
            policy_label = (
                "GPU preview policy" if self.uses_live_draft else "Preview policy"
            )
            window_seconds = (
                MAX_DRAFT_PREVIEW_SECONDS
                if self.uses_live_draft
                else self._preview_window_seconds
            )
            logging.getLogger(__name__).info(
                "%s: window=%ds interval=%.1fs min_rest=%.1fs "
                "busy_budget=%.2f pause=%.1fs audit=%.1fs",
                policy_label,
                window_seconds,
                policy.INTERVAL_SECONDS,
                policy.MIN_REST_SECONDS,
                policy.MAX_BUSY_FRACTION,
                policy.PAUSE_SECONDS,
                policy.AUDIT_SECONDS,
            )
        self._machine.transition_to(AppState.RECORDING)

    def seal(self, *, manage_state: bool = True) -> None:
        valid_states = (
            {AppState.RECORDING, AppState.LIVE_TRANSCRIBING}
            if manage_state
            else {
                AppState.RECORDING,
                AppState.LIVE_TRANSCRIBING,
                AppState.FINALIZING,
            }
        )
        if self.state not in valid_states:
            raise RuntimeError("No recording is in progress")
        if self._capture_sealed:
            return
        try:
            self._recorder.seal()
        except (OSError, RuntimeError):
            if manage_state and not self._shutting_down:
                self._machine.transition_to(AppState.READY)
            raise
        self._capture_sealed = True

    def stop(self, *, manage_state: bool = True) -> str:
        valid_states = (
            {AppState.RECORDING}
            if manage_state
            else {AppState.RECORDING, AppState.FINALIZING}
        )
        if self.state not in valid_states:
            raise RuntimeError("No recording is in progress")
        if self._final_cancel.is_set():
            if self._two_pass_active:
                self._cancel_two_pass_pipeline()
            self._recorder.cancel()
            self._capture_sealed = False
            if (
                manage_state
                and not self._shutting_down
                and self.state is AppState.FINALIZING
            ):
                self._machine.transition_to(AppState.READY)
            raise TranscriptionCancelled("Finalizing cancelled")
        if not self._capture_sealed:
            self.seal(manage_state=manage_state)
        if self._two_pass_active:
            return self._stop_two_pass(manage_state=manage_state)
        try:
            artifact = self._recorder.stop()
        except (OSError, RuntimeError):
            if manage_state and not self._shutting_down:
                self._machine.transition_to(AppState.READY)
            raise
        self._capture_sealed = False
        self._pending_audio = artifact
        self._warnings = artifact.warnings
        if manage_state and not self._shutting_down:
            self._machine.transition_to(AppState.FINALIZING)
        return self._recognize_pending(
            allow_tail=True, manage_state=manage_state
        )

    def retry(self, *, manage_state: bool = True) -> str:
        valid_states = (
            {AppState.RETRY_PENDING}
            if manage_state
            else {AppState.RETRY_PENDING, AppState.FINALIZING}
        )
        if self.state not in valid_states:
            raise RuntimeError("There is no failed recognition to retry")
        if manage_state and not self._shutting_down:
            self._machine.transition_to(AppState.FINALIZING)
        if self._two_pass_retry_pending:
            return self._retry_two_pass(manage_state=manage_state)
        self._reset_live_draft()
        return self._recognize_pending(
            allow_tail=False, manage_state=manage_state
        )

    def export_failed_recording(
        self, destination: Path, *, audio_only: bool = False,
    ) -> None:
        if (
            self.state is not AppState.RETRY_PENDING
            or self._pending_audio is None
            or self._failure_details is None
        ):
            raise RuntimeError("There is no failed recording to export")
        if audio_only:
            write_failure_audio(destination, self._pending_audio)
        else:
            write_failure_case(destination, self._pending_audio, self._failure_details)

    def should_run_preview(self) -> bool:
        if (
            self._shutting_down
            or self._capture_sealed
            or self.state is not AppState.RECORDING
            or self._model_id is None
        ):
            return False
        policy = self._preview_policy
        if policy is None:
            return True
        snapshot_since = getattr(self._recorder, "snapshot_since", None)
        if snapshot_since is None:
            self._preview_policy_approved = False
            return True
        try:
            delta = snapshot_since(policy.next_frame)
        except RecordingSealedError:
            return False
        try:
            should_run = policy.should_run(delta, monotonic())
        finally:
            self._recorder.discard(delta)
        self._preview_policy_approved = should_run
        return should_run

    def preview(
        self,
        *,
        cancel_event: threading.Event | None = None,
        manage_state: bool = True,
    ) -> str | None:
        if (
            self._shutting_down
            or self._capture_sealed
            or (cancel_event is not None and cancel_event.is_set())
        ):
            self._preview_policy_approved = False
            raise TranscriptionCancelled()
        valid_states = (
            {AppState.RECORDING}
            if manage_state
            else {AppState.RECORDING, AppState.LIVE_TRANSCRIBING}
        )
        if self.state not in valid_states or self._model_id is None:
            raise RuntimeError("No recording is in progress")
        if self._two_pass_active:
            if manage_state:
                self._machine.transition_to(AppState.LIVE_TRANSCRIBING)
            try:
                return self._step_two_pass_preview()
            finally:
                if (
                    manage_state
                    and not self._shutting_down
                    and self.state is AppState.LIVE_TRANSCRIBING
                ):
                    self._machine.transition_to(AppState.RECORDING)
        policy = self._preview_policy
        approved = self._preview_policy_approved
        self._preview_policy_approved = False
        if policy is not None and not approved:
            snapshot_since = getattr(self._recorder, "snapshot_since", None)
            if snapshot_since is not None:
                try:
                    delta = snapshot_since(policy.next_frame)
                except RecordingSealedError as exc:
                    raise TranscriptionCancelled() from exc
                try:
                    if not policy.should_run(delta, monotonic()):
                        return None
                finally:
                    self._recorder.discard(delta)
                approved = True
        try:
            artifact = self._recorder.snapshot(
                max_seconds=(
                    MAX_DRAFT_PREVIEW_SECONDS if self.uses_live_draft
                    else self._preview_window_seconds
                )
            )
        except RecordingSealedError as exc:
            raise TranscriptionCancelled() from exc
        try:
            if (
                policy is not None
                and not approved
                and not policy.should_run(artifact, monotonic())
            ):
                return None
            if manage_state:
                self._machine.transition_to(AppState.LIVE_TRANSCRIBING)
            if self.uses_live_draft:
                self._log_preview_window(artifact, self._model_id)
                success = False
                try:
                    text = self._recognizer.transcribe_preview(
                        artifact, self._model_id, cancel_event=cancel_event
                    ).strip()
                    success = True
                    return text
                finally:
                    if policy is not None:
                        policy.completed(
                            artifact, monotonic(), success=success
                        )
            success = False
            try:
                text, is_complete = self._recognize_preview(
                    artifact, self._model_id, cancel_event=cancel_event
                )
                if is_complete:
                    self._stable_prefix.observe(text, artifact.end_frame)
                success = True
                return text
            finally:
                if policy is not None:
                    policy.completed(
                        artifact, monotonic(), success=success
                    )
        finally:
            self._recorder.discard(artifact)
            if (
                manage_state
                and not self._shutting_down
                and self.state is AppState.LIVE_TRANSCRIBING
            ):
                self._machine.transition_to(AppState.RECORDING)

    def _recognize_preview(
        self,
        artifact: AudioArtifact,
        model_id: ModelId,
        *,
        cancel_event: threading.Event | None,
    ) -> tuple[str, bool]:
        max_frames = artifact.sample_rate * self._preview_window_seconds
        checkpoint = self._stable_prefix.checkpoint
        start_frame = max(0, artifact.frame_count - max_frames)
        if checkpoint is not None:
            overlap_frames = (
                artifact.sample_rate * self._tail_overlap_seconds
            )
            start_frame = max(
                start_frame,
                checkpoint.frame_count
                - overlap_frames
                - artifact.start_frame,
            )

        window = artifact
        sliced_window: AudioArtifact | None = None
        try:
            if start_frame > 0:
                sliced_window = self._recorder.slice_from(
                    artifact, start_frame
                )
                window = sliced_window
            self._log_preview_window(window, model_id)
            text = self._recognizer.transcribe(
                window, model_id, cancel_event=cancel_event
            ).strip()
            if checkpoint is not None:
                merged = merge_stable_tail(checkpoint, text)
                if merged is not None:
                    return merged, True
                return text, False
            is_complete = artifact.start_frame == 0 and start_frame == 0
            return text, is_complete
        finally:
            if sliced_window is not None:
                self._recorder.discard(sliced_window)

    @staticmethod
    def _log_preview_window(
        artifact: AudioArtifact, model_id: ModelId
    ) -> None:
        logging.getLogger(__name__).info(
            "Preview transcription input: model=%s duration=%.3fs frames=%d-%d",
            model_id,
            artifact.duration_seconds,
            artifact.start_frame,
            artifact.end_frame,
        )

    def _recognize_pending(
        self, *, allow_tail: bool, manage_state: bool = True
    ) -> str:
        if (
            self._pending_audio is None
            or self._model_id is None
            or self._target_window is None
        ):
            raise RuntimeError("Recognition session data is incomplete")
        context = self._recognizer.debug_context()
        try:
            text = self._recognize_final(
                self._pending_audio,
                self._model_id,
                allow_tail=allow_tail,
            )
        except TranscriptionCancelled:
            artifact = self._pending_audio
            self._pending_audio = None
            self._failure_details = None
            self._capture_sealed = False
            self._reset_live_draft()
            if artifact is not None:
                self._recorder.discard(artifact)
            if (
                manage_state
                and not self._shutting_down
                and self.state is AppState.FINALIZING
            ):
                self._machine.transition_to(AppState.READY)
            raise
        except RECOGNITION_ERRORS as exc:
            error_details: dict[str, object] = {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": "".join(traceback.format_exception(
                    type(exc), exc, exc.__traceback__
                )),
            }
            if isinstance(exc, GpuGenerationLimitError):
                error_details["generated_tokens"] = list(exc.tokens)
            self._failure_details = {
                "schema_version": 1,
                "failed_at": datetime.now(timezone.utc).isoformat(),
                "model_id": self._model_id.value,
                "recognizer": context,
                "error": error_details,
            }
            if manage_state and not self._shutting_down:
                self._machine.transition_to(AppState.RETRY_PENDING)
            raise FinalRecognitionError(str(exc)) from exc

        return self._complete(text, manage_state=manage_state)

    def _recognize_final(
        self,
        artifact: AudioArtifact,
        model_id: ModelId,
        *,
        allow_tail: bool,
    ) -> str:
        if self._final_cancel.is_set():
            raise TranscriptionCancelled("Finalizing cancelled")
        target_artifact = artifact
        if self._use_public_place_frontend():
            assert self._audio_processor is not None
            self._audio_processor.reset()
            processed_samples = self._audio_processor.process(artifact.samples)
            target_artifact = AudioArtifact(
                processed_samples,
                artifact.sample_rate,
                artifact.warnings,
                start_frame=artifact.start_frame,
            )
            allow_tail = False
        if self.uses_live_draft:
            try:
                return self._recognizer.transcribe_final(
                    target_artifact, model_id, cancel_event=self._final_cancel
                ).strip()
            except TypeError:
                return self._recognizer.transcribe_final(
                    target_artifact, model_id
                ).strip()
        checkpoint = self._stable_prefix.checkpoint
        if allow_tail and checkpoint is not None:
            overlap_frames = (
                target_artifact.sample_rate * self._tail_overlap_seconds
            )
            start_frame = max(0, checkpoint.frame_count - overlap_frames)
            tail_frames = target_artifact.frame_count - start_frame
            if tail_frames <= target_artifact.frame_count * MAX_TAIL_RATIO:
                merged = self._recognize_tail(
                    target_artifact, model_id, checkpoint, start_frame
                )
                if merged is not None:
                    return merged
        try:
            return self._recognizer.transcribe(
                target_artifact, model_id, cancel_event=self._final_cancel
            ).strip()
        except TypeError:
            return self._recognizer.transcribe(target_artifact, model_id).strip()

    def _recognize_tail(
        self,
        artifact: AudioArtifact,
        model_id: ModelId,
        checkpoint: StableCheckpoint,
        start_frame: int,
    ) -> str | None:
        started_at = monotonic()
        tail: AudioArtifact | None = None
        tail_duration = (
            max(0, artifact.frame_count - start_frame) / artifact.sample_rate
        )
        try:
            tail = self._recorder.slice_from(artifact, start_frame)
            tail_duration = tail.duration_seconds
            try:
                text = self._recognizer.transcribe(
                    tail, model_id, cancel_event=self._final_cancel
                ).strip()
            except TypeError:
                text = self._recognizer.transcribe(tail, model_id).strip()
            merged = merge_stable_tail(checkpoint, text)
            elapsed = max(0.0, monotonic() - started_at)
            logging.getLogger(__name__).info(
                "Final tail recognition: start_frame=%d tail_duration=%.3fs "
                "outcome=%s elapsed=%.3fs",
                start_frame,
                tail_duration,
                "merged" if merged is not None else "fallback_full",
                elapsed,
            )
            return merged
        except TranscriptionCancelled:
            raise
        except RECOGNITION_ERRORS as exc:
            elapsed = max(0.0, monotonic() - started_at)
            logging.getLogger(__name__).info(
                "Final tail recognition: start_frame=%d tail_duration=%.3fs "
                "outcome=fallback_full error=%s elapsed=%.3fs",
                start_frame,
                tail_duration,
                type(exc).__name__,
                elapsed,
            )
            return None
        finally:
            if tail is not None:
                self._recorder.discard(tail)

    def _complete(
        self,
        text: str,
        *,
        manage_state: bool = True,
        reference_text: str = "",
    ) -> str:
        if self._pending_audio is None or self._target_window is None:
            raise RuntimeError("Recognition session data is incomplete")
        artifact = self._pending_audio
        formatted_text = ""
        error_text: str | None = None
        should_save_debug = False
        try:
            if self._shutting_down:
                return ""
            if self._final_cancel.is_set():
                raise TranscriptionCancelled("Finalizing cancelled")
            if isinstance(
                self._text_postprocessor, TextPostProcessingPipeline
            ):
                formatted_text = self._text_postprocessor.process(
                    text,
                    reference_text=reference_text,
                    cancel_event=self._final_cancel,
                )
            else:
                formatted_text = self._text_postprocessor.process(text)
            if self._final_cancel.is_set():
                raise TranscriptionCancelled("Finalizing cancelled")
            should_save_debug = (
                not self._shutting_down and not self._final_cancel.is_set()
            )
            if formatted_text and not self._shutting_down:
                try:
                    self._paster.paste(formatted_text, self._target_window)
                except Exception as exc:
                    error_text = f"{type(exc).__name__}: {exc}"
                    raise
            return formatted_text
        except TranscriptionCancelled:
            should_save_debug = False
            raise
        except Exception as exc:
            if error_text is None:
                error_text = f"{type(exc).__name__}: {exc}"
            if not self._shutting_down and not self._final_cancel.is_set():
                should_save_debug = True
            raise
        finally:
            if (
                should_save_debug
                and not self._shutting_down
                and not self._final_cancel.is_set()
            ):
                self._maybe_save_debug_recording(
                    artifact=artifact,
                    raw_text=text,
                    reference_text=reference_text,
                    final_text=formatted_text,
                    error=error_text,
                )
            self._recorder.discard(artifact)
            self._pending_audio = None
            self._failure_details = None
            self._capture_sealed = False
            self._reset_live_draft()
            if manage_state and not self._shutting_down:
                self._machine.transition_to(AppState.READY)

    def _maybe_save_debug_recording(
        self,
        *,
        artifact: AudioArtifact,
        raw_text: str,
        reference_text: str,
        final_text: str,
        error: str | None = None,
    ) -> None:
        if (
            not self._debug_mode
            or self._debug_recordings_dir is None
            or artifact.frame_count <= 0
        ):
            return
        try:
            segments_info: list[dict[str, object]] = []
            with self._segment_store._lock:
                for sid in sorted(self._segment_store._records):
                    rec = self._segment_store._records[sid]
                    if rec.status.value == "superseded":
                        continue
                    segments_info.append(
                        {
                            "id": sid,
                            "start_s": round(rec.start_frame / artifact.sample_rate, 3),
                            "end_s": round(rec.end_frame / artifact.sample_rate, 3),
                            "forced_split": rec.forced_split,
                            "status": rec.status.value,
                            "pass1_preview": rec.preview_text,
                            "pass2_final": rec.final_text,
                            "error": rec.error,
                        }
                    )
            frontend_stats: dict[str, object] | None = None
            if self._use_public_place_frontend() and self._audio_processor is not None:
                st = self._audio_processor.summary()
                frontend_stats = {
                    "backend": st.backend,
                    "total_frames": st.total_frames,
                    "loud_gated_ratio": round(st.loud_gated_ratio, 4),
                    "raw_rms_p50": round(st.raw_rms_p50, 6),
                    "out_rms_p50": round(st.out_rms_p50, 6),
                    "noise_floor_rms": round(
                        self._audio_processor.effective_noise_floor_rms, 6
                    ),
                    "activate_below_rms": round(
                        self._audio_processor.effective_activate_below_rms, 6
                    ),
                }
            saved = save_debug_recording(
                self._debug_recordings_dir,
                artifact,
                {
                    "model_id": self._model_id.value if self._model_id else None,
                    "public_place_mode": self._public_place_mode,
                    "speaker_enrolled": bool(
                        self._speaker_guard is not None
                        and self._speaker_guard.has_enrolled_profile
                    ),
                    "duration_seconds": round(artifact.duration_seconds, 3),
                    "sample_rate": artifact.sample_rate,
                    "frames": artifact.frame_count,
                    "warnings": list(artifact.warnings),
                    "frontend_stats": frontend_stats,
                    "segments": segments_info,
                    "raw_text": raw_text,
                    "reference_text": reference_text,
                    "final_text": final_text,
                    "error": error,
                },
            )
            logging.getLogger(__name__).info(
                "Debug recording saved: %s (%.2fs, segments=%d)",
                saved.name,
                artifact.duration_seconds,
                len(segments_info),
            )
        except Exception:
            logging.getLogger(__name__).warning(
                "Failed to save debug recording", exc_info=True
            )

    def cancel_finalizing(self) -> None:
        logging.getLogger(__name__).info(
            "Finalizing cancellation requested by user"
        )
        self._final_cancel.set()
        self._two_pass_cancel.set()
        if self._two_pass_queue is not None:
            self._two_pass_queue.put(None)

    def cancel(self) -> None:
        if self.state is AppState.FINALIZING:
            self.cancel_finalizing()
            return
        self._preview_policy_approved = False
        self._reset_live_draft()
        if self._two_pass_active:
            self._cancel_two_pass_pipeline()
        elif self._two_pass_retry_pending:
            self._segment_store.cancel_session()
        self._two_pass_retry_pending = False
        if self.state is AppState.RECORDING:
            self._recorder.cancel()
            self._capture_sealed = False
        elif self.state is AppState.RETRY_PENDING and self._pending_audio:
            self._recorder.discard(self._pending_audio)
            self._pending_audio = None
        else:
            raise RuntimeError("There is no recording or failed audio to cancel")
        self._failure_details = None
        self._machine.transition_to(AppState.READY)

    def begin_shutdown(self) -> None:
        self._shutting_down = True
        self._preview_policy_approved = False
        if self._two_pass_active:
            self._cancel_two_pass_pipeline()
        self._two_pass_retry_pending = False
        if self.state in {AppState.RECORDING, AppState.LIVE_TRANSCRIBING}:
            self._recorder.cancel()
            self._capture_sealed = False

    def finish_shutdown(self) -> None:
        self._shutting_down = True
        self._preview_policy_approved = False
        self._two_pass_retry_pending = False
        self._failure_details = None
        if self._pending_audio is not None:
            self._recorder.discard(self._pending_audio)
            self._pending_audio = None

    def shutdown(self) -> None:
        self.begin_shutdown()
        self.finish_shutdown()

    def _start_two_pass_pipeline(self) -> None:
        cancel_event = threading.Event()
        self._two_pass_cancel = cancel_event
        self._two_pass_retry_pending = False
        self._segmenter.reset()
        self._pass1_cursor = 0
        self._last_pass1_text = ""
        self._pass1_speaker_blocked = bool(
            self._voiceprint_active
            and self._speaker_guard is not None
            and getattr(self._speaker_guard, "has_enrolled_profile", False)
        )
        self._pass1_speaker_reject_streak = 0
        self._pass1_last_speaker_check_frame = 0
        self._pass1_frozen_prefix = ""
        self._two_pass_session_id = self._segment_store.start_session()
        self._processed_buffer.reset()
        if self._segment_preparer is not None:
            self._segment_preparer.reset_session()
        elif self._speaker_guard is not None:
            self._speaker_guard.reset_session()
        if self._use_public_place_frontend():
            assert self._audio_processor is not None
            self._audio_processor.reset()
        preview_engine = getattr(self._recognizer, "preview_engine", None)
        if preview_engine is not None:
            set_mode = getattr(preview_engine, "set_public_place_mode", None)
            if callable(set_mode):
                set_mode(self._public_place_mode)
            preview_engine.reset_session()
        self._two_pass_queue = queue.Queue()
        session_id = self._two_pass_session_id
        self._two_pass_worker = threading.Thread(
            target=self._run_two_pass_worker,
            args=(session_id, self._two_pass_queue, cancel_event),
            name=f"VIM2-Pass2-{session_id}",
            daemon=True,
        )
        self._two_pass_worker.start()

    def _ingest_two_pass_delta(self, delta: AudioArtifact) -> AudioArtifact:
        if not self._use_public_place_frontend() or delta.frame_count == 0:
            return delta
        assert self._audio_processor is not None
        processed = self._audio_processor.process(delta.samples)
        self._processed_buffer.append(processed)
        return AudioArtifact(
            processed,
            delta.sample_rate,
            delta.warnings,
            start_frame=delta.start_frame,
        )

    def _read_two_pass_range(self, start_frame: int, end_frame: int) -> AudioArtifact:
        if self._use_public_place_frontend():
            return self._processed_buffer.read_range(start_frame, end_frame)
        return self._recorder.read_range(start_frame, end_frame)

    def _read_raw_range(self, start_frame: int, end_frame: int) -> AudioArtifact | None:
        if not self._use_public_place_frontend():
            return None
        read_range = getattr(self._recorder, "read_range", None)
        if not callable(read_range):
            return None
        try:
            return read_range(start_frame, end_frame)
        except (RuntimeError, ValueError):
            return None

    def _two_pass_buffer_bounds(self) -> tuple[int, int]:
        if self._use_public_place_frontend():
            return (
                self._processed_buffer.base_frame,
                self._processed_buffer.captured_frames,
            )
        return (
            getattr(self._recorder, "base_frame", 0),
            getattr(self._recorder, "captured_frames", 0),
        )

    def _step_two_pass_preview(self) -> str:
        end_frame = getattr(self._recorder, "captured_frames", 0)
        if end_frame > self._pass1_cursor and callable(
            getattr(self._recorder, "read_range", None)
        ):
            delta = self._recorder.read_range(self._pass1_cursor, end_frame)
            try:
                effective = self._ingest_two_pass_delta(delta)
                self._consume_two_pass_chunk(effective)
            finally:
                self._recorder.discard(delta)
            self._pass1_cursor = end_frame
        finalized, pending, active = self._segment_store.render_layers()
        return f"{finalized}{pending}{active}"

    def _consume_two_pass_chunk(
        self, delta: AudioArtifact, *, skip_speaker_gate: bool = False
    ) -> None:
        if delta.frame_count == 0:
            return
        preview_engine = getattr(self._recognizer, "preview_engine", None)
        # Process in bounded 64ms subchunks (1024 samples at 16kHz) so VAD silence
        # transitions are never smeared across multi-second bursts or Stop tails.
        subchunk_frames = max(1, int(delta.sample_rate * 0.064))
        for offset in range(0, delta.frame_count, subchunk_frames):
            sub = delta.samples[offset : offset + subchunk_frames]
            sub_start = delta.start_frame + offset
            was_blocked = False if skip_speaker_gate else self._pass1_speaker_blocked
            if preview_engine is not None:
                # When Pass-1 speaker gate has identified a bystander, feed silence
                # to Zipformer so bystander words do not accumulate in preview/logs,
                # while keeping real audio energy for VAD segmentation.
                if was_blocked:
                    detect_fn = getattr(preview_engine, "_detect_speech", None)
                    if callable(detect_fn):
                        is_speech = bool(detect_fn(sub))
                    else:
                        sub_rms = float((sub.astype("float64") ** 2).mean() ** 0.5)
                        is_speech = sub_rms >= 0.002
                    text = ""
                    is_endpoint = False
                else:
                    step = preview_engine.accept_chunk(sub)
                    text = step.text
                    is_speech = step.is_speech
                    is_endpoint = step.is_endpoint
                    if text and len(text) > len(self._last_pass1_text):
                        sub_rms = float((sub.astype("float64") ** 2).mean() ** 0.5)
                        if sub_rms >= 0.0012:
                            # Pass-1 streaming text growth on non-silent audio is a direct
                            # speech signal even if VAD missed quiet speech.
                            is_speech = True
                    if text:
                        self._last_pass1_text = text
            else:
                rms = float((sub.astype("float64") ** 2).mean() ** 0.5)
                text = ""
                is_speech = rms >= 0.002
                is_endpoint = False
            if skip_speaker_gate:
                self._pass1_speaker_blocked = False
                self._pass1_speaker_reject_streak = 0
                display_text = f"{self._pass1_frozen_prefix}{text}"
            else:
                self._update_pass1_speaker_gate(
                    end_frame=sub_start + len(sub),
                    sample_rate=delta.sample_rate,
                    is_speech=is_speech,
                )
                if (
                    not was_blocked
                    and self._pass1_speaker_blocked
                    and preview_engine is not None
                ):
                    if self._last_pass1_text:
                        self._pass1_frozen_prefix = (
                            f"{self._pass1_frozen_prefix}{self._last_pass1_text}"
                        )
                    preview_engine.reset_utterance()
                    self._last_pass1_text = ""
                elif (
                    was_blocked
                    and not self._pass1_speaker_blocked
                    and preview_engine is not None
                ):
                    # Back-feed the opening ~0.8s that was held during initial verification
                    # so Pass-1 ref text does not miss the first words of the sentence.
                    active_start = self._segmenter.active_start_frame
                    cur_end = sub_start + len(sub)
                    back_start = max(
                        active_start if active_start is not None else 0,
                        cur_end - int(delta.sample_rate * 0.8),
                    )
                    if cur_end > back_start:
                        try:
                            back_art = self._read_two_pass_range(back_start, cur_end)
                        except (RuntimeError, ValueError):
                            back_art = None
                        if back_art is not None and back_art.frame_count > 0:
                            try:
                                accept_rec = getattr(
                                    preview_engine, "accept_recognizer_only", None
                                )
                                if callable(accept_rec):
                                    text = accept_rec(back_art.samples)
                                else:
                                    back_step = preview_engine.accept_chunk(
                                        back_art.samples
                                    )
                                    text = back_step.text
                                if text:
                                    self._last_pass1_text = text
                            finally:
                                self._recorder.discard(back_art)
                if self._pass1_speaker_blocked:
                    display_text = self._pass1_frozen_prefix
                else:
                    display_text = f"{self._pass1_frozen_prefix}{text}"
            self._segment_store.set_active_preview(
                self._two_pass_session_id, display_text
            )
            span = self._segmenter.feed(
                sub,
                start_frame=sub_start,
                is_speech=is_speech,
                preview_text=display_text,
                is_endpoint=is_endpoint,
            )
            if span is not None:
                self._last_pass1_text = ""
                self._pass1_frozen_prefix = ""
                self._pass1_speaker_blocked = bool(
                    self._voiceprint_active
                    and self._speaker_guard is not None
                    and getattr(self._speaker_guard, "has_enrolled_profile", False)
                )
                self._pass1_speaker_reject_streak = 0
                self._pass1_last_speaker_check_frame = span.end_frame
                if preview_engine is not None:
                    preview_engine.reset_utterance()
                logging.getLogger(__name__).info(
                    "Two-pass segment emitted: start=%.2fs end=%.2fs forced=%s",
                    span.start_frame / delta.sample_rate,
                    span.end_frame / delta.sample_rate,
                    span.forced_split,
                )
                self._enqueue_two_pass_span(span)

    def _update_pass1_speaker_gate(
        self,
        *,
        end_frame: int,
        sample_rate: int,
        is_speech: bool,
    ) -> None:
        if (
            not self._voiceprint_active
            or self._speaker_guard is None
            or not getattr(self._speaker_guard, "is_available", True)
        ):
            self._pass1_speaker_blocked = False
            return
        active_start = self._segmenter.active_start_frame
        if active_start is None:
            self._pass1_speaker_blocked = bool(
                getattr(self._speaker_guard, "has_enrolled_profile", False)
            )
            return
        # When waiting to unlock Pass-1, probe faster (0.25s) with a shorter 0.8s
        # window so user speech appears promptly even right after a bystander.
        if self._pass1_speaker_blocked:
            check_interval = int(sample_rate * 0.25)
            min_window = int(sample_rate * 0.55)
            max_window = int(sample_rate * 0.80)
        else:
            check_interval = int(sample_rate * 0.50)
            min_window = int(sample_rate * 0.60)
            max_window = int(sample_rate * 1.20)
        if (
            not is_speech
            or end_frame - active_start < min_window
            or end_frame - self._pass1_last_speaker_check_frame < check_interval
        ):
            return
        self._pass1_last_speaker_check_frame = end_frame
        win_start = max(active_start, end_frame - max_window)
        try:
            window = self._read_two_pass_range(win_start, end_frame)
        except (RuntimeError, ValueError):
            return
        try:
            try:
                check = self._speaker_guard.verify_segment(
                    window.samples, window.sample_rate, update_anchor=False
                )
            except TypeError:
                check = self._speaker_guard.verify_segment(
                    window.samples, window.sample_rate
                )
        finally:
            self._recorder.discard(window)
        if check.accepted:
            self._pass1_speaker_reject_streak = 0
            self._pass1_speaker_blocked = False
        else:
            self._pass1_speaker_reject_streak += 1
            # Require 2 consecutive rejections (~1.0s) before wiping an active
            # primary-speaker preview, so brief mid-sentence breaths never clear ref.
            if self._pass1_speaker_blocked or self._pass1_speaker_reject_streak >= 2:
                self._pass1_speaker_blocked = True

    def _enqueue_two_pass_span(self, span) -> None:
        if self._two_pass_queue is None:
            return
        if self._segment_store.queued_count() >= 4:
            merged = self._segment_store.merge_oldest_queued(
                self._two_pass_session_id, max_frames=16_000 * 20
            )
            if merged is not None:
                self._two_pass_queue.put(merged)
        record = self._segment_store.add_segment(self._two_pass_session_id, span)
        if record is not None:
            self._two_pass_queue.put(record)

    def _run_two_pass_worker(
        self,
        session_id: int,
        work_queue: queue.Queue[SegmentRecord | None],
        cancel_event: threading.Event,
    ) -> None:
        transcribe_segment = getattr(
            self._recognizer, "transcribe_segment", self._recognizer.transcribe
        )
        while True:
            item = work_queue.get()
            if item is None:
                return
            if cancel_event.is_set() or session_id != self._segment_store.session_id:
                continue
            if not self._segment_store.mark_refining(item.key):
                continue
            try:
                audio = self._read_two_pass_range(item.start_frame, item.end_frame)
            except (RuntimeError, ValueError) as exc:
                self._segment_store.mark_failed(item.key, str(exc))
                continue

            speaker_note = ""
            segment_was_masked = False
            if self._voiceprint_active and self._segment_preparer is not None:
                raw_guide = self._read_raw_range(item.start_frame, item.end_frame)
                try:
                    if raw_guide is not None:
                        try:
                            prepared = self._segment_preparer.prepare(
                                audio,
                                raw_audio=raw_guide,
                                cancel_event=cancel_event,
                            )
                        except TypeError:
                            prepared = self._segment_preparer.prepare(
                                audio, cancel_event=cancel_event
                            )
                    else:
                        prepared = self._segment_preparer.prepare(
                            audio, cancel_event=cancel_event
                        )
                finally:
                    if raw_guide is not None:
                        self._recorder.discard(raw_guide)
                sim_val = (
                    f"{prepared.similarity:.3f}"
                    if prepared.similarity is not None
                    else "n/a"
                )
                speaker_note = (
                    f" speaker={prepared.source}({sim_val},kept={prepared.kept_ratio:.0%})"
                )
                if not prepared.accepted:
                    logging.getLogger(__name__).info(
                        "Two-pass segment rejected by speaker guard: id=%d dur=%.2fs "
                        "sim=%s source=%s",
                        item.key.segment_id,
                        audio.duration_seconds,
                        sim_val,
                        prepared.source,
                    )
                    self._recorder.discard(audio)
                    if self._segment_store.mark_finalized(item.key, ""):
                        self._release_safe_pcm()
                    continue
                if prepared.modified:
                    segment_was_masked = True
                    audio = prepared.audio
            elif self._voiceprint_active and self._speaker_guard is not None:
                raw_guide = self._read_raw_range(item.start_frame, item.end_frame)
                try:
                    verify_src = raw_guide if raw_guide is not None else audio
                    check = self._speaker_guard.verify_segment(
                        verify_src.samples, verify_src.sample_rate
                    )
                finally:
                    if raw_guide is not None:
                        self._recorder.discard(raw_guide)
                sim_val = (
                    f"{check.similarity:.3f}"
                    if check.similarity is not None
                    else "n/a"
                )
                speaker_note = f" speaker={check.source}({sim_val})"
                if not check.accepted:
                    logging.getLogger(__name__).info(
                        "Two-pass segment rejected by speaker guard: id=%d dur=%.2fs "
                        "sim=%s source=%s",
                        item.key.segment_id,
                        audio.duration_seconds,
                        sim_val,
                        check.source,
                    )
                    self._recorder.discard(audio)
                    if self._segment_store.mark_finalized(item.key, ""):
                        self._release_safe_pcm()
                    continue

            t_refine = monotonic()
            try:
                text = transcribe_segment(
                    audio,
                    self._model_id or ModelId.GPU,
                    cancel_event=cancel_event,
                )
            except TranscriptionCancelled:
                return
            except RECOGNITION_ERRORS as exc:
                self._segment_store.mark_failed(item.key, str(exc))
                continue
            finally:
                self._recorder.discard(audio)

            # Cross-check Pass 2 completeness against Pass 1 preview; skip when
            # speaker masking intentionally removed bystander speech from this segment.
            preview_core = self._core_char_count(item.preview_text)
            refined_core = self._core_char_count(text)
            if (
                not segment_was_masked
                and preview_core >= 4
                and refined_core < preview_core * 0.5
            ):
                try:
                    recovered = self._retry_segment_with_expanded_context(
                        item,
                        transcribe_segment=transcribe_segment,
                        cancel_event=cancel_event,
                        sample_rate=audio.sample_rate,
                    )
                    if (
                        recovered is None
                        or self._core_char_count(recovered) <= max(refined_core, 2)
                    ):
                        padded_recovered = self._retry_segment_with_silence_padding(
                            item,
                            transcribe_segment=transcribe_segment,
                            cancel_event=cancel_event,
                            sample_rate=audio.sample_rate,
                        )
                        if padded_recovered is not None and self._core_char_count(
                            padded_recovered
                        ) > self._core_char_count(recovered or ""):
                            recovered = padded_recovered
                except TranscriptionCancelled:
                    return
                if recovered is not None and self._core_char_count(recovered) > refined_core:
                    logging.getLogger(__name__).info(
                        "Two-pass segment recovered via retry: id=%d "
                        "preview_chars=%d before=%d after=%d",
                        item.key.segment_id,
                        preview_core,
                        refined_core,
                        self._core_char_count(recovered),
                    )
                    text = recovered
                    refined_core = self._core_char_count(text)
                stripped_pass2 = text.strip()
                if preview_core >= 4 and (
                    not stripped_pass2
                    or (len(stripped_pass2) == 1 and stripped_pass2.isascii())
                ):
                    logging.getLogger(__name__).warning(
                        "Two-pass segment collapsed (id=%d pass2_chars=%d preview_chars=%d); "
                        "falling back to Pass-1 preview",
                        item.key.segment_id,
                        len(stripped_pass2),
                        preview_core,
                    )
                    text = item.preview_text.strip()

            text = suppress_repetition_hallucinations(text).text
            logging.getLogger(__name__).info(
                "Two-pass segment refined: id=%d dur=%.2fs refine=%.2fs chars=%d%s",
                item.key.segment_id,
                audio.duration_seconds,
                monotonic() - t_refine,
                len(text),
                speaker_note,
            )
            if self._segment_store.mark_finalized(item.key, text):
                self._release_safe_pcm()

    @staticmethod
    def _core_char_count(text: str) -> int:
        return sum(1 for ch in text if ch.isalnum())

    def _retry_segment_with_expanded_context(
        self,
        item: SegmentRecord,
        *,
        transcribe_segment,
        cancel_event: threading.Event,
        sample_rate: int,
    ) -> str | None:
        pad_frames = int(sample_rate * 0.5)
        base_frame, captured_frames = self._two_pass_buffer_bounds()
        prev_end, next_start = self._segment_store.neighbor_bounds(
            item.key.segment_id
        )
        lower_bound = max(base_frame, prev_end)
        upper_bound = (
            min(captured_frames, next_start)
            if next_start is not None
            else captured_frames
        )
        exp_start = max(lower_bound, item.start_frame - pad_frames)
        exp_end = min(upper_bound, item.end_frame + pad_frames)
        if exp_end <= exp_start or (
            exp_start == item.start_frame and exp_end == item.end_frame
        ):
            return None
        try:
            expanded = self._read_two_pass_range(exp_start, exp_end)
        except (RuntimeError, ValueError):
            logging.getLogger(__name__).warning(
                "Unable to read expanded context for segment %d",
                item.key.segment_id,
                exc_info=True,
            )
            return None
        try:
            return transcribe_segment(
                expanded,
                self._model_id or ModelId.GPU,
                cancel_event=cancel_event,
            )
        except TranscriptionCancelled:
            raise
        except RECOGNITION_ERRORS:
            logging.getLogger(__name__).warning(
                "Expanded-context recognition failed for segment %d",
                item.key.segment_id,
                exc_info=True,
            )
            return None
        finally:
            self._recorder.discard(expanded)

    def _retry_segment_with_silence_padding(
        self,
        item: SegmentRecord,
        *,
        transcribe_segment,
        cancel_event: threading.Event,
        sample_rate: int,
    ) -> str | None:
        import numpy as np

        try:
            raw_audio = self._read_two_pass_range(item.start_frame, item.end_frame)
        except (RuntimeError, ValueError):
            return None
        try:
            pad = np.zeros(int(sample_rate * 0.3), dtype=np.float32)
            padded_samples = np.concatenate((pad, raw_audio.samples, pad))
            padded = AudioArtifact(
                samples=padded_samples,
                sample_rate=raw_audio.sample_rate,
                warnings=raw_audio.warnings,
                start_frame=raw_audio.start_frame,
            )
        finally:
            self._recorder.discard(raw_audio)
        try:
            return transcribe_segment(
                padded,
                self._model_id or ModelId.GPU,
                cancel_event=cancel_event,
            )
        except TranscriptionCancelled:
            raise
        except RECOGNITION_ERRORS:
            return None

    def _release_safe_pcm(self) -> None:
        release_before = getattr(self._recorder, "release_before", None)
        safe_frame = self._segment_store.safe_release_frame(
            pass1_cursor=self._pass1_cursor,
            pre_roll_frames=self._segmenter.pre_roll_frames,
            active_start_frame=self._segmenter.active_start_frame,
        )
        if safe_frame > 0:
            if callable(release_before) and not self._debug_mode:
                release_before(safe_frame)
            if self._use_public_place_frontend():
                self._processed_buffer.release_before(safe_frame)

    def _stop_two_pass(self, *, manage_state: bool) -> str:
        if manage_state and not self._shutting_down:
            self._machine.transition_to(AppState.FINALIZING)
        end_frame = getattr(self._recorder, "captured_frames", 0)
        if end_frame > self._pass1_cursor and callable(
            getattr(self._recorder, "read_range", None)
        ):
            tail = self._recorder.read_range(self._pass1_cursor, end_frame)
            try:
                effective_tail = self._ingest_two_pass_delta(tail)
                self._consume_two_pass_chunk(effective_tail)
            finally:
                self._recorder.discard(tail)
            self._pass1_cursor = end_frame
        preview_engine = getattr(self._recognizer, "preview_engine", None)
        flushed_preview = ""
        if preview_engine is not None:
            raw_flush = preview_engine.flush()
            if self._pass1_speaker_blocked:
                flushed_preview = self._pass1_frozen_prefix
            else:
                flushed_preview = f"{self._pass1_frozen_prefix}{raw_flush}"
            if flushed_preview:
                self._segment_store.set_active_preview(
                    self._two_pass_session_id, flushed_preview
                )
        final_span = self._segmenter.flush(end_frame)
        if final_span is not None:
            if flushed_preview:
                from vim2.two_pass import SegmentSpan

                final_span = SegmentSpan(
                    start_frame=final_span.start_frame,
                    end_frame=final_span.end_frame,
                    preview_text=flushed_preview,
                    forced_split=final_span.forced_split,
                )
            self._enqueue_two_pass_span(final_span)
        else:
            # Fallback: never silently drop uncovered non-silent audio (first OR trailing short speech)
            from vim2.two_pass import SegmentSpan

            base, _ = self._two_pass_buffer_bounds()
            last_covered = self._segment_store.last_covered_frame()
            uncovered_start = max(base, last_covered)
            no_segments_yet = last_covered <= base
            rms_threshold = (
                0.0005
                if no_segments_yet and (end_frame - base) >= 4_800
                else 0.0012
            )
            if end_frame > uncovered_start:
                chunk_frames = 16_000 * 18
                can_probe = self._use_public_place_frontend() or callable(
                    getattr(self._recorder, "read_range", None)
                )
                fallback_spans: list[tuple[int, int]] = []
                for seg_start in range(uncovered_start, end_frame, chunk_frames):
                    seg_end = min(end_frame, seg_start + chunk_frames)
                    if seg_end <= seg_start:
                        continue
                    if can_probe:
                        probe = self._read_two_pass_range(seg_start, seg_end)
                        has_signal = self._has_speech_energy(
                            probe.samples,
                            probe.sample_rate,
                            rms_threshold=rms_threshold,
                        )
                        self._recorder.discard(probe)
                        if not has_signal:
                            continue
                    fallback_spans.append((seg_start, seg_end))
                for idx, (seg_start, seg_end) in enumerate(fallback_spans):
                    self._enqueue_two_pass_span(
                        SegmentSpan(
                            start_frame=seg_start,
                            end_frame=seg_end,
                            preview_text=(
                                flushed_preview
                                if idx == len(fallback_spans) - 1
                                else ""
                            ),
                            forced_split=False,
                        )
                    )
        if self._two_pass_queue is not None:
            self._two_pass_queue.put(None)
        if self._two_pass_worker is not None:
            self._two_pass_worker.join()
            self._two_pass_worker = None
        self._two_pass_queue = None

        if self._final_cancel.is_set() or self._two_pass_cancel.is_set():
            artifact = self._recorder.stop()
            self._recorder.discard(artifact)
            self._capture_sealed = False
            self._two_pass_active = False
            self._processed_buffer.reset()
            self._segment_store.cancel_session()
            self._segment_store.cleanup_draft(self._two_pass_session_id)
            if (
                manage_state
                and not self._shutting_down
                and self.state is AppState.FINALIZING
            ):
                self._machine.transition_to(AppState.READY)
            raise TranscriptionCancelled("Finalizing cancelled")

        failed = self._segment_store.failed_records()
        artifact = self._recorder.stop()
        self._capture_sealed = False
        self._warnings = artifact.warnings
        self._two_pass_active = False

        if self._use_public_place_frontend():
            assert self._audio_processor is not None
            stats = self._audio_processor.summary()
            logging.getLogger(__name__).info(
                "Public-place frontend summary: backend=%s total_frames=%d "
                "loud_gated_ratio=%.3f raw_rms_p50=%.5f out_rms_p50=%.5f",
                stats.backend,
                stats.total_frames,
                stats.loud_gated_ratio,
                stats.raw_rms_p50,
                stats.out_rms_p50,
            )

        if failed or self._segment_store.has_incomplete():
            if self._use_public_place_frontend():
                processed_snap = self._processed_buffer.snapshot_all()
                self._pending_audio = AudioArtifact(
                    processed_snap.samples,
                    processed_snap.sample_rate,
                    artifact.warnings,
                    start_frame=processed_snap.start_frame,
                )
            else:
                self._pending_audio = artifact
            self._processed_buffer.reset()
            self._two_pass_retry_pending = True
            message = (
                failed[0].error
                if failed and failed[0].error
                else "Two-pass refinement did not complete for all segments"
            )
            self._failure_details = {
                "schema_version": 1,
                "failed_at": datetime.now(timezone.utc).isoformat(),
                "model_id": (self._model_id or ModelId.GPU).value,
                "recognizer": self._recognizer.debug_context(),
                "error": {
                    "type": "TwoPassSegmentError",
                    "message": message,
                    "failed_segments": [rec.key.segment_id for rec in failed],
                },
            }
            if manage_state and not self._shutting_down:
                self._machine.transition_to(AppState.RETRY_PENDING)
            raise FinalRecognitionError(message)

        text = self._segment_store.finalized_text()
        reference_text = self._segment_store.preview_reference_text()
        if not text and artifact.samples.size > 0:
            peak_rms = self._peak_window_rms(
                artifact.samples, artifact.sample_rate
            )
            logging.getLogger(__name__).info(
                "Two-pass finalized: frames=%d chars=0 peak_rms=%.5f",
                end_frame,
                peak_rms,
            )
        else:
            logging.getLogger(__name__).info(
                "Two-pass finalized: frames=%d chars=%d", end_frame, len(text)
            )
        self._processed_buffer.reset()
        self._pending_audio = artifact
        try:
            return self._complete(
                text,
                manage_state=manage_state,
                reference_text=reference_text,
            )
        finally:
            self._segment_store.cleanup_draft(self._two_pass_session_id)

    def _retry_two_pass(self, *, manage_state: bool) -> str:
        if self._pending_audio is None:
            raise RuntimeError("There is no failed recording to retry")
        artifact = self._pending_audio
        transcribe_segment = getattr(
            self._recognizer, "transcribe_segment", self._recognizer.transcribe
        )
        for rec in self._segment_store.failed_records():
            rel_start = max(0, rec.start_frame - artifact.start_frame)
            rel_end = min(artifact.frame_count, rec.end_frame - artifact.start_frame)
            segment_audio = AudioArtifact(
                artifact.samples[rel_start:rel_end],
                artifact.sample_rate,
                start_frame=rec.start_frame,
            )
            if self._voiceprint_active and self._segment_preparer is not None:
                prepared = self._segment_preparer.prepare(segment_audio)
                if not prepared.accepted:
                    rec.status = rec.status.__class__.REFINING
                    self._segment_store.mark_finalized(rec.key, "")
                    continue
                if prepared.modified:
                    segment_audio = prepared.audio
            try:
                if self._final_cancel.is_set():
                    raise TranscriptionCancelled("Finalizing cancelled")
                try:
                    text = transcribe_segment(
                        segment_audio,
                        self._model_id or ModelId.GPU,
                        cancel_event=self._final_cancel,
                    )
                except TypeError:
                    text = transcribe_segment(
                        segment_audio, self._model_id or ModelId.GPU
                    )
            except TranscriptionCancelled:
                self._two_pass_retry_pending = False
                self._recorder.discard(artifact)
                self._pending_audio = None
                self._failure_details = None
                self._segment_store.cancel_session()
                self._segment_store.cleanup_draft(self._two_pass_session_id)
                if (
                    manage_state
                    and not self._shutting_down
                    and self.state is AppState.FINALIZING
                ):
                    self._machine.transition_to(AppState.READY)
                raise
            except RECOGNITION_ERRORS as exc:
                self._segment_store.mark_failed(rec.key, str(exc))
                if manage_state and not self._shutting_down:
                    self._machine.transition_to(AppState.RETRY_PENDING)
                raise FinalRecognitionError(str(exc)) from exc
            text = suppress_repetition_hallucinations(text).text
            rec.status = rec.status.__class__.REFINING
            self._segment_store.mark_finalized(rec.key, text)

        self._two_pass_retry_pending = False
        full_text = self._segment_store.finalized_text()
        try:
            return self._complete(full_text, manage_state=manage_state)
        finally:
            self._segment_store.cleanup_draft(self._two_pass_session_id)

    def _cancel_two_pass_pipeline(self) -> None:
        self._two_pass_cancel.set()
        self._segment_store.cancel_session()
        if self._two_pass_queue is not None:
            self._two_pass_queue.put(None)
        if self._two_pass_worker is not None:
            self._two_pass_worker.join(timeout=5.0)
            self._two_pass_worker = None
        self._two_pass_queue = None
        self._two_pass_active = False
        self._processed_buffer.reset()
        if self._audio_processor is not None:
            self._audio_processor.reset()

    @staticmethod
    def _peak_window_rms(samples, sample_rate: int) -> float:
        if samples.size == 0:
            return 0.0
        win = max(1, int(sample_rate * 0.064))
        peak = 0.0
        for start in range(0, samples.size, win):
            chunk = samples[start : start + win].astype("float64")
            rms = float((chunk * chunk).mean() ** 0.5)
            if rms > peak:
                peak = rms
        return peak

    @staticmethod
    def _has_speech_energy(samples, sample_rate: int, *, rms_threshold: float = 0.004) -> bool:
        return VoiceSession._peak_window_rms(samples, sample_rate) >= rms_threshold
