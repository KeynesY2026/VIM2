from __future__ import annotations

import logging
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import Protocol

from vim2.audio import AudioArtifact, RecordingSealedError
from vim2.diagnostics import write_failure_audio, write_failure_case
from vim2.draft import GpuGenerationLimitError
from vim2.models import ModelId
from vim2.postprocessing import (
    TextPostProcessor,
    TextPostProcessingPipeline,
)
from vim2.preview import CpuPreviewPolicy, DraftPreviewPolicy
from vim2.recognizer import TranscriptionCancelled
from vim2.state import AppState, StateMachine
from vim2.transcript import (
    StableCheckpoint,
    StablePrefixTracker,
    merge_stable_tail,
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

    @property
    def state(self) -> AppState:
        return self._machine.current

    @property
    def warnings(self) -> tuple[str, ...]:
        return self._warnings

    @property
    def uses_live_draft(self) -> bool:
        return getattr(self._recognizer, "supports_live_draft", False)

    def _reset_live_draft(self) -> None:
        if self.uses_live_draft:
            self._recognizer.reset_live_draft()

    def start(self, *, target_window: int, model_id: ModelId) -> None:
        if self.state is not AppState.READY:
            raise RuntimeError(f"Cannot start recording while {self.state.value}")
        if self.uses_live_draft:
            policy: DraftPreviewPolicy | None = DraftPreviewPolicy()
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
        if policy is not None:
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
        if not self._capture_sealed:
            self.seal(manage_state=manage_state)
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
        if self.uses_live_draft:
            return self._recognizer.transcribe_final(artifact, model_id).strip()
        checkpoint = self._stable_prefix.checkpoint
        if allow_tail and checkpoint is not None:
            overlap_frames = (
                artifact.sample_rate * self._tail_overlap_seconds
            )
            start_frame = max(0, checkpoint.frame_count - overlap_frames)
            tail_frames = artifact.frame_count - start_frame
            if tail_frames <= artifact.frame_count * MAX_TAIL_RATIO:
                merged = self._recognize_tail(
                    artifact, model_id, checkpoint, start_frame
                )
                if merged is not None:
                    return merged
        return self._recognizer.transcribe(artifact, model_id).strip()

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

    def _complete(self, text: str, *, manage_state: bool = True) -> str:
        if self._pending_audio is None or self._target_window is None:
            raise RuntimeError("Recognition session data is incomplete")
        artifact = self._pending_audio
        try:
            if self._shutting_down:
                return ""
            formatted_text = self._text_postprocessor.process(text)
            if formatted_text and not self._shutting_down:
                self._paster.paste(formatted_text, self._target_window)
            return formatted_text
        finally:
            self._recorder.discard(artifact)
            self._pending_audio = None
            self._failure_details = None
            self._capture_sealed = False
            self._reset_live_draft()
            if manage_state and not self._shutting_down:
                self._machine.transition_to(AppState.READY)

    def cancel(self) -> None:
        self._preview_policy_approved = False
        self._reset_live_draft()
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
        if self.state in {AppState.RECORDING, AppState.LIVE_TRANSCRIBING}:
            self._recorder.cancel()
            self._capture_sealed = False

    def finish_shutdown(self) -> None:
        self._shutting_down = True
        self._preview_policy_approved = False
        self._failure_details = None
        if self._pending_audio is not None:
            self._recorder.discard(self._pending_audio)
            self._pending_audio = None

    def shutdown(self) -> None:
        self.begin_shutdown()
        self.finish_shutdown()
