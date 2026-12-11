from __future__ import annotations

from enum import StrEnum
import threading


class AppState(StrEnum):
    STARTING = "starting"
    MODEL_LOADING = "model_loading"
    READY = "ready"
    RECORDING = "recording"
    LIVE_TRANSCRIBING = "live_transcribing"
    FINALIZING = "finalizing"
    RETRY_PENDING = "retry_pending"
    MODEL_SWITCHING = "model_switching"
    ERROR = "error"
    EXITING = "exiting"


_TRANSITIONS: dict[AppState, frozenset[AppState]] = {
    AppState.STARTING: frozenset(
        {AppState.MODEL_LOADING, AppState.ERROR, AppState.EXITING}
    ),
    AppState.MODEL_LOADING: frozenset(
        {AppState.READY, AppState.ERROR, AppState.EXITING}
    ),
    AppState.READY: frozenset(
        {
            AppState.RECORDING,
            AppState.MODEL_SWITCHING,
            AppState.ERROR,
            AppState.EXITING,
        }
    ),
    AppState.RECORDING: frozenset(
        {
            AppState.LIVE_TRANSCRIBING,
            AppState.FINALIZING,
            AppState.READY,
            AppState.ERROR,
            AppState.EXITING,
        }
    ),
    AppState.LIVE_TRANSCRIBING: frozenset(
        {
            AppState.RECORDING,
            AppState.FINALIZING,
            AppState.READY,
            AppState.ERROR,
            AppState.EXITING,
        }
    ),
    AppState.FINALIZING: frozenset(
        {
            AppState.READY,
            AppState.RETRY_PENDING,
            AppState.ERROR,
            AppState.EXITING,
        }
    ),
    AppState.RETRY_PENDING: frozenset(
        {AppState.FINALIZING, AppState.READY, AppState.EXITING}
    ),
    AppState.MODEL_SWITCHING: frozenset(
        {AppState.READY, AppState.MODEL_LOADING, AppState.ERROR, AppState.EXITING}
    ),
    AppState.ERROR: frozenset(
        {
            AppState.MODEL_LOADING,
            AppState.READY,
            AppState.FINALIZING,
            AppState.EXITING,
        }
    ),
    AppState.EXITING: frozenset(),
}


class StateMachine:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._current = AppState.STARTING

    @property
    def current(self) -> AppState:
        with self._lock:
            return self._current

    def transition_to(self, next_state: AppState) -> None:
        with self._lock:
            if next_state not in _TRANSITIONS[self._current]:
                raise ValueError(
                    f"Invalid state transition: {self._current.value} -> {next_state.value}"
                )
            self._current = next_state
