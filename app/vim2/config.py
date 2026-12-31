from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

from vim2.models import ModelId
from vim2.polish import (
    DEFAULT_POLISH_DEVICE,
    DEFAULT_POLISH_MODE,
    DEFAULT_POLISH_MODEL,
    DEFAULT_POLISH_TIMEOUT_MS,
    MAX_POLISH_TIMEOUT_MS,
    MIN_POLISH_TIMEOUT_MS,
    PolishDevice,
    PolishMode,
    PolishModelId,
)

logger = logging.getLogger(__name__)

_LEGACY_MODEL_IDS = {
    "qwen3-asr-0.6b-fp16": ModelId.GPU,
    "qwen3-asr-1.7b-int8": ModelId.GPU,
}
_LEGACY_POLISH_MODEL_IDS = {
    "qwen3-0.6b-q4": PolishModelId.QWEN3_1_7B,
}

DEFAULT_HOTKEY = "RightAlt"
DEFAULT_PREVIEW_INTERVAL_MS = 1_000
MIN_PREVIEW_INTERVAL_MS = 250
MAX_PREVIEW_INTERVAL_MS = 1_000
DEFAULT_PREVIEW_WINDOW_SECONDS = 8
MIN_PREVIEW_WINDOW_SECONDS = 1
MAX_PREVIEW_WINDOW_SECONDS = 30
DEFAULT_TAIL_OVERLAP_SECONDS = 5
MIN_TAIL_OVERLAP_SECONDS = 1
MAX_TAIL_OVERLAP_SECONDS = 15


class PublicPlaceLevel(StrEnum):
    OFF = "off"
    DENOISE = "denoise"
    VOICEPRINT = "voiceprint"


@dataclass(frozen=True, slots=True)
class Settings:
    selected_model: ModelId = ModelId.GPU
    hotkey: str = DEFAULT_HOTKEY
    max_recording_seconds: int = 300
    preview_interval_ms: int = DEFAULT_PREVIEW_INTERVAL_MS
    preview_window_seconds: int = DEFAULT_PREVIEW_WINDOW_SECONDS
    tail_overlap_seconds: int = DEFAULT_TAIL_OVERLAP_SECONDS
    normalize_numbers: bool = True
    polish_device: PolishDevice = DEFAULT_POLISH_DEVICE
    polish_model: PolishModelId = DEFAULT_POLISH_MODEL
    polish_mode: PolishMode = DEFAULT_POLISH_MODE
    polish_timeout_ms: int = DEFAULT_POLISH_TIMEOUT_MS
    public_place_mode: bool = False
    public_place_level: PublicPlaceLevel = PublicPlaceLevel.OFF
    debug_mode: bool = False

    def __post_init__(self) -> None:
        # Keep legacy boolean flag and 4-level enum synchronized.
        if self.public_place_level is PublicPlaceLevel.OFF and self.public_place_mode:
            object.__setattr__(
                self, "public_place_level", PublicPlaceLevel.VOICEPRINT
            )
        elif (
            self.public_place_level is not PublicPlaceLevel.OFF
            and not self.public_place_mode
        ):
            object.__setattr__(self, "public_place_mode", True)


class SettingsRepository:
    def __init__(self, config_dir: Path) -> None:
        self._config_dir = config_dir
        self._settings_path = config_dir / "settings.json"
        self._local_settings_path = Path.home() / ".vim2" / "settings.local.json"
        self._hotkey_path = config_dir / "hotkey.conf"

    def load(self) -> Settings:
        values: dict[str, object] = {}
        if self._settings_path.is_file():
            values = json.loads(self._settings_path.read_text(encoding="utf-8"))
        if self._local_settings_path.is_file():
            values.update(
                json.loads(self._local_settings_path.read_text(encoding="utf-8"))
            )

        raw_model = values.get("selected_model", ModelId.GPU)
        if isinstance(raw_model, str) and raw_model in _LEGACY_MODEL_IDS:
            model = _LEGACY_MODEL_IDS[raw_model]
            logger.info(
                "Migrated legacy GPU model %s to %s", raw_model, model.value
            )
        else:
            try:
                model = ModelId(raw_model)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid selected_model: {raw_model!r}"
                ) from exc

        max_seconds = values.get("max_recording_seconds", 300)
        if (
            not isinstance(max_seconds, int)
            or isinstance(max_seconds, bool)
            or not (max_seconds == 0 or 1 <= max_seconds <= 300)
        ):
            raise ValueError(
                "max_recording_seconds must be 0 (unlimited) or an integer from 1 through 300"
            )

        preview_interval_ms = values.get(
            "preview_interval_ms", DEFAULT_PREVIEW_INTERVAL_MS
        )
        if (
            not isinstance(preview_interval_ms, int)
            or not MIN_PREVIEW_INTERVAL_MS
            <= preview_interval_ms
            <= MAX_PREVIEW_INTERVAL_MS
        ):
            raise ValueError(
                "preview_interval_ms must be an integer from 250 through 1000"
            )

        preview_window_seconds = values.get(
            "preview_window_seconds", DEFAULT_PREVIEW_WINDOW_SECONDS
        )
        if (
            not isinstance(preview_window_seconds, int)
            or not MIN_PREVIEW_WINDOW_SECONDS
            <= preview_window_seconds
            <= MAX_PREVIEW_WINDOW_SECONDS
        ):
            raise ValueError(
                "preview_window_seconds must be an integer from 1 through 30"
            )

        tail_overlap_seconds = values.get(
            "tail_overlap_seconds", DEFAULT_TAIL_OVERLAP_SECONDS
        )
        if (
            not isinstance(tail_overlap_seconds, int)
            or not MIN_TAIL_OVERLAP_SECONDS
            <= tail_overlap_seconds
            <= MAX_TAIL_OVERLAP_SECONDS
        ):
            raise ValueError(
                "tail_overlap_seconds must be an integer from 1 through 15"
            )

        normalize_numbers = values.get("normalize_numbers", True)
        if not isinstance(normalize_numbers, bool):
            raise ValueError("normalize_numbers must be a boolean")

        public_place_mode = values.get("public_place_mode", False)
        if not isinstance(public_place_mode, bool):
            raise ValueError("public_place_mode must be a boolean")

        raw_level = values.get("public_place_level")
        if raw_level is not None:
            if raw_level == "separation":
                # Gracefully migrate removed legacy separation tier to voiceprint.
                public_place_level = PublicPlaceLevel.VOICEPRINT
            else:
                try:
                    public_place_level = PublicPlaceLevel(raw_level)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid public_place_level: {raw_level!r}"
                    ) from exc
            public_place_mode = public_place_level is not PublicPlaceLevel.OFF
        else:
            public_place_level = (
                PublicPlaceLevel.VOICEPRINT
                if public_place_mode
                else PublicPlaceLevel.OFF
            )

        debug_mode = values.get("debug_mode", False)
        if not isinstance(debug_mode, bool):
            raise ValueError("debug_mode must be a boolean")

        raw_polish_device = values.get("polish_device", DEFAULT_POLISH_DEVICE)
        try:
            polish_device = PolishDevice(raw_polish_device)
        except ValueError as exc:
            raise ValueError(
                f"Invalid polish_device: {raw_polish_device!r}"
            ) from exc

        raw_polish_model = values.get("polish_model", DEFAULT_POLISH_MODEL)
        if (
            isinstance(raw_polish_model, str)
            and raw_polish_model in _LEGACY_POLISH_MODEL_IDS
        ):
            polish_model = _LEGACY_POLISH_MODEL_IDS[raw_polish_model]
            logger.info(
                "Migrated legacy polish model %s to %s",
                raw_polish_model,
                polish_model.value,
            )
        else:
            try:
                polish_model = PolishModelId(raw_polish_model)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid polish_model: {raw_polish_model!r}"
                ) from exc

        raw_polish_mode = values.get("polish_mode", DEFAULT_POLISH_MODE)
        try:
            polish_mode = PolishMode(raw_polish_mode)
        except ValueError as exc:
            raise ValueError(
                f"Invalid polish_mode: {raw_polish_mode!r}"
            ) from exc

        polish_timeout_ms = values.get(
            "polish_timeout_ms", DEFAULT_POLISH_TIMEOUT_MS
        )
        if (
            not isinstance(polish_timeout_ms, int)
            or isinstance(polish_timeout_ms, bool)
            or not MIN_POLISH_TIMEOUT_MS
            <= polish_timeout_ms
            <= MAX_POLISH_TIMEOUT_MS
        ):
            raise ValueError(
                f"polish_timeout_ms must be an integer from {MIN_POLISH_TIMEOUT_MS} "
                f"through {MAX_POLISH_TIMEOUT_MS}"
            )

        hotkey = DEFAULT_HOTKEY
        if self._hotkey_path.is_file():
            hotkey = self._hotkey_path.read_text(encoding="utf-8").strip()
            if not hotkey:
                raise ValueError("hotkey.conf must not be empty")

        return Settings(
            selected_model=model,
            hotkey=hotkey,
            max_recording_seconds=max_seconds,
            preview_interval_ms=preview_interval_ms,
            preview_window_seconds=preview_window_seconds,
            tail_overlap_seconds=tail_overlap_seconds,
            normalize_numbers=normalize_numbers,
            polish_device=polish_device,
            polish_model=polish_model,
            polish_mode=polish_mode,
            polish_timeout_ms=polish_timeout_ms,
            public_place_mode=public_place_mode,
            public_place_level=public_place_level,
            debug_mode=debug_mode,
        )

    def save(self, settings: Settings) -> None:
        self._config_dir.mkdir(parents=True, exist_ok=True)
        settings_values = asdict(settings)
        settings_values.pop("hotkey")
        settings_values.pop("debug_mode", None)
        settings_values.pop("public_place_level", None)
        settings_values["selected_model"] = settings.selected_model.value
        settings_values["polish_device"] = settings.polish_device.value
        settings_values["polish_model"] = settings.polish_model.value
        settings_values["polish_mode"] = settings.polish_mode.value
        if settings.public_place_level is not PublicPlaceLevel.OFF:
            settings_values["public_place_level"] = (
                settings.public_place_level.value
            )
        self._write_atomic(
            self._settings_path,
            json.dumps(
                settings_values,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )
        self._write_atomic(self._hotkey_path, f"{settings.hotkey}\n")

    def save_selected_model(self, model_id: ModelId) -> None:
        self._update_settings({"selected_model": model_id.value})

    def save_polish_settings(
        self,
        polish_device: PolishDevice,
        polish_model: PolishModelId,
    ) -> None:
        self._update_settings(
            {
                "polish_device": polish_device.value,
                "polish_model": polish_model.value,
            }
        )

    def save_polish_mode(self, polish_mode: PolishMode) -> None:
        self._update_settings({"polish_mode": polish_mode.value})

    def save_public_place_mode(self, enabled: bool) -> None:
        level = (
            PublicPlaceLevel.VOICEPRINT if enabled else PublicPlaceLevel.OFF
        )
        self.save_public_place_level(level)

    def save_public_place_level(self, level: PublicPlaceLevel) -> None:
        self._update_settings(
            {
                "public_place_mode": level is not PublicPlaceLevel.OFF,
                "public_place_level": level.value,
            }
        )

    def save_debug_mode(self, enabled: bool) -> None:
        self._update_local_settings({"debug_mode": bool(enabled)})

    def _update_local_settings(self, updates: dict[str, object]) -> None:
        settings_path = self._local_settings_path
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings_values: dict[str, object] = {}
        if settings_path.is_file():
            settings_values = json.loads(
                settings_path.read_text(encoding="utf-8")
            )
        settings_values.update(updates)
        self._write_atomic(
            settings_path,
            json.dumps(
                settings_values,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )

    def _update_settings(self, updates: dict[str, object]) -> None:
        settings_path = (
            self._local_settings_path
            if self._local_settings_path.is_file()
            else self._settings_path
        )
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings_values: dict[str, object] = {}
        if settings_path.is_file():
            settings_values = json.loads(
                settings_path.read_text(encoding="utf-8")
            )
        settings_values.update(updates)
        self._write_atomic(
            settings_path,
            json.dumps(
                settings_values,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )

    @staticmethod
    def _write_atomic(path: Path, content: str) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
