from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class AppPaths:
    root: Path
    config_dir: Path
    runtime_dir: Path
    models_dir: Path
    temp_dir: Path

    @property
    def hotwords_file(self) -> Path:
        return self.config_dir / "hotwords.txt"

    @property
    def polish_prompt_file(self) -> Path:
        return self.config_dir / "polish_prompt.txt"

    def polish_prompt_file_for_mode(self, mode: str) -> Path:
        if mode == "faithful":
            mode_file = self.config_dir / "polish_prompt_faithful.txt"
            return mode_file if mode_file.is_file() else self.polish_prompt_file
        return self.config_dir / f"polish_prompt_{mode}.txt"

    @property
    def polish_models_dir(self) -> Path:
        return self.models_dir / "llm-polish"

    @property
    def llama_runtime_dir(self) -> Path:
        return self.runtime_dir / "llama"

    @property
    def denoiser_model_path(self) -> Path:
        return self.models_dir / "gtcrn_simple.onnx"

    @property
    def speaker_model_path(self) -> Path:
        return self.models_dir / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"

    @property
    def speaker_profile_file(self) -> Path:
        return Path.home() / ".vim2" / "speaker_profile.json"

    @property
    def debug_recordings_dir(self) -> Path:
        return Path.home() / ".vim2" / "debug-recordings"

    @classmethod
    def from_root(cls, root: Path) -> AppPaths:
        resolved = root.resolve()
        return cls(
            root=resolved,
            config_dir=resolved / "config",
            runtime_dir=resolved / "runtime",
            models_dir=resolved / ".models",
            temp_dir=resolved / "temp",
        )
