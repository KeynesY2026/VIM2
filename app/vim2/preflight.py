from __future__ import annotations

import sys
from importlib.util import find_spec
from dataclasses import dataclass
from typing import Callable

from vim2.models import (
    MODEL_SPECS,
    ModelBackend,
    ModelId,
    validate_model_directory,
)
from vim2.paths import AppPaths


@dataclass(frozen=True, slots=True)
class PreflightResult:
    errors: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors


class PreflightChecker:
    def __init__(
        self,
        paths: AppPaths,
        python_version: tuple[int, int, int] | None = None,
        dependency_finder: Callable[[str], object | None] = find_spec,
    ) -> None:
        self._paths = paths
        self._python_version = python_version or sys.version_info[:3]
        self._dependency_finder = dependency_finder

    def check(
        self,
        selected_model: ModelId,
        *,
        check_cuda: bool = True,
        check_runtime: bool = True,
    ) -> PreflightResult:
        errors: list[str] = []
        major, minor, _ = self._python_version
        if major != 3 or minor < 10 or minor > 13:
            errors.append(
                f"Python {major}.{minor} is unsupported; "
                "install Python 3.10 through 3.13."
            )

        spec = MODEL_SPECS[selected_model]
        model_dir = self._paths.models_dir / spec.directory_name
        model_errors = validate_model_directory(model_dir, spec.backend)
        if model_errors:
            errors.append(f"Model is incomplete: {model_dir}")
            errors.extend(model_errors)

        if check_runtime:
            if spec.backend is ModelBackend.SHERPA_ONNX_CPU:
                modules = (
                    "PySide6",
                    "sounddevice",
                    "sherpa_onnx",
                    "numpy",
                    "soundfile",
                )
            else:
                modules = (
                    "torch",
                    "torchaudio",
                    "PySide6",
                    "sounddevice",
                    "sherpa_onnx",
                    "numpy",
                    "soundfile",
                    "transformers",
                )
            for module in modules:
                if self._dependency_finder(module) is None:
                    errors.append(
                        f"Python dependency is missing: {module}"
                    )

        warnings: list[str] = []
        if check_cuda and spec.backend is ModelBackend.FUNASR_TWO_PASS_CUDA:
            errors.extend(self._check_cuda())

        if check_runtime and spec.backend is ModelBackend.FUNASR_TWO_PASS_CUDA:
            warnings.extend(
                self._check_optional_gpu_separation(check_cuda=check_cuda)
            )

        return PreflightResult(tuple(errors), tuple(warnings))

    def model_unavailable_reason(
        self,
        model_id: ModelId,
        *,
        check_cuda: bool = True,
    ) -> str | None:
        spec = MODEL_SPECS[model_id]
        if spec.backend is ModelBackend.SHERPA_ONNX_CPU:
            modules = (
                "PySide6",
                "sounddevice",
                "sherpa_onnx",
                "numpy",
                "soundfile",
            )
        else:
            modules = (
                "torch",
                "torchaudio",
                "PySide6",
                "sounddevice",
                "sherpa_onnx",
                "numpy",
                "soundfile",
                "transformers",
            )
        missing = [
            module
            for module in modules
            if self._dependency_finder(module) is None
        ]
        if missing:
            if len(missing) <= 2:
                return f"缺少 {' / '.join(missing)}"
            return f"缺少 {missing[0]} 等 {len(missing)} 个依赖"

        model_dir = self._paths.models_dir / spec.directory_name
        if validate_model_directory(model_dir, spec.backend):
            return "缺少模型"

        if (
            check_cuda
            and spec.backend is ModelBackend.FUNASR_TWO_PASS_CUDA
            and "torch" in sys.modules
        ):
            try:
                torch_mod = sys.modules["torch"]
                if not torch_mod.cuda.is_available():
                    return "未检测到 CUDA"
            except Exception:
                return "未检测到 CUDA"

        return None

    def _check_optional_gpu_separation(
        self, *, check_cuda: bool
    ) -> list[str]:
        warnings: list[str] = []
        if self._dependency_finder("onnxruntime") is None:
            warnings.append(
                "Optional GPU separation unavailable: onnxruntime-gpu==1.26.0 is not installed."
            )
            return warnings
        if check_cuda:
            try:
                import onnxruntime as ort

                if "CUDAExecutionProvider" not in ort.get_available_providers():
                    warnings.append(
                        "Optional GPU separation unavailable: onnxruntime lacks CUDAExecutionProvider "
                        "(install onnxruntime-gpu==1.26.0 for CUDA 12.8)."
                    )
            except Exception as exc:
                warnings.append(
                    f"Optional GPU separation probe failed: {exc}"
                )
        if not self._paths.separator_model_path.is_file():
            warnings.append(
                f"Optional GPU separation model missing: {self._paths.separator_model_path}"
            )
        return warnings

    @staticmethod
    def _check_cuda() -> list[str]:
        try:
            import torch
        except ImportError:
            return [
                "PyTorch is missing from runtime; restore the portable dependencies."
            ]
        if not torch.cuda.is_available():
            return [
                "CUDA is unavailable; install a compatible NVIDIA driver and "
                "confirm that the GPU is enabled."
            ]
        return []
