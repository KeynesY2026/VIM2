from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class ModelId(StrEnum):
    CPU = "qwen3-asr-0.6b-int8-cpu"
    GPU = "fun-asr-nano-2512-gpu"


class ModelBackend(StrEnum):
    SHERPA_ONNX_CPU = "sherpa-onnx-cpu"
    FUNASR_TWO_PASS_CUDA = "funasr-two-pass-cuda"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_id: ModelId
    display_name: str
    directory_name: str
    upstream_id: str
    revision: str
    torch_dtype: str
    load_in_8bit: bool
    backend: ModelBackend = ModelBackend.FUNASR_TWO_PASS_CUDA


MODEL_SPECS = {
    ModelId.CPU: ModelSpec(
        model_id=ModelId.CPU,
        display_name="Qwen3-ASR 0.6B INT8 (CPU)",
        directory_name="sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
        upstream_id="zengshuishui/Qwen3-ASR-onnx",
        revision="2026-03-25",
        torch_dtype="",
        load_in_8bit=False,
        backend=ModelBackend.SHERPA_ONNX_CPU,
    ),
    ModelId.GPU: ModelSpec(
        model_id=ModelId.GPU,
        display_name="Fun-ASR-Nano 2512 (GPU)",
        directory_name="Fun-ASR-Nano-2512-hf",
        upstream_id="FunAudioLLM/Fun-ASR-Nano-2512-hf",
        revision="main",
        torch_dtype="bfloat16",
        load_in_8bit=False,
        backend=ModelBackend.FUNASR_TWO_PASS_CUDA,
    ),
}

_REQUIRED_METADATA = (
    "config.json",
    "tokenizer_config.json",
)

_REQUIRED_SHERPA_FILES = (
    "conv_frontend.onnx",
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "tokenizer/merges.txt",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
)


def validate_model_directory(
    model_dir: Path,
    backend: ModelBackend = ModelBackend.FUNASR_TWO_PASS_CUDA,
) -> list[str]:
    if backend is ModelBackend.SHERPA_ONNX_CPU:
        return [
            f"missing model file: {name}"
            for name in _REQUIRED_SHERPA_FILES
            if not (model_dir / name).is_file()
        ]

    errors = [
        f"missing model file: {name}"
        for name in _REQUIRED_METADATA
        if not (model_dir / name).is_file()
    ]
    index_path = model_dir / "model.safetensors.index.json"
    single_weight = model_dir / "model.safetensors"

    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            weight_files = sorted(set(index["weight_map"].values()))
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            errors.append(f"invalid model index: {exc}")
        else:
            errors.extend(
                f"missing model file: {name}"
                for name in weight_files
                if not (model_dir / name).is_file()
            )
    elif not single_weight.is_file():
        errors.append("missing model weights")

    return errors
