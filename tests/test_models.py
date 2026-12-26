from pathlib import Path

from vim2.models import (
    MODEL_SPECS,
    ModelBackend,
    ModelId,
    validate_model_directory,
)


def test_model_catalog_matches_release_requirements() -> None:
    cpu = MODEL_SPECS[ModelId.CPU]
    gpu = MODEL_SPECS[ModelId.GPU]

    assert cpu.backend is ModelBackend.SHERPA_ONNX_CPU
    assert cpu.directory_name == (
        "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
    )
    assert gpu.backend is ModelBackend.FUNASR_TWO_PASS_CUDA
    assert gpu.directory_name == "Fun-ASR-Nano-2512-hf"
    assert gpu.torch_dtype == "bfloat16"
    assert gpu.load_in_8bit is False


def test_sharded_model_requires_every_referenced_weight(tmp_path: Path) -> None:
    for name in (
        "config.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "model.safetensors.index.json",
        "model-00001-of-00002.safetensors",
    ):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map":{"a":"model-00001-of-00002.safetensors",'
        '"b":"model-00002-of-00002.safetensors"}}',
        encoding="utf-8",
    )

    errors = validate_model_directory(tmp_path)

    assert errors == ["missing model file: model-00002-of-00002.safetensors"]


def test_single_file_model_is_accepted_when_metadata_exists(tmp_path: Path) -> None:
    for name in (
        "config.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "model.safetensors",
    ):
        (tmp_path / name).write_text("{}", encoding="utf-8")

    assert validate_model_directory(tmp_path) == []


def test_sherpa_model_requires_onnx_graphs_and_tokenizer(tmp_path: Path) -> None:
    for name in (
        "conv_frontend.onnx",
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "tokenizer/merges.txt",
        "tokenizer/tokenizer_config.json",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")

    assert validate_model_directory(
        tmp_path, ModelBackend.SHERPA_ONNX_CPU
    ) == ["missing model file: tokenizer/vocab.json"]
