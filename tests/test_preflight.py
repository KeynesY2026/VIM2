from pathlib import Path

from vim2.models import MODEL_SPECS, ModelId
from vim2.paths import AppPaths
from vim2.preflight import PreflightChecker


def _create_minimal_model(model_dir: Path) -> None:
    model_dir.mkdir(parents=True)
    for name in (
        "config.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "model.safetensors",
    ):
        (model_dir / name).write_text("{}", encoding="utf-8")


def _create_minimal_cpu_model(model_dir: Path) -> None:
    for name in (
        "conv_frontend.onnx",
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "tokenizer/merges.txt",
        "tokenizer/tokenizer_config.json",
        "tokenizer/vocab.json",
    ):
        path = model_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")


def test_preflight_reports_missing_selected_model(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    checker = PreflightChecker(paths, python_version=(3, 13, 0))

    result = checker.check(
        ModelId.GPU, check_cuda=False, check_runtime=False
    )

    assert not result.ok
    assert result.errors == (
        f"Model is incomplete: {paths.models_dir / MODEL_SPECS[ModelId.GPU].directory_name}",
        "missing model file: config.json",
        "missing model file: tokenizer_config.json",
        "missing model weights",
    )


def test_preflight_accepts_complete_portable_model_without_cuda_probe(
    tmp_path: Path,
) -> None:
    paths = AppPaths.from_root(tmp_path)
    _create_minimal_model(
        paths.models_dir / MODEL_SPECS[ModelId.GPU].directory_name
    )

    result = PreflightChecker(paths, python_version=(3, 13, 0)).check(
        ModelId.GPU, check_cuda=False, check_runtime=False
    )

    assert result.ok
    assert result.errors == ()


def test_preflight_rejects_unsupported_python_version(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    checker = PreflightChecker(paths, python_version=(3, 14, 0))

    result = checker.check(
        ModelId.GPU, check_cuda=False, check_runtime=False
    )

    assert result.errors[0] == (
        "Python 3.14 is unsupported; install Python 3.10 through 3.13."
    )


def test_preflight_reports_missing_portable_dependencies(
    tmp_path: Path,
) -> None:
    paths = AppPaths.from_root(tmp_path)
    _create_minimal_model(
        paths.models_dir / MODEL_SPECS[ModelId.GPU].directory_name
    )
    checker = PreflightChecker(
        paths,
        python_version=(3, 13, 0),
        dependency_finder=lambda name: object() if name == "torch" else None,
    )

    result = checker.check(ModelId.GPU, check_cuda=False)

    assert result.errors == (
        "Python dependency is missing: torchaudio",
        "Python dependency is missing: PySide6",
        "Python dependency is missing: sounddevice",
        "Python dependency is missing: sherpa_onnx",
        "Python dependency is missing: numpy",
        "Python dependency is missing: soundfile",
        "Python dependency is missing: transformers",
    )


def test_preflight_model_unavailable_reason_reports_missing_packages_and_model(
    tmp_path: Path,
) -> None:
    paths = AppPaths.from_root(tmp_path)
    all_present = lambda _name: object()

    missing_pkg_checker = PreflightChecker(
        paths,
        python_version=(3, 13, 0),
        dependency_finder=lambda name: (
            None if name in ("torch", "transformers") else object()
        ),
    )
    assert (
        missing_pkg_checker.model_unavailable_reason(
            ModelId.GPU, check_cuda=False
        )
        == "缺少 torch / transformers"
    )

    missing_model_checker = PreflightChecker(
        paths,
        python_version=(3, 13, 0),
        dependency_finder=all_present,
    )
    assert (
        missing_model_checker.model_unavailable_reason(
            ModelId.GPU, check_cuda=False
        )
        == "缺少模型"
    )

    _create_minimal_model(
        paths.models_dir / MODEL_SPECS[ModelId.GPU].directory_name
    )
    assert (
        missing_model_checker.model_unavailable_reason(
            ModelId.GPU, check_cuda=False
        )
        is None
    )


def test_cpu_preflight_requires_sherpa_but_not_cuda_runtime(
    tmp_path: Path,
) -> None:
    paths = AppPaths.from_root(tmp_path)
    _create_minimal_cpu_model(
        paths.models_dir / MODEL_SPECS[ModelId.CPU].directory_name
    )
    available = {"PySide6", "sounddevice", "numpy", "soundfile"}
    checker = PreflightChecker(
        paths,
        python_version=(3, 13, 0),
        dependency_finder=lambda name: (
            object() if name in available else None
        ),
    )

    result = checker.check(ModelId.CPU, check_cuda=True)

    assert result.errors == (
        "Python dependency is missing: sherpa_onnx",
    )


def test_torchaudio_is_required_only_for_gpu_two_pass(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    _create_minimal_model(
        paths.models_dir / MODEL_SPECS[ModelId.GPU].directory_name
    )
    _create_minimal_cpu_model(
        paths.models_dir / MODEL_SPECS[ModelId.CPU].directory_name
    )
    checker = PreflightChecker(
        paths, python_version=(3, 13, 0),
        dependency_finder=lambda name: None if name == "torchaudio" else object(),
    )
    assert checker.check(ModelId.GPU, check_cuda=False).errors == (
        "Python dependency is missing: torchaudio",
    )
    assert checker.check(ModelId.CPU, check_cuda=False).ok
