from pathlib import Path

from vim2.paths import AppPaths


def test_all_portable_paths_are_resolved_from_application_root(tmp_path: Path) -> None:
    root = tmp_path / "带 空格" / "VIM2"

    paths = AppPaths.from_root(root)

    assert paths.root == root.resolve()
    assert paths.config_dir == root.resolve() / "config"
    assert paths.hotwords_file == root.resolve() / "config" / "hotwords.txt"
    assert paths.runtime_dir == root.resolve() / "runtime"
    assert paths.models_dir == root.resolve() / ".models"
    assert paths.denoiser_model_path == root.resolve() / ".models" / "gtcrn_simple.onnx"
    assert (
        paths.speaker_model_path
        == root.resolve() / ".models" / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
    )
    assert (
        paths.speaker_profile_file
        == Path.home() / ".vim2" / "speaker_profile.json"
    )
    assert paths.temp_dir == root.resolve() / "temp"
