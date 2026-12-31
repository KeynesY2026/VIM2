from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QApplication

from vim2.ui import DesktopView
from vim2.version import APP_VERSION, BuildInfo, get_build_info


def test_get_build_info_reads_standard_git_dir(tmp_path: Path) -> None:
    git_dir = tmp_path / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/feature-test\n", encoding="utf-8")
    (git_dir / "refs" / "heads" / "feature-test").write_text(
        "0123456789abcdef0123456789abcdef01234567\n", encoding="utf-8"
    )

    info = get_build_info(tmp_path)
    assert info.version == APP_VERSION
    assert info.branch == "feature-test"
    assert info.commit == "0123456"
    assert info.menu_label == f"v{APP_VERSION} · feature-test@0123456"
    assert f"版本：v{APP_VERSION}" in info.about_text
    assert "分支：feature-test" in info.about_text
    assert "提交：0123456" in info.about_text


def test_get_build_info_reads_git_worktree_file(tmp_path: Path) -> None:
    common = tmp_path / "main-git"
    worktree_git = common / "worktrees" / "wt1"
    (common / "refs" / "heads").mkdir(parents=True)
    worktree_git.mkdir(parents=True)
    (worktree_git / "commondir").write_text("../..\n", encoding="utf-8")
    (worktree_git / "HEAD").write_text("ref: refs/heads/wt-branch\n", encoding="utf-8")
    (common / "refs" / "heads" / "wt-branch").write_text(
        "abcdef1234567890abcdef1234567890abcdef12\n", encoding="utf-8"
    )
    wt_root = tmp_path / "wt"
    wt_root.mkdir()
    (wt_root / ".git").write_text(f"gitdir: {worktree_git}\n", encoding="utf-8")

    info = get_build_info(wt_root)
    assert info.branch == "wt-branch"
    assert info.commit == "abcdef1"


def test_get_build_info_falls_back_without_git(tmp_path: Path) -> None:
    info = get_build_info(tmp_path)
    assert info == BuildInfo(version=APP_VERSION, branch=None, commit=None)
    assert info.menu_label == f"v{APP_VERSION}"


def test_desktop_view_about_action_includes_version_and_branch() -> None:
    _app = QApplication.instance() or QApplication([])
    view = DesktopView()
    try:
        assert f"v{APP_VERSION}" in view.about_action.text()
        assert view._build_info.menu_label in view.about_action.text()
        assert f"版本：v{APP_VERSION}" in view._build_info.about_text
    finally:
        view.overlay.close()
