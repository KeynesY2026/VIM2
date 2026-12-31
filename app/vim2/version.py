from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

APP_VERSION = "0.1.0"


@dataclass(frozen=True)
class BuildInfo:
    version: str = APP_VERSION
    branch: str | None = None
    commit: str | None = None

    @property
    def menu_label(self) -> str:
        parts = [f"v{self.version}"]
        if self.branch and self.commit:
            parts.append(f"{self.branch}@{self.commit}")
        elif self.branch:
            parts.append(self.branch)
        elif self.commit:
            parts.append(self.commit)
        return " · ".join(parts)

    @property
    def about_text(self) -> str:
        lines = [
            "VIM2 本地语音输入",
            f"版本：v{self.version}",
        ]
        if self.branch:
            lines.append(f"分支：{self.branch}")
        if self.commit:
            lines.append(f"提交：{self.commit}")
        lines.extend(
            [
                "本地离线语音识别（CPU / GPU）",
                "音频和识别文本始终保留在本机。",
            ]
        )
        return "\n".join(lines)


def _resolve_git_dir(root: Path) -> tuple[Path | None, Path | None]:
    dot_git = root / ".git"
    if dot_git.is_dir():
        return dot_git, dot_git
    if dot_git.is_file():
        try:
            content = dot_git.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            return None, None
        if content.startswith("gitdir:"):
            raw_path = content[len("gitdir:") :].strip()
            git_dir = Path(raw_path)
            if not git_dir.is_absolute():
                git_dir = (root / git_dir).resolve()
            common_dir = git_dir
            commondir_file = git_dir / "commondir"
            if commondir_file.is_file():
                try:
                    rel = commondir_file.read_text(
                        encoding="utf-8", errors="ignore"
                    ).strip()
                    if rel:
                        common_dir = (git_dir / rel).resolve()
                except OSError:
                    pass
            return git_dir, common_dir
    return None, None


def _resolve_ref(ref_name: str, git_dir: Path, common_dir: Path) -> str | None:
    for base in (git_dir, common_dir):
        ref_file = base / ref_name
        if ref_file.is_file():
            try:
                sha = ref_file.read_text(encoding="utf-8", errors="ignore").strip()
                if sha:
                    return sha
            except OSError:
                pass
    packed = common_dir / "packed-refs"
    if packed.is_file():
        try:
            for line in packed.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith(("#", "^")):
                    continue
                parts = stripped.split(" ", 1)
                if len(parts) == 2 and parts[1].strip() == ref_name:
                    return parts[0].strip()
        except OSError:
            pass
    return None


def get_build_info(root: Path | None = None) -> BuildInfo:
    base_root = (
        root
        if root is not None
        else Path(__file__).resolve().parents[2]
    )
    git_dir, common_dir = _resolve_git_dir(base_root)
    if git_dir is None or common_dir is None:
        return BuildInfo(version=APP_VERSION)
    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return BuildInfo(version=APP_VERSION)
    try:
        head = head_file.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return BuildInfo(version=APP_VERSION)
    branch: str | None = None
    full_sha: str | None = None
    if head.startswith("ref:"):
        ref_name = head[len("ref:") :].strip()
        if ref_name.startswith("refs/heads/"):
            branch = ref_name[len("refs/heads/") :]
        else:
            branch = ref_name
        full_sha = _resolve_ref(ref_name, git_dir, common_dir)
    elif head:
        full_sha = head
    short_sha = full_sha[:7] if full_sha and len(full_sha) >= 7 else full_sha
    return BuildInfo(version=APP_VERSION, branch=branch, commit=short_sha)
