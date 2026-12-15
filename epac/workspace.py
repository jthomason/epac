"""Workspace isolation: run-scoped git worktrees for code, versioned redlines for docs."""

from __future__ import annotations

import difflib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .models import FileDelta


@dataclass
class PreparedWorkspace:
    track: str              # "code" | "doc"
    source_workdir: str
    workspace_path: str
    is_worktree: bool = False
    worktree_branch: str = ""
    base_commit: str = ""


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=check,
    )


def find_git_root(path: Path) -> Path | None:
    try:
        res = _git(path, "rev-parse", "--show-toplevel", check=True)
        return Path(res.stdout.strip()).resolve()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _slugify(text: str, max_len: int = 32) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (slug[:max_len].strip("-")) or "run"


def prepare_workspace(
    *,
    workdir: str | Path,
    run_id: str,
    title: str,
    run_dir: Path,
    requested_track: str = "auto",
    use_worktree: bool = True,
) -> PreparedWorkspace:
    """Detect code vs doc track and provision an isolated run workspace."""
    src = Path(workdir).resolve()
    if not src.exists():
        src.mkdir(parents=True, exist_ok=True)

    git_root = find_git_root(src) if requested_track in ("auto", "code") else None
    track = "code" if (requested_track == "code" or (requested_track == "auto" and git_root is not None)) else "doc"

    if track == "code" and git_root is not None:
        head_res = _git(git_root, "rev-parse", "HEAD", check=False)
        base_commit = head_res.stdout.strip() if head_res.returncode == 0 else ""

        if use_worktree and base_commit:
            slug = _slugify(title)
            branch = f"epac/{run_id}/{slug}"
            wt_path = run_dir / "worktree"
            if wt_path.exists():
                return PreparedWorkspace(
                    track="code",
                    source_workdir=str(git_root),
                    workspace_path=str(wt_path),
                    is_worktree=True,
                    worktree_branch=branch,
                    base_commit=base_commit,
                )
            add_res = _git(git_root, "worktree", "add", "-b", branch, str(wt_path), base_commit, check=False)
            if add_res.returncode == 0:
                return PreparedWorkspace(
                    track="code",
                    source_workdir=str(git_root),
                    workspace_path=str(wt_path),
                    is_worktree=True,
                    worktree_branch=branch,
                    base_commit=base_commit,
                )

        # Fallback: code track in-place (e.g. empty repo without commits or worktree=False)
        return PreparedWorkspace(
            track="code",
            source_workdir=str(git_root),
            workspace_path=str(git_root),
            is_worktree=False,
            worktree_branch="",
            base_commit=base_commit,
        )

    # Document / research / analysis track: dedicated versioned drafts folder inside run_dir
    drafts_dir = run_dir / "drafts"
    drafts_dir.mkdir(parents=True, exist_ok=True)
    return PreparedWorkspace(
        track="doc",
        source_workdir=str(src),
        workspace_path=str(drafts_dir),
        is_worktree=False,
    )


def _is_ephemeral_cache_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./")
    parts = norm.split("/")
    if any(p in ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".epac") for p in parts):
        return True
    return norm.endswith((".pyc", ".pyo"))


def snapshot_code_changes(
    workspace_path: str | Path,
    base_commit: str,
    *,
    cycle: int,
    actor_round: int,
    auto_commit: bool = True,
) -> tuple[list[FileDelta], str, str]:
    """Commit worktree edits (if any) and extract real git file deltas + unified diff."""
    ws = Path(workspace_path).resolve()
    commit_sha = ""

    status = _git(ws, "status", "--porcelain", "-uall", check=False)
    dirty_paths: list[str] = []
    for line in (status.stdout or "").splitlines():
        if len(line) < 4:
            continue
        raw = line[3:].strip()
        if " -> " in raw:
            raw = raw.split(" -> ", 1)[1].strip()
        raw = raw.strip('"')
        if raw and not _is_ephemeral_cache_path(raw):
            dirty_paths.append(raw)

    if auto_commit and dirty_paths:
        _git(ws, "add", "-A", "--", *dirty_paths, check=False)
        _git(
            ws,
            "-c",
            "user.name=EPAC Actor",
            "-c",
            "user.email=epac@local",
            "commit",
            "-m",
            f"epac: cycle {cycle} actor pass {actor_round}",
            "--no-verify",
            check=False,
        )

    head = _git(ws, "rev-parse", "HEAD", check=False)
    if head.returncode == 0:
        commit_sha = head.stdout.strip()

    diff_args = ["diff", base_commit, "HEAD"] if (base_commit and commit_sha) else ["diff"]
    diff_res = _git(ws, *diff_args, check=False)
    full_diff = diff_res.stdout or ""

    stat_args = ["diff", "--numstat", "--name-status", base_commit, "HEAD"] if (base_commit and commit_sha) else ["diff", "--name-status"]
    name_status_res = _git(ws, "diff", "--name-status", *([base_commit, "HEAD"] if (base_commit and commit_sha) else []), check=False)
    numstat_res = _git(ws, "diff", "--numstat", *([base_commit, "HEAD"] if (base_commit and commit_sha) else []), check=False)
    _ = stat_args  # keep clean

    counts: dict[str, tuple[int, int]] = {}
    for line in (numstat_res.stdout or "").splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            added = int(parts[0]) if parts[0].isdigit() else 0
            removed = int(parts[1]) if parts[1].isdigit() else 0
            counts[parts[2]] = (added, removed)

    action_map = {"A": "created", "M": "modified", "D": "deleted", "R": "modified"}
    deltas: list[FileDelta] = []
    for line in (name_status_res.stdout or "").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            code = parts[0][:1].upper()
            fpath = parts[-1]
            added, removed = counts.get(fpath, (0, 0))
            per_file = _git(
                ws,
                "diff",
                *([base_commit, "HEAD"] if (base_commit and commit_sha) else []),
                "--",
                fpath,
                check=False,
            ).stdout
            deltas.append(
                FileDelta(
                    path=fpath,
                    action=action_map.get(code, "modified"),
                    diff=per_file,
                    lines_added=added,
                    lines_removed=removed,
                )
            )

    return deltas, full_diff, commit_sha


def snapshot_doc_iteration(
    workspace_path: str | Path,
    *,
    cycle: int,
    actor_round: int,
    content: str | None = None,
    previous_artifact_path: str = "",
) -> tuple[Path, str]:
    """Save or locate `iter-<cycle>-<round>.md` and compute a unified redline diff against previous pass."""
    ws = Path(workspace_path).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    target = ws / f"iter-{cycle}-{actor_round}.md"

    if content is not None:
        target.write_text(content, encoding="utf-8")
    elif not target.exists():
        # Human Actor may have edited `draft.md` or latest markdown file directly
        candidates = sorted(ws.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            target.write_text(candidates[0].read_text(encoding="utf-8"), encoding="utf-8")
        else:
            target.write_text("", encoding="utf-8")

    # Keep a stable `latest.md` convenience copy for humans
    latest_text = target.read_text(encoding="utf-8")
    (ws / "latest.md").write_text(latest_text, encoding="utf-8")

    prev_text = ""
    prev_label = "empty"
    if previous_artifact_path and Path(previous_artifact_path).is_file():
        prev_text = Path(previous_artifact_path).read_text(encoding="utf-8")
        prev_label = Path(previous_artifact_path).name

    redline = "".join(
        difflib.unified_diff(
            prev_text.splitlines(keepends=True),
            latest_text.splitlines(keepends=True),
            fromfile=prev_label,
            tofile=target.name,
        )
    )
    return target, redline


def ship_worktree(
    source_workdir: str | Path,
    worktree_branch: str,
    *,
    mode: str = "merge",
) -> tuple[bool, str]:
    """Ship an approved worktree branch by merging into the source repo's current branch or keeping branch."""
    src = Path(source_workdir).resolve()
    if not worktree_branch:
        return True, "No separate worktree branch; changes are already in workspace."
    if mode == "branch":
        return True, f"Approved branch ready at `{worktree_branch}`."
    res = _git(src, "merge", "--no-ff", worktree_branch, "-m", f"Merge EPAC run {worktree_branch}", check=False)
    if res.returncode != 0:
        return False, f"Git merge failed: {(res.stderr or res.stdout).strip()}"
    return True, f"Merged `{worktree_branch}` into {src}."


def remove_worktree(source_workdir: str | Path, workspace_path: str | Path) -> None:
    src = Path(source_workdir).resolve()
    ws = Path(workspace_path).resolve()
    if src == ws or not ws.exists():
        return
    _git(src, "worktree", "remove", "--force", str(ws), check=False)
