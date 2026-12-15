"""Mechanical role-boundary guards via Hermes pre_tool_call / post_tool_call hooks."""

from __future__ import annotations

import fnmatch
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# File-mutating Hermes tool names
_WRITE_TOOLS = frozenset({"write_file", "patch"})

# Always blocked for Actor to prevent CI supply-chain or remote side effects before Expert sign-off
_ALWAYS_BLOCKED_ACTOR_GLOBS = (
    ".github/workflows/*",
    ".github/workflows/**",
    ".github/actions/*",
    ".github/actions/**",
)

# Mutating shell patterns blocked for read-only roles (planner, critic, expert)
_READONLY_BLOCKED_SHELL_PATTERNS = (
    re.compile(r"\bgit\s+(add|commit|push|pull|merge|rebase|reset|checkout|switch|cherry-pick|apply|am|stash|rm|mv)\b"),
    re.compile(r"\b(rm|mv|cp|mkdir|rmdir|touch|chmod|chown|truncate|dd|tee)\b"),
    re.compile(r"\bsed\s+-i\b"),
    re.compile(r"\bperl\s+-i\b"),
    re.compile(r"(^|[^0-9&])>>?\s*[^\s&]"),  # shell output redirection (> or >>)
)

# Dangerous remote/deploy patterns blocked even for Actor
_ACTOR_BLOCKED_SHELL_PATTERNS = (
    re.compile(r"\bgit\s+push\b"),
    re.compile(r"\bgh\s+pr\s+(create|merge)\b"),
    re.compile(r"\b(npm|yarn|pnpm|twine|cargo|gem)\s+publish\b"),
    re.compile(r"\b(kubectl|helm|terraform)\s+(apply|delete|destroy)\b"),
)


def _resolve_target_path(raw_path: str, worktree_root: Path | None) -> Path:
    p = Path(raw_path)
    if not p.is_absolute() and worktree_root is not None:
        p = worktree_root / p
    return p.resolve()


def _is_under(target: Path, parent: Path) -> bool:
    try:
        target.relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _matches_any_glob(rel_path: str, globs: list[str]) -> str | None:
    norm = rel_path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    norm = norm.lstrip("/")
    for pattern in globs:
        pat = pattern.replace("\\", "/")
        while pat.startswith("./"):
            pat = pat[2:]
        pat = pat.lstrip("/")
        if fnmatch.fnmatch(norm, pat) or norm.startswith(pat.rstrip("*")):
            return pattern
    return None


def pre_tool_call_guard(
    tool_name: str = "",
    args: dict[str, Any] | None = None,
    task_id: str = "",
    **kwargs: Any,
) -> dict[str, str] | None:
    """Enforce EPAC stage permissions when running inside a spawned EPAC worker.

    Returns None when outside EPAC or when the call is permitted.
    Returns ``{"action": "block", "message": ...}`` to veto unauthorized mutations.
    """
    _ = task_id, kwargs
    role = os.environ.get("EPAC_ACTIVE_ROLE", "").strip().lower()
    if not role:
        return None

    args = args or {}

    # Block recursive EPAC orchestration inside worker children
    if tool_name.startswith("epac_"):
        return {
            "action": "block",
            "message": f"EPAC worker role '{role}' cannot invoke '{tool_name}' (recursive loops forbidden).",
        }

    staging_raw = os.environ.get("EPAC_STAGING_PATH", "").strip()
    staging_path = Path(staging_raw).resolve() if staging_raw else None

    wt_raw = os.environ.get("EPAC_WORKTREE_ROOT", "").strip()
    worktree_root = Path(wt_raw).resolve() if wt_raw else None

    # 1. File-write tools (write_file, patch)
    if tool_name in _WRITE_TOOLS:
        raw_path = str(args.get("path") or args.get("file_path") or "")
        if not raw_path:
            return {"action": "block", "message": f"EPAC guard: missing target path for {tool_name}."}

        target = _resolve_target_path(raw_path, worktree_root)

        # Every role is allowed to write its own designated staging artifact file.
        if staging_path is not None and target == staging_path:
            return None

        # Planner, Critic, and LLM Expert are strictly read-only on repository/workspace files.
        if role in ("planner", "critic", "expert"):
            return {
                "action": "block",
                "message": (
                    f"EPAC guard: role '{role}' is read-only and cannot modify '{raw_path}'. "
                    f"Write only your structured stage artifact to '{staging_raw}'."
                ),
            }

        # Actor must stay inside the run workspace and avoid protected CI/policy paths.
        if role == "actor":
            if worktree_root is not None and not _is_under(target, worktree_root):
                return {
                    "action": "block",
                    "message": (
                        f"EPAC guard: Actor cannot write outside run workspace '{worktree_root}' "
                        f"(attempted '{target}')."
                    ),
                }

            rel = (
                str(target.relative_to(worktree_root))
                if worktree_root is not None and _is_under(target, worktree_root)
                else raw_path
            )
            extra_globs: list[str] = []
            raw_blocked = os.environ.get("EPAC_BLOCKED_PATHS", "").strip()
            if raw_blocked:
                try:
                    parsed = json.loads(raw_blocked)
                    if isinstance(parsed, list):
                        extra_globs = [str(g) for g in parsed]
                except json.JSONDecodeError:
                    pass

            hit = _matches_any_glob(rel, [*_ALWAYS_BLOCKED_ACTOR_GLOBS, *extra_globs])
            if hit:
                return {
                    "action": "block",
                    "message": f"EPAC guard: Actor is prohibited from modifying protected path '{rel}' (matched '{hit}').",
                }
            return None

    # 2. Shell / terminal commands
    if tool_name == "terminal":
        cmd = str(args.get("command") or "")
        if role in ("planner", "critic", "expert"):
            for pat in _READONLY_BLOCKED_SHELL_PATTERNS:
                if pat.search(cmd):
                    return {
                        "action": "block",
                        "message": (
                            f"EPAC guard: role '{role}' is read-only and cannot run mutating command: {cmd[:120]}"
                        ),
                    }
        elif role == "actor":
            for pat in _ACTOR_BLOCKED_SHELL_PATTERNS:
                if pat.search(cmd):
                    return {
                        "action": "block",
                        "message": (
                            f"EPAC guard: Actor cannot push/publish/deploy before Expert approval: {cmd[:120]}"
                        ),
                    }

    return None


def post_tool_call_audit(
    tool_name: str = "",
    args: dict[str, Any] | None = None,
    result: Any = None,
    **kwargs: Any,
) -> None:
    """Append compact tool-call audit records for active EPAC workers."""
    role = os.environ.get("EPAC_ACTIVE_ROLE", "").strip().lower()
    log_path = os.environ.get("EPAC_AUDIT_LOG_PATH", "").strip()
    if not role or not log_path:
        return
    try:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": os.environ.get("EPAC_RUN_ID", ""),
            "role": role,
            "tool": tool_name,
            "args_keys": sorted((args or {}).keys()),
            "is_error": bool(kwargs.get("is_error", False)),
            "result_preview": str(result or "")[:200],
        }
        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        # Audit logging must never break tool execution
        pass
