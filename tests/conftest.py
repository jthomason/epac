"""Shared pytest fixtures for EPAC Hermes plugin tests."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture()
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
    (repo / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=repo, check=True, capture_output=True)
    return repo


class FakePluginContext:
    """Minimal stand-in for Hermes PluginContext for plugin registration & tool tests."""

    def __init__(self, cwd: str = ".", settings: dict[str, Any] | None = None) -> None:
        self._cwd = cwd
        self._settings = dict(settings or {})
        self.tools: dict[str, dict[str, Any]] = {}
        self.hooks: dict[str, list[Any]] = {}
        self.commands: dict[str, Any] = {}
        self.cli_commands: dict[str, Any] = {}
        self.skills: dict[str, Path] = {}
        self.context_refs: list[Any] = []
        self.prompt_sections: dict[str, str] = {}
        self.rpc_methods: dict[str, Any] = {}
        self.emitted: list[tuple[str, dict[str, Any]]] = []
        self.injected: list[dict[str, Any]] = []
        self.capabilities: set[str] = {"llm.provider_override", "llm.model_override"}

    def get_config(self, key: str, default: Any = None) -> Any:
        return self._settings.get(key, default)

    def has_capability(self, cap: str) -> bool:
        return cap in self.capabilities

    def session_cwd(self) -> str:
        return self._cwd

    def session_surface(self) -> str:
        return "desktop"

    def register_tool(self, name: str, toolset: str, schema: dict, handler: Any, **kwargs: Any) -> None:
        self.tools[name] = {"toolset": toolset, "schema": schema, "handler": handler, **kwargs}

    def register_hook(self, hook_name: str, callback: Any, **kwargs: Any) -> None:
        self.hooks.setdefault(hook_name, []).append(callback)

    def register_command(self, name: str, handler: Any, **kwargs: Any) -> None:
        self.commands[name] = {"handler": handler, **kwargs}

    def register_cli_command(self, name: str, help: str, setup_fn: Any, handler_fn: Any = None, **kwargs: Any) -> None:
        self.cli_commands[name] = {"help": help, "setup_fn": setup_fn, "handler_fn": handler_fn, **kwargs}

    def register_context_reference(self, provider: Any) -> None:
        self.context_refs.append(provider)

    def register_skill(self, name: str, path: Path) -> None:
        self.skills[name] = path

    def register_system_prompt_section(self, section_id: str, content: str, **kwargs: Any) -> None:
        self.prompt_sections[section_id] = content

    def register_rpc(self, name: str, handler: Any) -> None:
        self.rpc_methods[name] = handler

    def emit(self, event: str, payload: dict[str, Any] | None = None) -> int:
        self.emitted.append((event, dict(payload or {})))
        return 1

    def inject_message(self, content: str, role: str = "user", **kwargs: Any) -> bool:
        self.injected.append({"content": content, "role": role, **kwargs})
        return True
