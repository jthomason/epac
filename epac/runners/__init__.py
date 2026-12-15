"""Pluggable EPAC stage runners (human, hermes agent, fast ctx.llm, external cli)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from ..config import StageConfig
from ..models import HumanWait, RunPhase, RunState, StageProvenance


@dataclass
class RunnerRequest:
    stage: str              # expert | planner | actor | critic
    phase: RunPhase
    state: RunState
    stage_config: StageConfig
    prompt: str
    run_dir: Path
    staging_path: Path
    cycle: int
    round_num: int
    expected_actions: list[str] = field(default_factory=list)
    human_summary: str = ""
    human_context: dict[str, Any] = field(default_factory=dict)
    plugin_ctx: Any = None


@dataclass
class RunnerResult:
    status: str             # "ok" | "awaiting_human" | "error"
    raw_output: Any = None
    provenance: StageProvenance | None = None
    human_wait: HumanWait | None = None
    error: str = ""


class StageRunner(Protocol):
    def run(self, req: RunnerRequest) -> RunnerResult: ...


def build_default_runners() -> dict[str, StageRunner]:
    from .cli_agent import CliAgentRunner
    from .fast_llm import FastLlmRunner
    from .hermes_agent import HermesAgentRunner
    from .human import HumanRunner

    return {
        "human": HumanRunner(),
        "agent": HermesAgentRunner(),
        "fast": FastLlmRunner(),
        "cli": CliAgentRunner(),
    }


__all__ = [
    "RunnerRequest",
    "RunnerResult",
    "StageRunner",
    "build_default_runners",
]
