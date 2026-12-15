"""3-layer EPAC configuration, per-stage performer specs, presets, and model alias parsing."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

PROJECT_CONFIG_FILENAME = ".epac.yaml"

# Built-in short aliases matching Hermes CLI conventions. Exact provider/model strings pass through verbatim.
KNOWN_SHORT_ALIASES = frozenset(
    {
        "opus",
        "sonnet",
        "haiku",
        "claude",
        "gpt5",
        "gpt",
        "codex",
        "o3",
        "o4",
        "gemini",
        "deepseek",
        "grok",
        "llama",
        "qwen",
        "minimax",
        "nemotron",
        "kimi",
        "glm",
        "step",
        "mimo",
        "trinity",
        "default",
    }
)

# Default Hermes toolsets per role when runner == "agent" and toolsets is not explicitly overridden.
DEFAULT_ROLE_TOOLSETS: dict[str, list[str]] = {
    "expert": ["file"],
    "planner": ["file", "web"],
    "actor": ["file", "terminal", "web"],
    "critic": ["file", "terminal"],
}

DEFAULT_ROLE_SESSIONS: dict[str, Literal["fresh", "persistent"]] = {
    "expert": "fresh",
    "planner": "fresh",
    "actor": "persistent",
    "critic": "fresh",
}


class StageConfig(BaseModel):
    """Performer configuration for a single EPAC seat (expert, planner, actor, or critic)."""

    performer: str = "default"  # "human" | model alias ("opus", "codex", ...) | "provider/model" | "default"
    runner: Literal["human", "agent", "fast", "cli"] = "agent"
    provider: str = ""          # optional explicit Hermes provider override
    model: str = ""             # resolved model string or alias
    reasoning: str = ""         # none|minimal|low|medium|high|xhigh|max|ultra
    base_url: str = ""
    session: Literal["fresh", "persistent"] | None = None
    toolsets: list[str] = Field(default_factory=list)
    max_turns: int = 35
    run_budget_seconds: int = 600
    system_prompt: str = ""
    cli_tool: str = ""          # when runner == "cli": "codex" | "claude" | "opencode"

    @property
    def is_human(self) -> bool:
        return self.runner == "human" or self.performer.strip().lower() == "human"

    @property
    def display_name(self) -> str:
        if self.is_human:
            return "human"
        if self.runner == "cli" and self.cli_tool:
            return f"cli:{self.cli_tool}"
        base = self.model or self.performer or "default"
        if self.provider and "/" not in base:
            base = f"{self.provider}/{base}"
        if self.runner == "fast":
            return f"fast:{base}"
        return base

    @model_validator(mode="after")
    def _normalize_performer(self) -> "StageConfig":
        raw = (self.performer or "").strip()
        if not raw:
            raw = "human" if self.runner == "human" else "default"
            self.performer = raw

        lower = raw.lower()
        if lower == "human":
            self.runner = "human"
            self.performer = "human"
            self.model = ""
            return self

        # Support shorthand prefixes: fast:<model>, agent:<model>, cli:<tool>, plus @reasoning suffix
        spec = raw
        if ":" in spec and not spec.startswith(("http://", "https://")):
            prefix, rest = spec.split(":", 1)
            pl = prefix.strip().lower()
            if pl in ("fast", "agent", "cli"):
                self.runner = pl  # type: ignore[assignment]
                spec = rest.strip()
                if pl == "cli":
                    self.cli_tool = spec
                    self.model = spec
                    return self

        if "@" in spec:
            spec, reasoning = spec.rsplit("@", 1)
            if not self.reasoning:
                self.reasoning = reasoning.strip()

        if self.runner == "human":
            # User changed performer away from human without specifying runner
            self.runner = "agent"

        if not self.model:
            self.model = spec

        # Infer provider prefix when explicit "provider/model" and provider not set.
        # Keep OpenRouter-style 2-slash specs intact (e.g. openrouter/anthropic/claude-opus-4-6).
        if not self.provider and "/" in self.model:
            head, tail = self.model.split("/", 1)
            head_l = head.lower()
            known_providers = {
                "anthropic",
                "openai",
                "openai-codex",
                "openrouter",
                "gemini",
                "google",
                "deepseek",
                "xai",
                "nous",
                "zai",
                "minimax",
                "kimi-coding",
                "fireworks",
                "together",
                "bedrock",
                "vertex",
                "custom",
            }
            if head_l in known_providers:
                if head_l == "google":
                    # Gemini API uses provider "gemini" or OpenRouter "google/..." — preserve full model id
                    # so OpenRouter users with `google/gemini-2.5-pro` work cleanly when provider is auto.
                    pass
                else:
                    self.provider = head_l
                    if head_l != "openrouter":
                        self.model = tail
                    else:
                        self.model = tail

        return self


class StageRoster(BaseModel):
    expert: StageConfig = Field(default_factory=lambda: StageConfig(performer="human", runner="human"))
    planner: StageConfig = Field(default_factory=lambda: StageConfig(performer="default", runner="agent"))
    actor: StageConfig = Field(default_factory=lambda: StageConfig(performer="default", runner="agent", session="persistent"))
    critic: StageConfig = Field(default_factory=lambda: StageConfig(performer="default", runner="agent", session="fresh"))

    def get(self, stage: str) -> StageConfig:
        key = stage.strip().lower()
        if key not in ("expert", "planner", "actor", "critic"):
            raise ValueError(f"Unknown EPAC stage: {stage!r}")
        cfg: StageConfig = getattr(self, key)
        if cfg.session is None:
            cfg = cfg.model_copy(update={"session": DEFAULT_ROLE_SESSIONS[key]})
        if not cfg.toolsets and cfg.runner == "agent":
            cfg = cfg.model_copy(update={"toolsets": list(DEFAULT_ROLE_TOOLSETS[key])})
        return cfg

    def with_stage(self, stage: str, performer: str | StageConfig | dict[str, Any]) -> "StageRoster":
        key = stage.strip().lower()
        if key not in ("expert", "planner", "actor", "critic"):
            raise ValueError(f"Unknown EPAC stage: {stage!r}")
        if isinstance(performer, str):
            new_cfg = parse_stage_spec(performer, stage=key)
        elif isinstance(performer, dict):
            new_cfg = StageConfig(**performer)
        else:
            new_cfg = performer
        return self.model_copy(update={key: new_cfg})


class EPACSettings(BaseModel):
    """Effective configuration for an EPAC run after merging global -> .epac.yaml -> per-run overrides."""

    track: Literal["auto", "code", "doc"] = "auto"
    worktree: bool = True
    plan_max_rounds: int = 2
    actor_max_rounds: int = 4
    replan_max_rounds: int = 2
    scanners: list[str] = Field(default_factory=list)
    test_commands: list[str] = Field(default_factory=list)
    preset: str = "classic"
    stages: StageRoster = Field(default_factory=StageRoster)

    def diversity_warnings(self) -> list[str]:
        warnings: list[str] = []
        a = self.stages.get("actor")
        c = self.stages.get("critic")
        if not a.is_human and not c.is_human:
            a_key = (a.provider.lower(), (a.model or a.performer).lower())
            c_key = (c.provider.lower(), (c.model or c.performer).lower())
            if a_key == c_key:
                warnings.append(
                    f"Actor and Critic are both using '{a.display_name}'. "
                    "Critic still runs in a fresh isolated context window, and using a different model family catches more blind spots."
                )
        return warnings


PRESETS: dict[str, dict[str, Any]] = {
    "classic": {
        "expert": {"performer": "human", "runner": "human"},
    },
    "pair": {
        "expert": {"performer": "human", "runner": "human"},
        "actor": {"performer": "human", "runner": "human"},
    },
    "architect": {
        "expert": {"performer": "human", "runner": "human"},
        "planner": {"performer": "human", "runner": "human"},
    },
    "reviewer": {
        "expert": {"performer": "human", "runner": "human"},
        "critic": {"performer": "human", "runner": "human"},
    },
    "autonomous": {
        "expert": {"performer": "default", "runner": "agent"},
    },
}


def parse_stage_spec(spec: str, stage: str = "actor") -> StageConfig:
    """Parse a compact performer string such as 'human', 'opus', 'google/gemini-2.5-pro@high', 'fast:haiku', 'cli:codex'."""
    raw = spec.strip()
    if raw.lower() == "human":
        return StageConfig(performer="human", runner="human")
    return StageConfig(
        performer=raw,
        runner="agent",
        session=DEFAULT_ROLE_SESSIONS.get(stage, "fresh"),
        toolsets=list(DEFAULT_ROLE_TOOLSETS.get(stage, ["file"])),
    )


def load_project_config(workdir: str | Path) -> dict[str, Any]:
    """Load `.epac.yaml` from workdir (or nearest git root ancestor) if present."""
    start = Path(workdir).resolve()
    candidates = [start]
    for parent in start.parents:
        candidates.append(parent)
        if (parent / ".git").exists():
            break
    for directory in candidates:
        cfg_file = directory / PROJECT_CONFIG_FILENAME
        if cfg_file.is_file():
            raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
            if isinstance(raw, dict):
                return raw
    return {}


def save_project_config(workdir: str | Path, settings: EPACSettings | dict[str, Any]) -> Path:
    """Write `.epac.yaml` in the project root."""
    root = Path(workdir).resolve()
    for parent in [root, *root.parents]:
        if (parent / ".git").exists():
            root = parent
            break
    cfg_path = root / PROJECT_CONFIG_FILENAME
    data = settings.model_dump(mode="json", exclude_none=True) if isinstance(settings, EPACSettings) else dict(settings)
    # Clean compact YAML formatting
    header = "# EPAC project configuration — automatically loaded by the Hermes EPAC plugin\n"
    cfg_path.write_text(header + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return cfg_path


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if v is None:
            continue
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _normalize_stages_dict(raw_stages: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for stage_name in ("expert", "planner", "actor", "critic"):
        if stage_name not in raw_stages or raw_stages[stage_name] is None:
            continue
        val = raw_stages[stage_name]
        if isinstance(val, str):
            out[stage_name] = parse_stage_spec(val, stage=stage_name).model_dump(exclude_none=True)
        elif isinstance(val, StageConfig):
            out[stage_name] = val.model_dump(exclude_none=True)
        elif isinstance(val, dict):
            # Preserve existing fields while allowing shorthand {"performer": "human"}
            out[stage_name] = dict(val)
    return out


def resolve_settings(
    workdir: str | Path = ".",
    global_settings: dict[str, Any] | None = None,
    preset: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> EPACSettings:
    """Resolve 3-layer EPAC config: global plugin defaults -> project `.epac.yaml` -> preset -> per-run overrides."""
    combined: dict[str, Any] = {}

    if global_settings:
        g = dict(global_settings)
        if isinstance(g.get("stages"), dict):
            g["stages"] = _normalize_stages_dict(g["stages"])
        combined = _deep_merge(combined, g)

    proj = load_project_config(workdir)
    if proj:
        p = dict(proj)
        if isinstance(p.get("stages"), dict):
            p["stages"] = _normalize_stages_dict(p["stages"])
        combined = _deep_merge(combined, p)

    active_preset = preset or (overrides.get("preset") if overrides else None)
    if active_preset:
        pl = active_preset.strip().lower()
        if pl not in PRESETS:
            raise ValueError(f"Unknown EPAC preset {active_preset!r}. Choose from: {', '.join(sorted(PRESETS))}")
        combined = _deep_merge(combined, {"preset": pl, "stages": PRESETS[pl]})

    if overrides:
        ov = dict(overrides)
        if isinstance(ov.get("stages"), dict):
            ov["stages"] = _normalize_stages_dict(ov["stages"])
        combined = _deep_merge(combined, ov)

    # Apply fast shortcut if requested
    if combined.pop("fast", False):
        stages = combined.setdefault("stages", {})
        for s in ("planner", "critic"):
            st = dict(stages.get(s, {}))
            if st.get("performer", "").lower() != "human":
                st["runner"] = "fast"
                stages[s] = st

    return EPACSettings(**combined)


def is_epac_worker_env() -> bool:
    """True inside a spawned EPAC worker child process."""
    return bool(os.environ.get("EPAC_ACTIVE_ROLE", "").strip())
