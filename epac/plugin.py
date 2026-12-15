"""Hermes native plugin registration for EPAC (`register(ctx)`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .commands import handle_cli, handle_slash_command, setup_cli
from .config import is_epac_worker_env
from .context_ref import EPACContextReferenceProvider
from .guard import post_tool_call_audit, pre_tool_call_guard
from .tools import epac_tools_enabled, make_tool_handlers

_SYSTEM_PROMPT_HINT = (
    "The EPAC (Expert, Planner, Actor, Critic) plugin is active. "
    "When the user asks to use EPAC, wants multi-model iterative refinement, or wants to configure "
    "per-project EPAC stage models, load `skill_view('epac:epac')` for the operating workflow and "
    "drive loops with `epac_start`, `epac_steer`, and `epac_inspect`."
)


def _find_skill_path() -> Path | None:
    # Works whether installed as directory plugin (repo root / skills/epac/SKILL.md) or via pip
    here = Path(__file__).resolve()
    for base in (here.parent.parent, here.parent):
        candidate = base / "skills" / "epac" / "SKILL.md"
        if candidate.is_file():
            return candidate
    return None


def register(ctx: Any) -> None:
    """Wire all EPAC plugin surfaces into Hermes."""
    # 1. Mechanical role-boundary & audit hooks (active inside spawned EPAC workers, no-op otherwise)
    ctx.register_hook("pre_tool_call", pre_tool_call_guard)
    ctx.register_hook("post_tool_call", post_tool_call_audit)

    # 2. Three lean Hermes agent tools (gated off via check_fn inside EPAC worker children)
    handlers = make_tool_handlers(ctx)
    for name, (schema, handler) in handlers.items():
        ctx.register_tool(
            name=name,
            toolset="epac",
            schema=schema,
            handler=handler,
            check_fn=epac_tools_enabled,
            description=schema.get("description", ""),
        )

    # 3. Zero-token `/epac` in-session slash command
    ctx.register_command(
        name="epac",
        handler=lambda raw_args="": handle_slash_command(raw_args, ctx=ctx),
        description="Run, steer, inspect, or configure EPAC multi-stage refinement loops",
        args_hint="<guidance | steer | ship | status | swap | project | list>",
    )

    # 4. Operator CLI subcommand (`hermes epac ...`)
    ctx.register_cli_command(
        name="epac",
        help="Run and inspect EPAC (Expert-Planner-Actor-Critic) refinement loops",
        setup_fn=setup_cli,
        handler_fn=handle_cli,
        description="Operator CLI for driving EPAC loops with configurable human or LLM stages.",
    )

    # 5. Context reference provider (`@epac:latest` / `@epac:<run_id>`)
    if hasattr(ctx, "register_context_reference"):
        try:
            ctx.register_context_reference(EPACContextReferenceProvider())
        except Exception:
            pass

    # 6. Bundled read-only skill (`epac:epac`)
    skill_md = _find_skill_path()
    if skill_md is not None and hasattr(ctx, "register_skill"):
        ctx.register_skill("epac", skill_md)

    # 7. Compact system prompt hint (skipped inside worker children so workers focus purely on their role)
    if not is_epac_worker_env() and hasattr(ctx, "register_system_prompt_section"):
        ctx.register_system_prompt_section(
            "epac",
            _SYSTEM_PROMPT_HINT,
            position="after_memory",
            max_chars=500,
        )
