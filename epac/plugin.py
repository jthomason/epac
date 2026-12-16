"""Hermes native plugin registration for EPAC (`register(ctx)`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .commands import handle_cli, handle_slash_command, setup_cli
from .config import EPACSettings, is_epac_worker_env
from .context_ref import EPACContextReferenceProvider
from .engine import EPACEngine
from .guard import post_tool_call_audit, pre_tool_call_guard
from .live import read_live_state
from .store import EPACStore
from .tools import epac_tools_enabled, make_tool_handlers

_SYSTEM_PROMPT_HINT = (
    "The EPAC (Expert, Planner, Actor, Critic) plugin is active. "
    "When the user asks to use EPAC, wants multi-model iterative refinement, or wants to configure "
    "per-project EPAC stage models, load `skill_view('epac:epac')` for the operating workflow and "
    "drive loops with `epac_start`, `epac_steer`, and `epac_inspect`."
)


def _find_skill_path() -> Path | None:
    here = Path(__file__).resolve()
    for base in (here.parent.parent, here.parent):
        candidate = base / "skills" / "epac" / "SKILL.md"
        if candidate.is_file():
            return candidate
    return None


def _serialize_run_for_ui(
    store: EPACStore,
    engine: EPACEngine,
    run_id: str,
    *,
    include_diff: bool = False,
) -> dict[str, Any] | None:
    state = store.load_run(run_id)
    if state is None:
        return None
    settings = EPACSettings(**state.settings)
    live = read_live_state(store.run_dir(state.run_id))
    critique = state.latest_output_critique or state.latest_plan_critique
    out = state.latest_output
    payload: dict[str, Any] = {
        "run_id": state.run_id,
        "title": state.title,
        "track": state.track,
        "status": state.status.value,
        "phase": state.phase.value,
        "cycle": state.cycle,
        "plan_round": state.plan_round,
        "actor_round": state.actor_round,
        "replan_count": state.replan_count,
        "worktree_branch": state.worktree_branch,
        "workspace_path": state.workspace_path,
        "background_running": engine.is_running_background(state.run_id),
        "stages": {
            s: settings.stages.get(s).display_name
            for s in ("expert", "planner", "actor", "critic")
        },
        "live": live,
        "guidance_checks": [r.model_dump(mode="json") for r in (critique.guidance_checks if critique else [])],
        "must_fix_count": len(critique.must_fix) if critique else 0,
        "suggestions": [f.model_dump(mode="json") for f in (critique.suggestions if critique else [])],
        "refinement_log": [ev.model_dump(mode="json") for ev in state.refinement_log[-25:]],
        "human_wait": state.human_wait.model_dump(mode="json") if state.human_wait else None,
        "warnings": list(state.warnings),
        "error": state.error,
        "failed_phase": state.failed_phase,
        "tokens": state.total_tokens(),
        "files_changed": len(out.file_deltas) if out else 0,
        "lines_added": sum(d.lines_added for d in (out.file_deltas if out else [])),
        "lines_removed": sum(d.lines_removed for d in (out.file_deltas if out else [])),
        "checks": [c.model_dump(mode="json") for c in (out.checks if out else [])],
        "created_at": state.created_at,
        "updated_at": state.updated_at,
    }
    if include_diff:
        payload["diff"] = out.diff_text[:40000] if out else ""
        payload["plan"] = state.latest_plan.model_dump(mode="json") if state.latest_plan else None
    return payload


def register(ctx: Any) -> None:
    """Wire all EPAC plugin surfaces into Hermes."""
    store = EPACStore()
    engine = EPACEngine(store=store, plugin_ctx=ctx)

    # 1. Mechanical role-boundary & audit hooks
    ctx.register_hook("pre_tool_call", pre_tool_call_guard)
    ctx.register_hook("post_tool_call", post_tool_call_audit)

    # 2. Three lean Hermes agent tools (gated off via check_fn inside EPAC worker children)
    handlers = make_tool_handlers(ctx, store=store, engine=engine)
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
        handler=lambda raw_args="": handle_slash_command(raw_args, ctx=ctx, store=store, engine=engine),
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

    # 5. Gateway JSON-RPC methods for live Hermes Desktop UI (`plugin.epac.runs`, `.run`, `.action`)
    if hasattr(ctx, "register_rpc"):
        def rpc_runs(params: dict[str, Any], *, session_id: str | None = None, **kwargs: Any) -> dict[str, Any]:
            _ = session_id, kwargs
            limit = int(params.get("limit") or 12)
            rows = store.list_runs(limit=limit)
            runs = []
            for r in rows:
                item = _serialize_run_for_ui(store, engine, r["run_id"], include_diff=False)
                if item is not None:
                    runs.append(item)
            return {"runs": runs}

        def rpc_run(params: dict[str, Any], *, session_id: str | None = None, **kwargs: Any) -> dict[str, Any]:
            _ = session_id, kwargs
            rid = str(params.get("run_id") or "latest")
            item = _serialize_run_for_ui(store, engine, rid, include_diff=True)
            return {"run": item}

        def rpc_action(params: dict[str, Any], *, session_id: str | None = None, **kwargs: Any) -> dict[str, Any]:
            _ = session_id, kwargs
            rid = str(params.get("run_id") or "latest")
            act = str(params.get("action") or "").strip().lower()
            text = str(params.get("text") or "")
            if act == "ship":
                state = engine.ship_run(rid, mode=str(params.get("ship_mode") or "merge"), notes=text)
            elif act == "retry":
                state = engine.retry_run(rid, auto_advance=True, background=True)
            elif act == "abort":
                state = engine.abort_run(rid, reason=text)
            elif act == "steer":
                state = engine.steer(rid, text, auto_advance=True, background=True)
            elif act == "swap":
                state = engine.swap_stage(rid, str(params.get("stage") or ""), str(params.get("performer") or ""))
            else:
                state = engine.respond(rid, action=act, text=text, auto_advance=True, background=True)
            return {"ok": True, "run": _serialize_run_for_ui(store, engine, state.run_id, include_diff=True)}

        ctx.register_rpc("runs", rpc_runs)
        ctx.register_rpc("run", rpc_run)
        ctx.register_rpc("action", rpc_action)

    # 6. Context reference provider (`@epac:latest` / `@epac:<run_id>`)
    if hasattr(ctx, "register_context_reference"):
        try:
            ctx.register_context_reference(EPACContextReferenceProvider(store=store))
        except Exception:
            pass

    # 7. Bundled read-only skill (`epac:epac`)
    skill_md = _find_skill_path()
    if skill_md is not None and hasattr(ctx, "register_skill"):
        ctx.register_skill("epac", skill_md)

    # 8. Compact system prompt hint (skipped inside worker children)
    if not is_epac_worker_env() and hasattr(ctx, "register_system_prompt_section"):
        ctx.register_system_prompt_section(
            "epac",
            _SYSTEM_PROMPT_HINT,
            position="after_memory",
            max_chars=500,
        )
