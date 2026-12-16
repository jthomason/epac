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
from .trace import build_run_trace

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
    ws_root = Path(state.workspace_path).resolve() if state.workspace_path else None
    file_rows = [
        {
            "path": d.path,
            "action": d.action,
            "lines_added": d.lines_added,
            "lines_removed": d.lines_removed,
        }
        for d in (out.file_deltas if out else [])
    ]
    preview_files: list[str] = []
    if out and ws_root and ws_root.exists():
        # Prefer interactive HTML entrypoints first (e.g. index.html), then markdown/pdf artifacts
        html_hits = [
            d.path for d in out.file_deltas
            if d.action != "deleted" and d.path.lower().endswith((".html", ".htm")) and (ws_root / d.path).is_file()
        ]
        html_hits.sort(key=lambda p: (0 if Path(p).name.lower() == "index.html" else 1, p))
        preview_files.extend(html_hits[:3])
        if out.artifact_path and Path(out.artifact_path).is_file():
            try:
                rel = str(Path(out.artifact_path).resolve().relative_to(ws_root))
                if rel not in preview_files:
                    preview_files.append(rel)
            except ValueError:
                pass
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
        "source_workdir": state.source_workdir,
        "worktree_branch": state.worktree_branch,
        "workspace_path": state.workspace_path,
        "background_running": engine.is_running_background(state.run_id),
        "stages": {
            s: settings.stages.get(s).display_name
            for s in ("expert", "planner", "actor", "critic")
        },
        "live": live,
        "output_summary": out.summary if out else "",
        "output_notes": out.notes if out else "",
        "files": file_rows,
        "preview_files": preview_files,
        "critic_rationale": critique.rationale if critique else "",
        "critic_verdict": critique.verdict.value if critique else "",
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
            if act == "open":
                import os
                import subprocess
                import sys

                st = store.load_run(rid)
                if st is None:
                    raise KeyError(f"EPAC run '{rid}' not found.")
                ws = Path(st.workspace_path).resolve()
                rel_file = str(params.get("file") or "").strip()
                target = (ws / rel_file).resolve() if rel_file else ws
                try:
                    target.relative_to(ws)
                except ValueError as exc:
                    raise ValueError("Refusing to open path outside run workspace.") from exc
                if not target.exists():
                    raise FileNotFoundError(f"File not found: {target}")
                if sys.platform == "darwin":
                    subprocess.Popen(["open", str(target)])
                elif sys.platform.startswith("linux"):
                    subprocess.Popen(["xdg-open", str(target)])
                elif hasattr(os, "startfile"):
                    os.startfile(str(target))  # type: ignore[attr-defined]
                return {"ok": True, "opened": str(target)}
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

        def rpc_trace(params: dict[str, Any], *, session_id: str | None = None, **kwargs: Any) -> dict[str, Any]:
            _ = session_id, kwargs
            rid = str(params.get("run_id") or "latest")
            st = store.load_run(rid)
            return {"trace": build_run_trace(store, st) if st is not None else None}

        ctx.register_rpc("runs", rpc_runs)
        ctx.register_rpc("run", rpc_run)
        ctx.register_rpc("trace", rpc_trace)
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
