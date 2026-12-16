"""Three lean Hermes tools for conversational EPAC orchestration: epac_start, epac_steer, epac_inspect."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import (
    is_epac_worker_env,
    resolve_settings,
    save_project_config,
)
from .engine import EPACEngine
from .live import read_live_state
from .render import (
    render_desktop_card_html,
    render_expert_brief,
    render_refinement_log,
    render_status_line,
)
from .store import EPACStore


def _read_plugin_settings(ctx: Any) -> dict[str, Any]:
    if ctx is None or not hasattr(ctx, "get_config"):
        return {}
    keys = ("track", "worktree", "plan_max_rounds", "actor_max_rounds", "replan_max_rounds", "scanners", "stages")
    out: dict[str, Any] = {}
    for k in keys:
        val = ctx.get_config(k, None)
        if val is not None:
            out[k] = val
    return out


def _resolve_workdir(ctx: Any, workdir: str | None) -> str:
    if workdir and workdir.strip():
        return str(Path(workdir).expanduser().resolve())
    if ctx is not None and hasattr(ctx, "session_cwd"):
        try:
            cwd = ctx.session_cwd()
            if cwd:
                return str(Path(cwd).resolve())
        except Exception:
            pass
    return str(Path.cwd().resolve())


def _build_overrides(args: dict[str, Any]) -> dict[str, Any]:
    ov: dict[str, Any] = {}
    stages: dict[str, Any] = {}
    for stage_name in ("expert", "planner", "actor", "critic"):
        if args.get(stage_name) is not None:
            stages[stage_name] = args[stage_name]
    if isinstance(args.get("stages"), dict):
        stages.update(args["stages"])
    if stages:
        ov["stages"] = stages
    for k in ("track", "worktree", "plan_max_rounds", "actor_max_rounds", "replan_max_rounds", "scanners", "test_commands", "fast"):
        if args.get(k) is not None:
            ov[k] = args[k]
    return ov


# ── Tool JSON Schemas ────────────────────────────────────────────────────────

EPAC_START_SCHEMA: dict[str, Any] = {
    "name": "epac_start",
    "description": (
        "Start an EPAC (Expert, Planner, Actor, Critic) iterative refinement loop from natural guidance, "
        "or save a project-level `.epac.yaml` model roster (set save_project_only=true). "
        "Each stage (expert, planner, actor, critic) accepts 'human', a Hermes model alias ('opus', 'sonnet', "
        "'codex', 'gemini', 'deepseek'), an exact 'provider/model' string (e.g. 'google/gemini-2.5-pro'), "
        "'fast:<model>', or 'cli:<tool>'."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "guidance": {
                "type": "string",
                "description": "Natural or technical Expert guidance describing what to achieve (pinned as North Star).",
            },
            "workdir": {
                "type": "string",
                "description": "Target project/directory path (defaults to current session working directory).",
            },
            "title": {"type": "string", "description": "Optional short run title."},
            "preset": {
                "type": "string",
                "enum": ["classic", "pair", "architect", "reviewer", "autonomous"],
                "description": "Optional preset stage binding.",
            },
            "expert": {"type": "string", "description": "Expert seat performer ('human' or model spec)."},
            "planner": {"type": "string", "description": "Planner seat performer ('human' or model spec)."},
            "actor": {"type": "string", "description": "Actor seat performer ('human' or model spec)."},
            "critic": {"type": "string", "description": "Critic seat performer ('human' or model spec)."},
            "track": {"type": "string", "enum": ["auto", "code", "doc"], "description": "Workspace track."},
            "worktree": {"type": "boolean", "description": "Isolate code runs in a dedicated git worktree."},
            "fast": {"type": "boolean", "description": "Use lightweight single-shot runner for Planner and Critic."},
            "plan_path": {"type": "string", "description": "Optional path to an existing Markdown plan file (Architect mode)."},
            "scanners": {"type": "array", "items": {"type": "string"}, "description": "Critic scanners (bandit, semgrep, sarif)."},
            "test_commands": {"type": "array", "items": {"type": "string"}, "description": "Verification commands to run after Actor."},
            "background": {
                "type": "boolean",
                "default": True,
                "description": "Run the loop asynchronously in the background (default true) so chat stays responsive.",
            },
            "save_project_config": {
                "type": "boolean",
                "default": False,
                "description": "Also persist these stage/track settings to `.epac.yaml` in the project root.",
            },
            "save_project_only": {
                "type": "boolean",
                "default": False,
                "description": "Only write `.epac.yaml` for this project without starting a run yet.",
            },
        },
        "required": [],
    },
}

EPAC_STEER_SCHEMA: dict[str, Any] = {
    "name": "epac_steer",
    "description": (
        "Interact with an EPAC run: steer with new Expert guidance (mid-flight or at Expert review), "
        "ship/merge an approved run, signal human Actor/Planner/Critic completion, swap any stage between "
        "'human' and any LLM mid-run, advance one step, or abort."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "run_id": {
                "type": "string",
                "default": "latest",
                "description": "EPAC run ID, or 'latest' for the most recent run.",
            },
            "action": {
                "type": "string",
                "enum": ["steer", "ship", "retry", "done", "respond", "approve", "reject", "replan", "extend", "swap", "step", "advance", "abort"],
                "description": "Action to perform on the run.",
            },
            "text": {
                "type": "string",
                "description": "Natural-language guidance, human plan Markdown, human Critic feedback, or notes.",
            },
            "file_path": {"type": "string", "description": "Optional file path for human plan/artifact input."},
            "stage": {
                "type": "string",
                "enum": ["expert", "planner", "actor", "critic"],
                "description": "Target stage when action='swap'.",
            },
            "performer": {
                "type": "string",
                "description": "New performer ('human' or model spec) when action='swap'.",
            },
            "ship_mode": {
                "type": "string",
                "enum": ["merge", "branch"],
                "default": "merge",
                "description": "When action='ship' on a git worktree: merge into current branch or keep branch.",
            },
            "background": {
                "type": "boolean",
                "default": True,
                "description": "Resume asynchronously in the background after submitting input.",
            },
        },
        "required": ["action"],
    },
}

EPAC_INSPECT_SCHEMA: dict[str, Any] = {
    "name": "epac_inspect",
    "description": (
        "Inspect EPAC runs: list runs, show the Expert Brief / status, read the current git diff or draft "
        "redline, inspect the Refinement Log, export SARIF, check effective project settings, or render an "
        "interactive HTML loop card for Hermes Desktop ::preview."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "run_id": {
                "type": "string",
                "default": "latest",
                "description": "EPAC run ID or 'latest'.",
            },
            "view": {
                "type": "string",
                "enum": ["brief", "status", "diff", "log", "plan", "critique", "sarif", "card", "list", "config"],
                "default": "brief",
                "description": "What to inspect.",
            },
            "workdir": {"type": "string", "description": "Project directory (for view='config' or filtering view='list')."},
            "limit": {"type": "integer", "default": 15, "description": "Max runs returned for view='list'."},
        },
        "required": [],
    },
}


# ── Tool Handler Factories ───────────────────────────────────────────────────

def make_tool_handlers(ctx: Any, store: EPACStore | None = None, engine: EPACEngine | None = None) -> dict[str, Any]:
    _store = store or EPACStore()
    _engine = engine or EPACEngine(store=_store, plugin_ctx=ctx)

    def handle_start(args: dict[str, Any], **kwargs: Any) -> str:
        _ = kwargs
        workdir = _resolve_workdir(ctx, args.get("workdir"))
        global_cfg = _read_plugin_settings(ctx)
        overrides = _build_overrides(args)
        preset = args.get("preset")

        if args.get("save_project_only") or args.get("save_project_config"):
            resolved = resolve_settings(
                workdir=workdir,
                global_settings=global_cfg,
                preset=preset,
                overrides=overrides,
            )
            cfg_path = save_project_config(workdir, resolved)
            if args.get("save_project_only"):
                return json.dumps(
                    {
                        "ok": True,
                        "saved_config_path": str(cfg_path),
                        "stages": {
                            s: resolved.stages.get(s).display_name
                            for s in ("expert", "planner", "actor", "critic")
                        },
                        "warnings": resolved.diversity_warnings(),
                    },
                    indent=2,
                )

        guidance = str(args.get("guidance") or "").strip()
        if not guidance:
            return json.dumps({"ok": False, "error": "Provide `guidance` to start an EPAC run (or set save_project_only=true)."})

        surface = ""
        if ctx is not None and hasattr(ctx, "session_surface"):
            try:
                surface = ctx.session_surface() or ""
            except Exception:
                surface = ""

        state = _engine.start_run(
            guidance,
            workdir=workdir,
            title=str(args.get("title") or ""),
            global_settings=global_cfg,
            preset=preset,
            overrides=overrides,
            initial_plan_path=args.get("plan_path"),
            origin_surface=surface,
        )

        run_bg = bool(args.get("background", True))
        if run_bg:
            # If the very first stage is human, park immediately rather than spawning a thread
            first_stage = "critic" if args.get("plan_path") else "planner"
            from .config import EPACSettings

            st_cfg = EPACSettings(**state.settings).stages.get(first_stage)
            if st_cfg.is_human:
                state = _engine.step(state.run_id)
            else:
                _engine.start_background(state.run_id)
        else:
            state = _engine.advance(state.run_id)

        card_path = render_desktop_card_html(state, _store.run_dir(state.run_id) / "card.html")
        return json.dumps(
            {
                "ok": True,
                "run_id": state.run_id,
                "status": state.status.value,
                "phase": state.phase.value,
                "track": state.track,
                "workspace_path": state.workspace_path,
                "worktree_branch": state.worktree_branch,
                "background_running": _engine.is_running_background(state.run_id),
                "warnings": state.warnings,
                "live_widget": f'::epac{{id="{state.run_id}"}}',
                "display_hint": (
                    f'Include `::epac{{id="{state.run_id}"}}` alone on its own line in your reply '
                    "so Hermes Desktop renders the live auto-updating EPAC card right inside this chat."
                ),
                "card_html_path": str(card_path),
                "brief": render_expert_brief(state),
            },
            indent=2,
        )

    def handle_steer(args: dict[str, Any], **kwargs: Any) -> str:
        _ = kwargs
        run_id = str(args.get("run_id") or "latest")
        action = str(args.get("action") or "").strip().lower()
        text = str(args.get("text") or "")
        file_path = str(args.get("file_path") or "")
        run_bg = bool(args.get("background", True))

        try:
            if action == "swap":
                stage = str(args.get("stage") or "")
                performer = str(args.get("performer") or "")
                if not stage or not performer:
                    return json.dumps({"ok": False, "error": "action='swap' requires `stage` and `performer`."})
                state = _engine.swap_stage(run_id, stage, performer)
            elif action == "step":
                state = _engine.step(run_id)
            elif action == "advance":
                if run_bg:
                    state = _store.load_run(run_id)
                    if state is None:
                        raise KeyError(f"EPAC run '{run_id}' not found.")
                    _engine.start_background(state.run_id)
                else:
                    state = _engine.advance(run_id)
            elif action == "ship":
                state = _engine.ship_run(run_id, mode=str(args.get("ship_mode") or "merge"), notes=text)
            elif action == "retry":
                state = _engine.retry_run(run_id, auto_advance=True, background=run_bg)
            elif action == "abort":
                state = _engine.abort_run(run_id, reason=text)
            elif action == "steer":
                state = _engine.steer(run_id, text, auto_advance=True, background=run_bg)
            else:
                state = _engine.respond(
                    run_id,
                    action=action,
                    text=text,
                    file_path=file_path,
                    auto_advance=True,
                    background=run_bg,
                    ship_mode=str(args.get("ship_mode") or "merge"),
                )
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        card_path = render_desktop_card_html(state, _store.run_dir(state.run_id) / "card.html")
        return json.dumps(
            {
                "ok": True,
                "run_id": state.run_id,
                "status": state.status.value,
                "phase": state.phase.value,
                "background_running": _engine.is_running_background(state.run_id),
                "card_html_path": str(card_path),
                "brief": render_expert_brief(state),
            },
            indent=2,
        )

    def handle_inspect(args: dict[str, Any], **kwargs: Any) -> str:
        _ = kwargs
        view = str(args.get("view") or "brief").strip().lower()
        run_id = str(args.get("run_id") or "latest")

        if view == "list":
            rows = _store.list_runs(limit=int(args.get("limit") or 15))
            return json.dumps({"ok": True, "runs": rows}, indent=2)

        if view == "config":
            workdir = _resolve_workdir(ctx, args.get("workdir"))
            resolved = resolve_settings(workdir=workdir, global_settings=_read_plugin_settings(ctx))
            return json.dumps(
                {
                    "ok": True,
                    "workdir": workdir,
                    "settings": resolved.model_dump(mode="json"),
                    "warnings": resolved.diversity_warnings(),
                },
                indent=2,
            )

        state = _store.load_run(run_id)
        if state is None:
            return json.dumps({"ok": False, "error": f"EPAC run '{run_id}' not found."})

        if view == "status":
            live = read_live_state(_store.run_dir(state.run_id))
            return json.dumps(
                {
                    "ok": True,
                    "run_id": state.run_id,
                    "summary": render_status_line(state),
                    "status": state.status.value,
                    "phase": state.phase.value,
                    "background_running": _engine.is_running_background(state.run_id),
                    "live": live,
                    "tokens": state.total_tokens(),
                },
                indent=2,
            )
        if view == "diff":
            diff = state.latest_output.diff_text if state.latest_output else ""
            return json.dumps({"ok": True, "run_id": state.run_id, "diff": diff or "(no diff yet)"})
        if view == "log":
            return json.dumps({"ok": True, "run_id": state.run_id, "log": render_refinement_log(state)})
        if view == "plan":
            return json.dumps(
                {
                    "ok": True,
                    "run_id": state.run_id,
                    "plan": state.latest_plan.model_dump(mode="json") if state.latest_plan else None,
                },
                indent=2,
            )
        if view == "critique":
            c = state.latest_output_critique or state.latest_plan_critique
            return json.dumps(
                {"ok": True, "run_id": state.run_id, "critique": c.model_dump(mode="json") if c else None},
                indent=2,
            )
        if view == "sarif":
            c = state.latest_output_critique or state.latest_plan_critique
            return json.dumps(
                {"ok": True, "run_id": state.run_id, "sarif": c.to_sarif_dict() if c else None},
                indent=2,
            )
        if view == "card":
            card_path = render_desktop_card_html(state, _store.run_dir(state.run_id) / "card.html")
            return json.dumps(
                {
                    "ok": True,
                    "run_id": state.run_id,
                    "card_html_path": str(card_path),
                    "preview_directive": f'::preview{{file="{card_path}"}}',
                },
                indent=2,
            )
        return json.dumps({"ok": True, "run_id": state.run_id, "brief": render_expert_brief(state)})

    return {
        "epac_start": (EPAC_START_SCHEMA, handle_start),
        "epac_steer": (EPAC_STEER_SCHEMA, handle_steer),
        "epac_inspect": (EPAC_INSPECT_SCHEMA, handle_inspect),
    }


def epac_tools_enabled() -> bool:
    """Hide EPAC orchestration tools inside spawned EPAC worker children."""
    return not is_epac_worker_env()
