"""Zero-token `/epac` slash command and `hermes epac` operator CLI subcommand tree."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any

from .config import resolve_settings, save_project_config
from .engine import EPACEngine
from .render import (
    render_desktop_card_html,
    render_expert_brief,
    render_refinement_log,
    render_status_line,
)
from .store import EPACStore


def _parse_start_tokens(tokens: list[str]) -> tuple[dict[str, Any], str]:
    """Parse `--p opus --a codex --c gemini --e human --preset pair --fast --plan path <guidance>`."""
    opts: dict[str, Any] = {}
    stages: dict[str, str] = {}
    rest: list[str] = []
    i = 0
    flag_stage = {
        "--e": "expert", "--expert": "expert",
        "--p": "planner", "--planner": "planner",
        "--a": "actor", "--actor": "actor",
        "--c": "critic", "--critic": "critic",
    }
    while i < len(tokens):
        tok = tokens[i]
        if tok in flag_stage and i + 1 < len(tokens):
            stages[flag_stage[tok]] = tokens[i + 1]
            i += 2
        elif tok == "--preset" and i + 1 < len(tokens):
            opts["preset"] = tokens[i + 1]
            i += 2
        elif tok == "--track" and i + 1 < len(tokens):
            opts["track"] = tokens[i + 1]
            i += 2
        elif tok == "--plan" and i + 1 < len(tokens):
            opts["plan_path"] = tokens[i + 1]
            i += 2
        elif tok == "--workdir" and i + 1 < len(tokens):
            opts["workdir"] = tokens[i + 1]
            i += 2
        elif tok == "--fast":
            opts["fast"] = True
            i += 1
        elif tok == "--sync":
            opts["background"] = False
            i += 1
        elif tok == "--no-worktree":
            opts["worktree"] = False
            i += 1
        else:
            rest.append(tok)
            i += 1
    if stages:
        opts["stages"] = stages
    return opts, " ".join(rest).strip()


def handle_slash_command(
    raw_args: str,
    *,
    ctx: Any = None,
    store: EPACStore | None = None,
    engine: EPACEngine | None = None,
    workdir: str | None = None,
) -> str:
    """In-session `/epac ...` slash command handler (zero LLM tokens spent on control)."""
    _store = store or EPACStore()
    _engine = engine or EPACEngine(store=_store, plugin_ctx=ctx)

    cwd = workdir
    if not cwd and ctx is not None and hasattr(ctx, "session_cwd"):
        try:
            cwd = ctx.session_cwd()
        except Exception:
            cwd = None
    cwd = cwd or str(Path.cwd())

    text = (raw_args or "").strip()
    if not text or text in ("help", "-h", "--help"):
        return (
            "**EPAC Slash Commands**\n"
            "- `/epac <guidance>` — start an EPAC loop (supports `--p`, `--a`, `--c`, `--e`, `--preset`, `--fast`, `--plan`)\n"
            "- `/epac steer <guidance>` — steer the active run mid-flight or at Expert review\n"
            "- `/epac ship [run_id]` — accept and merge/export the finished run\n"
            "- `/epac done [notes]` — mark human Actor work ready for Critic\n"
            "- `/epac status [run_id]` | `/epac diff [run_id]` | `/epac log [run_id]` | `/epac list`\n"
            "- `/epac swap <stage> <performer>` — switch a stage between `human` and any model\n"
            "- `/epac project set --p <m> --a <m> --c <m>` — save project `.epac.yaml` roster\n"
            "- `/epac stop [run_id]` — abort active run"
        )

    try:
        tokens = shlex.split(text)
    except ValueError:
        tokens = text.split()

    verb = tokens[0].lower()
    tail = tokens[1:]

    try:
        if verb == "list":
            rows = _store.list_runs(limit=15)
            if not rows:
                return "No EPAC runs yet. Start one with `/epac <guidance>` or just ask Hermes."
            return "\n".join(
                f"- `{r['run_id']}` [{r['status']}/{r['phase']}] {r['title']}" for r in rows
            )

        if verb == "status":
            rid = tail[0] if tail else "latest"
            state = _store.load_run(rid)
            if state is None:
                return f"EPAC run `{rid}` not found."
            return render_expert_brief(state)

        if verb == "diff":
            rid = tail[0] if tail else "latest"
            state = _store.load_run(rid)
            if state is None:
                return f"EPAC run `{rid}` not found."
            diff = state.latest_output.diff_text if state.latest_output else ""
            return f"```diff\n{diff[:12000]}\n```" if diff else f"No diff recorded yet for `{state.run_id}`."

        if verb == "log":
            rid = tail[0] if tail else "latest"
            state = _store.load_run(rid)
            if state is None:
                return f"EPAC run `{rid}` not found."
            return render_refinement_log(state)

        if verb in ("ship", "approve"):
            rid = tail[0] if tail else "latest"
            state = _store.load_run(rid)
            if state is None:
                return f"EPAC run `{rid}` not found."
            if state.phase.value in ("plan_critique", "output_critique"):
                state = _engine.respond(state.run_id, action="approve", auto_advance=True, background=True)
            else:
                state = _engine.ship_run(state.run_id)
            return render_expert_brief(state)

        if verb == "done":
            notes = " ".join(tail).strip()
            state = _engine.respond("latest", action="done", text=notes, auto_advance=True, background=True)
            return render_expert_brief(state)

        if verb == "stop" or verb == "abort":
            rid = tail[0] if tail else "latest"
            state = _engine.abort_run(rid)
            return f"Aborted EPAC run `{state.run_id}`."

        if verb == "steer":
            msg = " ".join(tail).strip()
            if not msg:
                return "Usage: `/epac steer <guidance>`"
            state = _engine.steer("latest", msg, auto_advance=True, background=True)
            return render_expert_brief(state)

        if verb == "swap":
            if len(tail) < 2:
                return "Usage: `/epac swap <expert|planner|actor|critic> <human|model>`"
            stage, performer = tail[0], tail[1]
            rid = tail[2] if len(tail) > 2 else "latest"
            state = _engine.swap_stage(rid, stage, performer)
            return render_status_line(state)

        if verb == "project":
            sub = tail[0].lower() if tail else "show"
            if sub == "set":
                opts, _ = _parse_start_tokens(tail[1:])
                resolved = resolve_settings(workdir=opts.get("workdir") or cwd, overrides=opts)
                path = save_project_config(opts.get("workdir") or cwd, resolved)
                roster = ", ".join(f"{s}={resolved.stages.get(s).display_name}" for s in ("expert", "planner", "actor", "critic"))
                return f"Saved project EPAC roster to `{path}` ({roster})."
            resolved = resolve_settings(workdir=cwd)
            roster = ", ".join(f"{s}={resolved.stages.get(s).display_name}" for s in ("expert", "planner", "actor", "critic"))
            return f"Effective EPAC config for `{cwd}`: {roster}"

        # Default: treat `/epac [flags] <guidance>` as starting a new run (or `start` subcommand)
        start_tokens = tail if verb in ("start", "run") else tokens
        opts, guidance = _parse_start_tokens(start_tokens)
        if not guidance:
            return "Provide guidance to start a run, e.g. `/epac Add Redis rate limiting`."
        target_dir = opts.pop("workdir", None) or cwd
        plan_path = opts.pop("plan_path", None)
        preset = opts.pop("preset", None)
        run_bg = opts.pop("background", True)
        state = _engine.start_run(
            guidance,
            workdir=target_dir,
            preset=preset,
            overrides=opts,
            initial_plan_path=plan_path,
            source="slash",
        )
        if run_bg:
            _engine.start_background(state.run_id)
            return f"Started EPAC run `{state.run_id}` in the background.\n\n{render_expert_brief(state)}"
        state = _engine.advance(state.run_id)
        return render_expert_brief(state)
    except Exception as exc:
        return f"EPAC error: {exc}"


# ── Hermes Operator CLI (`hermes epac ...`) ──────────────────────────────────

def setup_cli(subparser: argparse.ArgumentParser) -> None:
    sub = subparser.add_subparsers(dest="epac_cmd", required=True)

    p_start = sub.add_parser("start", aliases=["run"], help="Start a new EPAC refinement loop")
    p_start.add_argument("guidance", nargs="*", help="Natural or technical Expert guidance")
    p_start.add_argument("--guidance-file", help="Read guidance from a file")
    p_start.add_argument("--workdir", default=".", help="Target repository or directory")
    p_start.add_argument("--preset", choices=["classic", "pair", "architect", "reviewer", "autonomous"])
    p_start.add_argument("-e", "--expert", help="Expert seat ('human' or model spec)")
    p_start.add_argument("-p", "--planner", help="Planner seat ('human' or model spec)")
    p_start.add_argument("-a", "--actor", help="Actor seat ('human' or model spec)")
    p_start.add_argument("-c", "--critic", help="Critic seat ('human' or model spec)")
    p_start.add_argument("--track", choices=["auto", "code", "doc"])
    p_start.add_argument("--plan", dest="plan_path", help="Path to an existing Markdown plan")
    p_start.add_argument("--fast", action="store_true", help="Use fast single-shot mode for Planner/Critic")
    p_start.add_argument("--no-worktree", action="store_true", help="Run in-place without creating a git worktree")

    p_status = sub.add_parser("status", help="Show status and Expert Brief for a run")
    p_status.add_argument("run_id", nargs="?", default="latest")
    p_status.add_argument("--json", dest="as_json", action="store_true")

    p_list = sub.add_parser("list", aliases=["ls"], help="List EPAC runs")
    p_list.add_argument("--limit", type=int, default=20)
    p_list.add_argument("--json", dest="as_json", action="store_true")

    p_steer = sub.add_parser("steer", help="Provide follow-up guidance or mid-flight steering")
    p_steer.add_argument("guidance", nargs="+")
    p_steer.add_argument("--run-id", default="latest")

    p_respond = sub.add_parser("respond", help="Respond to a parked human seat")
    p_respond.add_argument("run_id", nargs="?", default="latest")
    p_respond.add_argument("--action", default="respond")
    p_respond.add_argument("--text", default="")
    p_respond.add_argument("--file", dest="file_path", default="")

    p_ship = sub.add_parser("ship", help="Accept and merge/export a completed run")
    p_ship.add_argument("run_id", nargs="?", default="latest")
    p_ship.add_argument("--mode", choices=["merge", "branch"], default="merge")

    p_done = sub.add_parser("done", help="Mark human Actor work ready for Critic")
    p_done.add_argument("run_id", nargs="?", default="latest")
    p_done.add_argument("--notes", default="")

    p_swap = sub.add_parser("swap", help="Swap any stage between human and an LLM mid-run")
    p_swap.add_argument("stage", choices=["expert", "planner", "actor", "critic"])
    p_swap.add_argument("performer")
    p_swap.add_argument("--run-id", default="latest")

    p_diff = sub.add_parser("diff", help="Show latest git diff or doc redline")
    p_diff.add_argument("run_id", nargs="?", default="latest")

    p_log = sub.add_parser("log", help="Show full Refinement Log")
    p_log.add_argument("run_id", nargs="?", default="latest")

    p_watch = sub.add_parser("watch", help="Stream live EPAC worker activity in real time")
    p_watch.add_argument("run_id", nargs="?", default="latest")
    p_watch.add_argument("--interval", type=float, default=1.0)

    p_report = sub.add_parser("report", help="Export run report (md, json, sarif, html)")
    p_report.add_argument("run_id", nargs="?", default="latest")
    p_report.add_argument("--format", choices=["md", "json", "sarif", "html"], default="md")
    p_report.add_argument("--output", "-o", default="")

    p_proj = sub.add_parser("project", help="Show or save per-project `.epac.yaml` model roster")
    p_proj.add_argument("project_action", choices=["show", "set"], nargs="?", default="show")
    p_proj.add_argument("--workdir", default=".")
    p_proj.add_argument("-e", "--expert")
    p_proj.add_argument("-p", "--planner")
    p_proj.add_argument("-a", "--actor")
    p_proj.add_argument("-c", "--critic")
    p_proj.add_argument("--track", choices=["auto", "code", "doc"])

    p_stop = sub.add_parser("stop", aliases=["abort"], help="Abort a run")
    p_stop.add_argument("run_id", nargs="?", default="latest")
    p_stop.add_argument("--cleanup-worktree", action="store_true")


def handle_cli(args: argparse.Namespace, *, store: EPACStore | None = None, engine: EPACEngine | None = None) -> int:
    _store = store or EPACStore()
    _engine = engine or EPACEngine(store=_store)
    cmd = getattr(args, "epac_cmd", "")

    if cmd in ("start", "run"):
        guidance = " ".join(args.guidance or []).strip()
        if getattr(args, "guidance_file", None):
            guidance = Path(args.guidance_file).expanduser().read_text(encoding="utf-8").strip()
        if not guidance:
            print("Error: provide guidance text or --guidance-file.", file=sys.stderr)
            return 2
        overrides: dict[str, Any] = {}
        stages = {k: getattr(args, k) for k in ("expert", "planner", "actor", "critic") if getattr(args, k, None)}
        if stages:
            overrides["stages"] = stages
        if getattr(args, "track", None):
            overrides["track"] = args.track
        if getattr(args, "fast", False):
            overrides["fast"] = True
        if getattr(args, "no_worktree", False):
            overrides["worktree"] = False
        state = _engine.start_run(
            guidance,
            workdir=args.workdir,
            preset=args.preset,
            overrides=overrides,
            initial_plan_path=args.plan_path,
            source="cli",
        )
        state = _engine.advance(state.run_id)
        print(render_expert_brief(state))
        return 0 if state.status.value != "failed" else 1

    if cmd in ("list", "ls"):
        rows = _store.list_runs(limit=args.limit)
        if args.as_json:
            print(json.dumps(rows, indent=2))
        elif not rows:
            print("No EPAC runs found.")
        else:
            for r in rows:
                print(f"{r['run_id']}  {r['status']:16s}  {r['phase']:16s}  {r['title']}")
        return 0

    if cmd == "status":
        state = _store.load_run(args.run_id)
        if state is None:
            print(f"EPAC run '{args.run_id}' not found.", file=sys.stderr)
            return 1
        print(json.dumps(state.model_dump(mode="json"), indent=2) if args.as_json else render_expert_brief(state))
        return 0

    if cmd == "steer":
        state = _engine.steer(args.run_id, " ".join(args.guidance), auto_advance=True, background=False)
        print(render_expert_brief(state))
        return 0

    if cmd == "respond":
        state = _engine.respond(
            args.run_id,
            action=args.action,
            text=args.text,
            file_path=args.file_path,
            auto_advance=True,
            background=False,
        )
        print(render_expert_brief(state))
        return 0

    if cmd == "ship":
        state = _engine.ship_run(args.run_id, mode=args.mode)
        print(render_expert_brief(state))
        return 0 if not state.error else 1

    if cmd == "done":
        state = _engine.respond(args.run_id, action="done", text=args.notes, auto_advance=True, background=False)
        print(render_expert_brief(state))
        return 0

    if cmd == "swap":
        state = _engine.swap_stage(args.run_id, args.stage, args.performer)
        print(render_status_line(state))
        return 0

    if cmd == "diff":
        state = _store.load_run(args.run_id)
        if state is None:
            print(f"EPAC run '{args.run_id}' not found.", file=sys.stderr)
            return 1
        print(state.latest_output.diff_text if state.latest_output else "")
        return 0

    if cmd == "log":
        state = _store.load_run(args.run_id)
        if state is None:
            print(f"EPAC run '{args.run_id}' not found.", file=sys.stderr)
            return 1
        print(render_refinement_log(state))
        return 0

    if cmd == "watch":
        import time as _time

        from .live import read_live_state

        seen_events = 0
        seen_log = 0
        print(f"Watching EPAC run '{args.run_id}' (Ctrl+C to stop)...", flush=True)
        try:
            while True:
                state = _store.load_run(args.run_id)
                if state is None:
                    print(f"EPAC run '{args.run_id}' not found.", file=sys.stderr)
                    return 1
                for ev in state.refinement_log[seen_log:]:
                    print(f"[c{ev.cycle} {ev.stage}] {ev.summary}", flush=True)
                seen_log = len(state.refinement_log)
                live = read_live_state(_store.run_dir(state.run_id))
                raw_tail = live.get("activity_tail")
                tail: list[dict[str, Any]] = raw_tail if isinstance(raw_tail, list) else []
                for item in tail[seen_events:]:
                    print(f"  · [{item.get('stage')}] {item.get('text')}", flush=True)
                seen_events = len(tail)
                if state.status.value in ("ready_for_expert", "awaiting_human", "shipped", "aborted", "failed"):
                    print("\n" + render_expert_brief(state), flush=True)
                    return 0
                _time.sleep(max(0.25, float(args.interval)))
        except KeyboardInterrupt:
            return 0

    if cmd == "report":
        state = _store.load_run(args.run_id)
        if state is None:
            print(f"EPAC run '{args.run_id}' not found.", file=sys.stderr)
            return 1
        if args.format == "json":
            out = json.dumps(state.model_dump(mode="json"), indent=2)
        elif args.format == "sarif":
            c = state.latest_output_critique or state.latest_plan_critique
            out = json.dumps(c.to_sarif_dict() if c else {}, indent=2)
        elif args.format == "html":
            target = Path(args.output) if args.output else (_store.run_dir(state.run_id) / "card.html")
            render_desktop_card_html(state, target)
            print(f"Wrote HTML loop card to {target}")
            return 0
        else:
            out = render_expert_brief(state)
        if args.output:
            Path(args.output).write_text(out, encoding="utf-8")
            print(f"Wrote report to {args.output}")
        else:
            print(out)
        return 0

    if cmd == "project":
        if args.project_action == "set":
            ov: dict[str, Any] = {}
            stages = {k: getattr(args, k) for k in ("expert", "planner", "actor", "critic") if getattr(args, k, None)}
            if stages:
                ov["stages"] = stages
            if args.track:
                ov["track"] = args.track
            resolved = resolve_settings(workdir=args.workdir, overrides=ov)
            path = save_project_config(args.workdir, resolved)
            print(f"Saved project EPAC config to {path}")
            return 0
        resolved = resolve_settings(workdir=args.workdir)
        print(json.dumps(resolved.model_dump(mode="json"), indent=2))
        return 0

    if cmd in ("stop", "abort"):
        state = _engine.abort_run(args.run_id, cleanup_worktree=args.cleanup_worktree)
        print(f"Aborted EPAC run {state.run_id}")
        return 0

    return 2


def standalone_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="epac", description="EPAC — Expert-Planner-Actor-Critic CLI")
    setup_cli(parser)
    parsed = parser.parse_args(argv)
    sys.exit(handle_cli(parsed))
