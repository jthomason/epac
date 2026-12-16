"""Structured execution trace & BPMN/BPEL diagram telemetry builder for EPAC runs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .config import EPACSettings
from .live import read_live_state
from .models import CriticVerdict, RunPhase, RunState
from .store import EPACStore


def _summarize_tool_input(tool_input: Any) -> str:
    if not isinstance(tool_input, dict):
        return str(tool_input or "")[:120]
    for key in ("command", "path", "pattern", "query", "url"):
        val = tool_input.get(key)
        if val:
            return f"{key}={str(val)[:110]}"
    compact = ", ".join(f"{k}={str(v)[:36]}" for k, v in list(tool_input.items())[:3])
    return compact[:120]


def _parse_jsonl_tool_calls(log_path: Path) -> list[dict[str, Any]]:
    """Parse stream-json JSONL worker logs into correlated tool call trace entries."""
    if not log_path.is_file():
        return []
    calls: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    try:
        raw = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    for line in raw.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        etype = ev.get("type")
        if etype == "tool_use":
            cid = str(ev.get("tool_call_id") or f"call-{len(calls)}")
            inp = ev.get("input")
            entry = {
                "id": cid,
                "name": str(ev.get("name") or "tool"),
                "input_summary": _summarize_tool_input(inp),
                "input": inp if isinstance(inp, dict) else {"raw": str(inp or "")[:400]},
                "output_preview": "",
                "duration_ms": 0,
                "is_error": False,
                "status": "running",
                "timestamp": ev.get("timestamp"),
            }
            calls.append(entry)
            by_id[cid] = entry
        elif etype == "tool_result":
            cid = str(ev.get("tool_call_id") or "")
            target = by_id.get(cid)
            if target is None:
                # Fallback match by most recent pending tool of same name
                name = str(ev.get("name") or "tool")
                for c in reversed(calls):
                    if c["name"] == name and c["status"] == "running":
                        target = c
                        break
            out_text = str(ev.get("output") or "")
            if target is not None:
                target["output_preview"] = out_text[:2000]
                target["duration_ms"] = int(ev.get("duration_ms") or 0)
                target["is_error"] = bool(ev.get("is_error", False))
                target["status"] = "error" if target["is_error"] else "ok"
            else:
                calls.append(
                    {
                        "id": cid or f"res-{len(calls)}",
                        "name": str(ev.get("name") or "tool"),
                        "input_summary": "",
                        "input": {},
                        "output_preview": out_text[:2000],
                        "duration_ms": int(ev.get("duration_ms") or 0),
                        "is_error": bool(ev.get("is_error", False)),
                        "status": "error" if ev.get("is_error") else "ok",
                        "timestamp": ev.get("timestamp"),
                    }
                )
    return calls


def _locate_log_and_prompt(run_dir: Path, phase: str, stage: str, cycle: int, round_num: int) -> tuple[Path, Path]:
    logs_dir = run_dir / "logs"
    prompts_dir = run_dir / "prompts"
    # Prefer phase-specific filenames (e.g. plan_critique_c1_r1.jsonl), fallback to legacy stage-named files
    log_phase = logs_dir / f"{phase}_c{cycle}_r{round_num}.jsonl"
    log_legacy = logs_dir / f"{stage}_c{cycle}_r{round_num}.jsonl"
    log_path = log_phase if log_phase.is_file() else log_legacy

    prompt_phase = prompts_dir / f"{phase}_c{cycle}_r{round_num}.md"
    prompt_legacy = prompts_dir / f"{stage}_c{cycle}_r{round_num}.md"
    prompt_path = prompt_phase if prompt_phase.is_file() else prompt_legacy
    return log_path, prompt_path


def _read_prompt_preview(prompt_path: Path, max_chars: int = 6000) -> str:
    if not prompt_path.is_file():
        return ""
    try:
        txt = prompt_path.read_text(encoding="utf-8", errors="replace")
        return txt if len(txt) <= max_chars else txt[:max_chars] + "\n... [truncated]"
    except OSError:
        return ""


def _provenance_block(prov: Any) -> dict[str, Any]:
    if prov is None:
        return {
            "performer": "human",
            "runner": "human",
            "model": "",
            "duration_ms": 0,
            "session_id": "",
            "tokens": {"input": 0, "output": 0, "cache_read": 0, "total": 0, "cache_hit_pct": 0},
        }
    inp = int(prov.usage.input_tokens or 0) if prov.usage else 0
    out = int(prov.usage.output_tokens or 0) if prov.usage else 0
    cr = int(prov.usage.cache_read_tokens or 0) if prov.usage else 0
    tot = int(prov.usage.total_tokens or 0) if prov.usage else 0
    hit_pct = int(round((cr / inp) * 100)) if inp > 0 else 0
    return {
        "performer": prov.performer or prov.model or "llm",
        "runner": prov.runner or "",
        "model": prov.model or prov.performer or "",
        "duration_ms": int(prov.duration_ms or 0),
        "session_id": prov.session_id or "",
        "tokens": {
            "input": inp,
            "output": out,
            "cache_read": cr,
            "total": tot,
            "cache_hit_pct": hit_pct,
        },
    }


def _compute_task_progress(state: RunState, live: dict[str, Any]) -> list[dict[str, Any]]:
    """Derive live Plan Task progress by matching planned files against real diffs and live tool touches."""
    plan = state.latest_plan
    if plan is None or not plan.tasks:
        return []

    changed_paths = {d.path.lstrip("./") for d in (state.latest_output.file_deltas if state.latest_output else [])}
    live_touched: set[str] = set()
    raw_tail = live.get("activity_tail")
    tail_items: list[dict[str, Any]] = raw_tail if isinstance(raw_tail, list) else []
    for ev in tail_items:
        txt = str(ev.get("text") or "")
        if txt.startswith(("write_file ", "patch ")):
            path_part = txt.split(" ", 1)[1].strip()
            live_touched.add(Path(path_part).name)
            live_touched.add(path_part.lstrip("./"))

    actor_done = bool(state.latest_output and state.latest_output.cycle == state.cycle)
    critic_ok = bool(
        state.latest_output_critique
        and state.latest_output_critique.cycle == state.cycle
        and state.latest_output_critique.verdict == CriticVerdict.SATISFIED
    )

    rows: list[dict[str, Any]] = []
    for idx, t in enumerate(plan.tasks, 1):
        planned = [f.lstrip("./") for f in t.files]
        matched = [
            f for f in planned
            if f in changed_paths or Path(f).name in {Path(cp).name for cp in changed_paths}
        ]
        live_hit = [
            f for f in planned
            if f in live_touched or Path(f).name in live_touched
        ]
        if critic_ok or (actor_done and (matched or not planned)):
            t_status = "done"
        elif live_hit or (state.phase == RunPhase.ACTING and idx == 1 and live.get("active")):
            t_status = "in_progress"
        elif actor_done:
            t_status = "done"
        else:
            t_status = "pending"
        rows.append(
            {
                "index": idx,
                "id": t.id,
                "title": t.title,
                "description": t.description,
                "files": t.files,
                "touched_files": matched or live_hit,
                "verification": t.verification,
                "status": t_status,
            }
        )
    return rows


def build_run_trace(store: EPACStore, state: RunState) -> dict[str, Any]:
    """Assemble the complete BPMN/BPEL diagram metrics, chronological span trace, and task progress."""
    run_dir = store.run_dir(state.run_id)
    settings = EPACSettings(**state.settings)
    live = read_live_state(run_dir)
    spans: list[dict[str, Any]] = []

    # 1. Guidance versions (Expert)
    for g in state.guidance_history:
        spans.append(
            {
                "span_id": f"guidance-v{g.version}",
                "node": "expert",
                "stage": "expert",
                "kind": "guidance",
                "label": f"Expert Guidance v{g.version}",
                "cycle": g.version,
                "round_num": 1,
                "status": "ok",
                "created_at": g.created_at,
                "performer": settings.stages.get("expert").display_name,
                "duration_ms": 0,
                "tokens": {"input": 0, "output": 0, "cache_read": 0, "total": 0, "cache_hit_pct": 0},
                "session_id": "",
                "headline": g.text.strip().splitlines()[0][:140] if g.text.strip() else "Guidance submitted",
                "details": {"guidance_text": g.text, "source": g.source, "attachments": g.attachments},
                "tool_calls": [],
                "prompt_preview": "",
            }
        )

    # 2. Planner spans
    for p in state.plans:
        prov = _provenance_block(p.provenance)
        log_path, prompt_path = _locate_log_and_prompt(run_dir, "planning", "planner", p.cycle, p.plan_round)
        tools = _parse_jsonl_tool_calls(log_path)
        spans.append(
            {
                "span_id": f"c{p.cycle}-planner-r{p.plan_round}-{p.id}",
                "node": "planner",
                "stage": "planner",
                "kind": "plan",
                "label": f"Planner · pass {p.plan_round}",
                "cycle": p.cycle,
                "round_num": p.plan_round,
                "status": "ok",
                "created_at": p.created_at,
                "performer": prov["performer"],
                "duration_ms": prov["duration_ms"],
                "tokens": prov["tokens"],
                "session_id": prov["session_id"],
                "headline": f"Drafted {len(p.tasks)}-task plan — {p.summary[:110]}",
                "details": {
                    "summary": p.summary,
                    "definition_of_done": p.definition_of_done,
                    "tasks": [t.model_dump(mode="json") for t in p.tasks],
                    "design_decisions": p.design_decisions,
                    "risks": p.risks,
                },
                "tool_calls": tools,
                "prompt_preview": _read_prompt_preview(prompt_path),
            }
        )

    # 3. Actor spans
    for out in state.outputs:
        prov = _provenance_block(out.provenance)
        log_path, prompt_path = _locate_log_and_prompt(run_dir, "acting", "actor", out.cycle, out.actor_round)
        tools = _parse_jsonl_tool_calls(log_path)
        added = sum(d.lines_added for d in out.file_deltas)
        removed = sum(d.lines_removed for d in out.file_deltas)
        spans.append(
            {
                "span_id": f"c{out.cycle}-actor-r{out.actor_round}-{out.id}",
                "node": "actor",
                "stage": "actor",
                "kind": "act",
                "label": f"Actor · pass {out.actor_round}",
                "cycle": out.cycle,
                "round_num": out.actor_round,
                "status": "ok",
                "created_at": out.created_at,
                "performer": prov["performer"],
                "duration_ms": prov["duration_ms"],
                "tokens": prov["tokens"],
                "session_id": prov["session_id"],
                "headline": (
                    f"{len(out.file_deltas)} files (+{added}/-{removed}) — {out.summary[:100]}"
                    if out.file_deltas
                    else out.summary[:130]
                ),
                "details": {
                    "summary": out.summary,
                    "notes": out.notes,
                    "git_commit": out.git_commit,
                    "artifact_path": out.artifact_path,
                    "files": [
                        {
                            "path": d.path,
                            "action": d.action,
                            "lines_added": d.lines_added,
                            "lines_removed": d.lines_removed,
                        }
                        for d in out.file_deltas
                    ],
                    "checks": [c.model_dump(mode="json") for c in out.checks],
                },
                "tool_calls": tools,
                "prompt_preview": _read_prompt_preview(prompt_path),
            }
        )

    # 4. Critic spans (plan_critique + output_critique)
    for c in state.critiques:
        prov = _provenance_block(c.provenance)
        phase_key = "plan_critique" if c.target == "plan" else "output_critique"
        node_key = "plan_critic" if c.target == "plan" else "output_critic"
        log_path, prompt_path = _locate_log_and_prompt(run_dir, phase_key, "critic", c.cycle, c.round_num)
        tools = _parse_jsonl_tool_calls(log_path)
        span_status = (
            "ok"
            if c.verdict == CriticVerdict.SATISFIED
            else ("replan" if c.verdict == CriticVerdict.REPLAN else "refine")
        )
        passed_gc = sum(1 for r in c.guidance_checks if r.status == "pass")
        if c.verdict == CriticVerdict.SATISFIED:
            hl = (
                f"SATISFIED ({passed_gc}/{len(c.guidance_checks)} checks) — {c.rationale[:100]}"
                if c.guidance_checks
                else f"SATISFIED — {c.rationale[:110]}"
            )
        else:
            hl = f"{c.verdict.value.upper()} ({len(c.must_fix)} MUST_FIX) — {c.rationale[:100]}"

        spans.append(
            {
                "span_id": f"c{c.cycle}-{phase_key}-r{c.round_num}-{c.id}",
                "node": node_key,
                "stage": "critic",
                "kind": phase_key,
                "label": f"{'Plan' if c.target == 'plan' else 'Output'} Critic · r{c.round_num}",
                "cycle": c.cycle,
                "round_num": c.round_num,
                "status": span_status,
                "created_at": c.created_at,
                "performer": prov["performer"],
                "duration_ms": prov["duration_ms"],
                "tokens": prov["tokens"],
                "session_id": prov["session_id"],
                "headline": hl,
                "details": {
                    "target": c.target,
                    "verdict": c.verdict.value,
                    "rationale": c.rationale,
                    "feedback": c.feedback,
                    "expert_question": c.expert_question,
                    "guidance_checks": [r.model_dump(mode="json") for r in c.guidance_checks],
                    "must_fix": [f.model_dump(mode="json") for f in c.must_fix],
                    "suggestions": [f.model_dump(mode="json") for f in c.suggestions],
                },
                "tool_calls": tools,
                "prompt_preview": _read_prompt_preview(prompt_path),
            }
        )

    # 5. Significant lifecycle events (failures, retries, ship, abort)
    for idx, ev in enumerate(state.refinement_log):
        if ev.event in ("failed", "retried", "shipped", "aborted", "stage_swapped", "replan_triggered"):
            node = "expert"
            if ev.stage in ("planner", "planning"):
                node = "planner"
            elif ev.stage in ("actor", "acting"):
                node = "actor"
            elif ev.stage == "plan_critique":
                node = "plan_critic"
            elif ev.stage in ("critic", "output_critique"):
                node = "output_critic"
            spans.append(
                {
                    "span_id": f"ev-{idx}-{ev.event}",
                    "node": node,
                    "stage": ev.stage,
                    "kind": ev.event,
                    "label": ev.event.replace("_", " ").title(),
                    "cycle": ev.cycle,
                    "round_num": ev.round_num,
                    "status": "failed" if ev.event == "failed" else ("replan" if ev.event == "replan_triggered" else "ok"),
                    "created_at": ev.timestamp,
                    "performer": ev.performer or "system",
                    "duration_ms": 0,
                    "tokens": {"input": 0, "output": 0, "cache_read": 0, "total": 0, "cache_hit_pct": 0},
                    "session_id": "",
                    "headline": ev.summary,
                    "details": {"summary": ev.summary, "event": ev.event},
                    "tool_calls": [],
                    "prompt_preview": "",
                }
            )

    spans.sort(key=lambda sp: sp["created_at"])

    # 6. Append real-time currently executing span when a worker is live!
    is_running = state.status.value == "running"
    if is_running and live.get("active"):
        phase_now = str(live.get("phase") or state.phase.value)
        stage_now = str(live.get("stage") or "planner")
        node_now = (
            "plan_critic"
            if phase_now == "plan_critique"
            else ("output_critic" if phase_now == "output_critique" else stage_now)
        )
        c_now = int(live.get("cycle") or state.cycle)
        r_now = int(live.get("round_num") or 1)
        log_path, prompt_path = _locate_log_and_prompt(run_dir, phase_now, stage_now, c_now, r_now)
        live_tools = _parse_jsonl_tool_calls(log_path)
        started_ms = int(live.get("stage_started_at_ms") or int(time.time() * 1000))
        elapsed_ms = max(0, int(time.time() * 1000) - started_ms)
        spans.append(
            {
                "span_id": f"live-{phase_now}-c{c_now}-r{r_now}",
                "node": node_now,
                "stage": stage_now,
                "kind": phase_now,
                "label": f"{node_now.replace('_', ' ').title()} · live",
                "cycle": c_now,
                "round_num": r_now,
                "status": "running",
                "created_at": state.updated_at,
                "performer": str(live.get("performer") or settings.stages.get(stage_now).display_name),
                "duration_ms": elapsed_ms,
                "tokens": {"input": 0, "output": 0, "cache_read": 0, "total": 0, "cache_hit_pct": 0},
                "session_id": "",
                "headline": str(live.get("last_activity") or f"Running {phase_now}..."),
                "details": {
                    "summary": str(live.get("last_activity") or ""),
                    "text_preview": str(live.get("text_preview") or ""),
                },
                "tool_calls": live_tools,
                "prompt_preview": _read_prompt_preview(prompt_path),
            }
        )

    # 7. Compute true Gantt waterfall offsets (active-elapsed timeline so human pauses don't crush bars)
    total_active_ms = sum(max(0, int(sp.get("duration_ms") or 0)) for sp in spans) or 1
    cursor_ms = 0
    for sp in spans:
        dur_ms = max(0, int(sp.get("duration_ms") or 0))
        sp["start_offset_ms"] = cursor_ms
        sp["end_offset_ms"] = cursor_ms + dur_ms
        sp["offset_pct"] = round((cursor_ms / total_active_ms) * 100.0, 2)
        sp["width_pct"] = round((dur_ms / total_active_ms) * 100.0, 2) if dur_ms > 0 else 0.0
        # Also compute relative tool waterfall bars within each span
        t_calls = sp.get("tool_calls") or []
        if t_calls:
            tool_total_ms = sum(max(1, int(c.get("duration_ms") or 0)) for c in t_calls) or 1
            t_cur = 0
            for c in t_calls:
                c_dur = max(0, int(c.get("duration_ms") or 0))
                c["offset_pct"] = round((t_cur / tool_total_ms) * 100.0, 2)
                c["width_pct"] = round((max(1, c_dur) / tool_total_ms) * 100.0, 2)
                t_cur += max(1, c_dur)
        cursor_ms += dur_ms

    # 8. Compute BPMN/BPEL node & edge aggregates
    max_dur = max((int(sp.get("duration_ms") or 0) for sp in spans), default=1) or 1

    def _node_stats(node_id: str, stage_key: str, label: str) -> dict[str, Any]:
        node_spans = [sp for sp in spans if sp["node"] == node_id and sp["kind"] not in ("retried", "stage_swapped")]
        total_ms = sum(int(sp.get("duration_ms") or 0) for sp in node_spans)
        total_tok = sum(int(sp["tokens"].get("total") or 0) for sp in node_spans)
        work_spans = [sp for sp in node_spans if sp["kind"] in ("plan", "plan_critique", "act", "output_critique", "guidance")]
        latest = node_spans[-1] if node_spans else None

        active_node = ""
        if state.phase == RunPhase.PLANNING:
            active_node = "planner"
        elif state.phase == RunPhase.PLAN_CRITIQUE:
            active_node = "plan_critic"
        elif state.phase == RunPhase.ACTING:
            active_node = "actor"
        elif state.phase == RunPhase.OUTPUT_CRITIQUE:
            active_node = "output_critic"
        elif state.phase in (RunPhase.EXPERT_REVIEW, RunPhase.EXPERT_QUESTION, RunPhase.ESCALATED):
            active_node = "expert"

        if active_node == node_id and state.status.value == "running":
            n_status = "running"
        elif active_node == node_id and state.status.value in ("ready_for_expert", "awaiting_human"):
            n_status = "awaiting"
        elif state.status.value == "failed" and (
            (node_id == "planner" and state.failed_phase == "planning")
            or (node_id == "plan_critic" and state.failed_phase == "plan_critique")
            or (node_id == "actor" and state.failed_phase == "acting")
            or (node_id == "output_critic" and state.failed_phase == "output_critique")
        ):
            n_status = "failed"
        elif latest is not None:
            n_status = latest["status"]
        else:
            n_status = "idle"

        return {
            "id": node_id,
            "stage": stage_key,
            "label": label,
            "performer": settings.stages.get(stage_key).display_name,
            "passes": len(work_spans),
            "total_duration_ms": total_ms,
            "total_tokens": total_tok,
            "status": n_status,
            "latest_span_id": latest["span_id"] if latest else "",
        }

    plan_refines = sum(1 for c in state.critiques if c.target == "plan" and c.verdict == CriticVerdict.REFINE)
    actor_refines = sum(1 for c in state.critiques if c.target == "output" and c.verdict == CriticVerdict.REFINE)
    replans = sum(1 for c in state.critiques if c.verdict == CriticVerdict.REPLAN) or state.replan_count

    active_edge = ""
    if state.status.value == "running":
        edge_map = {
            RunPhase.PLANNING: "expert_to_planner" if state.plan_round == 0 else "plan_refine",
            RunPhase.PLAN_CRITIQUE: "planner_to_pcritic",
            RunPhase.ACTING: "pcritic_to_actor" if state.actor_round == 0 else "actor_refine",
            RunPhase.OUTPUT_CRITIQUE: "actor_to_ocritic",
        }
        active_edge = edge_map.get(state.phase, "")
    elif state.status.value in ("ready_for_expert", "shipped"):
        active_edge = "ocritic_to_expert"

    diagram = {
        "nodes": {
            "expert": _node_stats("expert", "expert", "Expert"),
            "planner": _node_stats("planner", "planner", "Planner"),
            "plan_critic": _node_stats("plan_critic", "critic", "Plan Critic"),
            "actor": _node_stats("actor", "actor", "Actor"),
            "output_critic": _node_stats("output_critic", "critic", "Output Critic"),
        },
        "edges": {
            "plan_refine_count": plan_refines,
            "actor_refine_count": actor_refines,
            "replan_count": replans,
            "steer_count": max(0, len(state.guidance_history) - 1),
            "active_edge": active_edge,
        },
    }

    return {
        "run_id": state.run_id,
        "status": state.status.value,
        "phase": state.phase.value,
        "max_duration_ms": max_dur,
        "total_duration_ms": total_active_ms,
        "diagram": diagram,
        "task_progress": _compute_task_progress(state, live),
        "spans": spans,
    }
