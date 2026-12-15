"""Markdown Expert Brief, Refinement Log, SARIF, and themed Hermes Desktop ::preview HTML card."""

from __future__ import annotations

import html
from pathlib import Path

from .config import EPACSettings
from .models import RunState


def render_status_line(state: RunState) -> str:
    settings = EPACSettings(**state.settings)
    roster = (
        f"E={settings.stages.get('expert').display_name} "
        f"P={settings.stages.get('planner').display_name} "
        f"A={settings.stages.get('actor').display_name} "
        f"C={settings.stages.get('critic').display_name}"
    )
    return (
        f"[{state.run_id}] {state.title} | {state.status.value} ({state.phase.value}) | "
        f"cycle {state.cycle} (plan r{state.plan_round}, actor r{state.actor_round}) | {roster}"
    )


def render_expert_brief(state: RunState) -> str:
    """Render the concise Expert Brief + Refinement Log described in README.md."""
    settings = EPACSettings(**state.settings)
    lines: list[str] = [
        f"### EPAC Run `{state.run_id}` | {state.status.value.replace('_', ' ').title()}",
        f"**Task** {state.title}",
        f"**Phase** `{state.phase.value}` (cycle {state.cycle}, plan rounds {state.plan_round}, actor passes {state.actor_round})",
        (
            f"**Seats** Expert `{settings.stages.get('expert').display_name}` | "
            f"Planner `{settings.stages.get('planner').display_name}` | "
            f"Actor `{settings.stages.get('actor').display_name}` | "
            f"Critic `{settings.stages.get('critic').display_name}`"
        ),
    ]

    if state.track == "code" and state.worktree_branch:
        out = state.latest_output
        added = sum(d.lines_added for d in (out.file_deltas if out else []))
        removed = sum(d.lines_removed for d in (out.file_deltas if out else []))
        nfiles = len(out.file_deltas) if out else 0
        lines.append(f"**Branch** `{state.worktree_branch}` ({nfiles} files, +{added} / -{removed})")
    elif state.track == "doc" and state.latest_output and state.latest_output.artifact_path:
        lines.append(f"**Draft** `{state.latest_output.artifact_path}`")

    if state.latest_output and state.latest_output.checks:
        passed = sum(1 for c in state.latest_output.checks if c.passed)
        total = len(state.latest_output.checks)
        lines.append(f"**Checks** {passed}/{total} passed")

    if state.warnings:
        lines.append("")
        for w in state.warnings:
            lines.append(f"> Note: {w}")

    critique = state.latest_output_critique or state.latest_plan_critique
    if critique and critique.guidance_checks:
        lines.append("\n**Guidance Check**")
        for row in critique.guidance_checks:
            lines.append(f"- `[{row.status.upper()}]` {row.criterion}" + (f" — {row.evidence}" if row.evidence else ""))

    if state.refinement_log:
        lines.append("\n**Refinement Log**")
        for ev in state.refinement_log[-10:]:
            lines.append(f"- `[c{ev.cycle} {ev.stage}]` {ev.summary}")

    if critique and critique.suggestions:
        lines.append("\n**Non-blocking Notes**")
        for s in critique.suggestions[:5]:
            loc = f"`{s.location}` " if s.location else ""
            lines.append(f"- {loc}{s.message}")

    if state.human_wait:
        lines.append(f"\n**Next Step ({state.human_wait.stage.title()} Seat)**")
        lines.append(state.human_wait.prompt)

    if state.error:
        lines.append(f"\n**Error** {state.error}")

    tokens = state.total_tokens()
    if tokens["total"] > 0:
        lines.append(
            f"\n*Tokens* total {tokens['total']:,} "
            f"(P {tokens['planner']:,}, A {tokens['actor']:,}, C {tokens['critic']:,})"
        )

    return "\n".join(lines)


def render_refinement_log(state: RunState) -> str:
    if not state.refinement_log:
        return f"No refinement events recorded yet for `{state.run_id}`."
    lines = [f"### EPAC Refinement Log (`{state.run_id}`)"]
    for ev in state.refinement_log:
        perf = f" ({ev.performer})" if ev.performer else ""
        lines.append(f"- `{ev.timestamp}` `[c{ev.cycle} r{ev.round_num} {ev.stage}{perf}]` **{ev.event}** — {ev.summary}")
    return "\n".join(lines)


def render_desktop_card_html(state: RunState, output_path: Path) -> Path:
    """Write a Hermes Desktop ::preview HTML loop board using live theme CSS variables."""
    settings = EPACSettings(**state.settings)
    stages = [
        ("Expert", "expert", settings.stages.get("expert").display_name),
        ("Planner", "planner", settings.stages.get("planner").display_name),
        ("Actor", "actor", settings.stages.get("actor").display_name),
        ("Critic", "critic", settings.stages.get("critic").display_name),
    ]
    phase_stage_map = {
        "planning": "planner",
        "plan_critique": "critic",
        "acting": "actor",
        "output_critique": "critic",
        "expert_review": "expert",
        "expert_question": "expert",
        "escalated": "expert",
    }
    active_key = phase_stage_map.get(state.phase.value, "")

    stage_cards = []
    for label, key, perf in stages:
        cls = "stage active" if key == active_key else "stage"
        stage_cards.append(
            f'<div class="{cls}"><div class="stage-name">{html.escape(label)}</div>'
            f'<div class="stage-perf">{html.escape(perf)}</div></div>'
        )

    log_items = "".join(
        f'<li><span class="tag">c{ev.cycle} {html.escape(ev.stage)}</span> {html.escape(ev.summary)}</li>'
        for ev in state.refinement_log[-8:]
    )

    critique = state.latest_output_critique or state.latest_plan_critique
    check_rows = ""
    if critique and critique.guidance_checks:
        check_rows = "".join(
            f'<li><span class="badge {html.escape(r.status)}">{html.escape(r.status.upper())}</span> '
            f'{html.escape(r.criterion)}</li>'
            for r in critique.guidance_checks
        )

    run_id_esc = html.escape(state.run_id)
    doc = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; }}
  .wrap {{ padding: 12px 4px; color: var(--foreground); }}
  .hdr {{ display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: 10px; }}
  .title {{ font-size: 15px; font-weight: 600; }}
  .meta {{ font-size: 12px; color: var(--muted-foreground); }}
  .stages {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin-bottom: 12px; }}
  .stage {{ border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; background: var(--card); }}
  .stage.active {{ border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }}
  .stage-name {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted-foreground); }}
  .stage-perf {{ font-size: 13px; font-weight: 600; margin-top: 2px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .sec {{ font-size: 12px; font-weight: 600; margin: 10px 0 6px; color: var(--muted-foreground); text-transform: uppercase; }}
  ul {{ list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 4px; font-size: 13px; }}
  .tag {{ font-size: 11px; padding: 1px 6px; border: 1px solid var(--border); border-radius: 4px; color: var(--muted-foreground); margin-right: 6px; }}
  .badge {{ font-size: 10px; font-weight: 700; padding: 1px 5px; border-radius: 4px; margin-right: 6px; }}
  .badge.pass {{ background: rgba(34,197,94,0.18); color: #22c55e; }}
  .badge.fail {{ background: rgba(239,68,68,0.18); color: #ef4444; }}
  .badge.unverified {{ background: rgba(234,179,8,0.18); color: #eab308; }}
  .actions {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }}
  button {{ border: 1px solid var(--border); background: var(--card); color: var(--foreground); border-radius: 6px; padding: 6px 10px; font-size: 12px; cursor: pointer; }}
  button.primary {{ border-color: var(--accent); background: var(--accent); color: #fff; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div class="title">EPAC {run_id_esc} — {html.escape(state.title)}</div>
    <div class="meta">{html.escape(state.status.value)} · {html.escape(state.phase.value)} · cycle {state.cycle}</div>
  </div>
  <div class="stages">{''.join(stage_cards)}</div>
  {f'<div class="sec">Guidance Check</div><ul>{check_rows}</ul>' if check_rows else ''}
  <div class="sec">Refinement Log</div>
  <ul>{log_items}</ul>
  <div class="actions">
    <button class="primary" data-hermes-send="Ship EPAC run {run_id_esc} using epac_steer(run_id='{run_id_esc}', action='ship')">Ship</button>
    <button data-hermes-send="Show full diff for EPAC run {run_id_esc} using epac_inspect(run_id='{run_id_esc}', view='diff')">View Diff</button>
    <button data-hermes-send="Refresh EPAC loop card for run {run_id_esc} using epac_inspect(run_id='{run_id_esc}', view='card')">Refresh</button>
    <button data-hermes-send="Abort EPAC run {run_id_esc} using epac_steer(run_id='{run_id_esc}', action='abort')">Stop</button>
  </div>
</div>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")
    return output_path
