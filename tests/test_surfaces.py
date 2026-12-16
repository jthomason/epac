"""Tests for Hermes plugin registration, 3 tools, /epac slash command, CLI, @epac ref, HTML card, and skill."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import yaml

from epac.commands import handle_cli, handle_slash_command, setup_cli
from epac.context_ref import EPACContextReferenceProvider
from epac.engine import EPACEngine
from epac.plugin import register
from epac.runners import RunnerRequest, RunnerResult
from epac.runners.human import HumanRunner
from epac.store import EPACStore
from epac.tools import epac_tools_enabled, make_tool_handlers
from tests.conftest import FakePluginContext


class _QuickRunner:
    def run(self, req: RunnerRequest) -> RunnerResult:
        if req.phase.value == "planning":
            return RunnerResult(status="ok", raw_output={"summary": "Quick plan", "tasks": [{"title": "Step 1"}]})
        if req.phase.value in ("plan_critique", "output_critique"):
            return RunnerResult(status="ok", raw_output={"verdict": "satisfied", "rationale": "Looks good"})
        return RunnerResult(status="ok", raw_output={"summary": "Done"})


def test_plugin_registration_matches_manifest():
    manifest = yaml.safe_load((Path(__file__).resolve().parent.parent / "plugin.yaml").read_text(encoding="utf-8"))
    ctx = FakePluginContext()
    register(ctx)

    assert set(ctx.tools.keys()) == set(manifest["provides_tools"])
    assert set(ctx.hooks.keys()) == set(manifest["provides_hooks"])
    assert "epac" in ctx.commands
    assert "epac" in ctx.cli_commands
    assert "epac" in ctx.skills and ctx.skills["epac"].is_file()
    assert len(ctx.context_refs) == 1 and ctx.context_refs[0].prefix == "epac"
    assert "epac" in ctx.prompt_sections
    assert set(ctx.rpc_methods.keys()) == {"runs", "run", "trace", "action"}


def test_trace_builder_bpmn_spans_and_tool_calls(git_repo: Path, tmp_path: Path):
    from epac.trace import build_run_trace

    store = EPACStore(data_dir=tmp_path / "trace-data")
    runner = _QuickRunner()
    engine = EPACEngine(store=store, runners={"human": HumanRunner(), "agent": runner, "fast": runner, "cli": runner})
    state = engine.start_run("Build widget", workdir=git_repo)
    state = engine.advance(state.run_id)

    # Seed a realistic JSONL tool log for planning pass 1
    logs_dir = store.run_dir(state.run_id) / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "planning_c1_r1.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "tool_use", "name": "read_file", "tool_call_id": "c1", "input": {"path": "app.py"}, "timestamp": 1000}),
                json.dumps({"type": "tool_result", "name": "read_file", "tool_call_id": "c1", "output": "def greet(): ...", "duration_ms": 18, "is_error": False, "timestamp": 1018}),
            ]
        ),
        encoding="utf-8",
    )

    trace = build_run_trace(store, state)
    assert set(trace["diagram"]["nodes"].keys()) == {"expert", "planner", "plan_critic", "actor", "output_critic"}
    assert trace["diagram"]["nodes"]["planner"]["passes"] == 1
    assert trace["diagram"]["nodes"]["output_critic"]["status"] == "ok"
    assert trace["total_duration_ms"] > 0
    assert len(trace["task_progress"]) == 1
    plan_spans = [s for s in trace["spans"] if s["kind"] == "plan"]
    assert len(plan_spans) == 1
    assert "offset_pct" in plan_spans[0] and "width_pct" in plan_spans[0]
    assert len(plan_spans[0]["tool_calls"]) == 1
    assert plan_spans[0]["tool_calls"][0]["name"] == "read_file"
    assert plan_spans[0]["tool_calls"][0]["duration_ms"] == 18
    assert "offset_pct" in plan_spans[0]["tool_calls"][0]


def test_live_tracker_and_rpc_snapshot(tmp_path: Path):
    from epac.live import LiveTracker, read_live_state

    ctx = FakePluginContext()
    run_dir = tmp_path / "run_live"
    tracker = LiveTracker(
        run_dir=run_dir,
        run_id="live01",
        stage="planner",
        performer="google/gemini-4-carbon",
        phase="planning",
        cycle=1,
        round_num=1,
        plugin_ctx=ctx,
    )
    tracker.on_tool_use("read_file", {"path": "README.md"})
    tracker.on_tool_result("read_file", duration_ms=42)
    tracker.on_text_delta("Planning webhook verifier...")
    tracker.finish("Planner finished")

    snap = read_live_state(run_dir)
    assert snap["tool_count"] == 1
    assert snap["active"] is False
    assert any("read_file README.md" in e["text"] for e in snap["activity_tail"])
    assert any(ev == "updated" for ev, _ in ctx.emitted)


def test_bundled_skill_frontmatter():
    skill_path = Path(__file__).resolve().parent.parent / "skills" / "epac" / "SKILL.md"
    raw = skill_path.read_text(encoding="utf-8")
    assert raw.startswith("---\n")
    fm_block = raw.split("---\n", 2)[1]
    fm = yaml.safe_load(fm_block)
    assert fm["name"] == "epac"
    assert len(fm["description"]) <= 60
    assert fm["description"].endswith(".")


def test_tools_hidden_inside_worker(monkeypatch):
    monkeypatch.delenv("EPAC_ACTIVE_ROLE", raising=False)
    assert epac_tools_enabled() is True
    monkeypatch.setenv("EPAC_ACTIVE_ROLE", "critic")
    assert epac_tools_enabled() is False


def test_three_tools_and_project_config_and_card(git_repo: Path, tmp_path: Path):
    store = EPACStore(data_dir=tmp_path / "data")
    runner = _QuickRunner()
    engine = EPACEngine(store=store, runners={"human": HumanRunner(), "agent": runner, "fast": runner, "cli": runner})
    ctx = FakePluginContext(cwd=str(git_repo))
    handlers = make_tool_handlers(ctx, store=store, engine=engine)

    # 1. Conversational project roster save -> writes `.epac.yaml`
    res_cfg = json.loads(
        handlers["epac_start"][1](
            {
                "workdir": str(git_repo),
                "planner": "google/gemini-2.5-pro",
                "actor": "google/gemini-2.5-pro",
                "critic": "anthropic/claude-opus-4-6",
                "save_project_only": True,
            }
        )
    )
    assert res_cfg["ok"] is True
    assert (git_repo / ".epac.yaml").is_file()

    # 2. Start run synchronously inheriting `.epac.yaml`
    res_start = json.loads(
        handlers["epac_start"][1](
            {"workdir": str(git_repo), "guidance": "Add health endpoint", "background": False}
        )
    )
    assert res_start["ok"] is True
    assert res_start["status"] == "ready_for_expert"
    run_id = res_start["run_id"]
    assert Path(res_start["card_html_path"]).is_file()

    # 3. Inspect card, list, status, sarif
    card = json.loads(handlers["epac_inspect"][1]({"run_id": run_id, "view": "card"}))
    assert "::preview{file=" in card["preview_directive"]
    listed = json.loads(handlers["epac_inspect"][1]({"view": "list"}))
    assert any(r["run_id"] == run_id for r in listed["runs"])

    # 4. Ship via epac_steer
    shipped = json.loads(handlers["epac_steer"][1]({"run_id": run_id, "action": "ship"}))
    assert shipped["status"] == "shipped"

    # 5. Context reference @epac:latest
    ref = EPACContextReferenceProvider(store=store)
    items = asyncio.run(ref.autocomplete(""))
    assert any(i.text == "latest" for i in items)
    expanded = asyncio.run(ref.expand("latest"))
    assert expanded is not None and run_id in expanded


def test_slash_command_and_cli(git_repo: Path, tmp_path: Path, capsys):
    store = EPACStore(data_dir=tmp_path / "cli-data")
    runner = _QuickRunner()
    engine = EPACEngine(store=store, runners={"human": HumanRunner(), "agent": runner, "fast": runner, "cli": runner})

    out = handle_slash_command(
        "--sync --p opus --a codex --c gemini Add logging",
        store=store,
        engine=engine,
        workdir=str(git_repo),
    )
    assert "Ready For Expert" in out or "EPAC Run" in out

    list_out = handle_slash_command("list", store=store, engine=engine, workdir=str(git_repo))
    assert "Add logging" in list_out

    # Test argparse CLI subcommand tree
    parser = argparse.ArgumentParser()
    setup_cli(parser)
    args = parser.parse_args(["list", "--json"])
    code = handle_cli(args, store=store, engine=engine)
    assert code == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 1
