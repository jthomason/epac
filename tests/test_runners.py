"""Tests for HumanRunner, HermesAgentRunner, FastLlmRunner, and CliAgentRunner."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from epac.config import StageConfig
from epac.models import RunPhase, RunState
from epac.runners import RunnerRequest
from epac.runners.fast_llm import FastLlmRunner
from epac.runners.hermes_agent import HermesAgentRunner
from epac.runners.human import HumanRunner


def _make_req(tmp_path: Path, stage: str = "planner", cfg: StageConfig | None = None, ctx=None) -> RunnerRequest:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    state = RunState(run_id="t1", title="Test", workspace_path=str(ws))
    return RunnerRequest(
        stage=stage,
        phase=RunPhase.PLANNING,
        state=state,
        stage_config=cfg or StageConfig(performer="google/gemini-2.5-pro@high", runner="agent"),
        prompt="Plan this feature",
        run_dir=run_dir,
        staging_path=run_dir / "staging" / "out.json",
        cycle=1,
        round_num=1,
        expected_actions=["submit_plan"],
        human_summary="Write plan",
        plugin_ctx=ctx,
    )


def test_human_runner_parks_without_blocking(tmp_path: Path):
    req = _make_req(tmp_path, cfg=StageConfig(performer="human", runner="human"))
    res = HumanRunner().run(req)
    assert res.status == "awaiting_human"
    assert res.human_wait is not None
    assert Path(res.human_wait.draft_path).is_file()


def test_hermes_agent_runner_argv_env_and_stream_json(monkeypatch, tmp_path: Path):
    cfg = StageConfig(
        performer="openrouter/anthropic/claude-opus-4-6@high",
        runner="agent",
        toolsets=["file", "terminal"],
        session="persistent",
        max_turns=20,
        run_budget_seconds=120,
    )
    req = _make_req(tmp_path, stage="actor", cfg=cfg)
    runner = HermesAgentRunner(hermes_bin="/usr/local/bin/hermes")

    captured: dict = {}

    def fake_run(argv, cwd, env, capture_output, text, timeout):
        captured["argv"] = argv
        captured["env"] = env
        # Simulate worker writing staged artifact + emitting stream-json telemetry
        Path(env["EPAC_STAGING_PATH"]).write_text(json.dumps({"summary": "Implemented"}), encoding="utf-8")
        stream = "\n".join(
            [
                json.dumps({"type": "system", "subtype": "init", "model": "claude-opus-4-6", "session_id": "sess-99"}),
                json.dumps({"type": "text", "text": "done"}),
                json.dumps(
                    {
                        "type": "result",
                        "session_id": "sess-99",
                        "exit_code": 0,
                        "text": "done",
                        "tokens": {"input": 400, "output": 120, "total": 520, "cache_read": 50, "cache_write": 0},
                        "duration_ms": 810,
                    }
                ),
            ]
        )
        return subprocess.CompletedProcess(argv, 0, stdout=stream, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = runner.run(req)

    assert res.status == "ok"
    assert json.loads(res.raw_output)["summary"] == "Implemented"
    assert res.provenance is not None
    assert res.provenance.session_id == "sess-99"
    assert res.provenance.usage.total_tokens == 520
    assert captured["env"]["EPAC_ACTIVE_ROLE"] == "actor"
    assert "--oneshot" in captured["argv"]
    assert "stream-json" in captured["argv"]
    assert "--continue" in captured["argv"]
    assert "--provider" in captured["argv"]
    assert "openrouter" in captured["argv"]
    assert "--reasoning" in captured["argv"]


def test_hermes_agent_accepts_valid_json_on_nonzero_exit_and_cleans_stderr(monkeypatch, tmp_path: Path):
    req = _make_req(tmp_path, stage="actor")
    runner = HermesAgentRunner(hermes_bin="/usr/local/bin/hermes")

    # Case 1: exit_code=1 without staging file, but result.text holds valid JSON -> succeeds!
    def fake_ok_json(argv, cwd, env, capture_output, text, timeout):
        stream = json.dumps(
            {
                "type": "result",
                "session_id": "s1",
                "exit_code": 1,
                "text": json.dumps({"summary": "Built index.html", "checks": []}),
                "tokens": {"total": 100},
            }
        )
        return subprocess.CompletedProcess(argv, 1, stdout=stream, stderr="Session: local-abc\n\nsession_id: local-abc\n")

    monkeypatch.setattr(subprocess, "run", fake_ok_json)
    res1 = runner.run(req)
    assert res1.status == "ok"
    assert json.loads(res1.raw_output)["summary"] == "Built index.html"

    # Case 2: real failure with only Session banner on stderr -> clear human-readable message!
    def fake_real_fail(argv, cwd, env, capture_output, text, timeout):
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="Session: local-abc\n\nsession_id: local-abc\n")

    monkeypatch.setattr(subprocess, "run", fake_real_fail)
    res2 = runner.run(req)
    assert res2.status == "error"
    assert "Session: local-abc" not in res2.error
    assert "Retry" in res2.error


def test_fast_llm_runner_respects_capabilities(tmp_path: Path):
    calls: list[dict] = []

    class FakeLlm:
        def complete_structured(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                parsed={"verdict": "satisfied", "rationale": "clean"},
                text='{"verdict":"satisfied"}',
                provider="anthropic",
                model="claude-haiku-4-5",
                usage=SimpleNamespace(input_tokens=100, output_tokens=50, total_tokens=150),
            )

    class FakeCtx:
        llm = FakeLlm()

        def has_capability(self, cap: str) -> bool:
            return cap == "llm.model_override"  # provider override NOT granted

    cfg = StageConfig(performer="fast:anthropic/claude-haiku-4-5")
    req = _make_req(tmp_path, stage="critic", cfg=cfg, ctx=FakeCtx())
    res = FastLlmRunner().run(req)

    assert res.status == "ok"
    assert res.raw_output["verdict"] == "satisfied"
    assert "model" in calls[0]
    assert "provider" not in calls[0]  # fail-closed on unconsented capability
    assert res.provenance is not None and res.provenance.usage.total_tokens == 150
