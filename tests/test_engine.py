"""End-to-end state-machine tests covering P<->C, A<->C, REPLAN, stall detection, steering, and all human/LLM seats."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from epac.engine import EPACEngine
from epac.models import RunPhase, RunStatus, StageProvenance, TokenUsage
from epac.runners import RunnerRequest, RunnerResult
from epac.runners.human import HumanRunner
from epac.store import EPACStore


class ScriptedRunner:
    """Deterministic fake LLM runner that returns scripted outputs per (stage, phase, call_index)."""

    def __init__(self, handler: Callable[[RunnerRequest, int], Any]) -> None:
        self._handler = handler
        self.calls: list[RunnerRequest] = []

    def run(self, req: RunnerRequest) -> RunnerResult:
        idx = len(self.calls)
        self.calls.append(req)
        payload = self._handler(req, idx)
        prov = StageProvenance(
            performer_kind="llm",
            stage=req.stage,  # type: ignore[arg-type]
            performer=req.stage_config.display_name,
            runner="agent",
            model=req.stage_config.model or "mock-model",
            usage=TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150),
        )
        return RunnerResult(status="ok", raw_output=payload, provenance=prov)


def _engine_with_script(tmp_path: Path, handler: Callable[[RunnerRequest, int], Any]) -> tuple[EPACEngine, ScriptedRunner]:
    store = EPACStore(data_dir=tmp_path / "epac-data")
    scripted = ScriptedRunner(handler)
    engine = EPACEngine(
        store=store,
        runners={"human": HumanRunner(), "agent": scripted, "fast": scripted, "cli": scripted},
    )
    return engine, scripted


def test_classic_full_loop_with_plan_refinement_actor_refinement_steer_and_ship(git_repo: Path, tmp_path: Path):
    """Verifies P<->C (2 rounds), A<->C (2 passes), Expert Brief, Guidance v2 steer -> cycle 2, and worktree merge."""
    counts = {"plan": 0, "plan_c": 0, "actor": 0, "out_c": 0}

    def script(req: RunnerRequest, _idx: int) -> Any:
        ws = Path(req.state.workspace_path)
        if req.phase == RunPhase.PLANNING:
            counts["plan"] += 1
            return {
                "summary": f"Plan v{counts['plan']}",
                "definition_of_done": ["Return greeting with name"],
                "tasks": [{"title": "Update app.py", "files": ["app.py"]}],
            }
        if req.phase == RunPhase.PLAN_CRITIQUE:
            counts["plan_c"] += 1
            if counts["plan_c"] == 1:
                return {
                    "verdict": "refine",
                    "rationale": "Missing edge case for empty name",
                    "findings": [{"severity": "must_fix", "category": "plan", "message": "Handle empty name"}],
                    "feedback": "Add empty-name check to task 1",
                }
            return {"verdict": "satisfied", "rationale": "Plan is solid"}
        if req.phase == RunPhase.ACTING:
            counts["actor"] += 1
            if counts["actor"] == 1:
                (ws / "app.py").write_text("def greet(name):\n    return f'hello {name}'\n", encoding="utf-8")
                return {"summary": "Pass 1: added name param"}
            if counts["actor"] == 2:
                (ws / "app.py").write_text("def greet(name='world'):\n    return f'hello {name or \"world\"}'\n", encoding="utf-8")
                return {"summary": "Pass 2: handled empty name"}
            (ws / "app.py").write_text("def greet(name='world'):\n    return f'hi {name or \"world\"}!'\n", encoding="utf-8")
            return {"summary": "Cycle 2: updated tone to hi!"}
        if req.phase == RunPhase.OUTPUT_CRITIQUE:
            counts["out_c"] += 1
            if counts["out_c"] == 1:
                return {
                    "verdict": "refine",
                    "rationale": "Empty name not handled",
                    "findings": [{"severity": "must_fix", "category": "correctness", "location": "app.py:1", "message": "Empty name crashes"}],
                    "feedback": "Default empty name to world",
                }
            return {
                "verdict": "satisfied",
                "rationale": "All guidance checks pass",
                "guidance_checks": [{"criterion": "Greets cleanly", "status": "pass", "evidence": "app.py:1"}],
            }
        raise AssertionError(f"Unexpected phase {req.phase}")

    engine, _ = _engine_with_script(tmp_path, script)
    state = engine.start_run(
        "Update greet() to accept a name and handle empty input cleanly",
        workdir=git_repo,
        overrides={"stages": {"planner": "opus", "actor": "codex", "critic": "gemini"}},
    )
    state = engine.advance(state.run_id)

    assert state.status == RunStatus.READY_FOR_EXPERT
    assert state.phase == RunPhase.EXPERT_REVIEW
    assert counts == {"plan": 2, "plan_c": 2, "actor": 2, "out_c": 2}
    assert state.latest_output is not None and "app.py" in {d.path for d in state.latest_output.file_deltas}
    # Main repo still untouched before ship
    assert "def greet():" in (git_repo / "app.py").read_text(encoding="utf-8")

    # Expert steers with natural Guidance v2 -> triggers Cycle 2!
    state = engine.steer(state.run_id, "Change greeting to say 'hi' with an exclamation mark", background=False)
    assert state.status == RunStatus.READY_FOR_EXPERT
    assert state.cycle == 2
    assert len(state.guidance_history) == 2

    # Expert ships -> merges worktree branch cleanly into main
    state = engine.ship_run(state.run_id, mode="merge")
    assert state.status == RunStatus.SHIPPED
    assert "hi " in (git_repo / "app.py").read_text(encoding="utf-8")


def test_critic_replan_and_stall_detection(git_repo: Path, tmp_path: Path):
    """When the exact same MUST_FIX repeats on consecutive Actor passes, EPAC auto-triggers REPLAN."""
    plan_calls = 0
    out_c_calls = 0

    def script(req: RunnerRequest, _idx: int) -> Any:
        nonlocal plan_calls, out_c_calls
        if req.phase == RunPhase.PLANNING:
            plan_calls += 1
            return {"summary": f"Plan #{plan_calls}", "tasks": [{"title": "Do work"}]}
        if req.phase == RunPhase.PLAN_CRITIQUE:
            return {"verdict": "satisfied", "rationale": "ok"}
        if req.phase == RunPhase.ACTING:
            (Path(req.state.workspace_path) / "app.py").write_text(f"# plan {plan_calls}\n", encoding="utf-8")
            return {"summary": "coded"}
        if req.phase == RunPhase.OUTPUT_CRITIQUE:
            out_c_calls += 1
            if out_c_calls in (1, 2):
                # Identical MUST_FIX twice -> must trigger automatic stall-to-replan!
                return {
                    "verdict": "refine",
                    "rationale": "Still broken",
                    "findings": [
                        {
                            "severity": "must_fix",
                            "category": "correctness",
                            "location": "app.py:1",
                            "message": "Architecture lacks async pool",
                        }
                    ],
                }
            return {"verdict": "satisfied", "rationale": "Replan fixed root cause"}
        raise AssertionError(req.phase)

    engine, _ = _engine_with_script(tmp_path, script)
    state = engine.start_run("Build async client", workdir=git_repo)
    state = engine.advance(state.run_id)

    assert state.status == RunStatus.READY_FOR_EXPERT
    assert plan_calls == 2
    assert state.replan_count == 1
    assert any(ev.event == "replan_triggered" for ev in state.refinement_log)


def test_critic_ask_expert_question_and_resume(git_repo: Path, tmp_path: Path):
    asked = False

    def script(req: RunnerRequest, _idx: int) -> Any:
        nonlocal asked
        if req.phase == RunPhase.PLANNING:
            return {"summary": "Plan", "tasks": [{"title": "Step 1"}]}
        if req.phase == RunPhase.PLAN_CRITIQUE:
            if not asked:
                asked = True
                return {"verdict": "ask_expert", "expert_question": "Should Redis errors fail open or closed?"}
            return {"verdict": "satisfied", "rationale": "Clear now"}
        if req.phase == RunPhase.ACTING:
            return {"summary": "Done"}
        if req.phase == RunPhase.OUTPUT_CRITIQUE:
            return {"verdict": "satisfied", "rationale": "Good"}
        raise AssertionError(req.phase)

    engine, _ = _engine_with_script(tmp_path, script)
    state = engine.start_run("Add Redis cache", workdir=git_repo)
    state = engine.advance(state.run_id)
    assert state.phase == RunPhase.EXPERT_QUESTION
    assert state.status == RunStatus.AWAITING_HUMAN

    state = engine.respond(state.run_id, action="answer", text="Fail open with a warning log", background=False)
    assert state.status == RunStatus.READY_FOR_EXPERT
    assert any("Fail open" in g.text for g in state.guidance_history)


def test_human_seats_planner_actor_critic_zero_json(git_repo: Path, tmp_path: Path):
    # 1. Human Planner (Architect mode)
    def ok_script(req: RunnerRequest, _idx: int) -> Any:
        if req.phase == RunPhase.PLAN_CRITIQUE:
            return {"verdict": "satisfied", "rationale": "Clean human plan"}
        if req.phase == RunPhase.ACTING:
            return {"summary": "Implemented"}
        if req.phase == RunPhase.OUTPUT_CRITIQUE:
            return {"verdict": "satisfied", "rationale": "Passed"}
        return {"summary": "Plan", "tasks": [{"title": "Do it"}]}

    engine, _ = _engine_with_script(tmp_path, ok_script)
    s1 = engine.start_run("Refactor auth", workdir=git_repo, preset="architect")
    s1 = engine.advance(s1.run_id)
    assert s1.status == RunStatus.AWAITING_HUMAN and s1.human_wait.stage == "planner"
    s1 = engine.respond(s1.run_id, text="# Auth Plan\n- Split token verifier\n- Add expiry tests", background=False)
    assert s1.status == RunStatus.READY_FOR_EXPERT
    assert len(s1.latest_plan.tasks) == 2

    # 2. Human Actor (Pair mode: human edits real worktree, says done, AI Critic reviews)
    s2 = engine.start_run("Add helper", workdir=git_repo, preset="pair")
    s2 = engine.advance(s2.run_id)
    assert s2.status == RunStatus.AWAITING_HUMAN and s2.human_wait.stage == "actor"
    (Path(s2.workspace_path) / "helper.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
    s2 = engine.respond(s2.run_id, action="done", text="Added helper.py", background=False)
    assert s2.status == RunStatus.READY_FOR_EXPERT
    assert "helper.py" in {d.path for d in s2.latest_output.file_deltas}

    # 3. Human Critic (Reviewer mode: human rejects in plain English, Actor retries, human passes)
    s3 = engine.start_run("Write docs", workdir=git_repo, preset="reviewer")
    s3 = engine.advance(s3.run_id)
    assert s3.phase == RunPhase.PLAN_CRITIQUE and s3.human_wait.stage == "critic"
    s3 = engine.respond(s3.run_id, text="pass", background=False)
    assert s3.phase == RunPhase.OUTPUT_CRITIQUE and s3.human_wait.stage == "critic"
    s3 = engine.respond(s3.run_id, text="fail, missing timeout handling", background=False)
    assert s3.phase == RunPhase.OUTPUT_CRITIQUE and s3.actor_round == 2
    s3 = engine.respond(s3.run_id, text="lgtm", background=False)
    assert s3.status == RunStatus.READY_FOR_EXPERT


def test_autonomous_llm_expert_and_schema_repair_and_doc_track(tmp_path: Path):
    non_git = tmp_path / "docs_work"
    non_git.mkdir()
    bad_once = False

    def script(req: RunnerRequest, _idx: int) -> Any:
        nonlocal bad_once
        if req.phase == RunPhase.PLANNING:
            if not bad_once:
                bad_once = True
                return "not valid json at all!"  # triggers bounded 1-shot schema repair!
            return {"summary": "Contract audit plan", "tasks": [{"title": "Check liability & SLA"}]}
        if req.phase == RunPhase.PLAN_CRITIQUE:
            return {"verdict": "satisfied", "rationale": "Solid checklist"}
        if req.phase == RunPhase.ACTING:
            return {"summary": "Drafted MSA redlines", "document_markdown": "# MSA Review\n- Cap liability at 12m fees.\n"}
        if req.phase == RunPhase.OUTPUT_CRITIQUE:
            return {"verdict": "satisfied", "rationale": "Thorough review"}
        if req.phase == RunPhase.EXPERT_REVIEW:
            return {"action": "ship", "guidance": "Meets all policy bars."}
        raise AssertionError(req.phase)

    engine, _ = _engine_with_script(tmp_path, script)
    state = engine.start_run("Review vendor MSA", workdir=non_git, preset="autonomous")
    state = engine.advance(state.run_id)
    assert state.track == "doc"
    assert state.status == RunStatus.SHIPPED
    assert state.latest_output and Path(state.latest_output.artifact_path).is_file()


def test_live_swap_midflight_steer_and_background_execution(git_repo: Path, tmp_path: Path):
    def script(req: RunnerRequest, _idx: int) -> Any:
        if req.phase == RunPhase.PLANNING:
            return {"summary": "Plan", "tasks": [{"title": "Work"}]}
        if req.phase == RunPhase.PLAN_CRITIQUE:
            return {"verdict": "satisfied", "rationale": "ok"}
        if req.phase == RunPhase.ACTING:
            return {"summary": "done"}
        if req.phase == RunPhase.OUTPUT_CRITIQUE:
            return {"verdict": "satisfied", "rationale": "ok"}
        return {}

    engine, _ = _engine_with_script(tmp_path, script)
    state = engine.start_run("Background task", workdir=git_repo)
    engine.steer(state.run_id, "Keep footprint minimal")
    engine.swap_stage(state.run_id, "critic", "anthropic/claude-opus-4-6")

    started = engine.start_background(state.run_id)
    assert started is True
    for _ in range(50):
        cur = engine.store.load_run(state.run_id)
        if cur and cur.status == RunStatus.READY_FOR_EXPERT:
            break
        time.sleep(0.05)

    final = engine.store.load_run(state.run_id)
    assert final is not None
    assert final.status == RunStatus.READY_FOR_EXPERT
    assert any("Keep footprint minimal" in g.text for g in final.guidance_history)
    assert any(ev.event == "stage_swapped" for ev in final.refinement_log)


def test_retry_failed_run_resumes_from_failed_stage(git_repo: Path, tmp_path: Path):
    actor_attempts = 0
    plan_attempts = 0

    class FlakyActorRunner:
        def run(self, req: RunnerRequest) -> RunnerResult:
            nonlocal actor_attempts, plan_attempts
            if req.phase == RunPhase.PLANNING:
                plan_attempts += 1
                return RunnerResult(status="ok", raw_output={"summary": "Plan", "tasks": [{"title": "Build"}]})
            if req.phase == RunPhase.PLAN_CRITIQUE:
                return RunnerResult(status="ok", raw_output={"verdict": "satisfied", "rationale": "ok"})
            if req.phase == RunPhase.ACTING:
                actor_attempts += 1
                if actor_attempts == 1:
                    return RunnerResult(status="error", error="Transient provider drop")
                return RunnerResult(status="ok", raw_output={"summary": "Succeeded on retry"})
            if req.phase == RunPhase.OUTPUT_CRITIQUE:
                return RunnerResult(status="ok", raw_output={"verdict": "satisfied", "rationale": "clean"})
            return RunnerResult(status="ok", raw_output={})

    store = EPACStore(data_dir=tmp_path / "retry-data")
    flaky = FlakyActorRunner()
    engine = EPACEngine(store=store, runners={"human": HumanRunner(), "agent": flaky, "fast": flaky, "cli": flaky})

    state = engine.start_run("Build game", workdir=git_repo)
    state = engine.advance(state.run_id)
    assert state.status == RunStatus.FAILED
    assert state.failed_phase == "acting"
    assert plan_attempts == 1

    # Retry resumes straight at ACTING without re-running Planner!
    resumed = engine.retry_run(state.run_id, auto_advance=True, background=False)
    assert resumed.status == RunStatus.READY_FOR_EXPERT
    assert plan_attempts == 1
    assert actor_attempts == 2
