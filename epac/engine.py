"""Full EPAC loop engine (Planner <-> Critic, Actor <-> Critic, REPLAN, Expert steering)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .config import EPACSettings, resolve_settings
from .models import (
    ActorOutput,
    CriticVerdict,
    CritiqueArtifact,
    GuidanceVersion,
    HumanWait,
    RefinementEvent,
    RunPhase,
    RunState,
    RunStatus,
    StageProvenance,
)
from .prompts import (
    build_actor_prompt,
    build_expert_prompt,
    build_output_critic_prompt,
    build_plan_critic_prompt,
    build_planner_prompt,
    critique_from_plain_text,
    extract_json_object,
    normalize_actor_output,
    normalize_critique,
    normalize_plan,
    plan_from_markdown,
)
from .runners import RunnerRequest, RunnerResult, StageRunner, build_default_runners
from .scanners import run_scanners, run_test_commands
from .store import EPACStore
from .workspace import (
    prepare_workspace,
    remove_worktree,
    ship_worktree,
    snapshot_code_changes,
    snapshot_doc_iteration,
)

# Active background threads keyed by run_id
_ACTIVE_THREADS: dict[str, threading.Thread] = {}
_THREAD_LOCK = threading.Lock()


def _make_title(guidance: str) -> str:
    first = guidance.strip().splitlines()[0] if guidance.strip() else "EPAC Run"
    return first[:72].strip()


class EPACEngine:
    """Deterministic, resumable EPAC loop coordinator backed by EPACStore."""

    def __init__(
        self,
        store: EPACStore | None = None,
        runners: dict[str, StageRunner] | None = None,
        plugin_ctx: Any = None,
        on_event: Callable[[RunState, RefinementEvent], None] | None = None,
    ) -> None:
        self.store = store or EPACStore()
        self.runners = runners or build_default_runners()
        self.plugin_ctx = plugin_ctx
        self.on_event = on_event

    # ── Lifecycle entry points ───────────────────────────────────────────────

    def start_run(
        self,
        guidance: str,
        *,
        workdir: str | Path = ".",
        title: str = "",
        global_settings: dict[str, Any] | None = None,
        preset: str | None = None,
        overrides: dict[str, Any] | None = None,
        attachments: list[str] | None = None,
        initial_plan_path: str | None = None,
        origin_session_key: str = "",
        origin_surface: str = "",
        author: str = "expert",
        source: str = "chat",
    ) -> RunState:
        settings = resolve_settings(
            workdir=workdir,
            global_settings=global_settings,
            preset=preset,
            overrides=overrides,
        )
        run_title = title.strip() or _make_title(guidance)
        state = RunState(
            title=run_title,
            status=RunStatus.PENDING,
            phase=RunPhase.PLANNING,
            settings=settings.model_dump(mode="json"),
            guidance_history=[
                GuidanceVersion(
                    version=1,
                    text=guidance.strip(),
                    author=author,
                    source=source,
                    attachments=list(attachments or []),
                )
            ],
            origin_session_key=origin_session_key,
            origin_surface=origin_surface,
            warnings=settings.diversity_warnings(),
        )

        run_dir = self.store.run_dir(state.run_id)
        ws = prepare_workspace(
            workdir=workdir,
            run_id=state.run_id,
            title=run_title,
            run_dir=run_dir,
            requested_track=settings.track,
            use_worktree=settings.worktree,
        )
        state.track = ws.track  # type: ignore[assignment]
        state.source_workdir = ws.source_workdir
        state.workspace_path = ws.workspace_path
        state.is_worktree = ws.is_worktree
        state.worktree_branch = ws.worktree_branch
        state.base_commit = ws.base_commit

        self._record(
            state,
            stage="expert",
            event="guidance_submitted",
            summary=f"Started EPAC run ({state.track} track) with Guidance v1.",
            performer=settings.stages.get("expert").display_name,
        )

        # Support Architect mode pointing directly at an existing Markdown plan file
        if initial_plan_path:
            plan_text = Path(initial_plan_path).expanduser().read_text(encoding="utf-8")
            plan = plan_from_markdown(plan_text, cycle=1, plan_round=1, guidance_version=1)
            plan.provenance = StageProvenance(
                performer_kind="human",
                stage="planner",
                performer="human",
                runner="human",
            )
            state.plans.append(plan)
            state.plan_round = 1
            state.phase = RunPhase.PLAN_CRITIQUE
            self.store.save_artifact(state.run_id, "planner", "plan", plan.id, plan.model_dump(mode="json"))
            self._record(
                state,
                stage="planner",
                event="plan_loaded",
                summary=f"Loaded human plan from {initial_plan_path} ({len(plan.tasks)} tasks).",
                performer="human",
                artifact_id=plan.id,
            )

        return self.store.save_run(state)

    def step(self, run_id: str) -> RunState:
        """Execute exactly one stage transition and persist state."""
        state = self._require_run(run_id)
        if state.status in (RunStatus.SHIPPED, RunStatus.ABORTED, RunStatus.FAILED):
            return state

        # Fold any queued mid-flight steering into a new GuidanceVersion at stage boundaries
        self._absorb_pending_steer(state)

        state.status = RunStatus.RUNNING
        state.human_wait = None
        self.store.save_run(state)

        phase = state.phase
        if phase == RunPhase.PLANNING:
            state = self._run_planner(state)
        elif phase == RunPhase.PLAN_CRITIQUE:
            state = self._run_plan_critique(state)
        elif phase == RunPhase.ACTING:
            state = self._run_actor(state)
        elif phase == RunPhase.OUTPUT_CRITIQUE:
            state = self._run_output_critique(state)
        elif phase in (RunPhase.EXPERT_REVIEW, RunPhase.EXPERT_QUESTION, RunPhase.ESCALATED):
            state = self._run_expert_gate(state)
        else:
            state.status = RunStatus.FAILED
            state.phase = RunPhase.FAILED
            state.error = f"Unhandled phase: {phase}"

        return self.store.save_run(state)

    def advance(self, run_id: str, max_steps: int = 40) -> RunState:
        """Advance through consecutive automated stages until a human seat or terminal state."""
        state = self._require_run(run_id)
        for _ in range(max_steps):
            if state.status in (
                RunStatus.AWAITING_HUMAN,
                RunStatus.READY_FOR_EXPERT,
                RunStatus.SHIPPED,
                RunStatus.ABORTED,
                RunStatus.FAILED,
            ):
                break
            state = self.step(run_id)
        return state

    def start_background(
        self,
        run_id: str,
        *,
        on_complete: Callable[[RunState], None] | None = None,
    ) -> bool:
        """Run `advance(run_id)` asynchronously on a background thread and notify when parked or done."""
        with _THREAD_LOCK:
            existing = _ACTIVE_THREADS.get(run_id)
            if existing is not None and existing.is_alive():
                return False

            def _worker() -> None:
                try:
                    final_state = self.advance(run_id)
                    if on_complete is not None:
                        on_complete(final_state)
                    self._notify_origin(final_state)
                finally:
                    with _THREAD_LOCK:
                        _ACTIVE_THREADS.pop(run_id, None)

            thread = threading.Thread(target=_worker, name=f"epac-run-{run_id}", daemon=True)
            _ACTIVE_THREADS[run_id] = thread
            thread.start()
            return True

    def is_running_background(self, run_id: str) -> bool:
        with _THREAD_LOCK:
            t = _ACTIVE_THREADS.get(run_id)
            return t is not None and t.is_alive()

    # ── Human interaction, steering, seat swapping, shipping ─────────────────

    def respond(
        self,
        run_id: str,
        *,
        action: str = "",
        text: str = "",
        file_path: str = "",
        auto_advance: bool = True,
        background: bool = False,
        ship_mode: str = "merge",
    ) -> RunState:
        """Accept natural-language/Markdown/workspace input for whichever human seat is active."""
        state = self._require_run(run_id)
        act = action.strip().lower()
        content = text.strip()
        if file_path and not content:
            content = Path(file_path).expanduser().read_text(encoding="utf-8").strip()

        if act in ("abort", "stop", "cancel"):
            return self.abort_run(run_id, reason=content or "Aborted by user")

        phase = state.phase
        settings = self._settings(state)

        # 1. Human Planner
        if phase == RunPhase.PLANNING:
            plan_text = content
            if not plan_text and state.human_wait and state.human_wait.draft_path:
                p = Path(state.human_wait.draft_path)
                if p.is_file():
                    plan_text = p.read_text(encoding="utf-8").strip()
            if not plan_text:
                raise ValueError("Provide plan text or a Markdown file path for the human Planner seat.")
            state.plan_round += 1
            plan = plan_from_markdown(
                plan_text,
                cycle=state.cycle,
                plan_round=state.plan_round,
                guidance_version=len(state.guidance_history),
            )
            plan.provenance = StageProvenance(
                performer_kind="human", stage="planner", performer="human", runner="human"
            )
            state.plans.append(plan)
            state.human_wait = None
            state.status = RunStatus.RUNNING
            state.phase = RunPhase.PLAN_CRITIQUE
            self.store.save_artifact(
                state.run_id, "planner", "plan", plan.id, plan.model_dump(mode="json"),
                cycle=state.cycle, round_num=state.plan_round,
            )
            self._record(
                state,
                stage="planner",
                event="human_plan_submitted",
                summary=f"Human Planner submitted plan ({len(plan.tasks)} tasks).",
                performer="human",
                artifact_id=plan.id,
            )

        # 2. Human Actor
        elif phase == RunPhase.ACTING:
            state.actor_round += 1
            output = ActorOutput(
                cycle=state.cycle,
                actor_round=state.actor_round,
                plan_id=state.latest_plan.id if state.latest_plan else "",
                summary=content or f"Human Actor completed pass {state.actor_round}",
                notes=content,
                provenance=StageProvenance(
                    performer_kind="human", stage="actor", performer="human", runner="human"
                ),
            )
            self._finalize_actor_output(state, settings, output, inline_doc=content if (state.track == "doc" and content and act != "done") else None)
            state.human_wait = None
            state.status = RunStatus.RUNNING
            state.phase = RunPhase.OUTPUT_CRITIQUE

        # 3. Human Critic (plan or output)
        elif phase in (RunPhase.PLAN_CRITIQUE, RunPhase.OUTPUT_CRITIQUE):
            target = "plan" if phase == RunPhase.PLAN_CRITIQUE else "output"
            target_art = state.latest_plan if target == "plan" else state.latest_output
            round_num = state.plan_round if target == "plan" else state.actor_round
            raw_text = content or (act if act else "pass")
            if act in ("approve", "pass", "satisfied", "lgtm") and not content:
                raw_text = "pass"
            elif act in ("replan", "refine", "fail", "reject") and content:
                raw_text = f"{act}: {content}"
            critique = critique_from_plain_text(
                raw_text,
                target=target,
                cycle=state.cycle,
                round_num=round_num,
                target_artifact_id=target_art.id if target_art else "",
            )
            critique.provenance = StageProvenance(
                performer_kind="human", stage="critic", performer="human", runner="human"
            )
            state.human_wait = None
            state.status = RunStatus.RUNNING
            self._apply_critique_transition(state, settings, critique)

        # 4. Human Expert (Review / Question / Escalation)
        elif phase in (RunPhase.EXPERT_REVIEW, RunPhase.EXPERT_QUESTION, RunPhase.ESCALATED):
            if act in ("ship", "approve", "accept", "merge"):
                return self.ship_run(run_id, mode=ship_mode, notes=content)

            if phase == RunPhase.EXPERT_QUESTION:
                answer = content or act
                if not answer:
                    raise ValueError("Provide an answer for the Critic's question.")
                self._append_guidance(state, f"[Answer to Critic question] {answer}", source="expert_answer")
                state.human_wait = None
                state.status = RunStatus.RUNNING
                last_c = state.latest_critique
                state.phase = RunPhase.PLANNING if (last_c and last_c.target == "plan") else RunPhase.ACTING

            elif phase == RunPhase.ESCALATED and act in ("extend", "continue"):
                settings.actor_max_rounds += 2
                settings.plan_max_rounds += 1
                state.settings = settings.model_dump(mode="json")
                if content:
                    self._append_guidance(state, content, source="steer")
                state.human_wait = None
                state.status = RunStatus.RUNNING
                state.phase = RunPhase.ACTING if state.latest_plan else RunPhase.PLANNING
                self._record(state, stage="expert", event="escalation_extended", summary="Expert extended loop caps and resumed.", performer="human")

            else:
                # Default natural response at Expert review/escalation = new Guidance v(n+1) -> next EPAC cycle!
                guidance_text = content or act
                if not guidance_text:
                    raise ValueError("Provide guidance to steer the next pass, or use action='ship' / 'abort'.")
                self._start_next_cycle(state, guidance_text, source="steer", performer="human")

        else:
            raise ValueError(f"Run {run_id} is in phase '{phase.value}' and not awaiting a human response.")

        self.store.save_run(state)
        if auto_advance and state.status == RunStatus.RUNNING:
            if background:
                self.start_background(run_id)
                return self._require_run(run_id)
            return self.advance(run_id)
        return state

    def steer(
        self,
        run_id: str,
        guidance: str,
        *,
        auto_advance: bool = True,
        background: bool = False,
    ) -> RunState:
        """Inject natural Expert guidance either mid-flight (queued) or immediately if parked."""
        state = self._require_run(run_id)
        msg = guidance.strip()
        if not msg:
            raise ValueError("Guidance text cannot be empty.")

        if state.status in (RunStatus.READY_FOR_EXPERT, RunStatus.AWAITING_HUMAN) and state.phase in (
            RunPhase.EXPERT_REVIEW,
            RunPhase.EXPERT_QUESTION,
            RunPhase.ESCALATED,
        ):
            return self.respond(
                run_id,
                action="steer",
                text=msg,
                auto_advance=auto_advance,
                background=background,
            )

        state.pending_steer.append(msg)
        self._record(
            state,
            stage="expert",
            event="midflight_steer_queued",
            summary=f"Queued mid-flight steering: {msg[:100]}",
            performer="human",
        )
        return self.store.save_run(state)

    def swap_stage(self, run_id: str, stage: str, performer: str) -> RunState:
        """Swap any seat (`expert|planner|actor|critic`) between `human` and any LLM mid-run."""
        state = self._require_run(run_id)
        settings = self._settings(state)
        old_name = settings.stages.get(stage).display_name
        settings.stages = settings.stages.with_stage(stage, performer)
        new_name = settings.stages.get(stage).display_name
        state.settings = settings.model_dump(mode="json")
        state.warnings = settings.diversity_warnings()
        self._record(
            state,
            stage=stage.lower(),
            event="stage_swapped",
            summary=f"Swapped {stage} seat: {old_name} -> {new_name}.",
            performer=new_name,
        )
        return self.store.save_run(state)

    def ship_run(self, run_id: str, *, mode: str = "merge", notes: str = "") -> RunState:
        state = self._require_run(run_id)
        msg = "Approved and finalized."
        if state.track == "code" and state.is_worktree:
            ok, msg = ship_worktree(state.source_workdir, state.worktree_branch, mode=mode)
            if not ok:
                state.error = msg
                self._record(state, stage="expert", event="ship_failed", summary=msg, performer="human")
                return self.store.save_run(state)
        elif state.track == "doc" and state.latest_output and state.latest_output.artifact_path:
            msg = f"Final document approved at {state.latest_output.artifact_path}."

        state.status = RunStatus.SHIPPED
        state.phase = RunPhase.SHIPPED
        state.human_wait = None
        summary = f"Shipped run {state.run_id}. {msg}" + (f" Notes: {notes}" if notes else "")
        self._record(state, stage="expert", event="shipped", summary=summary, performer="human")
        return self.store.save_run(state)

    def abort_run(self, run_id: str, *, reason: str = "", cleanup_worktree: bool = False) -> RunState:
        state = self._require_run(run_id)
        state.status = RunStatus.ABORTED
        state.phase = RunPhase.ABORTED
        state.human_wait = None
        if reason:
            state.error = reason
        if cleanup_worktree and state.is_worktree:
            remove_worktree(state.source_workdir, state.workspace_path)
        self._record(
            state,
            stage="expert",
            event="aborted",
            summary=reason or "Run aborted.",
            performer="human",
        )
        return self.store.save_run(state)

    # ── Internal stage executors ─────────────────────────────────────────────

    def _run_planner(self, state: RunState) -> RunState:
        settings = self._settings(state)
        cfg = settings.stages.get("planner")
        next_round = state.plan_round + 1
        staging = self.store.run_dir(state.run_id) / "staging" / f"plan_c{state.cycle}_r{next_round}.json"
        prompt = build_planner_prompt(state, staging_path=str(staging) if cfg.runner == "agent" else "")

        req = RunnerRequest(
            stage="planner",
            phase=RunPhase.PLANNING,
            state=state,
            stage_config=cfg,
            prompt=prompt,
            run_dir=self.store.run_dir(state.run_id),
            staging_path=staging,
            cycle=state.cycle,
            round_num=next_round,
            expected_actions=["submit_plan", "abort"],
            human_summary=f"Write or provide a Markdown plan for: {state.title}",
        )
        res = self._dispatch(cfg.runner, req)
        if res.status == "awaiting_human":
            state.status = RunStatus.AWAITING_HUMAN
            state.human_wait = res.human_wait
            return state
        if res.status == "error":
            return self._fail(state, res.error)

        plan = self._parse_with_repair(
            cfg.runner,
            req,
            res,
            lambda raw: normalize_plan(
                raw,
                cycle=state.cycle,
                plan_round=next_round,
                guidance_version=len(state.guidance_history),
            ),
        )
        if isinstance(plan, str):
            return self._fail(state, plan)

        plan.provenance = res.provenance
        state.plan_round = next_round
        state.plans.append(plan)
        state.phase = RunPhase.PLAN_CRITIQUE
        self.store.save_artifact(
            state.run_id, "planner", "plan", plan.id, plan.model_dump(mode="json"),
            cycle=state.cycle, round_num=next_round,
        )
        self._record(
            state,
            stage="planner",
            event="plan_produced",
            summary=f"Planner ({cfg.display_name}) produced plan pass {next_round} ({len(plan.tasks)} tasks).",
            performer=cfg.display_name,
            artifact_id=plan.id,
        )
        return state

    def _run_plan_critique(self, state: RunState) -> RunState:
        settings = self._settings(state)
        cfg = settings.stages.get("critic")
        plan = state.latest_plan
        if plan is None:
            return self._fail(state, "PLAN_CRITIQUE invoked without a plan.")

        staging = self.store.run_dir(state.run_id) / "staging" / f"plan_critique_c{state.cycle}_r{state.plan_round}.json"
        prompt = build_plan_critic_prompt(state, staging_path=str(staging) if cfg.runner == "agent" else "")

        req = RunnerRequest(
            stage="critic",
            phase=RunPhase.PLAN_CRITIQUE,
            state=state,
            stage_config=cfg,
            prompt=prompt,
            run_dir=self.store.run_dir(state.run_id),
            staging_path=staging,
            cycle=state.cycle,
            round_num=state.plan_round,
            expected_actions=["approve", "feedback", "abort"],
            human_summary=f"Critique plan pass {state.plan_round}: {plan.summary}",
            human_context={"plan": plan.model_dump(mode="json")},
        )
        res = self._dispatch(cfg.runner, req)
        if res.status == "awaiting_human":
            state.status = RunStatus.AWAITING_HUMAN
            state.human_wait = res.human_wait
            return state
        if res.status == "error":
            return self._fail(state, res.error)

        critique = self._parse_with_repair(
            cfg.runner,
            req,
            res,
            lambda raw: normalize_critique(
                raw,
                target="plan",
                cycle=state.cycle,
                round_num=state.plan_round,
                target_artifact_id=plan.id,
            ),
        )
        if isinstance(critique, str):
            return self._fail(state, critique)

        critique.provenance = res.provenance
        self._apply_critique_transition(state, settings, critique)
        return state

    def _run_actor(self, state: RunState) -> RunState:
        settings = self._settings(state)
        cfg = settings.stages.get("actor")
        next_round = state.actor_round + 1
        staging = self.store.run_dir(state.run_id) / "staging" / f"actor_c{state.cycle}_r{next_round}.json"
        doc_target = str(Path(state.workspace_path) / f"iter-{state.cycle}-{next_round}.md") if state.track == "doc" else ""
        prompt = build_actor_prompt(
            state,
            staging_path=str(staging) if cfg.runner == "agent" else "",
            doc_target_path=doc_target,
        )

        req = RunnerRequest(
            stage="actor",
            phase=RunPhase.ACTING,
            state=state,
            stage_config=cfg,
            prompt=prompt,
            run_dir=self.store.run_dir(state.run_id),
            staging_path=staging,
            cycle=state.cycle,
            round_num=next_round,
            expected_actions=["done", "abort"],
            human_summary=(
                f"Make your changes in `{state.workspace_path}` for pass {next_round}, "
                "then run `/epac done` (or reply ready for Critic)."
            ),
        )
        res = self._dispatch(cfg.runner, req)
        if res.status == "awaiting_human":
            state.status = RunStatus.AWAITING_HUMAN
            state.human_wait = res.human_wait
            return state
        if res.status == "error":
            return self._fail(state, res.error)

        parsed = self._parse_with_repair(
            cfg.runner,
            req,
            res,
            lambda raw: normalize_actor_output(
                raw,
                cycle=state.cycle,
                actor_round=next_round,
                plan_id=state.latest_plan.id if state.latest_plan else "",
            ),
        )
        if isinstance(parsed, str):
            return self._fail(state, parsed)

        output, inline_doc = parsed
        output.provenance = res.provenance
        state.actor_round = next_round
        self._finalize_actor_output(state, settings, output, inline_doc=inline_doc)
        state.phase = RunPhase.OUTPUT_CRITIQUE
        return state

    def _run_output_critique(self, state: RunState) -> RunState:
        settings = self._settings(state)
        cfg = settings.stages.get("critic")
        output = state.latest_output
        if output is None:
            return self._fail(state, "OUTPUT_CRITIQUE invoked without Actor output.")

        scanner_findings = []
        if state.track == "code" and settings.scanners:
            changed = [d.path for d in output.file_deltas if d.action != "deleted"]
            scanner_findings = run_scanners(state.workspace_path, settings.scanners, changed_files=changed or None)

        staging = self.store.run_dir(state.run_id) / "staging" / f"output_critique_c{state.cycle}_r{state.actor_round}.json"
        prompt = build_output_critic_prompt(
            state,
            scanner_findings=scanner_findings,
            staging_path=str(staging) if cfg.runner == "agent" else "",
        )

        req = RunnerRequest(
            stage="critic",
            phase=RunPhase.OUTPUT_CRITIQUE,
            state=state,
            stage_config=cfg,
            prompt=prompt,
            run_dir=self.store.run_dir(state.run_id),
            staging_path=staging,
            cycle=state.cycle,
            round_num=state.actor_round,
            expected_actions=["approve", "feedback", "replan", "abort"],
            human_summary=f"Review Actor pass {state.actor_round} ({output.summary}). Reply 'pass' or describe what to fix.",
            human_context={
                "output_summary": output.summary,
                "diff_preview": output.diff_text[:4000],
                "scanner_findings": [f.model_dump(mode="json") for f in scanner_findings],
            },
        )
        res = self._dispatch(cfg.runner, req)
        if res.status == "awaiting_human":
            state.status = RunStatus.AWAITING_HUMAN
            state.human_wait = res.human_wait
            return state
        if res.status == "error":
            return self._fail(state, res.error)

        critique = self._parse_with_repair(
            cfg.runner,
            req,
            res,
            lambda raw: normalize_critique(
                raw,
                target="output",
                cycle=state.cycle,
                round_num=state.actor_round,
                target_artifact_id=output.id,
                extra_findings=scanner_findings,
            ),
        )
        if isinstance(critique, str):
            return self._fail(state, critique)

        critique.provenance = res.provenance
        self._apply_critique_transition(state, settings, critique)
        return state

    def _run_expert_gate(self, state: RunState) -> RunState:
        settings = self._settings(state)
        cfg = settings.stages.get("expert")
        mode = "question" if state.phase == RunPhase.EXPERT_QUESTION else "review"

        if cfg.is_human:
            if state.phase == RunPhase.EXPERT_QUESTION:
                q = state.latest_critique.expert_question if state.latest_critique else "Clarification requested."
                prompt_text = f"Critic needs one quick clarification from Expert: {q}"
                actions = ["answer", "abort"]
                state.status = RunStatus.AWAITING_HUMAN
            elif state.phase == RunPhase.ESCALATED:
                prompt_text = (
                    f"EPAC loop reached cap or stalled at cycle {state.cycle}. "
                    "Choose: extend (more passes), steer (new guidance), ship (accept current output), or abort."
                )
                actions = ["extend", "steer", "ship", "abort"]
                state.status = RunStatus.AWAITING_HUMAN
            else:
                prompt_text = (
                    f"EPAC run {state.run_id} is ready for Expert review. "
                    "Say 'ship' to accept, or give follow-up guidance to run another refinement cycle."
                )
                actions = ["ship", "steer", "abort"]
                state.status = RunStatus.READY_FOR_EXPERT

            state.human_wait = HumanWait(
                stage="expert",
                phase=state.phase,
                prompt=prompt_text,
                expected_actions=actions,
                workspace_path=state.workspace_path,
            )
            return state

        # Autonomous LLM Expert seat
        staging = self.store.run_dir(state.run_id) / "staging" / f"expert_c{state.cycle}_{mode}.json"
        prompt = build_expert_prompt(state, mode=mode, staging_path=str(staging) if cfg.runner == "agent" else "")
        req = RunnerRequest(
            stage="expert",
            phase=state.phase,
            state=state,
            stage_config=cfg,
            prompt=prompt,
            run_dir=self.store.run_dir(state.run_id),
            staging_path=staging,
            cycle=state.cycle,
            round_num=1,
        )
        res = self._dispatch(cfg.runner, req)
        if res.status == "error":
            return self._fail(state, res.error)

        try:
            decision = extract_json_object(res.raw_output)
        except ValueError as exc:
            return self._fail(state, f"LLM Expert returned invalid JSON: {exc}")

        act = str(decision.get("action") or "ship").strip().lower()
        note = str(decision.get("guidance") or decision.get("notes") or "").strip()

        if mode == "question":
            self._append_guidance(state, f"[LLM Expert answer] {note or 'Proceed with best judgment.'}", source="llm_expert")
            last_c = state.latest_critique
            state.phase = RunPhase.PLANNING if (last_c and last_c.target == "plan") else RunPhase.ACTING
            return state

        if act == "abort":
            return self.abort_run(state.run_id, reason=note or "Aborted by LLM Expert")
        if act == "steer" and state.cycle < 3 and note:
            self._start_next_cycle(state, note, source="llm_expert", performer=cfg.display_name)
            return state
        if not state.outputs:
            return self._fail(
                state,
                f"LLM Expert cannot ship run {state.run_id} with zero Actor outputs "
                f"(cycle {state.cycle}, action={act!r}; planning never reached Actor execution).",
            )
        return self.ship_run(state.run_id, mode="branch", notes=note or f"Approved by LLM Expert ({cfg.display_name})")

    # ── Transition helpers ───────────────────────────────────────────────────

    def _finalize_actor_output(
        self,
        state: RunState,
        settings: EPACSettings,
        output: ActorOutput,
        *,
        inline_doc: str | None = None,
    ) -> None:
        if state.track == "code":
            deltas, full_diff, sha = snapshot_code_changes(
                state.workspace_path,
                state.base_commit,
                cycle=state.cycle,
                actor_round=output.actor_round,
                auto_commit=state.is_worktree,
            )
            output.file_deltas = deltas
            output.diff_text = full_diff
            output.git_commit = sha
            if output.provenance and sha:
                output.provenance.git_commit = sha
            if settings.test_commands:
                output.checks.extend(run_test_commands(state.workspace_path, settings.test_commands))
        else:
            prev_path = state.latest_output.artifact_path if state.latest_output else ""
            target, redline = snapshot_doc_iteration(
                state.workspace_path,
                cycle=state.cycle,
                actor_round=output.actor_round,
                content=inline_doc,
                previous_artifact_path=prev_path,
            )
            output.artifact_path = str(target)
            output.diff_text = redline

        state.outputs.append(output)
        self.store.save_artifact(
            state.run_id, "actor", "output", output.id, output.model_dump(mode="json"),
            cycle=state.cycle, round_num=output.actor_round,
        )
        perf = output.provenance.performer if output.provenance else "actor"
        self._record(
            state,
            stage="actor",
            event="output_produced",
            summary=f"Actor ({perf}) finished pass {output.actor_round} ({len(output.file_deltas)} files changed)."
            if state.track == "code"
            else f"Actor ({perf}) produced draft pass {output.actor_round}.",
            performer=perf,
            artifact_id=output.id,
        )

    def _apply_critique_transition(
        self,
        state: RunState,
        settings: EPACSettings,
        critique: CritiqueArtifact,
    ) -> None:
        prior_same_target = (
            state.latest_plan_critique if critique.target == "plan" else state.latest_output_critique
        )
        state.critiques.append(critique)
        self.store.save_artifact(
            state.run_id, "critic", f"{critique.target}_critique", critique.id,
            critique.model_dump(mode="json"), cycle=state.cycle, round_num=critique.round_num,
        )
        perf = critique.provenance.performer if critique.provenance else "critic"

        if critique.verdict == CriticVerdict.ASK_EXPERT:
            self._record(
                state,
                stage="critic",
                event="asked_expert",
                summary=f"Critic ({perf}) asked Expert: {critique.expert_question}",
                performer=perf,
                artifact_id=critique.id,
            )
            state.phase = RunPhase.EXPERT_QUESTION
            return

        if critique.target == "plan":
            if critique.verdict == CriticVerdict.SATISFIED:
                self._record(
                    state,
                    stage="critic",
                    event="plan_satisfied",
                    summary=f"Critic ({perf}) approved plan after {state.plan_round} round(s).",
                    performer=perf,
                    artifact_id=critique.id,
                )
                state.phase = RunPhase.ACTING
                state.actor_round = 0
                return

            if state.plan_round < settings.plan_max_rounds:
                self._record(
                    state,
                    stage="critic",
                    event="plan_refine_requested",
                    summary=f"Critic ({perf}) flagged {len(critique.must_fix)} plan gap(s): {critique.rationale[:140]}",
                    performer=perf,
                    artifact_id=critique.id,
                )
                state.phase = RunPhase.PLANNING
            else:
                self._record(
                    state,
                    stage="critic",
                    event="plan_cap_reached",
                    summary=f"Plan critique reached max rounds ({settings.plan_max_rounds}); escalating to Expert.",
                    performer=perf,
                    artifact_id=critique.id,
                )
                state.phase = RunPhase.ESCALATED
            return

        # Output critique routing
        if critique.verdict == CriticVerdict.SATISFIED:
            self._record(
                state,
                stage="critic",
                event="output_satisfied",
                summary=f"Critic ({perf}) SATISFIED after {state.actor_round} Actor pass(es). Surfacing Expert Brief.",
                performer=perf,
                artifact_id=critique.id,
            )
            state.phase = RunPhase.EXPERT_REVIEW
            return

        # Detect repeated MUST_FIX stall across consecutive output passes in the same cycle
        stalled = False
        if (
            critique.verdict == CriticVerdict.REFINE
            and prior_same_target is not None
            and prior_same_target.cycle == state.cycle
            and prior_same_target.must_fix
            and critique.must_fix
        ):
            prev_fps = {f.fingerprint for f in prior_same_target.must_fix}
            curr_fps = {f.fingerprint for f in critique.must_fix}
            if prev_fps & curr_fps:
                stalled = True

        if critique.verdict == CriticVerdict.REPLAN or stalled:
            reason = "repeated MUST_FIX stall" if stalled else "structural plan flaw"
            if state.replan_count < settings.replan_max_rounds:
                state.replan_count += 1
                state.plan_round = 0
                state.actor_round = 0
                self._record(
                    state,
                    stage="critic",
                    event="replan_triggered",
                    summary=f"Critic ({perf}) triggered REPLAN ({reason}) -> routing back to Planner.",
                    performer=perf,
                    artifact_id=critique.id,
                )
                state.phase = RunPhase.PLANNING
            else:
                self._record(
                    state,
                    stage="critic",
                    event="replan_cap_reached",
                    summary=f"REPLAN cap ({settings.replan_max_rounds}) reached after {reason}; escalating to Expert.",
                    performer=perf,
                    artifact_id=critique.id,
                )
                state.phase = RunPhase.ESCALATED
            return

        # Standard REFINE back to Actor
        if state.actor_round < settings.actor_max_rounds:
            self._record(
                state,
                stage="critic",
                event="actor_refine_requested",
                summary=f"Critic ({perf}) requested Actor revision ({len(critique.must_fix)} MUST_FIX): {critique.rationale[:140]}",
                performer=perf,
                artifact_id=critique.id,
            )
            state.phase = RunPhase.ACTING
        else:
            self._record(
                state,
                stage="critic",
                event="actor_cap_reached",
                summary=f"Actor-Critic reached max passes ({settings.actor_max_rounds}); escalating to Expert.",
                performer=perf,
                artifact_id=critique.id,
            )
            state.phase = RunPhase.ESCALATED

    # ── Utility helpers ──────────────────────────────────────────────────────

    def _dispatch(self, runner_name: str, req: RunnerRequest) -> RunnerResult:
        req.plugin_ctx = self.plugin_ctx
        runner = self.runners.get(runner_name)
        if runner is None:
            return RunnerResult(status="error", error=f"No runner registered for '{runner_name}'.")
        return runner.run(req)

    def _parse_with_repair(
        self,
        runner_name: str,
        req: RunnerRequest,
        res: RunnerResult,
        parser: Callable[[Any], Any],
    ) -> Any:
        try:
            return parser(res.raw_output)
        except Exception as first_exc:
            if runner_name == "human":
                return f"Failed to parse {req.stage} output: {first_exc}"
            # Bounded 1-shot schema repair retry
            repair_req = RunnerRequest(
                stage=req.stage,
                phase=req.phase,
                state=req.state,
                stage_config=req.stage_config,
                prompt=(
                    f"Your previous {req.stage} response could not be parsed as valid JSON ({first_exc}).\n"
                    f"Previous response excerpt:\n{str(res.raw_output)[:1000]}\n\n"
                    "Return ONLY a single valid JSON object matching the schema requested previously."
                ),
                run_dir=req.run_dir,
                staging_path=req.staging_path,
                cycle=req.cycle,
                round_num=req.round_num,
                plugin_ctx=self.plugin_ctx,
            )
            retry_res = self._dispatch(runner_name, repair_req)
            if retry_res.status != "ok":
                return f"Stage {req.stage} schema repair failed: {retry_res.error or first_exc}"
            try:
                return parser(retry_res.raw_output)
            except Exception as second_exc:
                return f"Stage {req.stage} returned invalid JSON after repair retry: {second_exc}"

    def _absorb_pending_steer(self, state: RunState) -> None:
        if not state.pending_steer:
            return
        combined = "\n".join(state.pending_steer)
        state.pending_steer.clear()
        self._append_guidance(state, combined, source="steer")

    def _append_guidance(self, state: RunState, text: str, *, source: str) -> GuidanceVersion:
        g = GuidanceVersion(
            version=len(state.guidance_history) + 1,
            text=text.strip(),
            source=source,
        )
        state.guidance_history.append(g)
        self._record(
            state,
            stage="expert",
            event="guidance_added",
            summary=f"Recorded Guidance v{g.version}: {g.text[:100]}",
            performer="expert",
        )
        return g

    def _start_next_cycle(self, state: RunState, guidance_text: str, *, source: str, performer: str) -> None:
        self._append_guidance(state, guidance_text, source=source)
        state.cycle += 1
        state.plan_round = 0
        state.actor_round = 0
        state.replan_count = 0
        state.human_wait = None
        state.status = RunStatus.RUNNING
        state.phase = RunPhase.PLANNING
        self._record(
            state,
            stage="expert",
            event="cycle_started",
            summary=f"Started EPAC cycle {state.cycle} from new Expert guidance.",
            performer=performer,
        )

    def _settings(self, state: RunState) -> EPACSettings:
        return EPACSettings(**state.settings)

    def _require_run(self, run_id: str) -> RunState:
        state = self.store.load_run(run_id)
        if state is None:
            raise KeyError(f"EPAC run '{run_id}' not found.")
        return state

    def retry_run(self, run_id: str, *, auto_advance: bool = True, background: bool = False) -> RunState:
        """Resume a failed or aborted run directly from the stage where it stopped, preserving prior work."""
        state = self._require_run(run_id)
        resume_phase = RunPhase.PLANNING
        if state.failed_phase:
            try:
                resume_phase = RunPhase(state.failed_phase)
            except ValueError:
                resume_phase = RunPhase.PLANNING
        else:
            # Infer resume stage for runs created before failed_phase was tracked
            if state.outputs and (not state.latest_output_critique or state.latest_output_critique.target_artifact_id != state.outputs[-1].id):
                resume_phase = RunPhase.OUTPUT_CRITIQUE
            elif state.plans and state.latest_plan_critique and state.latest_plan_critique.verdict == CriticVerdict.SATISFIED:
                resume_phase = RunPhase.ACTING
            elif state.plans:
                resume_phase = RunPhase.PLAN_CRITIQUE
            else:
                resume_phase = RunPhase.PLANNING

        state.phase = resume_phase
        state.status = RunStatus.RUNNING
        state.error = ""
        state.failed_phase = ""
        state.human_wait = None
        self._record(
            state,
            stage=resume_phase.value,
            event="retried",
            summary=f"Retrying from `{resume_phase.value}` (preserving approved plan and workspace files).",
            performer="expert",
        )
        self.store.save_run(state)
        if auto_advance:
            if background:
                self.start_background(state.run_id)
                return self._require_run(state.run_id)
            return self.advance(state.run_id)
        return state

    def _fail(self, state: RunState, message: str) -> RunState:
        failed_stage = state.phase.value if state.phase != RunPhase.FAILED else (state.failed_phase or "unknown")
        state.failed_phase = failed_stage
        state.status = RunStatus.FAILED
        state.phase = RunPhase.FAILED
        state.error = message
        self._record(state, stage=failed_stage, event="failed", summary=message)
        return state

    def _record(
        self,
        state: RunState,
        *,
        stage: str,
        event: str,
        summary: str,
        performer: str = "",
        artifact_id: str = "",
    ) -> None:
        ev = RefinementEvent(
            stage=stage,
            event=event,
            summary=summary,
            cycle=state.cycle,
            round_num=max(state.plan_round, state.actor_round, 1),
            performer=performer,
            artifact_id=artifact_id,
        )
        state.refinement_log.append(ev)
        from .live import emit_plugin_update

        emit_plugin_update(
            self.plugin_ctx,
            state.run_id,
            {
                "status": state.status.value,
                "phase": state.phase.value,
                "stage": stage,
                "event": event,
                "summary": summary,
            },
        )
        if self.on_event is not None:
            try:
                self.on_event(state, ev)
            except Exception:
                pass

    def _notify_origin(self, state: RunState) -> None:
        """Push a clean status/brief back into the origin Hermes session if supported."""
        if self.plugin_ctx is None or not state.origin_session_key:
            return
        inject = getattr(self.plugin_ctx, "inject_message", None)
        if not callable(inject):
            return
        from .render import render_expert_brief

        try:
            inject(
                render_expert_brief(state),
                role="user",
                session_key=state.origin_session_key,
            )
        except Exception:
            pass
