"""Core Pydantic v2 data models for the EPAC Hermes plugin."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunPhase(str, Enum):
    INIT = "init"
    PLANNING = "planning"
    PLAN_CRITIQUE = "plan_critique"
    ACTING = "acting"
    OUTPUT_CRITIQUE = "output_critique"
    EXPERT_REVIEW = "expert_review"
    EXPERT_QUESTION = "expert_question"
    ESCALATED = "escalated"
    SHIPPED = "shipped"
    ABORTED = "aborted"
    FAILED = "failed"


class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_HUMAN = "awaiting_human"
    READY_FOR_EXPERT = "ready_for_expert"
    SHIPPED = "shipped"
    ABORTED = "aborted"
    FAILED = "failed"


class CriticVerdict(str, Enum):
    SATISFIED = "satisfied"
    REFINE = "refine"
    REPLAN = "replan"
    ASK_EXPERT = "ask_expert"


class FindingSeverity(str, Enum):
    MUST_FIX = "must_fix"
    SUGGESTION = "suggestion"


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


class StageProvenance(BaseModel):
    performer_kind: Literal["human", "llm"]
    stage: Literal["expert", "planner", "actor", "critic"]
    performer: str = ""
    runner: str = ""  # "human" | "agent" | "fast" | "cli"
    provider: str = ""
    model: str = ""
    reasoning: str = ""
    session_id: str = ""
    duration_ms: int = 0
    usage: TokenUsage = Field(default_factory=TokenUsage)
    git_commit: str = ""
    created_at: str = Field(default_factory=utcnow_iso)


class GuidanceVersion(BaseModel):
    """Immutable verbatim Expert guidance pinned as the North Star for every stage."""

    version: int = 1
    text: str
    author: str = "expert"
    source: str = "chat"  # chat | slash | cli | steer | llm_expert
    attachments: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utcnow_iso)


class PlanTask(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    title: str
    description: str = ""
    files: list[str] = Field(default_factory=list)
    verification: str = ""


class PlanArtifact(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:12])
    cycle: int = 1
    plan_round: int = 1
    guidance_version: int = 1
    summary: str
    definition_of_done: list[str] = Field(default_factory=list)
    tasks: list[PlanTask] = Field(default_factory=list)
    design_decisions: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    raw_markdown: str = ""
    provenance: StageProvenance | None = None
    created_at: str = Field(default_factory=utcnow_iso)


class FileDelta(BaseModel):
    path: str
    action: str = "modified"  # created | modified | deleted
    diff: str = ""
    lines_added: int = 0
    lines_removed: int = 0


class VerificationCheck(BaseModel):
    name: str
    command: str = ""
    passed: bool = True
    summary: str = ""
    output: str = ""


class ActorOutput(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:12])
    cycle: int = 1
    actor_round: int = 1
    plan_id: str = ""
    summary: str = ""
    notes: str = ""
    file_deltas: list[FileDelta] = Field(default_factory=list)
    checks: list[VerificationCheck] = Field(default_factory=list)
    artifact_path: str = ""  # for doc track (iter-N.md)
    diff_text: str = ""      # unified git diff or doc redline diff
    git_commit: str = ""
    provenance: StageProvenance | None = None
    created_at: str = Field(default_factory=utcnow_iso)


class CritiqueFinding(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    fingerprint: str = ""    # normalized key used for stall detection across rounds
    severity: FindingSeverity = FindingSeverity.MUST_FIX
    category: str = "correctness"  # guidance | correctness | security | tests | plan | clarity
    message: str
    location: str = ""       # file:line or section name
    suggested_fix: str = ""
    source: str = "critic"   # critic | bandit | semgrep | sarif

    @model_validator(mode="after")
    def _ensure_fingerprint(self) -> "CritiqueFinding":
        if not self.fingerprint:
            loc = self.location.strip().lower()
            msg_key = " ".join(self.message.lower().split())[:80]
            self.fingerprint = f"{self.category}:{loc}:{msg_key}"
        return self


class GuidanceCheckRow(BaseModel):
    criterion: str
    status: Literal["pass", "fail", "unverified"] = "pass"
    evidence: str = ""


class CritiqueArtifact(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:12])
    target: Literal["plan", "output"]
    cycle: int = 1
    round_num: int = 1
    target_artifact_id: str = ""
    verdict: CriticVerdict
    rationale: str = ""
    guidance_checks: list[GuidanceCheckRow] = Field(default_factory=list)
    findings: list[CritiqueFinding] = Field(default_factory=list)
    feedback: str = ""       # concrete instructions for Planner or Actor
    expert_question: str = ""  # populated only when verdict == ASK_EXPERT
    provenance: StageProvenance | None = None
    created_at: str = Field(default_factory=utcnow_iso)

    @property
    def must_fix(self) -> list[CritiqueFinding]:
        return [f for f in self.findings if f.severity == FindingSeverity.MUST_FIX]

    @property
    def suggestions(self) -> list[CritiqueFinding]:
        return [f for f in self.findings if f.severity == FindingSeverity.SUGGESTION]

    @model_validator(mode="after")
    def _enforce_verdict_invariant(self) -> "CritiqueArtifact":
        # Critic can never mark SATISFIED when unaddressed MUST_FIX findings exist.
        if self.verdict == CriticVerdict.SATISFIED and self.must_fix:
            self.verdict = CriticVerdict.REFINE
        return self

    def to_sarif_dict(self) -> dict[str, Any]:
        """Export findings as SARIF 2.1.0 for code scanning tools."""
        results = []
        for f in self.findings:
            level = "error" if f.severity == FindingSeverity.MUST_FIX else "warning"
            entry: dict[str, Any] = {
                "ruleId": f"{f.source}/{f.category}",
                "level": level,
                "message": {"text": f.message},
            }
            if f.location:
                parts = f.location.rsplit(":", 1)
                uri = parts[0]
                loc: dict[str, Any] = {
                    "physicalLocation": {
                        "artifactLocation": {"uri": uri, "uriBaseId": "%SRCROOT%"}
                    }
                }
                if len(parts) == 2 and parts[1].isdigit():
                    loc["physicalLocation"]["region"] = {"startLine": int(parts[1])}
                entry["locations"] = [loc]
            if f.suggested_fix:
                entry["fixes"] = [{"description": {"text": f.suggested_fix}}]
            results.append(entry)
        return {
            "$schema": "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/Schemata/sarif-schema-2.1.0.json",
            "version": "2.1.0",
            "runs": [{"tool": {"driver": {"name": "epac-critic"}}, "results": results}],
        }


class RefinementEvent(BaseModel):
    """Human-readable log entry explaining what the EPAC loop actually caught and improved."""

    timestamp: str = Field(default_factory=utcnow_iso)
    stage: str
    event: str
    summary: str
    cycle: int = 1
    round_num: int = 1
    performer: str = ""
    artifact_id: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class HumanWait(BaseModel):
    """Non-blocking prompt parked in SQLite whenever a human seat is active."""

    stage: Literal["expert", "planner", "actor", "critic"]
    phase: RunPhase
    prompt: str
    expected_actions: list[str] = Field(default_factory=list)
    workspace_path: str = ""
    draft_path: str = ""
    context: dict[str, Any] = Field(default_factory=dict)


class RunState(BaseModel):
    """Full durable state of an EPAC loop run."""

    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    title: str = ""
    track: Literal["code", "doc"] = "code"
    status: RunStatus = RunStatus.PENDING
    phase: RunPhase = RunPhase.INIT

    # Workspace metadata
    source_workdir: str = "."
    workspace_path: str = "."
    worktree_branch: str = ""
    base_commit: str = ""
    is_worktree: bool = False

    # Config snapshot (dict serialized from EPACSettings to avoid circular import)
    settings: dict[str, Any] = Field(default_factory=dict)

    # Immutable verbatim Expert guidance versions + mid-flight steering queue
    guidance_history: list[GuidanceVersion] = Field(default_factory=list)
    pending_steer: list[str] = Field(default_factory=list)

    # Artifacts across cycles
    plans: list[PlanArtifact] = Field(default_factory=list)
    outputs: list[ActorOutput] = Field(default_factory=list)
    critiques: list[CritiqueArtifact] = Field(default_factory=list)

    # Counters
    cycle: int = 1
    plan_round: int = 0
    actor_round: int = 0
    replan_count: int = 0

    # Park slot for human stages or Expert review
    human_wait: HumanWait | None = None

    # Origin session info for async push notifications
    origin_session_key: str = ""
    origin_surface: str = ""

    # Audit & Refinement Log
    refinement_log: list[RefinementEvent] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str = ""
    failed_phase: str = ""

    created_at: str = Field(default_factory=utcnow_iso)
    updated_at: str = Field(default_factory=utcnow_iso)

    @property
    def latest_guidance(self) -> GuidanceVersion | None:
        return self.guidance_history[-1] if self.guidance_history else None

    @property
    def latest_plan(self) -> PlanArtifact | None:
        return self.plans[-1] if self.plans else None

    @property
    def latest_output(self) -> ActorOutput | None:
        return self.outputs[-1] if self.outputs else None

    @property
    def latest_critique(self) -> CritiqueArtifact | None:
        return self.critiques[-1] if self.critiques else None

    @property
    def latest_output_critique(self) -> CritiqueArtifact | None:
        for c in reversed(self.critiques):
            if c.target == "output":
                return c
        return None

    @property
    def latest_plan_critique(self) -> CritiqueArtifact | None:
        for c in reversed(self.critiques):
            if c.target == "plan":
                return c
        return None

    def total_tokens(self) -> dict[str, int]:
        by_stage: dict[str, int] = {"expert": 0, "planner": 0, "actor": 0, "critic": 0}
        for artifact in (*self.plans, *self.outputs, *self.critiques):
            prov = artifact.provenance
            if prov and prov.usage:
                by_stage[prov.stage] = by_stage.get(prov.stage, 0) + prov.usage.total_tokens
        by_stage["total"] = sum(v for k, v in by_stage.items() if k != "total")
        return by_stage
