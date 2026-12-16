# EPAC Pattern Specification

**Name** EPAC (Expert-Planner-Actor-Critic)
**Also known as** Multi-Stage Critic-Refined Agentic Loop, Configurable-Seat PAC Loop
**Version** 2.0 (Hermes Agent Native Architecture)
**Author** James Thomason
**Date** December 2026
**Classification** Agentic Systems Macro-Pattern (Composition of Role Separation, Adversarial Critique, Workspace Isolation, and Human-or-LLM Seat Binding)
**Reference Implementation** `github.com/jthomason/epac` (Hermes Agent Manifest v2 Plugin, v1.0.0)

---

## 1. Context

Developers, researchers, analysts, and enterprise teams increasingly delegate complex, multi-step work to autonomous AI agents. Those agents read real codebases, edit files, execute tests, analyze contracts, and draft production artifacts.

Two realities shape modern agentic work.

1. Single-agent, single-context execution degrades on non-trivial tasks. As one model plans, builds, and judges its own output inside a single crowded context window, it rationalizes early assumptions, misses omissions, and accumulates sunk-cost bias.
2. Rigid enterprise gate pipelines fail in day-to-day builder workflows. Forcing human domain experts to fill out multi-field specification schemas, write JSON, or rubber-stamp static intermediate gates creates friction so high that practitioners abandon the workflow altogether.

Organizations and individual builders need a repeatable architecture that captures natural human intent, compounds output quality through structured multi-model iteration, works across both software repositories and non-code documents, and preserves full forensic traceability without slowing the builder down.

---

## 2. Problem

How do you structure a multi-stage agentic workflow so that:

- **Intent stays exact.** Natural-language guidance from an Expert remains the immutable North Star across every pass without forcing rigid form entry.
- **Design flaws surface before execution.** Plans are independently stress-tested against the Expert's intent before an Actor writes a line of code or prose.
- **Output quality compounds across passes.** Implementation and independent evaluation occur in separate context windows (and ideally across different model families), with structural errors routed back to planning rather than patched blindly.
- **Every seat adapts to the task.** Any role (Expert, Planner, Actor, or Critic) can be filled by either a human working naturally or a specific LLM/harness, and seats can be swapped mid-run without losing state.
- **Execution is grounded in reality.** Agents act on real isolated workspaces (git worktrees or versioned document folders) and real verification outputs rather than synthetic JSON claims.
- **Role boundaries are mechanical.** Tool permissions, workspace containment, and recursion guards are enforced by the host runtime rather than polite prompt instructions.
- **Background loops stay transparent.** Operators can observe live stage transitions, tool calls, token costs, and refinement deltas in real time across terminal, chat, and desktop surfaces.

---

## 3. Forces

| Force | Tension |
|---|---|
| Quality vs. latency | Multi-stage critique catches real defects, yet every extra pass adds time and token cost. |
| Natural UX vs. rigor | Experts want to speak or write in plain language, yet downstream agents need verifiable structure and strict contracts. |
| Autonomy vs. control | Background loops must iterate autonomously without nagging the Expert on every turn, yet humans must retain steering and final ship authority. |
| Specialization vs. flexibility | Strict role boundaries prevent self-review bias, yet builders sometimes want to occupy the Planner, Actor, or Critic seat themselves (or swap models mid-flight). |
| Persistence vs. fresh eyes | An Actor benefits from retaining working memory across revision rounds, whereas a Critic loses independence if it inherits the Actor's reasoning trace. |
| Local speed vs. enterprise auditability | Builders want zero-setup local runs, while regulated environments require versioned artifacts, SARIF findings, tool audit trails, and clear human accountability. |

---

## 4. Solution

Instantiate four bounded roles (**Expert**, **Planner**, **Actor**, **Critic**) coordinated by a durable state machine where **every seat is independently bound to either `human` or a specific LLM runner**, and where the **Critic refines both the Planner's plan and the Actor's output** before surfacing a concise Expert Brief.

### 4.1 Role Specifications

#### Role 1. Expert (Intent, Steering, and Sign-Off)

- **Default seat** `human` (configurable to any LLM for autonomous overnight sweeps or benchmarks).
- **Inputs** Business context, domain judgment, live progress telemetry, Critic-verified `Expert Brief`, `Refinement Log`, unified diffs/redlines, and optional `ASK_EXPERT` questions.
- **Outputs** Immutable `GuidanceVersion` entries (`v1, v2, ...`), mid-flight `pending_steer` injections, ship/merge/export decisions, or seat swaps.
- **Responsibilities** Define what success means in plain or technical language, resolve genuine ambiguity when escalated, steer direction across cycles, and authorize shipping changes out of the isolated workspace.
- **Boundaries** When an LLM occupies the Expert seat, it evaluates against the run's root principles and cannot bypass the Critic or push directly to protected remotes without explicit policy approval.
- **Zero-JSON human experience** Human Experts converse naturally in chat, voice, slash commands (`/epac`), CLI (`hermes epac`), or Desktop buttons (**Ship & Merge**, **Play / Open**, **Send Guidance**, **Retry**).

#### Role 2. Planner (Decomposition and Architecture)

- **Default seat** Configured LLM (`agent` runner with full read-only workspace inspection, or `fast` single-shot runner), configurable to `human`.
- **Inputs** Verbatim `GuidanceVersion` (pinned as North Star), live workspace repository/files, any `pending_steer` updates, and (on revision or `REPLAN`) Critic `MUST_FIX` findings and feedback.
- **Outputs** Typed `PlanArtifact` (`summary`, `definition_of_done`, ordered `tasks` with target `files` and per-task `verification`, `design_decisions`, `risks`, and optional `raw_markdown`).
- **Responsibilities** Read the real codebase or source documents, eliminate ambiguity before implementation begins, define concrete verification criteria, and re-architect when Critic triggers `REPLAN`.
- **Mechanical boundaries** Enforced via host `pre_tool_call` hook. Read-only on repository files, cannot execute `write_file`/`patch`, cannot run mutating shell commands, cannot invoke recursive `epac_*` orchestration tools, and cannot alter the Expert's verbatim guidance.
- **Zero-JSON human experience** A human Planner authors a plain Markdown plan or points EPAC at an existing plan file (`--plan path/to/plan.md`). EPAC parses headings and checklist items into a `PlanArtifact` automatically.

#### Role 3. Actor (Execution in an Isolated Workspace)

- **Default seat** Configured LLM (`agent` runner with persistent session across revision passes inside a cycle, or external `cli` harness such as Codex, Claude Code, or OpenCode), configurable to `human`.
- **Inputs** Approved `PlanArtifact`, pinned `GuidanceVersion`, isolated workspace path, any mid-flight `pending_steer` messages, and (on pass 2+) Critic `MUST_FIX` findings and concrete feedback.
- **Outputs** Real filesystem changes inside the isolated workspace plus a typed `ActorOutput` (`summary`, `notes`, real `file_deltas` computed from `git diff` or document redlines, executed `VerificationCheck` results, `artifact_path`, `diff_text`, and `git_commit`).
- **Responsibilities** Execute the approved plan task by task, run real tests/linters/builds, address every `MUST_FIX` item on revision passes, and never fabricate verification results.
- **Mechanical boundaries** Enforced via host `pre_tool_call` hook. Confined strictly to the run's isolated `workspace_path`, blocked from touching CI/CD workflow definitions (`.github/workflows`, `.github/actions`), blocked from destructive or remote git mutations (`git push`, `git reset --hard`, `git checkout -f`), and blocked from invoking recursive `epac_*` tools.
- **Zero-JSON human experience** A human Actor edits real files directly in their editor inside the worktree or draft folder and runs `/epac done` (or clicks **Ready for Critic**). EPAC automatically snapshots the real `git diff` and test results for the Critic.

#### Role 4. Critic (Independent Evaluation at Every Stage)

- **Default seat** Configured LLM running in a **fresh context window on every pass** (`session: fresh`) and ideally a **different model family** than Planner and Actor, configurable to `human`.
- **Inputs** Pinned `GuidanceVersion` (North Star), target artifact (`PlanArtifact` during `plan_critique` or real `ActorOutput` + real unified `git diff` + executed checks + optional SAST scanner findings during `output_critique`), and prior round `MUST_FIX` fingerprints (on pass 2+ to prevent goalpost drift).
- **Outputs** Typed `CritiqueArtifact` (`target`, `verdict`, `rationale`, per-requirement `guidance_checks`, typed `findings` with `severity` and normalized `fingerprint`, actionable `feedback`, optional `expert_question`, and SARIF 2.1.0 export).
- **Verdict algebra**
  - `SATISFIED` Target satisfies the Expert's guidance with zero unaddressed `MUST_FIX` findings. (A Pydantic model invariant enforces that `SATISFIED` with any `MUST_FIX` item is automatically downgraded to `REFINE`.)
  - `REFINE` Target has actionable `MUST_FIX` items that the same stage (Planner or Actor) can fix on the next pass.
  - `REPLAN` Output critique uncovered a structural design flaw, impossible task assumption, or deadlocked approach that requires returning to the Planner rather than burning more Actor passes.
  - `ASK_EXPERT` Genuine ambiguity or policy trade-off exists that only the Expert can decide, pausing the loop cleanly with a targeted `expert_question`.
- **Mechanical boundaries** Read-only on repository files, cannot modify Actor code or drafts, cannot execute mutating shell commands, cannot invoke recursive `epac_*` tools, and runs in a clean isolated session with no access to the Actor's private chain of thought.
- **Zero-JSON human experience** A human Critic inspects the plan, diff, or draft and responds in plain language (for example, `"approve"` or `"fail, missing TimeoutError handler in middleware/rate_limit.py"`). EPAC classifies the verdict and routes structured feedback straight back to the Planner or Actor.

---

### 4.2 Process Topology and Loop Closure (BPMN / BPEL Flow)

Unlike v1.0 (which only placed the Critic after the Actor and forced an Expert pause after every plan), EPAC v2.0 places the **Critic after both Planner and Actor** and adds explicit **`REPLAN`** and **`ASK_EXPERT`** transitions.

```text
                       ┌───────────────────────────────────────────────┐
                       │               EXPERT (Human/LLM)              │
                       │  Guidance v1, v2... · Steer · Answer · Ship   │
                       └───────────────────────┬───────────────────────┘
                                               │ Verbatim North Star
                                               ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                              INNER EPAC CYCLE (c1, c2, ...)                      │
│                                                                                  │
│                       ┌──── refine (<= plan_max_rounds) ────┐                    │
│                       ▼                                     │                    │
│               ┌───────────────┐                     ┌───────┴───────┐            │
│               │    PLANNER    │──── PlanArtifact ──►│  PLAN CRITIC  │            │
│               │  (read-only)  │                     │   (gateway)   │            │
│               └───────▲───────┘                     └───────┬───────┘            │
│                       │                                     │ SATISFIED          │
│                       │                                     ▼                    │
│                       │                     ┌─── refine (<= actor_max_rounds) ──┐│
│                       │                     ▼                                   ││
│                       │             ┌───────────────┐                   ┌───────┴┴──────┐
│                       │             │     ACTOR     │── real diff/run ─►│ OUTPUT CRITIC │
│                       │             │  (isolated)   │                   │   (gateway)   │
│                       │             └───────────────┘                   └───────┬───────┘
│                       │                                                         │
│                       └────────── REPLAN (or 2x identical MUST_FIX stall) ──────┤
│                                                                                 │
│                                  ASK_EXPERT ──► parks for Expert answer ────────┤
│                                                                                 │
│                                  SATISFIED ──► Ready for Expert Sign-Off ───────┘
└──────────────────────────────────────────────────────────────────────────────────┘
                                                  │
                                                  ▼
                          Expert Brief + Refinement Log + Live Trace
                          (Ship & Merge / Export, or Guidance vN+1 -> next cycle)
```

### 4.3 Convergence and Anti-Thrashing Guarantees

Multi-agent critique loops fail in practice when Critics nitpick forever, invent new criteria on pass 3, or trap an Actor in an unsolvable plan. EPAC enforces five structural safeguards.

1. **Binary Severity Discipline (`MUST_FIX` vs. `SUGGESTION`).** Every finding is classified as either blocking `MUST_FIX` (violates Expert guidance, breaks correctness or tests, introduces a security flaw, or omits a required deliverable) or non-blocking `SUGGESTION`. Only `MUST_FIX` findings can block a stage.
2. **Verdict Invariant.** `CritiqueArtifact` mechanically enforces at validation time that `verdict == SATISFIED` is impossible when `must_fix` is non-empty.
3. **No Moving Goalposts.** On round 2 and beyond, the Critic receives the prior round's `MUST_FIX` list and is constrained to verifying genuine resolution and checking for newly introduced regressions rather than inventing stylistic nitpicks it ignored earlier.
4. **Fingerprint-Based Stall Detection -> Automatic `REPLAN`.** Every `CritiqueFinding` carries a normalized `fingerprint` (`{category}:{location}:{normalized_message}`). If the same `MUST_FIX` fingerprint recurs across consecutive Actor passes, the engine stops burning Actor iterations and triggers `REPLAN` back to the Planner (up to `replan_max_rounds`, default `2`) before escalating to the Expert with a structured summary of the deadlock.
5. **Hard Round Caps and Mid-Run Recovery.** Bounded defaults (`plan_max_rounds = 2`, `actor_max_rounds = 4`, `replan_max_rounds = 2`) guarantee termination. If a worker fails due to transient provider errors or timeouts, `failed_phase` is recorded in `RunState` so a 1-click **Retry** resumes cleanly from the exact failed stage without discarding approved plans or workspace changes.

---

## 5. Artifact Contracts and Durable State

Every stage boundary produces a Pydantic v2 typed artifact persisted in profile-scoped SQLite (`plugin_db("epac")`) alongside a mirrored `state.json` snapshot in `$HERMES_HOME/plugin-data/epac/runs/<run_id>/`.

| Artifact / Record | Producer | Primary Consumers | Model Class (`epac.models`) |
|---|---|---|---|
| Verbatim Guidance | Expert | Every stage (pinned North Star) | `GuidanceVersion` |
| Structured Plan | Planner | Plan Critic, Actor, Trace Task Checklist | `PlanArtifact` (`PlanTask[]`) |
| Execution Output | Actor | Output Critic, Expert Brief | `ActorOutput` (`FileDelta[]`, `VerificationCheck[]`) |
| Plan or Output Review | Critic | Planner (`refine`/`replan`), Actor (`refine`), Expert | `CritiqueArtifact` (`CritiqueFinding[]`, `GuidanceCheckRow[]`, SARIF 2.1.0) |
| Stage Provenance | Engine + Runner | Audit trail, Token accounting, Trace spans | `StageProvenance` (`TokenUsage`, `session_id`, `duration_ms`, `git_commit`) |
| Refinement Event | Engine | Expert Brief `Refinement Log`, Timeline | `RefinementEvent` |
| Human Park Slot | Engine | Chat, `/epac`, CLI, Desktop action bar | `HumanWait` |
| Run State | Engine | All surfaces, Resumption, Retry | `RunState` (`RunPhase`, `RunStatus`) |

### 5.1 Dual Workspace Tracks (`code` vs. `doc`)

EPAC auto-detects the workspace track (or accepts explicit `track: code | doc`).

- **`code` track (git repositories).** Provisions a dedicated run-scoped git worktree and branch (`epac/<run_id>/<slug>`) from the current `base_commit`. The main working tree and branch remain completely untouched until the Expert explicitly invokes `ship` (fast-forward/merge locally or open a PR). Every Actor pass records real `git diff` deltas, line counts, and commit hashes.
- **`doc` track (non-git directories, writing, research, contract review).** Provisions a versioned artifact directory (`iter-1.md`, `iter-2.md`, ...) inside the run folder and computes unified redline diffs between consecutive passes, eliminating software-build noise for non-code workflows.

---

## 6. Seat Binding, Runner Modes, and Configuration Precedence

Every stage (`expert`, `planner`, `actor`, `critic`) resolves to a `StageConfig` containing `performer`, `runner`, `provider`, `model`, `session`, and `reasoning`.

### 6.1 Runner Modes

| Runner | Mechanism | Best Used For |
|---|---|---|
| `human` | Parks `RunState` with a `HumanWait` record (non-blocking). Resumes immediately when the human replies via chat, `/epac`, CLI, or Desktop UI. | Expert sign-off, human Architect planning, human Actor coding with AI Critic, or human Critic code review. |
| `agent` (default for LLM seats) | Spawns an isolated Hermes worker (`hermes chat --oneshot --format stream-json`) inside `workspace_path` with `EPAC_*` role env vars, `pre_tool_call` guards, live telemetry streaming, and recorded `session_id`. | Reading real repositories, editing files, running tests, inspecting real diffs. |
| `fast` | Host-owned single-shot structured completion via `ctx.llm` (gating provider/model overrides behind explicit Hermes plugin capabilities `llm.provider_override` and `llm.model_override`). | Low-latency prose critiques, lightweight plan reviews, copy edits. |
| `cli` | Delegates execution to an external local coding harness (`codex`, `claude-code`, `opencode`) inside the same isolated worktree and Critic loop. | Pairing external specialized coding agents with a Hermes multi-model Critic. |

### 6.2 Three-Layer Configuration Precedence

1. **Per-run overrides** (conversational instructions, `epac_start` parameters, or `/epac` flags such as `--p`, `--a`, `--c`, `--e`, `--preset`).
2. **Per-project `.epac.yaml`** at repository root (persisted when a user specifies a project roster, version-controllable with the repo).
3. **Global plugin defaults** (`plugins.entries.epac.settings` in `~/.hermes/config.yaml` or the Hermes Desktop plugin settings form).

Standardized presets (`classic`, `pair`, `architect`, `reviewer`, `autonomous`) configure common human/LLM seat combinations in a single flag. Model strings preserve OpenRouter-style `vendor/model` identifiers (such as `google/gemini-2.5-pro` or `anthropic/claude-opus-4-6`) without forcing direct-provider routing unless an explicit Hermes provider prefix is requested.

---

## 7. Security, Isolation, and Mechanical Enforcement

EPAC treats prompt-only boundaries as insufficient. Role boundaries are enforced mechanically inside every spawned worker through Hermes's `pre_tool_call` and `post_tool_call` plugin hooks (`epac/guard.py`).

### 7.1 Mechanical Guard Rules (`pre_tool_call`)

When `EPAC_ROLE` is present in the worker environment:

1. **Anti-Recursion.** All `epac_*` orchestration tools are hidden from worker tool lists and blocked at `pre_tool_call` so workers cannot spawn nested EPAC runs.
2. **Read-Only Planner and Critic.** `write_file`, `patch`, and mutating shell commands are denied outright. Both stages can inspect files, search code, and run read-only verification commands, while never mutating repository artifacts.
3. **Actor Workspace Containment.** Every file write/patch target is canonicalized and verified to reside strictly inside `EPAC_WORKSPACE`. Path traversal outside the worktree is denied.
4. **CI/CD and Remote Protection.** Actor writes targeting `.github/workflows` or `.github/actions`, and shell invocations performing `git push`, destructive resets, or remote mutations, are blocked mechanically prior to Critic review and Expert sign-off.
5. **Immutable Audit Stream (`post_tool_call`).** Every tool call executed inside a worker appends a structured JSONL audit event (timestamp, `run_id`, `role`, tool name, outcome) to the run's audit log without slowing down execution.

### 7.2 Cross-Model Independence and SAST Integration

- **Model Diversity Warning.** When Actor and Critic resolve to the same model family, EPAC still enforces separate context windows (`session: fresh` for Critic) and emits a non-blocking diversity warning recommending distinct model families to eliminate correlated blind spots.
- **Automated Scanners.** In `code` track runs, Critic execution can automatically run `bandit`, `semgrep`, and local `sarif` ingestors (`epac/scanners.py`), normalizing findings into `CritiqueFinding` entries and exporting combined **SARIF 2.1.0** reports compatible with GitHub Code Scanning and enterprise security pipelines.

---

## 8. Real-Time Observability and Zero-Token Execution Tracing

Because EPAC runs multi-pass loops asynchronously in the background, opacity is a primary failure mode. EPAC v2.0 derives complete real-time observability with **zero additional LLM calls** directly from persisted worker artifacts.

### 8.1 Streaming Telemetry (`live.json`)

As `HermesAgentRunner` consumes `stream-json` events from each worker subprocess, `LiveTracker` (`epac/live.py`) atomically updates `runs/<run_id>/live.json` with:

- Active `phase`, `stage`, `cycle`, `round_num`, and `performer`.
- `stage_started_at_ms` for live elapsed-time counters.
- Rolling `activity_tail` of tool calls (`tool_name`, `summary`, timestamps) and live assistant text previews.
- Phase-scoped worker logs (`logs/{phase}_c{cycle}_r{round}.jsonl`) and exact prompts (`prompts/{phase}_c{cycle}_r{round}.md`) so `plan_critique` and `output_critique` traces never collide.

### 8.2 Unified Trace & BPMN Graph Builder (`epac/trace.py`)

Exposed via the `plugin.epac.trace` RPC, `build_run_trace()` synthesizes four synchronized views from `state.json`, `live.json`, worker JSONL logs, and prompt files.

1. **Interactive 5-Node BPMN / BPEL Graph** (`expert`, `planner`, `plan_critic`, `actor`, `output_critic`) with cumulative pass counts, durations, active-node highlighting, and live loopback edge counts (`plan_refine_count`, `actor_refine_count`, `replan_count`, `steer_count`).
2. **Chronological Execution Trace Waterfall** containing every guidance version, stage pass, live in-flight span, retry, and ship event with proportional duration bars, tool counts, token totals, and prompt cache hit percentages.
3. **Correlated Tool Call Trace & Prompt Forensics** parsing every worker JSONL log to pair each `tool_use` with its matching `tool_result` (exact arguments, per-call duration in milliseconds, error status, and output preview) alongside the collapsible exact prompt sent to that stage and its replayable Hermes `session_id`.
4. **Zero-Cost Plan Task Progress** matching each `PlanTask`'s target `files` against real git deltas and live `write_file`/`patch` touches so operators can watch checklist completion in real time.

---

## 9. Governance, Accountability, and Regulatory Mapping

### 9.1 RACI Matrix (Classic Human-Expert Mode)

| Activity | Expert | Planner | Actor | Critic | AI Owner / Org |
|---|---|---|---|---|---|
| Define intent and steer guidance | **R, A** | I | I | I | C |
| Draft and refine execution plan | I | **R** | I | C (`plan_critique`) | **A** |
| Implement changes in isolated worktree | I | C | **R** | I | **A** |
| Independent review and SAST verification | C (`ASK_EXPERT`) | I | I | **R** | **A** |
| Review Expert Brief and authorize Ship | **R, A** | I | I | C | I |

**Core principle** AI agents can be Responsible (R) for bounded stages, yet they are never Accountable (A). In autonomous LLM-Expert configurations, human accountability shifts upward to the operator who authored the root principles and approved the run's deployment boundary.

### 9.2 Standards Alignment

| Framework | EPAC v2.0 Control |
|---|---|
| **EU AI Act (Art. 14 Human Oversight)** | Non-blocking human seats, `ASK_EXPERT` escalations, isolated worktree staging, and explicit Expert sign-off before merge/export provide meaningful intervention without rubber-stamp fatigue. |
| **NIST AI RMF (GOVERN / MAP / MEASURE / MANAGE)** | Three-layer `.epac.yaml` rosters and `pre_tool_call` guards (GOVERN), Planner `risks` and scope decomposition (MAP), Critic `guidance_checks`, verified test output, and SARIF 2.1.0 findings (MEASURE), and `REFINE`/`REPLAN`/stall escalation loops (MANAGE). |
| **ISO/IEC 42001** | Durable SQLite state, `StageProvenance` (exact model, provider, session ID, commit hash, token usage), phase-keyed prompt/log archives, and `post_tool_call` JSONL audit logs establish end-to-end provenance. |
| **OWASP Agentic Top 10** | Addresses prompt injection (Critic isolation + immutable North Star), insecure tool use (`pre_tool_call` hooks), excessive agency (workspace containment + CI protection + no `git push`), and privilege escalation (anti-recursion + capability-gated host LLM overrides). |

---

## 10. Known Uses, Related Patterns, and Liabilities

### 10.1 Prior Work and Precedents

- **Actor-Critic Architectures** (Konda & Tsitsiklis, NeurIPS 1999) introduced two-timescale separation between a policy actor and an independent evaluator.
- **PACMAN** (Lyu et al., 2019) built a human-centered Planner-Actor-Critic loop combining symbolic planning, execution, and human feedback.
- **Gao & Juluri** (arXiv 2601.05016, 2026) empirically demonstrated that Planner-Actor-Critic iteration outperforms single-shot LLM synthesis.
- **Andrew Ng's Agentic Design Patterns** identified Reflection, Tool Use, Planning, and Multi-Agent Collaboration, which EPAC composes into a single operational macro-pattern.

### 10.2 Liabilities and Trade-Offs

- **Latency and token budget.** Running Planner, Plan Critic, Actor, and Output Critic across multiple passes consumes more wall-clock time and tokens than a single-shot prompt. EPAC mitigates this with prompt caching, background execution, the lightweight `fast` runner mode, and strict round caps.
- **Critic quality sets the ceiling.** A weak or overly permissive Critic can rubber-stamp subtle defects. Pairing a strong frontier model in the Critic seat with automated tests and static analyzers keeps the bar high.
- **State and orchestration surface area.** Worktrees, background workers, and durable SQLite state introduce operational moving parts compared to stateless prompting. Clean lifecycle controls (`retry`, `abort`, `cleanup`) and real-time BPMN/trace observability are essential to keep failures easy to diagnose and recover.

---

## 11. Reference Implementation Summary

EPAC v1.0.0 ships as a native Hermes Agent Manifest v2 plugin at `https://github.com/jthomason/epac` with:

- **Conversational layer** 3 lean tools (`epac_start`, `epac_steer`, `epac_inspect`), compact 3-line system prompt hint, bundled `epac:epac` skill, and `@epac:<run_id>` context reference.
- **Zero-token operator layer** `/epac` slash command and `hermes epac` CLI (`status`, `watch`, `diff`, `log`, `retry`, `swap`, `ship`, `done`, `stop`, `list`, `project`).
- **Native Hermes Desktop UI (`desktop/plugin.js`)** Left-sidebar **EPAC** Monitor page with collapsible Runs table, interactive 5-node BPMN SVG, Execution Trace Waterfall, Step Inspector with expandable tool calls, Plan Task Progress, color diffs, inline `::epac` live transcript card, dockable right pane, statusbar indicator, and `⌘K` palette entry.
