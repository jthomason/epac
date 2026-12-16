# EPAC: The Expert-Planner-Actor-Critic Guide for Hermes Agent

*Iterative multi-model and human-in-the-loop refinement for developers, writers, researchers, and builders*

---

## Table of Contents

1. [The Single-Agent Quality Ceiling](#chapter-1-the-single-agent-quality-ceiling)
2. [The EPAC Architecture on Hermes Agent](#chapter-2-the-epac-architecture-on-hermes-agent)
3. [The Expert Role (Guidance, Steering, and Sign-Off)](#chapter-3-the-expert-role-guidance-steering-and-sign-off)
4. [The Planner Role (Reading Reality Before Building)](#chapter-4-the-planner-role-reading-reality-before-building)
5. [The Actor Role (Isolated Execution on Real Workspaces)](#chapter-5-the-actor-role-isolated-execution-on-real-workspaces)
6. [The Critic Role (Adversarial Refinement at Every Stage)](#chapter-6-the-critic-role-adversarial-refinement-at-every-stage)
7. [Configurable Seats, Runners, and Multi-Model Lineups](#chapter-7-configurable-seats-runners-and-multi-model-lineups)
8. [Orchestration, Durable State, and Mechanical Guardrails](#chapter-8-orchestration-durable-state-and-mechanical-guardrails)
9. [Real-Time Observability (Live BPMN Flow and Execution Tracing)](#chapter-9-real-time-observability-live-bpmn-flow-and-execution-tracing)
10. [Governance, Security, and Getting Started](#chapter-10-governance-security-and-getting-started)

---

## Chapter 1: The Single-Agent Quality Ceiling

AI agents can now inspect large repositories, edit files, run test suites, read dense contracts, and synthesize technical reports. Yet anyone who relies on a single autonomous agent for serious work quickly hits the same frustrating wall.

### Why Single-Shot Agents Disappoint

The default way people work with coding and research agents is simple. You write a prompt, let the agent run, inspect the output, notice what it missed, and write another prompt. That loop lives entirely in your head. It depends on how tired you are, how carefully you read the diff, and whether you remember every edge case you cared about ten minutes ago.

The underlying models are rarely the bottleneck. The bottleneck is structural. When one agent plans, executes, and reviews its own work inside a single expanding context window, three predictable failures emerge.

1. **Intent drift without a North Star.** As tool outputs and intermediate dead ends pile up in context, the model quietly drifts away from what you actually asked for. A coding agent told to "fix test coverage" may weaken assertions to make a suite pass. A contract reviewer told to "flag risky clauses" may apply an arbitrary risk threshold you never chose.
2. **Sunk-cost self-review.** Asking the same model inside the same conversation to review its own output almost always produces polite confirmation. The model remembers why it made its shortcuts, rationalizes its assumptions, and fails to see errors of omission.
3. **Discarded iteration.** When you catch a bug and reprompt from scratch, there is no structured record of what failed, why the first design was flawed, or whether pass 2 actually resolved the root cause without breaking something else.

### Why Rigid Enterprise Pipelines Also Fail

Early attempts to solve this problem swung too far in the other direction. They replaced natural prompts with heavyweight specification forms, mandatory JSON schemas, and manual approval gates at every single boundary. In practice, builders refuse to fill out nine-field YAML forms just to ship a feature or review a document. When a workflow feels like bureaucracy, people bypass it and go straight back to single-shot prompting.

### What Actually Produces Reliable Outputs

Four structural principles consistently multiply agentic output quality without slowing down real work.

1. **Pin verbatim human guidance as the North Star.** Let the domain Expert write or speak naturally, then pin those exact words at the top of every downstream stage so intent never dilutes.
2. **Put an independent Critic at every stage.** Challenge the plan *before* code or prose is written, then challenge the real output *after* execution using a clean context window and ideally a different model family.
3. **Ground every pass in real artifacts.** Run Actors inside isolated git worktrees or versioned document folders so Critics review real diffs, real test output, and real scanner findings rather than self-reported summaries.
4. **Make every seat flexible and observable.** Allow either a human or any configured LLM to occupy any stage, run multi-pass loops asynchronously in the background, and expose every stage transition and tool call live.

EPAC for Hermes Agent builds all four principles directly into your daily Hermes environment.

---

## Chapter 2: The EPAC Architecture on Hermes Agent

EPAC stands for **Expert, Planner, Actor, Critic**. Version 1.0 ships as a native Hermes Agent Manifest v2 plugin (`epac`) rather than a standalone Python SDK wrapper. That means EPAC uses the model providers, OAuth logins, tool runtime, hook system, SQLite plugin storage, CLI, messaging gateways, and Hermes Desktop UI you already run.

### The Core Loop

```text
                       ┌──────────────────────────────────────────┐
                       │             EXPERT (Guidance)            │
                       │  Human or LLM setting intent & sign-off  │
                       └─────────────────────┬────────────────────┘
                                             │ Verbatim guidance (v1, v2, ...)
                                             ▼
    ┌────────────────────────────────────────────────────────────────────┐
    │                         INNER EPAC CYCLES                          │
    │                                                                    │
    │   ┌───────────┐    plan    ┌───────────┐                           │
    │   │  PLANNER  │───────────►│  CRITIC   │   Plan Refinement         │
    │   │           │◄───────────│           │   (max 2 rounds default)  │
    │   └─────▲─────┘   refine   └─────┬─────┘                           │
    │         │                        │ Plan cleared                    │
    │         │                        ▼                                 │
    │         │                  ┌───────────┐                           │
    │         │                  │   ACTOR   │   Isolated workspace      │
    │         │                  └─────┬─────┘                           │
    │         │                        │ Real diff, tests, or draft      │
    │         │                        ▼                                 │
    │         │                  ┌───────────┐                           │
    │         └───── REPLAN ─────┤  CRITIC   │   Output Verification     │
    │                            │           │   (max 4 rounds default)  │
    │         ◄───── REFINE ─────┤           │                           │
    │             (to Actor)     └─────┬─────┘                           │
    │                                  │                                 │
    │                       SATISFIED (ready for Expert)                 │
    └──────────────────────────────────┼─────────────────────────────────┘
                                       ▼
                     Expert Brief + Refinement Log + Live Trace
                     (Ship & Merge / Export, or send Guidance v2)
```

Notice the two major architectural leaps over simple Actor-Critic loops.

1. **Plan Critique precedes execution.** The Critic stress-tests the Planner's architecture against your verbatim guidance before the Actor touches a single file. Catching a concurrency flaw or missing requirement in a 40-second plan pass saves ten minutes of wasted implementation.
2. **Output Critique can trigger `REPLAN`.** When implementation exposes a flawed assumption in the plan (or when the Actor hits the same blocking defect twice in a row), the loop routes back to the Planner to re-architect instead of letting the Actor pile brittle hacks onto a broken design.

### Conversational-First Design

You never have to remember flags or read JSON to drive EPAC.

- **Talk to Hermes naturally.** Say *"Let's use EPAC on this repo to add sliding-window Redis rate limiting. Use Gemini 2.5 Pro for Planner and Actor, and Claude Opus 4.6 for Critic."* Hermes loads its bundled `epac:epac` skill, calls `epac_start`, saves project defaults if requested, and embeds an auto-updating live `::epac` card right in your chat.
- **Zero-token controls when you want speed.** Every operational action also exists as a `/epac` slash command inside chat (consuming zero LLM tokens) and as `hermes epac` in your terminal.
- **Zero-JSON human seats.** Whenever a human occupies Expert, Planner, Actor, or Critic, you interact exclusively in plain language, Markdown, or direct edits inside your editor.

### Dual Tracks (`code` and `doc`)

EPAC automatically detects whether you are working inside a git repository (`code` track) or on general documents, research, strategy, or legal drafts (`doc` track).

| Track | Workspace Isolation | Verification Signals | Shipping Action |
|---|---|---|---|
| `code` | Dedicated git worktree and branch (`epac/<run_id>/<slug>`) | Real `git diff`, test commands (`pytest`, `npm test`, etc.), optional SAST (`bandit`, `semgrep`, `sarif`) | Merge branch into target or open a pull request |
| `doc` | Versioned draft directory (`iter-1.md`, `iter-2.md`, ...) | Unified redline diffs between consecutive drafts and source cross-checks | Export final Markdown/document artifact |

---

## Chapter 3: The Expert Role (Guidance, Steering, and Sign-Off)

The Expert owns **why** the work exists and **when** it is good enough to ship. In classic workflows, you occupy the Expert seat. For autonomous overnight runs or evaluation sweeps, you can also place a frontier LLM in the Expert seat with explicit taste and acceptance principles.

### Verbatim Guidance as the Immutable North Star

Instead of forcing you to fill out a rigid specification wizard, EPAC captures your natural request verbatim as a versioned `GuidanceVersion`.

```python
class GuidanceVersion(BaseModel):
    version: int = 1
    text: str                    # Your exact words, preserved verbatim
    author: str = "expert"
    source: str = "chat"         # chat | slash | cli | steer | llm_expert
    attachments: list[str] = []  # Referenced specs, PDFs, screenshots, or files
    created_at: str
```

Every Planner, Actor, and Critic prompt pins the latest `GuidanceVersion` at the top. Downstream models can decompose your guidance into tasks or check rows, yet they can never silently rewrite or narrow what you asked for.

### Steering Without Restarting

Real work evolves while agents are running. If you notice an approach heading in the wrong direction or remember an extra requirement mid-run, you do not have to kill the loop and start over.

- **Mid-flight steer.** Tell Hermes *"Also exclude `/health` and `/metrics` from rate limiting"* (or run `/epac steer "..."` or type into the Hermes Desktop **Send Guidance** box). EPAC appends the note to `pending_steer`, injects it at the very next stage boundary, and records it in the trace.
- **Post-brief cycle (`Guidance v2`).** When the Critic signs off and presents the **Expert Brief**, you can inspect the deliverable (including 1-click **Play / Open** for web apps or generated files, plus full color diffs) and either **Ship & Merge** or send follow-up guidance. Sending follow-up guidance creates `Guidance v2` and runs Cycle 2 directly on the existing worktree branch, preserving everything already built.

### Answering Critic Escalations (`ASK_EXPERT`)

When a Critic encounters a genuine product or policy ambiguity that neither the codebase nor your initial guidance settles, it returns `verdict = ASK_EXPERT` with a single concrete `expert_question`. EPAC parks the run cleanly in `AWAITING_HUMAN` state, surfaces the exact question in chat and Desktop, and resumes the instant you answer.

### What Makes Great Expert Guidance

You do not need formal syntax, yet three habits dramatically sharpen every EPAC run.

1. **State concrete observable outcomes.** *"Return HTTP 429 with a Retry-After header after 100 requests per minute per API key"* gives the Critic an exact pass/fail bar.
2. **Name non-negotiable red lines.** *"Fail open with a warning if Redis times out. Never log raw API keys. Do not touch existing routes."* becomes mandatory Critic enforcement.
3. **Mention verification expectations when relevant.** *"Include headless browser or live canvas physics verification"* or *"Run pytest against a mocked Redis timeout"* tells both Planner and Critic what proof counts as done.

---

## Chapter 4: The Planner Role (Reading Reality Before Building)

The Planner translates your verbatim guidance into a structured, verifiable blueprint grounded in your actual workspace.

### Why the Planner Reads Real Files

A blind planner guesses file paths, invents API signatures that do not exist, and omits real dependencies. By default, EPAC's Planner runs as a full Hermes agent (`runner: agent`) with read-only access to your workspace. It inspects your directory layout, reads existing modules, checks package manifests and test conventions, and produces a grounded `PlanArtifact`.

```python
class PlanTask(BaseModel):
    id: str
    title: str
    description: str
    files: list[str]             # Target files tracked live during Actor execution
    verification: str            # Exact check proving this task succeeded

class PlanArtifact(BaseModel):
    id: str
    cycle: int
    plan_round: int
    guidance_version: int
    summary: str
    definition_of_done: list[str]
    tasks: list[PlanTask]
    design_decisions: list[str]
    risks: list[str]
    raw_markdown: str
    provenance: StageProvenance | None
```

### Plan Refinement (`Planner <-> Plan Critic`)

Before the Actor ever spins up, the `PlanArtifact` passes straight to the Critic in `plan_critique` mode. The Plan Critic verifies that:

- Every requirement and red line in the Expert's guidance maps to concrete tasks and `definition_of_done` criteria.
- Architectural decisions do not contain race conditions, security holes, or broken assumptions about the existing repo.
- Every task names target files and concrete verification steps.

If the Plan Critic returns `REFINE` with `MUST_FIX` items (for example, pointing out that a Redis ZSET check-then-increment sequence is non-atomic under concurrency), the Planner revises the plan into `Plan r2` (up to `plan_max_rounds`, default `2`). In Hermes Desktop, you can click both `Planner · pass 1` and `Planner · pass 2` in the trace waterfall to see the exact architectural evolution.

### Mechanical Read-Only Boundaries

The Planner's discipline is not left to prompt politeness. Inside every Planner worker, `epac/guard.py` intercepts `pre_tool_call` and blocks `write_file`, `patch`, mutating shell commands, and recursive `epac_*` calls. The Planner can inspect everything and modify nothing.

### Putting a Human in the Planner Seat

Pass `--p human` (or `--preset architect`, or `--plan .hermes/plans/my-plan.md`). EPAC either ingests your existing Markdown plan directly or parks cleanly so you can sketch the plan in plain prose. EPAC extracts tasks, files, and checks automatically without asking you for JSON.

---

## Chapter 5: The Actor Role (Isolated Execution on Real Workspaces)

The Actor turns the Critic-approved `PlanArtifact` into real working artifacts inside a strictly isolated workspace.

### Real Workspaces Over Synthetic Claims

Earlier agentic frameworks asked an LLM to return file diffs and test results inside a JSON payload. Models routinely hallucinated passing tests or subtle syntax mismatches.

In EPAC on Hermes Agent, the Actor edits real files and runs real commands.

- On the **`code` track**, EPAC creates an isolated git worktree (`epac/<run_id>/<slug>`). Your current branch and dirty working tree are never touched. After the Actor finishes, EPAC computes `file_deltas` and `diff_text` directly from `git diff` against `base_commit` and records the commit hash.
- On the **`doc` track**, the Actor writes a clean Markdown artifact (`iter-N.md`) and EPAC computes real unified redlines against `iter-(N-1).md`.

```python
class FileDelta(BaseModel):
    path: str
    action: str                  # created | modified | deleted
    diff: str
    lines_added: int
    lines_removed: int

class VerificationCheck(BaseModel):
    name: str
    command: str
    passed: bool
    summary: str
    output: str

class ActorOutput(BaseModel):
    id: str
    cycle: int
    actor_round: int
    plan_id: str
    summary: str
    notes: str
    file_deltas: list[FileDelta]
    checks: list[VerificationCheck]
    artifact_path: str
    diff_text: str
    git_commit: str
    provenance: StageProvenance | None
```

### Persistent Session Memory Across Revisions

By default, the Actor runs with `session: persistent` across Critic revision rounds within the same cycle. When the Output Critic sends back two `MUST_FIX` items after pass 1, the Actor already remembers the codebase layout and its own implementation context, so pass 2 fixes the defects rapidly and preserves high prompt-cache hit rates.

### Mechanical Containment (`epac/guard.py`)

Because the Actor can write files and run commands, it carries the strictest runtime boundaries.

1. **Workspace jail.** Every `write_file` and `patch` path is resolved against `EPAC_WORKSPACE`. Any attempt to escape the worktree is denied.
2. **Protected CI files.** Modifications to `.github/workflows` or `.github/actions` are blocked before Critic review.
3. **No remote mutation.** Shell commands attempting `git push`, destructive force checkouts, or upstream mutations are denied. Only the Expert's explicit `ship` action can promote changes out of the worktree.
4. **No recursive loops.** All `epac_*` orchestration tools are hidden and blocked inside worker sessions.

### Putting a Human in the Actor Seat (`--preset pair`)

Want to write the code or prose yourself while a top frontier model acts as your relentless adversarial Critic? Start a run with `--a human --c anthropic/claude-opus-4-6`. Edit files directly in the worktree (or your working directory), then tell Hermes *"ready for Critic"* or run `/epac done`. EPAC snapshots your real diff and tests, hands them to the Critic, and returns structured findings straight to you.

---

## Chapter 6: The Critic Role (Adversarial Refinement at Every Stage)

The Critic is the quality engine of EPAC. Its job is not to play hall monitor or nitpick formatting. Its job is to provide an independent, high-signal second perspective that turns a good first attempt into a rock-solid deliverable before it ever reaches the Expert.

### Why Independence Is Structural

Two design choices make the Critic genuinely independent.

1. **Fresh context on every pass (`session: fresh`).** The Critic never inherits the Planner's or Actor's internal conversation history. It sees only the pinned Expert guidance, the target artifact (plan or real diff/workspace), verification evidence, and any prior-round `MUST_FIX` items.
2. **Cross-model diversity.** Pairing distinct model families (for example, Gemini planning and building while Claude Opus critiques, or Codex building while Gemini critiques) breaks correlated blind spots. Even if you only configure one provider, EPAC still enforces clean context isolation and mechanical read-only separation.

### The `CritiqueArtifact` Contract

```python
class CritiqueFinding(BaseModel):
    id: str
    fingerprint: str             # Normalized key for cross-round stall detection
    severity: FindingSeverity    # MUST_FIX | SUGGESTION
    category: str                # guidance | correctness | security | tests | plan | clarity
    message: str
    location: str                # file:line or document section
    suggested_fix: str
    source: str                  # critic | bandit | semgrep | sarif

class GuidanceCheckRow(BaseModel):
    criterion: str
    status: Literal["pass", "fail", "unverified"]
    evidence: str

class CritiqueArtifact(BaseModel):
    id: str
    target: Literal["plan", "output"]
    cycle: int
    round_num: int
    target_artifact_id: str
    verdict: CriticVerdict       # SATISFIED | REFINE | REPLAN | ASK_EXPERT
    rationale: str
    guidance_checks: list[GuidanceCheckRow]
    findings: list[CritiqueFinding]
    feedback: str
    expert_question: str
    provenance: StageProvenance | None
```

### The Four Verdicts and Anti-Noise Discipline

- **`SATISFIED`** Zero unaddressed `MUST_FIX` findings remain. Every core requirement in the Expert's guidance is verified by real evidence. (If a model mistakenly emits `SATISFIED` while listing a `MUST_FIX` finding, Pydantic mechanically downgrades the verdict to `REFINE`.)
- **`REFINE`** Concrete `MUST_FIX` defects exist that the Planner (during `plan_critique`) or Actor (during `output_critique`) should fix immediately.
- **`REPLAN`** During `output_critique`, the Critic discovered that the underlying plan itself is broken or insufficient. The engine routes back to the Planner with the Critic's diagnosis so a new plan can be forged rather than wasting more Actor passes.
- **`ASK_EXPERT`** Genuine ambiguity requires an Expert decision before further iteration makes sense.

To prevent endless review loops, the Critic operates under two strict rules. First, non-blocking `SUGGESTION` notes never block sign-off (they are passed along quietly in the Expert Brief). Second, on pass 2 and beyond, the Critic verifies that prior `MUST_FIX` items were genuinely fixed and checks for regressions without moving the goalposts with newly invented style nits.

### Automated Security Scanners and SARIF 2.1.0

On `code` track runs, you can configure `scanners: [bandit, semgrep, sarif]` in `.epac.yaml` or global settings. `epac/scanners.py` runs those tools directly on changed workspace files, translates their results into typed `CritiqueFinding` entries attributed to the scanner source, and lets the Critic incorporate them into its verdict. Every `CritiqueArtifact` can also export a standards-compliant **SARIF 2.1.0** document via `to_sarif_dict()`.

---

## Chapter 7: Configurable Seats, Runners, and Multi-Model Lineups

One of EPAC's defining upgrades in Hermes Agent is that **no seat is hardcoded to human or AI**. Every stage accepts `human`, any Hermes alias, or any exact `vendor/model` identifier.

### Built-In Presets

| Preset | Expert | Planner | Actor | Critic | When to Use |
|---|---|---|---|---|---|
| `classic` (default) | `human` | LLM | LLM | LLM (diverse) | Daily software and document work where you steer and models grind in the background. |
| `pair` | `human` | `human` (or light) | `human` | LLM | You write the code or prose yourself and summon an adversarial AI Critic on demand. |
| `architect` | `human` | `human` | LLM | LLM | You author the Markdown plan and delegate implementation and review to models. |
| `reviewer` | `human` | LLM | LLM | `human` | Models plan and build while you occupy the Critic seat in plain English. |
| `autonomous` | LLM | LLM | LLM | LLM | Unattended sweeps, benchmarks, or overnight exploration with an LLM holding your principles. |

### Three Runner Backends

Each LLM stage supports three execution backends configured via `runner`.

1. **`agent` (default).** Spawns an isolated Hermes worker (`hermes chat --oneshot --format stream-json`) with tool access scoped by role and guarded by `pre_tool_call`. Best for real codebases, shell checks, and multi-file research.
2. **`fast`.** Calls Hermes's host-owned single-shot LLM router (`ctx.llm`) with zero subprocess startup overhead. Provider and model overrides respect Hermes's fail-closed plugin capability grants (`llm.provider_override`, `llm.model_override`). Best for quick copy reviews or lightweight plan critiques.
3. **`cli`.** Delegates a stage to an external local CLI harness (`codex`, `claude-code`, `opencode`) inside the exact same worktree and Critic loop.

### Three-Layer Configuration Precedence

Settings resolve predictably from most specific to most general.

1. **Per-run conversation or `/epac` flags** (highest precedence).
2. **Per-project `.epac.yaml`** at your repository root (saved automatically when you tell Hermes *"in this project, use Gemini 2.5 Pro for Planner and Actor, and Claude Opus 4.6 for Critic"*).
3. **Global plugin defaults** under `plugins.entries.epac.settings` in `~/.hermes/config.yaml` or the Hermes Desktop **Plugins -> EPAC** settings form.

```yaml
# Example .epac.yaml
track: auto
worktree: true
plan_max_rounds: 2
actor_max_rounds: 4
replan_max_rounds: 2
scanners: [bandit]
stages:
  expert:
    performer: human
  planner:
    performer: google/gemini-2.5-pro
    runner: agent
    reasoning: high
  actor:
    performer: google/gemini-2.5-pro
    runner: agent
    session: persistent
    reasoning: high
  critic:
    performer: anthropic/claude-opus-4-6
    runner: agent
    session: fresh
    reasoning: high
```

### Live Mid-Run Seat Swapping

Need stronger eyes on pass 2, or want to step into the Actor seat yourself after seeing the first draft? Swap any stage live without losing history.

```bash
/epac swap critic anthropic/claude-opus-4-6
/epac swap actor human
```

Or simply say *"swap Critic to Opus from here"* in chat.

---

## Chapter 8: Orchestration, Durable State, and Mechanical Guardrails

The EPAC engine (`epac/engine.py`) is an explicit, deterministic state machine backed by profile-scoped SQLite storage (`epac/store.py`).

### State Lifecycle (`RunPhase` and `RunStatus`)

A run moves through explicit phases (`init` -> `planning` -> `plan_critique` -> `acting` -> `output_critique` -> `expert_review` -> `shipped`), with clean branches for `expert_question`, `escalated`, `aborted`, and `failed`.

Every transition is persisted atomically before moving on.

- **Background execution.** Loops execute in background worker threads so your main Hermes chat stays responsive. You can start an EPAC run from Desktop, close the window, and receive or answer the Expert Brief from Telegram, Slack, Discord, CLI, or Desktop later.
- **Stall detection.** Before launching another Actor pass, the engine compares current `MUST_FIX` fingerprints against the previous round. Identical recurring defects automatically trigger `REPLAN` back to the Planner.
- **Zero-loss Retry.** If a provider returns a transient API error or timeout during `acting` or `output_critique`, EPAC records `failed_phase` and preserves every prior plan, critique, and workspace edit. Clicking **Retry** (or running `/epac retry`) resumes cleanly from the exact failed stage.
- **Schema repair retry.** If an LLM worker returns malformed JSON around an otherwise valid output, the engine extracts valid JSON envelopes (even on non-zero worker exit codes when a complete structured response was emitted) and performs a targeted repair retry before ever failing a stage.

### Storage Layout

All durable run data lives under `$HERMES_HOME/plugin-data/epac/`.

```text
~/.hermes/plugin-data/epac/
├── epac.db                        # Profile-scoped SQLite index (runs + versioned artifacts)
└── runs/
    └── <run_id>/
        ├── state.json             # Complete serialized RunState snapshot
        ├── live.json              # Atomic real-time worker telemetry (active phase, tool tail)
        ├── audit.jsonl            # Append-only post_tool_call audit stream
        ├── prompts/
        │   ├── planning_c1_r1.md
        │   ├── plan_critique_c1_r1.md
        │   ├── acting_c1_r1.md
        │   └── output_critique_c1_r1.md
        ├── logs/
        │   ├── planning_c1_r1.jsonl
        │   ├── plan_critique_c1_r1.jsonl
        │   ├── acting_c1_r1.jsonl
        │   └── output_critique_c1_r1.jsonl
        └── worktree/              # Isolated git worktree (code track) or draft folder (doc track)
```

---

## Chapter 9: Real-Time Observability (Live BPMN Flow and Execution Tracing)

Running multi-model loops in the background only feels trustworthy when you can see exactly what is happening at every second. EPAC v1.0 provides complete real-time observability across Desktop, Chat, and Terminal with **zero extra LLM tokens**.

![EPAC Live Monitor in Hermes Desktop](assets/epac-desktop-monitor.png)

### 1. Live Interactive BPMN / BPEL Process Flow

Open the **EPAC** page from the Hermes Desktop left sidebar. Across the top of any selected run sits a live, theme-native 5-node BPMN process diagram:

**`EXPERT` -> `PLANNER` ⇌ `PLAN CRITIC` -> `ACTOR` ⇌ `OUTPUT CRITIC` -> `EXPERT`**

- Each node displays the exact configured performer (`You (Human)`, `gemini-3.8-flash`, `claude-opus-4.6`), cumulative pass count, cumulative duration, and live status (`● LIVE`, `● YOUR TURN`, `✕ FAILED`, or green completion).
- Loopback arcs track real counts (`refine ×1`, `replan ×0`, `steered ×0`) and highlight active transitions.
- Clicking any node filters the Execution Trace directly to that stage. A **`Hide flow`** toggle and collapsible **`« Runs`** sidebar let you reclaim full screen height and width whenever you want deep reading space.

### 2. DevTools-Style Execution Trace Waterfall & Step Inspector

Below the BPMN diagram, the **`Trace & Logs`** tab splits into a compact left chronological waterfall rail and a wide right-hand **Step Inspector**.

- **Execution Trace Waterfall** lists every Guidance version, Planner pass, Plan Critic review, Actor pass, Output Critic review, Retry, and Ship event (plus a live ticking span while a worker is actively running) with proportional duration bars, tool counts, and token counts.
- **Step Inspector** reveals the full story of any selected step with zero raw JSON clutter:
  - Plain-English summaries, model badge, duration, token total, prompt cache hit percentage, and replayable Hermes `session_id`.
  - Context-rich stage views covering exact Plan task cards and design decisions for Planner passes, `MUST_FIX` blocking findings and Guidance Check scorecards for Critic passes, and clickable changed files plus Verification Checks for Actor passes.
  - **Plan Task Progress** automatically matches planned task files against real git deltas and live `write_file`/`patch` events so you see task completion update in real time.
  - **Complete Expandable Tool Call Trace** correlates every `tool_use` and `tool_result` from the worker's phase-scoped JSONL log so you can click any tool call to inspect its exact input arguments, millisecond duration, and output preview.
  - **Prompt Forensics** lets you expand the exact Markdown prompt sent to any stage.

### 3. Inline Chat Card, Dockable Pane, Statusbar, and CLI `watch`

- **Inline `::epac{id="<run_id>"}` card** embeds right inside your chat transcript so you see live progress, active tool calls, Critique highlights, 1-click **Play / Open**, **Retry**, **Steer**, and **Ship & Merge** without leaving your conversation.
- **Statusbar chip & dockable right pane** keep active runs one click away from any screen in Hermes Desktop.
- **Terminal streaming** via `hermes epac watch` tails live stage transitions and tool calls directly in any shell or tmux pane.
- **Context injection** via `@epac:latest` or `@epac:<run_id>` pulls a run's brief, diff, and Critic findings into any regular Hermes chat.

---

## Chapter 10: Governance, Security, and Getting Started

Auditability and governance in EPAC are not bolted on after the fact. They fall directly out of separating roles, persisting typed artifacts, enforcing `pre_tool_call` boundaries, and recording real diffs and tool logs.

### Accountability and Compliance Alignment

- **Clear human accountability.** AI stages are Responsible for bounded execution within their seat, while human Experts (or the human operators governing autonomous rosters) remain Accountable for intent and shipping decisions.
- **EU AI Act (Article 14).** Meaningful human oversight is operationalized through non-blocking Expert sign-off, `ASK_EXPERT` escalations, and isolated worktree staging where nothing hits `main` until approved.
- **NIST AI RMF & ISO 42001.** Versioned `.epac.yaml` configurations, `StageProvenance` metadata (exact model, provider, session ID, duration, token usage, commit hash), SARIF 2.1.0 security exports, and `audit.jsonl` tool logs satisfy audit and post-incident forensic needs out of the box.
- **OWASP Agentic Top 10.** Addressed mechanically via read-only Planner/Critic guards, Actor workspace containment, `.github/workflows` protection, anti-recursion blocking, and cross-model Critic review.

### Install in 30 Seconds

EPAC requires Python 3.11+ and Hermes Agent. No separate API keys or external orchestrators are needed because EPAC uses your existing Hermes providers.

```bash
hermes plugins install jthomason/epac
hermes plugins enable epac
hermes epac --help
```

*(If you plan to use `runner: fast` with explicit provider/model overrides, run `hermes plugins capabilities epac` to review and grant `llm.provider_override` and `llm.model_override` interactively.)*

### Your First Three Runs

#### 1. Conversational Software Feature (Classic EPAC)

Open any git repo in Hermes Desktop or CLI and talk naturally.

```text
In this project, let's use google/gemini-2.5-pro for Planner and Actor, and anthropic/claude-opus-4-6 for Critic.

Now use EPAC to add an HMAC-SHA256 webhook verifier module with constant-time signature comparison, 5-minute replay-window rejection, and full pytest coverage.
```

Watch the inline `::epac` card or open the **EPAC** sidebar page to follow the live BPMN diagram, Plan refinement, Actor tool calls, and Output Critic verification. When the Expert Brief arrives, review the diff and click **Ship & Merge** (or send follow-up guidance for Cycle 2).

#### 2. Pair Mode (You Write, AI Critiques)

```bash
/epac --preset pair --c anthropic/claude-opus-4-6 Refactor authentication middleware to support key rotation
```

Edit files directly in the worktree, then run `/epac done` to trigger an unbiased Critic pass on your real diff.

#### 3. Non-Code Document or Contract Review (`doc` Track)

```text
Use EPAC on ~/contracts/vendor-msa.pdf against our startup legal checklist. Flag uncapped liability, auto-renewal traps, and SLA carve-outs, and draft redline counter-language ready to email back. Use Opus to plan, Sonnet to draft, and Gemini to critique.
```

EPAC switches automatically to the `doc` track, iterates across versioned Markdown drafts (`iter-1.md`, `iter-2.md`), and delivers redline diffs showing exactly what the Critic caught between passes.

### Quick Command Reference

| Action | Natural Chat | Slash / CLI Shortcut |
|---|---|---|
| Start a loop | *"Use EPAC to build..."* | `/epac <guidance>` |
| Set project model roster | *"In this project use X for Planner/Actor and Y for Critic"* | `/epac project set --p X --a X --c Y` |
| Stream live activity | Open **EPAC** sidebar page | `hermes epac watch` |
| Steer mid-flight | *"Also exclude /health from rate limiting"* | `/epac steer "<note>"` |
| Swap a seat live | *"Swap Critic to Opus"* | `/epac swap critic <model\|human>` |
| Signal human Actor done | *"Ready for Critic"* | `/epac done` |
| Retry after transient failure | Click **Retry** in card or EPAC page | `/epac retry` |
| Inspect diff or log | Open **Changes** or **Trace & Logs** tab | `/epac diff` / `/epac log` |
| Accept and merge/export | *"Ship it"* or click **Ship & Merge** | `/epac ship` |

---

## Closing

> "The goal is not AI that does what we say. The goal is AI that does what we mean, within boundaries we set, for purposes we control, with evidence we can inspect. EPAC is an attempt to build that structure before the absence of it becomes a crisis."
>
> **James Thomason**

---

*EPAC for Hermes Agent Documentation. Better outputs through structured iteration. Auditability and governance as natural consequences.*
