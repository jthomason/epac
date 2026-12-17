# EPAC for Hermes Agent

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Hermes Plugin](https://img.shields.io/badge/hermes-native%20plugin-blue.svg)](https://hermes-agent.nousresearch.com/docs)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)

*Iterative multi-model and human-in-the-loop refinement for developers, writers, researchers, and builders inside Hermes Agent.*

[![EPAC Live Monitor in Hermes Desktop — click to watch the 70-second narrated demo](docs/assets/epac-desktop-monitor.png)](https://github.com/jthomason/epac/blob/main/docs/assets/epac-demo.mp4)

> **Watch the 70-second demo video** explaining how EPAC works and showing the live BPMN flow, Gantt execution waterfall, and 1-click ship in action ([play on GitHub](https://github.com/jthomason/epac/blob/main/docs/assets/epac-demo.mp4) · [direct MP4](https://raw.githubusercontent.com/jthomason/epac/main/docs/assets/epac-demo.mp4)).

> **Want the full deep dive?** This repository includes two complete companion books updated for the Hermes Agent v1.0 architecture. Read [The EPAC Guide (`docs/ebook.md`)](docs/ebook.md) for the ten-chapter practitioner handbook, or [The EPAC Pattern Specification (`docs/pattern.md`)](docs/pattern.md) for the formal architecture spec, artifact contracts, and governance mappings.

> **Coming from EPAC v0.1.x?** Version 1.0 is a ground-up rebuild of EPAC as a native [Hermes Agent](https://hermes-agent.nousresearch.com/docs) plugin. Earlier v0.1 releases were a standalone LangGraph and LiteLLM Python SDK with rigid YAML spec forms and fixed AI-only roles. Rebuilding natively on Hermes replaces that scaffolding with conversational guidance, configurable human-or-LLM seats at every stage, Critic refinement on both plans and outputs, real isolated git worktrees and doc redlines, mechanical `pre_tool_call` guardrails, and live BPMN/trace observability in Hermes Desktop. The original standalone SDK remains preserved at tag [`archive/v0.1.4-langgraph`](https://github.com/jthomason/epac/tree/archive/v0.1.4-langgraph).

---

## What Is EPAC?

EPAC (Expert, Planner, Actor, Critic) is a native Hermes Agent plugin that turns a single prompt into a structured, multi-stage refinement loop.

When you ask one AI agent to solve a hard problem in one shot, the same model plans, executes, and judges its own work inside the same crowded context window. It rationalizes its first instinct, misses edge cases buried in its own history, and hands you a draft you still have to debug by hand.

EPAC splits that work across four roles and cycles them until the output actually earns your sign-off.

- **Expert** sets the intent through plain or technical guidance and decides when the result is ready to ship.
- **Planner** reads your real workspace and turns your guidance into a concrete plan and definition of done.
- **Actor** executes that plan in an isolated workspace, writing real code, running real tests, or producing versioned drafts.
- **Critic** steps in with a fresh context window and (ideally) a different model family to challenge both the plan and the output until it believes the Expert will be satisfied.

Every seat in the loop can be a **human** or **any LLM Hermes can reach**. You can steer from the Expert seat while three different models iterate in the background, write the code yourself while an adversarial Critic hammers your diff, author the plan in plain Markdown while models implement and test it, or put an LLM in the Expert seat for unattended overnight runs.

---

## Why Use EPAC Instead of a Single Agent

- **No forms and no boilerplate.** You give natural guidance in chat, voice, or files. Your verbatim guidance stays pinned as the North Star for every stage so the loop never drifts away from what you actually meant.
- **The Critic refines every stage.** The Critic challenges the Planner's design *before* a line of code or prose is written, then verifies the Actor's real output against your guidance. If an implementation exposes a flawed assumption in the plan, the Critic sends the loop back to the Planner instead of letting the Actor patch around a bad design.
- **Different models and clean contexts.** Separating context windows breaks sunk-cost bias even on a single provider. Mixing model families (such as Opus planning, Codex building, and Gemini critiquing) removes correlated blind spots.
- **Real execution, not synthetic JSON.** In a git repository, EPAC runs inside a dedicated git worktree where the Actor edits real files and runs real tests while the Critic inspects the real diff. Outside git, EPAC switches to a versioned document workspace with redline diffs between passes.
- **Zero-JSON human seats.** When a human occupies any stage, you work in plain language, Markdown, or direct edits in your editor. EPAC handles all structure and handoffs behind the scenes.
- **Async loops you can steer live.** Multi-pass loops run in the background without freezing your chat. You see concise milestone updates, can drop new guidance mid-flight, and receive a crisp Expert Brief in Desktop, TUI, CLI, or your messaging gateway the moment the loop is ready for you.

---

## Install in 30 Seconds

EPAC uses the providers, OAuth logins, credential pools, and model aliases you already configured in Hermes. No extra API keys or external orchestrators are required.

```bash
hermes plugins install jthomason/epac
hermes plugins enable epac
```

Verify the install from your terminal or inside any Hermes chat.

```bash
hermes epac --help
```

---

## Step by Step Walkthrough 1 (Shipping a Code Feature)

Suppose you are in a FastAPI repository and want per-client rate limiting without breaking production if Redis blips. You do not need to memorize flags or commands. Just talk to Hermes naturally.

### 1. Tell Hermes what you want (and set models if you care)

Inside any Hermes chat (Desktop, TUI, CLI, or Slack/Telegram), talk to Hermes the way you already do.

```text
Hey, let's use EPAC on this repo. Add per-API-key Redis rate limiting (100 req/min sliding window, HTTP 429 with Retry-After). Fail open with a warning if Redis is unreachable, never log raw API keys, and keep existing routes untouched.
```

Hermes loads its bundled `epac` skill, inspects your configured providers, picks sensible defaults (choosing a different model family for the Critic whenever you have more than one configured), creates an isolated git worktree branch (`epac/a4f9c2/redis-rate-limiting`), and starts the loop in the background so your chat stays responsive.

Want specific model versions for a run or for an entire project? Just say so in plain English.

```text
In this project, let's use google/gemini-2.5-pro for Planner and Actor, and anthropic/claude-opus-4-6 for Critic.
```

Hermes saves that roster to the project (`.epac.yaml` or your local project settings) and uses those exact models on every future EPAC run in that repo. Prefer a zero-token shortcut? The `/epac` slash command does the exact same thing.

```text
/epac --p google/gemini-2.5-pro --a google/gemini-2.5-pro --c anthropic/claude-opus-4-6 Add per-API-key Redis rate limiting...
```

### 2. Watch Planner and Critic sharpen the plan first

Before any code is written, Planner reads your middleware stack, Redis client setup, and pytest layout, then drafts a plan. Critic (running in a fresh context window on a different model) immediately pressure-tests that plan against your guidance.

```text
[EPAC a4f9c2] Planner (gemini-2.5-pro) drafted a 4-task plan -> Critic (claude-opus-4-6) reviewing plan...
[EPAC a4f9c2] Critic flagged 1 plan gap -> Redis ZSET pipeline is non-atomic under concurrent bursts. Needs Lua script or atomic MULTI/EXEC.
[EPAC a4f9c2] Planner (gemini-2.5-pro) revised plan -> Critic approved plan (2 rounds, 38s).
```

That concurrency flaw was caught before the Actor wrote a single line of code.

### 3. Watch Actor and Critic iterate on real code and real tests

Actor implements the approved plan in the isolated worktree and runs `pytest`. Critic inspects the real `git diff`, runs the test suite itself, and runs any configured scanners (`bandit`, `semgrep`).

```text
[EPAC a4f9c2] Actor (gemini-2.5-pro) finished pass 1 (3 files changed, 9/9 pytest passing) -> Critic reviewing...
[EPAC a4f9c2] Critic (claude-opus-4-6) requested Actor revision (2 MUST_FIX items)
  1. middleware/rate_limit.py:64 catches redis.ConnectionError but not redis.TimeoutError (violates fail-open guidance).
  2. tests/test_rate_limit.py mocks Redis success only. Missing test proving fail-open when Redis times out.
[EPAC a4f9c2] Actor (gemini-2.5-pro) finished pass 2 (12/12 pytest passing) -> Critic reviewing...
[EPAC a4f9c2] Critic (claude-opus-4-6) SATISFIED -> Surfacing Expert Brief.
```

### 4. Read the Expert Brief and steer or ship

EPAC never dumps raw transcripts at you. It delivers a short brief showing the outcome, the exact diff, and the **Refinement Log** proving what the loop caught.

```text
EPAC Run a4f9c2 | Ready for Expert Review
Branch  epac/a4f9c2/redis-rate-limiting (4 files, +214 / -8)
Tests   12/12 passed (pytest)

Guidance Check
  [PASS] 100 req/min sliding window per API key with 429 + Retry-After
  [PASS] Fails open with warning on Redis ConnectionError and TimeoutError
  [PASS] API keys hashed with SHA-256 before Redis keys or log lines
  [PASS] Existing routes untouched

Refinement Log (what EPAC caught across passes)
  - Plan pass 1 -> 2   Replaced non-atomic ZSET sequence with atomic Lua sliding window
  - Code pass 1 -> 2   Added TimeoutError fail-open handling + 3 regression tests

Non-blocking Notes
  - Default window is configurable via RATE_LIMIT_PER_MIN env var (defaults to 100).
```

In Hermes Desktop, this arrives as an interactive card with **Ship**, **View Diff**, **Steer**, and **Swap Model** buttons. From any surface, just reply naturally to steer another cycle.

```text
Good, except exclude /health and /metrics from rate limiting and return X-RateLimit-Remaining on allowed responses.
```

Hermes feeds that in as Guidance v2. Planner, Actor, and Critic cycle again directly on the live worktree branch until the Critic is satisfied with the update. When you are happy with the result, just say `"ship it"` (or run `/epac ship`). Your main branch stayed untouched until you approved, and Hermes merges locally or opens a pull request straight from the worktree branch.

---

## Step by Step Walkthrough 2 (Writing, Research, and Contract Review)

EPAC works identically on non-code iterative work. Outside a git repository (or when working on documents), EPAC switches to a versioned artifact folder (`iter-1.md`, `iter-2.md`, ...) with clean redline diffs between passes and zero software-build noise.

```text
Let's run EPAC on ~/contracts/cloudvault-msa.pdf against our standard startup vendor policy. Flag uncapped liability, auto-renewal traps, and SLA loopholes, and draft redline counter-language I can send back today. Use Opus to plan, Sonnet to draft, and Gemini to critique.
```

1. **Planner (`opus`)** reads the contract structure and extracts a checklist of clauses to audit against your policy.
2. **Critic (`gemini`)** checks the audit checklist and spots that indemnification carve-outs and data-deletion timelines on termination were missing from the plan. Planner adds them.
3. **Actor (`sonnet`)** produces `iter-1.md` with flagged risks and proposed redlines.
4. **Critic (`gemini`)** cross-checks `iter-1.md` directly against the source PDF, finds that Section 7.4's force majeure clause quietly excuses SLA credits for third-party cloud outages, and sends the Actor back for pass 2.
5. **Actor (`sonnet`)** incorporates the Section 7.4 finding and tightens the redline language in `iter-2.md`.
6. **Critic (`gemini`)** signs off and surfaces your **Expert Brief** with the redline diff between pass 1 and pass 2 so you can see exactly what the second pass uncovered.

Reply with more guidance (`"soften the tone on section 5, we want to close this week"`) or tell Hermes to export the final document.

---

## Put a Human or Any Model in Any Seat

Every stage accepts `human`, any Hermes model alias (`opus`, `sonnet`, `codex`, `gemini`, `deepseek`), or any exact `provider/model` version string. Ask Hermes conversationally or use `/epac` directly.

| Recipe | Natural Chat | Slash Shortcut | When to use it |
|---|---|---|---|
| **Classic EPAC (default)** | `"Use EPAC to build X with Opus planning, Codex building, Gemini critiquing"` | `/epac --p opus --a codex --c gemini <guidance>` | You steer as Expert while distinct models plan, build, and critique. |
| **Project Roster** | `"In this project, use gemini-2.5-pro for Planner and Actor, and opus for Critic"` | `/epac project set --p gemini-2.5-pro --a gemini-2.5-pro --c opus` | Lock a repo's model lineup once in `.epac.yaml` so every run inherits it. |
| **Builder + AI Critic** | `"Let's use EPAC with me as Actor and Opus as Critic while I refactor auth"` | `/epac --a human --c opus <guidance>` | You write the code or prose yourself, then tell Hermes you are ready for adversarial review. |
| **Architect Mode** | `"Use EPAC with my plan in .hermes/plans/auth.md and let Codex + Gemini run it"` | `/epac --p human --plan .hermes/plans/auth.md` | You own the plan in plain Markdown and let Actor and Critic grind until it passes. |
| **Hands-On Reviewer** | `"Run EPAC on this feature, but put me in the Critic seat"` | `/epac --c human <guidance>` | Models plan and build while you critique in plain English and drive each pass. |
| **Fully Autonomous** | `"Run EPAC overnight with Opus as Expert, Sonnet planning, Codex acting, Gemini critiquing"` | `/epac --e opus --p sonnet --a codex --c gemini <guidance>` | An LLM holds your taste and principles in the Expert seat for unattended sweeps or benchmarks. |
| **Same Model, Fresh Context** | `"Use EPAC with Sonnet at every stage"` | `/epac --p sonnet --a sonnet --c sonnet <guidance>` | Only using one provider? Every stage still runs in an isolated context window with strict role boundaries. |

### How human seats feel

You never write JSON to play a role.

- **Human as Expert** gives natural guidance in chat, voice, or files, steers mid-flight, and ships when ready.
- **Human as Planner** writes plain Markdown or points at an existing plan file.
- **Human as Actor** edits real files in the workspace or draft folder and says `"ready for Critic"` (or `/epac done`). EPAC automatically snapshots your git diff and test output for the Critic.
- **Human as Critic** reads the diff or draft and replies in plain English (`"fail, missing empty-state handling in table.tsx"`). EPAC structures the feedback and immediately sends the Actor back to fix it.

### Swap seats mid-run

Need stronger eyes on a tricky review, or want to take over coding yourself after pass 1? Tell Hermes (`"swap Critic to Claude Opus"` or `"let me take over Actor from here"`) or run `/epac swap`.

```text
/epac swap critic anthropic/claude-opus-4-6
/epac swap actor human
```

---

## How the EPAC Loop Works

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
    │         │                  │   ACTOR   │   Real workspace/worktree │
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
                        Expert Brief + Refinement Log
                       (Ship, or send new guidance -> repeat)
```

### Safeguards That Keep Loops Sharp (Not Noisy)

1. **Severity discipline.** The Critic classifies every finding as either `MUST_FIX` (violates Expert guidance, fails a test or behavior check, introduces a real bug or security flaw, or omits a core requirement) or `SUGGESTION` (optional polish). Only `MUST_FIX` items block progress.
2. **No moving goalposts.** On pass 2 and beyond, the Critic verifies that previous `MUST_FIX` items were genuinely resolved and checks for newly introduced regressions. It is barred from inventing fresh stylistic nitpicks it ignored on pass 1.
3. **Automatic stall-to-replan.** If the same `MUST_FIX` item fails twice in a row, EPAC stops burning Actor iterations and triggers `REPLAN` back to the Planner (or escalates to the Expert with a clear summary of the deadlock).
4. **Mechanical role boundaries.** Hermes's `pre_tool_call` hook enforces stage permissions inside every spawned LLM worker. Planner and Critic are mechanically read-only on repository files, Actor is contained to the run's workspace and blocked from modifying CI workflows (`.github/workflows`, `.github/actions`) or running `git push`, and orchestration tools are hidden inside workers so loops can never spawn recursively.
5. **Immutable North Star.** Every prompt across every stage pins the Expert's verbatim guidance at the top so iterative passes always pull toward your actual goal.

---

## Built for Everyday Hermes Workflows

### Slash Commands and Operator CLI

Every command works identically as `/epac ...` inside Hermes chat (zero LLM tokens spent on control actions) and as `hermes epac ...` from your terminal, scripts, or cron jobs.

```bash
# Start a loop with defaults or per-stage overrides
/epac <guidance>
/epac --p opus --a codex --c gemini <guidance>
/epac --fast <guidance>           # lightweight single-shot Critic/Planner mode

# Steer a running loop without restarting it
/epac steer "Use SQLite instead of Postgres for local state"

# Respond to a human seat or Expert Brief
/epac ship                        # accept and merge or export
/epac done                        # signal human Actor work is ready for Critic
/epac <feedback text>             # give Expert v2 guidance or human Critic notes

# Inspect, watch, retry, swap, or stop
/epac status                      # live progress, iteration, token usage
/epac watch                       # stream live worker tool calls in terminal
/epac diff                        # current git diff or draft redline
/epac log                         # full Refinement Log and audit timeline
/epac retry                       # resume a failed run from the failed stage
/epac swap <stage> <performer>    # switch any stage between human and any model
/epac list                        # list active and past runs
/epac stop                        # abort active run cleanly
```

### Native Hermes Integrations

- **Live Hermes Desktop Monitor (`EPAC` page + inline `::epac` card).** Hermes Desktop ships with a full native plugin view featuring a live interactive BPMN process diagram (`Expert -> Planner <-> Plan Critic -> Actor <-> Output Critic -> Expert`), a DevTools-style Execution Trace Waterfall, a Step Inspector with expandable tool calls and inputs/outputs, live Plan Task Progress, color diffs, 1-click **Play/Open**, **Retry**, **Ship**, and **Steer**, plus an auto-updating inline `::epac` card right inside your chat session.
- **Context Reference `@epac`.** Mention `@epac:latest` or `@epac:<run_id>` in any regular Hermes conversation to inject the run's brief, diff, and Critic findings directly into context.
- **Background Runs Across Surfaces.** Start a loop from Desktop or your terminal, walk away, and approve or steer it from Telegram, Slack, Discord, or iMessage through the Hermes gateway.
- **Durable SQLite State.** All runs, versioned artifacts, diffs, session IDs, token counts, and audit logs live in profile-scoped Hermes plugin storage (`$HERMES_HOME/plugin-data/epac/`). Restart Hermes or resume a loop days later without losing a single pass.
- **Session Replay.** Every LLM stage records its Hermes `session_id`, so you can open or resume any Planner, Actor, or Critic session to inspect its exact reasoning and tool calls.

---

## Configuration

Configuration resolves in three layers (each layer overrides the one below it).

1. **Per-run conversation or flags** (anything you ask Hermes in chat or pass to `/epac`)
2. **Per-project `.epac.yaml`** in your repository root (created automatically when you tell Hermes `"in this project, use X for Planner and Actor, and Y for Critic"`)
3. **Global defaults** in the Hermes Desktop **Plugins -> EPAC** settings form, or under `plugins.entries.epac.settings` in `~/.hermes/config.yaml`

```yaml
# Example .epac.yaml (or global plugins.entries.epac.settings in ~/.hermes/config.yaml)
track: auto               # auto | code | doc
worktree: true            # isolated git worktree per code run
plan_max_rounds: 2        # Planner <-> Critic cap
actor_max_rounds: 4       # Actor <-> Critic cap
replan_max_rounds: 2      # Critic -> Planner cap
scanners: [bandit]        # optional Critic SAST tools (bandit, semgrep, sarif)
stages:
  expert:
    performer: human
  planner:
    performer: google/gemini-2.5-pro
    runner: agent         # agent (full Hermes tools) | fast (single-shot)
    reasoning: high
  actor:
    performer: google/gemini-2.5-pro
    runner: agent
    session: persistent   # keeps context across Critic revision passes
    reasoning: high
  critic:
    performer: anthropic/claude-opus-4-6
    runner: agent
    session: fresh        # clean unbiased eyes every pass
    reasoning: high
```

### Runner Modes

Each LLM stage supports three runner modes.

- **`agent` (default)** runs an isolated Hermes agent (`hermes chat --oneshot --format stream-json`) with full tool access scoped by role and guarded by `pre_tool_call`. Ideal for reading real codebases, editing files, and running real tests.
- **`fast`** runs a single-shot structured completion through Hermes's host-owned LLM router (`ctx.llm`) with zero subprocess overhead. Ideal for quick prose critiques, copy reviews, or lightweight plan checks.
- **`cli` (optional)** delegates a stage to an external local coding harness (`codex`, `claude-code`, `opencode`) inside the exact same worktree and EPAC Critic loop.

### Presets

Switch workflows in one flag without editing config.

```text
/epac --preset classic <guidance>         # Expert=human, P/A/C=configured LLMs
/epac --preset pair <guidance>            # Expert=human, Actor=human, Critic=LLM
/epac --preset architect <guidance>       # Expert=human, Planner=human, A/C=LLMs
/epac --preset reviewer <guidance>        # Expert=human, Critic=human, P/A=LLMs
/epac --preset autonomous <guidance>      # All four stages on configured LLMs
```

---

## The EPAC Books

EPAC ships with two full-length companion documents in `docs/` that cover both day-to-day craft and formal enterprise systems architecture.

### 1. [The EPAC Guide for Hermes Agent (`docs/ebook.md`)](docs/ebook.md)

A ten-chapter practitioner ebook written for developers, writers, researchers, and team leads who want to get the most out of multi-model refinement loops.

- **Chapters 1 and 2** break down why single-shot agents hit a quality ceiling (intent drift, sunk-cost self-review, discarded iteration) and how EPAC's Hermes-native architecture solves it without bureaucratic forms.
- **Chapters 3 through 6** go deep into each role (Expert, Planner, Actor, Critic), showing how verbatim guidance stays pinned as the North Star, why Plan Critique catches structural bugs before code is written, how real git worktrees and doc redlines replace synthetic JSON, and how Critic verdicts (`SATISFIED`, `REFINE`, `REPLAN`, `ASK_EXPERT`) keep loops sharp.
- **Chapters 7 and 8** explain configurable human and LLM seats, presets (`classic`, `pair`, `architect`, `reviewer`, `autonomous`), runner modes (`agent`, `fast`, `cli`), three-layer `.epac.yaml` precedence, durable SQLite state, and mechanical `pre_tool_call` guardrails.
- **Chapters 9 and 10** walk through zero-token real-time observability (the live BPMN diagram, Execution Trace Waterfall, Plan Task Progress checklist, and Tool Call Inspector), governance alignment, and complete step-by-step runs.

### 2. [The EPAC Pattern Specification v2.0 (`docs/pattern.md`)](docs/pattern.md)

A formal software and systems architecture pattern specification modeled after Hohpe and Woolf's *Enterprise Integration Patterns*, written for architects, security engineers, and compliance reviewers.

- **Problem, Forces, and Solution** formally define the tensions between speed, autonomy, oversight, and quality, along with the full five-node BPMN loop topology and Critic verdict algebra.
- **Convergence and Anti-Thrashing Guarantees** specify binary severity discipline (`MUST_FIX` vs `SUGGESTION`), the Pydantic verdict invariant, no-moving-goalposts rules, fingerprint-based stall detection into automatic `REPLAN`, and mid-run recovery.
- **Artifact Contracts and Mechanical Enforcement** document every Pydantic v2 schema (`GuidanceVersion`, `PlanArtifact`, `ActorOutput`, `CritiqueArtifact`, SARIF 2.1.0, `StageProvenance`, `RunState`), `pre_tool_call` / `post_tool_call` runtime boundaries, and `live.json` / `trace.py` observability internals.
- **Governance and Regulatory Mapping** include the RACI accountability matrix and concrete mappings to EU AI Act Article 14, NIST AI RMF, ISO/IEC 42001, and the OWASP Agentic Top 10.

### 3. [arXiv-Style Technical Paper (`docs/paper/`)](docs/paper/epac-paper.md)

A formal computer science preprint (*EPAC: A Configurable-Seat Expert-Planner-Actor-Critic Architecture for Verifiable Multi-Model Agentic Refinement*, `cs.AI` / `cs.SE` / `cs.MA`) available as [typeset PDF (`epac-arxiv.pdf`)](docs/paper/epac-arxiv.pdf), [LaTeX source (`epac-arxiv.tex`)](docs/paper/epac-arxiv.tex), and [Markdown (`epac-paper.md`)](docs/paper/epac-paper.md). Covers motivation, prior art (Konda and Tsitsiklis, PACMAN, ReAct, Self-Refine, Reflexion, CRITIC, CriticGPT, Multiagent Debate, MetaGPT, AutoGen, Gao and Juluri), formal role and verdict algebra, finite-termination proof, mechanical tool guardrails, real execution telemetry, and a compute-matched empirical evaluation protocol.

### 4. [Enterprise EPAC Conceptual Design Document (`docs/enterprise-architecture.md`)](docs/enterprise-architecture.md)

An enterprise systems architecture and operating model blueprint for systematizing EPAC across an entire organization (engineering, security, legal, finance, and operations). Covers the three-plane reference architecture (Control Plane, Zero-Trust MicroVM Execution Fleet + MCP Tool Policy Gateway, Intelligence & Critic Registry), Multi-Critic Panels, Signed Provenance Bundles, Risk Tiers 0 through 4, Defect-to-Skill Distillation, Critic Calibration Harnesses, and a four-phase rollout playbook.

---

## Prior Work and Inspiration

The iterative separation of planning, execution, and independent evaluation draws on established research.

- **Actor-Critic Architectures** (Konda & Tsitsiklis, NeurIPS 1999) introduced separating the policy actor from an independent evaluator providing corrective signal.
- **PACMAN** (Lyu et al., 2019) extended Actor-Critic with an explicit Planner and human feedback loop.
- **Gao & Juluri** (arXiv 2601.05016, 2026) demonstrated that structured Planner-Actor-Critic iteration consistently outperforms single-shot LLM prompting on complex synthesis tasks.
- **Andrew Ng's Agentic Design Patterns** (Reflection, Tool Use, Planning, Multi-Agent) and the **OWASP Top 10 for Agentic Applications**.

---

> "The goal is not AI that does what we say. The goal is AI that does what we mean, within boundaries we set, for purposes we control, with evidence we can inspect."
>
> **James Thomason**

---

## License and Citation

Apache 2.0. See [LICENSE](LICENSE).

```bibtex
@software{thomason2026epac,
  author  = {Thomason, James},
  title   = {EPAC: Expert-Planner-Actor-Critic Plugin for Hermes Agent},
  year    = {2026},
  url     = {https://github.com/jthomason/epac},
  license = {Apache-2.0}
}
```
