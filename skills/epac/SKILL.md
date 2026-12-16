---
name: epac
description: "Run multi-model or human EPAC iterative refinement loops."
version: 1.0.0
author: James Thomason (jthomason), Hermes Agent
license: Apache-2.0
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [epac, multi-agent, review, planning, workflow]
    related_skills: []
---

# EPAC Operating Guide

Use this skill whenever the user wants to run an EPAC (Expert, Planner, Actor, Critic) refinement loop, configure per-project stage models, or steer an active EPAC run through natural conversation.

## When to Use

- The user says "use EPAC", "run EPAC on this", or asks for multi-stage / multi-model Plan-Act-Critique refinement.
- The user wants to set per-project models for Planner, Actor, Critic, or Expert (for example, "in this project use Gemini 2.5 Pro for Planner and Actor, and Claude Opus for Critic").
- The user wants to play one seat themselves (`human` as Expert, Planner, Actor, or Critic) while LLMs cover the remaining seats.
- Don't use for trivial one-line edits or quick factual questions where a single response is already right.

## Core Rules

1. **Preserve verbatim guidance.** Pass the user's actual goals and constraints into `epac_start(guidance=...)` without watering them down or forcing a long questionnaire.
2. **Never impersonate a human seat.** When a run returns `status: "awaiting_human"` or `status: "ready_for_expert"`, present the concise brief (and `::preview{file="..."}` loop card on Desktop when helpful) and wait for the real user's decision or input. Use `clarify` only for crisp choices when appropriate.
3. **Smart model selection.**
   - Inspect effective settings first with `epac_inspect(view="config")` when the user did not specify models.
   - Honor exact `provider/model` versions or Hermes aliases (`opus`, `sonnet`, `codex`, `gemini`, `deepseek`) named by the user.
   - If the user asks to configure models "for this project" or "in this repo", pass `save_project_config=True` (or `save_project_only=True` if no task was given yet) to `epac_start` so `.epac.yaml` is written cleanly at the project root.
   - If Actor and Critic resolve to the exact same model and no preference was stated, note the diversity warning briefly and offer a distinct Critic model if another provider is available.
4. **Keep chat responsive and visible.** Run multi-stage LLM loops with `background=True` by default unless the user explicitly asks to wait synchronously. On Hermes Desktop, immediately emit `::epac{id="<run_id>"}` on its own line in your reply after `epac_start` so the user gets a live auto-updating EPAC widget right in the thread (they can also open the **EPAC** page in the left sidebar or right pane).

## Procedure

1. **Configure project roster (if requested):** Call `epac_start(planner=..., actor=..., critic=..., expert=..., save_project_only=True)` and confirm the saved `.epac.yaml` path and stage lineup.
2. **Start a loop:** Call `epac_start(guidance=..., planner=..., actor=..., critic=..., expert=..., preset=..., background=True)` and report the run ID, active seats, and workspace/worktree branch.
   - Completion criterion: run ID, stage lineup, and workspace path reported to user.
3. **Steer or respond to human seats:**
   - Mid-flight guidance or follow-up after Expert Brief -> `epac_steer(run_id=..., action="steer", text=...)`.
   - Human Actor finished editing -> `epac_steer(run_id=..., action="done", text=...)`.
   - Human Planner submitted plan -> `epac_steer(run_id=..., action="respond", text=... or file_path=...)`.
   - Human Critic replied in plain English -> `epac_steer(run_id=..., action="respond", text=...)`.
   - Swap a seat mid-run -> `epac_steer(run_id=..., action="swap", stage=..., performer=...)`.
   - Approve and finalize -> `epac_steer(run_id=..., action="ship", ship_mode="merge"|"branch")`.
   - Completion criterion: updated phase/status and next action confirmed from tool output.
4. **Inspect outcomes:** Use `epac_inspect(run_id=..., view="brief"|"diff"|"log"|"sarif"|"card")` to surface the Refinement Log and real diff without dumping raw transcripts.

## Pitfalls

- Do not call `epac_*` tools if you are running as a spawned EPAC worker (they are automatically gated off via `EPAC_ACTIVE_ROLE`).
- Never claim a branch was merged or tests passed without verifying the `epac_steer` / `epac_inspect` tool output.

## Verification

- `epac_inspect(view="brief")` shows `status: "shipped"` (or the expected parked human stage) with non-empty `Refinement Log` entries and real diff/check evidence.
