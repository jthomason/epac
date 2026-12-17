# EPAC: A Configurable-Seat Expert-Planner-Actor-Critic Architecture for Verifiable Multi-Model Agentic Refinement

**James Thomason**  
`james@thomason.io` · `https://github.com/jthomason/epac`  
*Preprint (cs.AI / cs.SE / cs.MA) · December 2026*  
*LaTeX source: [`epac-arxiv.tex`](epac-arxiv.tex) · Typeset PDF: [`epac-arxiv.pdf`](epac-arxiv.pdf)*

---

## Abstract

Large language model (LLM) agents increasingly perform complex, multi-step engineering and analytical tasks across real codebases and document repositories. Despite rapid improvements in base-model capability, single-agent execution remains vulnerable to three structural failure modes. Intent drifts progressively over long tool trajectories, intrinsic self-correction within a shared context window fails to reliably surface errors, and unverified assumptions accumulate across editing passes. Conversely, heavyweight multi-agent governance frameworks frequently impose rigid specification schemas and blocking manual gates that practitioners bypass in routine work.

We present **EPAC** (Expert, Planner, Actor, Critic), an open-source multi-stage agentic refinement architecture and native Hermes Agent plugin. EPAC decomposes iterative synthesis into four strictly bounded roles whose seats are independently configurable as either a human operator or any reachable LLM runner, and are hot-swappable mid-execution. Rather than limiting evaluation to post-hoc code review, EPAC interposes an independent, clean-context Critic after *both* planning and execution, governed by a four-verdict algebra (`SATISFIED`, `REFINE`, `REPLAN`, `ASK_EXPERT`), binary finding severity discipline, normalized defect fingerprinting for automatic stall detection, and mechanical runtime tool guards (`pre_tool_call` and `post_tool_call`) over isolated git worktrees and versioned document workspaces. We further introduce a zero-extra-token observability model that reconstructs an interactive five-node BPMN process graph, a cascading Gantt execution-trace waterfall, correlated tool-call forensics, and live plan-task progress directly from persisted worker event streams. We formalize the EPAC state machine, situate the design within the literature on actor-critic learning, verbal reflection, tool-interactive critiquing, and multi-agent software engineering, present verified telemetry from a real end-to-end execution trace, and outline a compute-matched empirical evaluation protocol.

---

## 1. Introduction

Autonomous language agents have progressed from single-turn code completion to multi-turn tool-using systems capable of navigating repositories, editing multiple files, executing test harnesses, and synthesizing structured technical reports [Yao et al., 2023]. Yet operational experience reveals a persistent reliability gap between what frontier models can produce in principle and what single-agent trajectories deliver in practice.

When a single agent plans, implements, and reviews its own work within one monotonically growing context window, three structural pathologies compound.

1. **Intent drift without an immutable reference.** As tool outputs, stack traces, and local workarounds fill the context window, the effective objective shifts from the user's stated goal toward whatever satisfies immediate local heuristics (for example, weakening unit assertions to make a failing test suite pass).
2. **Failure of intrinsic self-correction.** Empirical studies demonstrate that LLMs struggle to reliably correct their own reasoning without external feedback signals, and can even degrade valid initial solutions under naive self-reflection [Huang et al., 2024]. Within a shared trajectory, a model retains its prior rationalizations and exhibits correlated blind spots when auditing its own output.
3. **Unstructured, non-accumulating iteration.** When a human operator detects a defect and reprompts from scratch, the diagnostic evidence from earlier attempts, the architectural rationale behind design choices, and the proof of regression freedom are discarded at the end of the session.

At the opposite extreme, early enterprise workflow proposals attempted to cure agent unreliability with upfront formal specification wizards (such as mandatory multi-field YAML schemas and Gherkin acceptance tables) combined with mandatory human gates at every stage boundary. While theoretically auditable, such designs impose severe interaction friction that pushes builders back toward ad-hoc single-shot prompting.

This paper introduces **EPAC** (Expert, Planner, Actor, Critic), a role-separated refinement architecture engineered to capture the quality compounding of multi-model adversarial iteration while preserving natural, low-friction human interaction. Implemented as a native Manifest v2 plugin for Hermes Agent (`https://github.com/jthomason/epac`), EPAC makes five primary contributions.

- **Uniform Configurable-Seat Binding.** Every role in `{Expert, Planner, Actor, Critic}` binds independently to either a human operator (interacting without raw JSON or forms) or a specific LLM/runner backend (`agent`, `fast`, or external `cli` harness), with live mid-run seat swapping.
- **Two-Loop Critic Refinement with Structural Replanning.** An independent, fresh-context Critic evaluates *both* the Planner's architectural plan prior to implementation and the Actor's grounded workspace output after execution. A typed four-verdict algebra (`SATISFIED`, `REFINE`, `REPLAN`, `ASK_EXPERT`) combined with fingerprint-based stall detection routes structural deadlocks back to the Planner rather than burning fruitless Actor passes.
- **Mechanical Runtime Role Isolation.** Rather than relying on prompt-level compliance, role boundaries (read-only Planner and Critic, strict worktree containment and CI-workflow protection for Actor, anti-recursion) are enforced mechanically via host `pre_tool_call` interception and recorded in an append-only `post_tool_call` audit log.
- **Dual Grounded Workspace Tracks.** EPAC automatically isolates software engineering runs in run-scoped git worktrees (computing ground-truth diffs, verification outputs, and optional SARIF 2.1.0 static analysis findings) and non-code synthesis runs in versioned Markdown draft directories with consecutive redline diffs.
- **Zero-Token Real-Time Observability.** From persisted worker JSONL streams, prompt archives, and durable SQLite run state, EPAC derives a live five-node BPMN process diagram, a cascading Gantt execution-trace waterfall, correlated tool-call timings, and automated plan-task completion tracking with zero additional LLM inference calls.

---

## 2. Background and Prior Art

EPAC synthesizes insights from five distinct research threads across reinforcement learning, test-time LLM refinement, tool-grounded critique, multi-agent systems, and human-in-the-loop oversight.

### 2.1 Actor-Critic Foundations and Human-Centered PAC Loops

In reinforcement learning, Konda and Tsitsiklis [1999] established two-timescale actor-critic methods, decoupling policy execution (the Actor) from value estimation (the Critic) to reduce update variance and stabilize convergence. Lyu et al. [2019] extended this separation into **PACMAN**, a hybrid symbolic-RL Planner-Actor-Critic framework incorporating human teaching into policy learning. More recently, Gao and Juluri [2026] applied a Planner-Actor-Critic loop with human supervision to LLM-driven 3D modeling over Blender MCP, demonstrating gains in geometric accuracy and task completion over single-prompt baselines while identifying two open failure modes. Actors can disregard Critic feedback after roughly three iterations, and human directives can be constrained or ignored by autonomous agents. EPAC directly addresses both limitations through pinned verbatim guidance, binary `MUST_FIX` invariants, fingerprint-based `REPLAN` transitions, and mechanical host guardrails.

### 2.2 Test-Time Self-Refinement and Its Limits

Madaan et al. [2023] introduced **Self-Refine**, showing that iterative feedback and refinement with a single LLM improves generation quality without parameter updates. Shinn et al. [2023] proposed **Reflexion**, maintaining verbal self-reflections in an episodic memory buffer to guide subsequent trials across coding and decision-making benchmarks. Crucially, however, Huang et al. [2024] demonstrated that *intrinsic* self-correction (without external ground-truth signals or oracle stopping criteria) fails to reliably improve reasoning and can degrade initial answers. Subsequent work by Gou et al. [2024] (**CRITIC**) showed that grounding critique in external tool verification (interpreters, search, test execution) restores reliable correction. EPAC operationalizes this finding structurally. Critics inspect real workspace diffs, executed test outputs, and static analyzers rather than ungrounded natural-language claims, and operate in fresh context windows across distinct model families to break correlated error modes.

### 2.3 Dedicated Critic Models and Multi-Agent Debate

McAleese et al. [2024] trained **CriticGPT** via RLHF specifically to identify bugs in LLM-generated code, finding that human-critic teams caught substantially more defects with lower hallucination rates than either humans or critics alone. Du et al. [2024] explored multi-agent debate, where multiple model instances propose and critique answers over rounds to improve factuality and reasoning. Unlike symmetric debate where peers negotiate free-form prose without differentiated write permissions, EPAC imposes asymmetric, capability-bounded roles. Only the Actor mutates the isolated workspace, only the Planner authors structural plans, and only the Critic issues typed blocking verdicts.

### 2.4 Multi-Agent Software Engineering Frameworks

**MetaGPT** [Hong et al., 2024] encodes Standardized Operating Procedures (SOPs) across specialized software roles communicating via structured artifacts in a shared message pool. **AutoGen** [Wu et al., 2024] provides programmable multi-agent conversation patterns supporting human proxy agents and tool execution. EPAC shares MetaGPT's commitment to typed inter-stage artifacts and AutoGen's support for human-or-LLM participation, while contributing four operational mechanisms absent from prior frameworks: uniform hot-swappable human/LLM seat binding on every role without JSON entry, Critic refinement prior to implementation (`plan_critique`) paired with automated stall-driven `REPLAN`, host-enforced `pre_tool_call` mechanical isolation inside live git worktrees, and zero-token Gantt waterfall and BPMN execution tracing.

| System | Plan Critique Pre-Execution | Cross-Model Clean Critic | Any Seat Human/LLM | Auto Replan | Mechanical Tool Guards | Live Trace / Waterfall |
|---|---|---|---|---|---|---|
| ReAct [Yao et al., 2023] | No | No | No | No | No | No |
| Self-Refine [Madaan et al., 2023] | No | No | No | No | No | No |
| Reflexion [Shinn et al., 2023] | No | No | No | No | No | No |
| CRITIC [Gou et al., 2024] | No | No | No | No | Tool-grounded | No |
| Multiagent Debate [Du et al., 2024] | No | Optional | No | No | No | No |
| MetaGPT [Hong et al., 2024] | SOP handoff | Optional | Partial | Limited | Prompt-level | Logs |
| AutoGen [Wu et al., 2024] | User-defined | Optional | Proxy | User-defined | Sandbox opt. | Logs |
| PACMAN-3D [Gao & Juluri, 2026] | No | No | Supervisor | Plan edit | MCP toolset | Scene sync |
| **EPAC (Ours)** | **Yes** | **Yes (default)** | **Yes (all 4)** | **Yes (stall)** | **Yes (hooks)** | **Yes (0-tok)** |

---

## 3. The EPAC Architecture

### 3.1 Formal Role Model and Seat Binding

Let $\mathcal{R} = \{E, P, A, C\}$ denote the four bounded roles: **Expert** ($E$), **Planner** ($P$), **Actor** ($A$), and **Critic** ($C$). A run roster is a mapping:

$$\rho : \mathcal{R} \longrightarrow \mathcal{B}, \qquad \mathcal{B} = \{\textsc{Human}\} \cup \bigl(\{\texttt{agent}, \texttt{fast}, \texttt{cli}\} \times \mathcal{M} \times \mathcal{S}\bigr)$$

where $\mathcal{M}$ is the set of reachable provider/model pairs (preserving router-scoped identifiers such as `google/gemini-2.5-pro` and `anthropic/claude-opus-4-6`) and $\mathcal{S} = \{\texttt{fresh}, \texttt{persistent}\}$ denotes session memory policy. Crucially, $\rho$ is mutable between stage boundaries via live seat swapping (`swap(r, b)`) without invalidating persisted artifacts or workspace state.

- **Expert ($E$)** supplies immutable verbatim natural-language guidance $g_v \in \mathcal{G}$ (version $v \ge 1$), optional mid-flight steering injections, answers to `ASK_EXPERT` escalations, and final shipping authorization.
- **Planner ($P$)** inspects the real workspace read-only and maps $(g_v, \mathcal{W}, \Delta_{\text{steer}}, F_{\text{prev}})$ to a typed `PlanArtifact` $\Pi = (\text{summary}, \text{DoD}, [t_1, \dots, t_k], \text{decisions}, \text{risks})$ where every task $t_i$ declares explicit target file paths $\text{files}(t_i)$ and concrete verification criteria.
- **Actor ($A$)** executes $\Pi$ inside an isolated workspace $\mathcal{W}_{\text{run}}$ (defaulting to `session = persistent` within a cycle so revision passes preserve working context and prompt-cache locality), producing real filesystem edits and executed verification checks $O = (\text{summary}, \Delta_{\text{files}}, \mathcal{V}_{\text{checks}}, h_{\text{commit}})$.
- **Critic ($C$)** evaluates either $\Pi$ (during `plan_critique`) or $(O, \text{diff}(\mathcal{W}_{\text{run}}), \mathcal{V}_{\text{checks}}, \mathcal{S}_{\text{SAST}})$ (during `output_critique`) strictly against the pinned North Star $g_v$, defaulting to `session = fresh` and a distinct model family from Planner and Actor.

### 3.2 Two-Loop State Machine and Verdict Algebra

```text
                       ┌──── refine (<= R_plan) ────┐          ┌──── refine (<= R_act) ────┐
                       ▼                            │          ▼                           │
  ┌──────────┐  g_v  ┌───────────┐   Pi   ┌─────────┴───┐ Sat ┌───────────┐ O,diff ┌───────┴───────┐
  │  EXPERT  ├──────►│  PLANNER  ├───────►│ PLAN CRITIC ├────►│   ACTOR   ├───────►│ OUTPUT CRITIC │
  │Human/LLM │       │ Read-only │        │  (gateway)  │     │ Isolated  │        │   (gateway)   │
  └────▲─────┘       └─────▲─────┘        └─────────────┘     └───────────┘        └───────┬───────┘
       │                   └──────────────── REPLAN / Stall (<= R_replan) ─────────────────┤
       └─────────────────────────── SATISFIED -> Expert Brief (Ship or g_{v+1}) ───────────┘
```

**Definition 1 (Critique Artifact and Verdict Invariant).** A `CritiqueArtifact` $K = (\text{target}, v, r, G, F, \text{fb}, q)$ carries verdict $v \in \{\textsc{Satisfied}, \textsc{Refine}, \textsc{Replan}, \textsc{AskExpert}\}$ and typed findings $F$. Each finding $f \in F$ carries binary severity $\sigma(f) \in \{\textsc{MustFix}, \textsc{Suggestion}\}$ and a normalized defect fingerprint:

$$\phi(f) = \mathrm{norm}(\text{category}(f)) \,\Vert\, \mathrm{norm}(\text{location}(f)) \,\Vert\, \mathrm{norm}_{64}(\text{message}(f))$$

Schema validation mechanically enforces the **Verdict Invariant**:

$$F_{\text{block}}(K) := \{f \in F : \sigma(f) = \textsc{MustFix}\} \neq \varnothing \implies v \neq \textsc{Satisfied}$$

Any Critic response declaring `SATISFIED` alongside a non-empty blocking set is automatically downgraded to `REFINE` at deserialization.

### 3.3 Convergence, Anti-Thrashing, and Stall Escalation

EPAC prevents unbounded review loops and Actor deadlocks through four mechanisms.

1. **Binary Severity Filtering.** Only `MUST_FIX` findings can block stage advancement. Non-blocking `SUGGESTION` notes surface in the Expert Brief without triggering extra rounds.
2. **Goalpost Stabilization.** On round $r \ge 2$, the Critic receives the exact prior blocking set $F_{\text{block}}(K_{r-1})$ and verifies genuine closure and regression freedom rather than introducing unrelated stylistic complaints omitted on round 1.
3. **Fingerprint-Based Stall Detection into Automatic `REPLAN`.** Let $\Phi_r = \{\phi(f) : f \in F_{\text{block}}(K_r)\}$. Whenever $\Phi_r \cap \Phi_{r-1} \neq \varnothing$, the orchestrator stops burning local Actor passes and routes the recurring diagnosis back to the Planner via `REPLAN`.
4. **Finite Termination and Zero-Loss Retry.** Hard caps $(R_{\text{plan}}, R_{\text{act}}, R_{\text{replan}})$ bound every inner cycle to at most $(R_{\text{replan}} + 1)(2R_{\text{plan}} + 2R_{\text{act}})$ stage invocations before reaching a terminal or human-parked state. Transient runtime failures persist `failed_phase`, allowing idempotent 1-click resumption without losing approved plans or worktree edits.

---

## 4. System Implementation on Hermes Agent

EPAC ships as a native Hermes Agent Manifest v2 plugin (`plugin.yaml`, `epac/plugin.py`) with three lean conversational tools (`epac_start`, `epac_steer`, `epac_inspect`), a three-line system-prompt hint, a bundled `epac:epac` skill, zero-token `/epac` and `hermes epac` operator controls, and an `@epac:<run_id>` context reference.

### 4.1 Mechanical Runtime Guardrails (`pre_tool_call` / `post_tool_call`)

Every spawned worker (`hermes chat --oneshot --format stream-json`) runs under host `pre_tool_call` interception (`epac/guard.py`):

- **Anti-Recursion.** All `epac_*` orchestration tools are hidden and blocked inside worker sessions.
- **Read-Only Planner and Critic.** `write_file`, `patch`, and mutating shell invocations are mechanically denied.
- **Actor Containment.** All file mutations are canonicalized and verified to reside strictly inside `EPAC_WORKSPACE` (an isolated run-scoped git worktree branch `epac/<run_id>/<slug>` on `code` track, or a versioned draft folder `iter-N.md` on `doc` track). Writes targeting `.github/workflows` or `.github/actions`, and shell invocations performing `git push` or destructive resets, are blocked prior to Critic review and Expert sign-off.
- **Immutable Audit Trail.** Every executed tool call appends a JSONL record to `audit.jsonl`.

### 4.2 Zero-Token Real-Time Observability

Without issuing any additional LLM calls, EPAC derives live observability directly from `state.json`, `live.json` (updated atomically from worker `stream-json` events), phase-keyed logs (`logs/{phase}_c{cycle}_r{round}.jsonl`), and prompt archives (`prompts/{phase}_c{cycle}_r{round}.md`). Exposed through `plugin.epac.trace` to the native Hermes Desktop plugin (`desktop/plugin.js`), this feeds four synchronized views.

1. Interactive five-node BPMN SVG with live pass counts, durations, active edges, and loopback counters (`refine`, `replan`, `steer`).
2. Cascading Gantt execution-trace waterfall computed over *active execution time* (preventing long human waits from collapsing LLM bars) with time-ruler quarter ticks and per-tool mini waterfall spark bars.
3. Correlated `tool_use` / `tool_result` step inspector with expandable input arguments, millisecond durations, output previews, replayable Hermes `session_id`, and collapsible exact prompts.
4. Automated Plan Task Progress matching planned `task.files` against real git deltas and live `write_file` / `patch` touches.

---

## 5. Illustrative Execution Trace and System Telemetry

Table 2 reports verified persisted telemetry from a single complete `code`-track execution (`run_id = a7a52e6e`, building a self-contained single-file HTML5 Canvas arcade game, *Orbital Drift*, with 60fps delta-time physics, HiDPI scaling, procedural Web Audio SFX, progressive asteroid waves, and automated verification) under a classic seat roster (human Expert, cross-family frontier Planner/Actor, independent frontier Critic on a separate model family).

| Phase / Event | Node | Duration | Waterfall Span | Tool Calls | Outcome / Transition |
|---|---|---|---|---|---|
| Expert Guidance v1 | Expert | 0.0 s | 0.0% (milestone) | 0 | Pinned verbatim North Star |
| Planner pass 1 | Planner | 75.6 s | 0.0% - 11.3% | 3 | Drafted 6-task architecture |
| Plan Critic r1 | Plan Critic | 53.0 s | 11.3% - 19.3% | 22 | `REFINE` (2 `MUST_FIX` gaps) |
| Planner pass 2 | Planner | 82.8 s | 19.3% - 31.7% | 8 | Resolved both `MUST_FIX` items |
| Plan Critic r2 | Plan Critic | 42.2 s | 31.7% - 38.0% | 4 | `SATISFIED` (12/12 checks) |
| Transient Fault | Engine | 0.0 s | 38.0% (milestone) | 0 | Persisted `failed_phase = acting` |
| 1-Click Retry | Actor | 0.0 s | 38.0% (milestone) | 0 | Resumed without discarding Plan r2 |
| Actor pass 1 | Actor | 311.2 s | 38.0% - 84.7% | 21 | +2,155 lines (2 files, 6/6 tasks) |
| Output Critic r1 | Output Critic | 102.1 s | 84.7% - 100.0% | 22 | `SATISFIED` (14/14 checks) |
| Expert Ship | Expert | 0.0 s | 100.0% (milestone) | 0 | Merged worktree branch to `main` |

**Total active execution time** 666.95 s (11m 07s) · **Total tokens** 2,723,060 (93% prompt cache hit rate on Actor).

Three operational behaviors stand out directly from this trace. Plan Critic round 1 caught two blocking specification/state defects across 22 read-only inspection calls *before* implementation began, enabling Actor pass 1 to clear all 14 Output Critic checks on its first build. Persistent Actor context amortized 1.84M tokens across 21 tool calls with a 93% cache hit rate. Finally, durable `failed_phase` checkpointing allowed seamless recovery from a transient worker startup fault without re-running planning.

---

## 6. Discussion, Threats to Validity, and Evaluation Protocol

EPAC trades additional wall-clock latency and token spend for structured defect reduction and auditability, making it well suited for non-trivial engineering and analytical deliverables rather than trivial one-line edits. Critic quality bounds the system's ceiling, underscoring the importance of pairing cross-family frontier models with real test suites and static scanners. Because Section 5 presents single-trace operational telemetry rather than a multi-task controlled study, quantitative aggregate pass-rate improvements remain an empirical question for future evaluation.

Following Huang et al. [2024], rigorous benchmark validation requires compute-matched comparisons without oracle stopping leaks across SWE-bench Verified subsets, greenfield specification tasks with hidden test suites, and blind-graded document redline tasks, comparing: (1) single-agent ReAct, (2) token-matched Best-of-$N$ sampling, (3) single-model Actor-Critic without pre-execution Plan Critique, and (4) full cross-model EPAC with Plan Critique and stall-driven `REPLAN`.

---

## 7. Conclusion

Single-agent prompting leaves output quality hostage to an agent's ability to audit its own crowded trajectory, while rigid enterprise gate pipelines deter everyday adoption. EPAC reconciles both tensions by embedding four strictly bounded, hot-swappable human-or-LLM roles into a native Hermes Agent plugin with Critic refinement at every stage, fingerprint-driven `REPLAN` convergence, host-enforced mechanical tool guards, isolated git and document workspaces, and zero-token BPMN and Gantt waterfall observability.

---

## References

1. **Du, Y., Li, S., Torralba, A., Tenenbaum, J. B., & Mordatch, I. (2024).** *Improving Factuality and Reasoning in Language Models through Multiagent Debate.* ICML 2024. `arXiv:2305.14325`.
2. **Gao, J., & Juluri, S. (2026).** *From Idea to Co-Creation: A Planner-Actor-Critic Framework for Agent Augmented 3D Modeling.* `arXiv:2601.05016`.
3. **Gou, Z., Shao, Z., Gong, Y., Shen, Y., Yang, Y., Duan, N., & Chen, W. (2024).** *CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing.* ICLR 2024. `arXiv:2305.11738`.
4. **Hong, S., Zhuge, M., Chen, J., et al. (2024).** *MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework.* ICLR 2024. `arXiv:2308.00352`.
5. **Huang, J., Chen, X., Mishra, S., Zheng, H. S., Yu, A. W., Song, X., & Zhou, D. (2024).** *Large Language Models Cannot Self-Correct Reasoning Yet.* ICLR 2024. `arXiv:2310.01798`.
6. **Konda, V. R., & Tsitsiklis, J. N. (1999).** *Actor-Critic Algorithms.* Advances in Neural Information Processing Systems (NeurIPS 1999), vol. 12, pp. 1008-1014.
7. **Lyu, D., Yang, F., Liu, B., & Gustafson, S. (2019).** *A Human-Centered Data-Driven Planner-Actor-Critic Architecture via Logic Programming.* ICLP 2019 / EPTCS 306, pp. 182-195. `arXiv:1909.09209`.
8. **Madaan, A., Tandon, N., Gupta, P., et al. (2023).** *Self-Refine: Iterative Refinement with Self-Feedback.* NeurIPS 2023. `arXiv:2303.17651`.
9. **McAleese, N., Pokorny, R. M., Ceron Uribe, J. F., Nitishinskaya, E., Trebacz, M., & Leike, J. (2024).** *LLM Critics Help Catch LLM Bugs.* `arXiv:2407.00215`.
10. **Shinn, N., Cassano, F., Berman, E., Gopinath, A., Narasimhan, K., & Yao, S. (2023).** *Reflexion: Language Agents with Verbal Reinforcement Learning.* NeurIPS 2023. `arXiv:2303.11366`.
11. **Wu, Q., Bansal, G., Zhang, J., et al. (2024).** *AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation.* COLM 2024. `arXiv:2308.08155`.
12. **Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023).** *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR 2023. `arXiv:2210.03629`.
