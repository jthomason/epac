# Enterprise EPAC: Conceptual Design Document for Systematizing Agentic Workflows at Scale

**Author** James Thomason (with Hermes Agent)  
**Date** December 2026  
**Status** Conceptual Architecture & Operating Model Blueprint  
**Applies To** EPAC v1.0+ on Hermes Agent (`github.com/jthomason/epac`)

---

## 1. Executive Thesis: Paved Road Over Compliance Cage

Most enterprises adopting agentic AI today end up trapped between two bad states.

1. **Shadow Single-Shot Agents.** Engineers, analysts, and operators paste proprietary code, customer data, and contracts into ad-hoc single-agent tools. Outputs vary wildly because the same model plans, executes, and reviews its own work in one crowded context window. Security and compliance teams have zero visibility into what ran, which model produced what artifact, or what checks actually executed.
2. **Governance Paralysis.** Risk and platform teams react by banning autonomous agents or wrapping them in heavyweight ticket forms and manual review committees. Builders bypass the bureaucracy immediately because the governed path is slower and clunkier than going solo.

**Enterprise EPAC solves both failures with one inversion.** Instead of bolting governance on top of single-shot agents, the organization deploys **EPAC (Expert, Planner, Actor, Critic)** as the **golden paved road** for high-leverage knowledge work. Builders adopt it voluntarily because independent multi-model critique, isolated sandboxes, and real verification produce dramatically better outputs with less manual babysitting. Security, Legal, and Risk get mechanical guardrails, cryptographic provenance, policy-as-code Critics, and clear human accountability automatically as a byproduct of the workflow.

---

## 2. Core Design Principles

Five non-negotiable architectural principles govern Enterprise EPAC.

1. **Uniform Seat Abstraction (Human or LLM Anywhere).** Every seat (`Expert`, `Planner`, `Actor`, `Critic`) is an interface, not a hardcoded persona. Enterprise identity groups (such as `appsec-reviewers` or `commercial-legal`) bind to seats through the exact same contract as approved enterprise LLM endpoints, and any seat can swap mid-run.
2. **Critique Before Costly Mutation.** Plan Critique catches architectural mistakes, missing compliance constraints, and ambiguous requirements before an Actor spins up a sandbox, edits files, or touches downstream systems.
3. **Zero-Trust Mechanical Enforcement.** Prompt instructions are advisory, never security controls. Read-only Planner and Critic boundaries, workspace containment, secret isolation, egress filtering, and protected-path blocks are enforced at the infrastructure and tool-gateway layer.
4. **Risk-Proportional Ceremony.** Fixing an internal script should feel effortless while modifying payment rails or signing a customer MSA should invoke multi-Critic panels, MicroVM isolation, and dual human sign-off. One unified engine serves all risk tiers via policy-as-code.
5. **Compounding Organizational Memory.** Every blocking `MUST_FIX` defect caught by a Critic across the company is structured telemetry, not throwaway chat text. Recurring defect fingerprints automatically surface broken internal docs, missing linters, and weak team skills so the entire enterprise gets smarter every week.

---

## 3. Three-Plane Enterprise Reference Architecture

Scaling EPAC from a developer's laptop (local SQLite, local git worktree, local Hermes hooks) to an enterprise fleet (thousands of concurrent runs across engineering, security, legal, finance, and operations) separates the system into three clean planes.

```text
┌───────────────────────────────────────────────────────────────────────────────────────┐
│                                  USER & TRIGGER SURFACES                              │
│  Hermes Desktop · IDE / CLI · Slack / Teams · GitHub / GitLab PRs · Jira / ServiceNow │
└───────────────────────────────────────────┬───────────────────────────────────────────┘
                                            ▼
┌───────────────────────────────────────────────────────────────────────────────────────┐
│                           1. CONTROL PLANE (EPAC CENTRAL)                             │
│  ┌──────────────────┐  ┌───────────────────┐  ┌──────────────────┐  ┌──────────────┐  │
│  │  Workflow & Run  │  │ Policy Engine     │  │ Enterprise Roster│  │ FinOps &     │  │
│  │  State Machine   │  │ (OPA / Cedar      │  │ & SSO / RBAC     │  │ Token Budget │  │
│  │  (Postgres +     │  │  Risk Tiers 0-4)  │  │ (Humans + Models)│  │ Controller   │  │
│  │   Event Ledger)  │  └───────────────────┘  └──────────────────┘  └──────────────┘  │
└───────────────────────────────────────────┬───────────────────────────────────────────┘
                                            ▼
┌───────────────────────────────────────────────────────────────────────────────────────┐
│                        2. ZERO-TRUST EXECUTION PLANE (FLEET)                          │
│  ┌──────────────────────────┐  ┌──────────────────────────┐  ┌─────────────────────┐  │
│  │ Ephemeral Worker Pool    │  │ MCP / Tool Policy Gateway│  │ Enterprise Model    │  │
│  │ (Firecracker MicroVMs /  │◄►│ (Capability Tokens,      │◄►│ Router (Bedrock,    │  │
│  │  gVisor Pods, Ephemeral  │  │  Read-Only Enforcer,     │  │  Vertex, Azure,     │  │
│  │  Git Worktrees & Doc     │  │  DLP / PII Scrubbing,    │  │  Private VPC vLLM,  │  │
│  │  Sandboxes)              │  │  SPIFFE / Vault Broker)  │  │  Cross-Family Lock) │  │
│  └──────────────────────────┘  └──────────────────────────┘  └─────────────────────┘  │
└───────────────────────────────────────────┬───────────────────────────────────────────┘
                                            ▼
┌───────────────────────────────────────────────────────────────────────────────────────┐
│                   3. INTELLIGENCE, CRITIC & OBSERVABILITY PLANE                       │
│  ┌──────────────────┐  ┌───────────────────┐  ┌──────────────────┐  ┌──────────────┐  │
│  │ Enterprise Critic│  │ Zero-Token Trace  │  │ Defect-to-Skill  │  │ WORM Audit & │  │
│  │ Registry & Panel │  │ Engine (OTel,     │  │ Distillation     │  │ Signed SLSA  │  │
│  │ Aggregator       │  │  BPMN + Gantt     │  │ (Institutional   │  │ Provenance   │  │
│  │ (AppSec, Legal,  │  │  Mission Control) │  │  Memory Loop)    │  │ (7-yr Vault) │  │
│  │  FinOps, Arch)   │  └───────────────────┘  └──────────────────┘  └──────────────┘  │
└───────────────────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Plane 1: Control Plane (EPAC Central)

The Control Plane is the single durable source of truth across the enterprise.

- **Distributed State Machine & Event Ledger.** Replaces single-machine SQLite with a multi-tenant PostgreSQL state store backed by an append-only event stream (Kafka/NATS) and immutable object storage (S3/GCS with object lock) for versioned artifacts (`GuidanceVersion`, `PlanArtifact`, `ActorOutput`, `CritiqueArtifact`, prompts, JSONL logs, and diffs). Runs survive node failures, resume cleanly across regions, and park asynchronously for days when waiting on a human Expert or Legal reviewer.
- **Policy-as-Code Engine (OPA / Cedar).** Translates repository tags, data classification labels (`Public`, `Internal`, `Confidential`, `Restricted/PII`), and target systems into mandatory EPAC settings. Policies enforce minimum Critic panels, required model diversity, maximum autonomy tier, forbidden paths, and mandatory human sign-off rules before a run can even start.
- **Enterprise Roster & Identity Binding.** Integrates with corporate IdP (Okta, Entra ID, Google Workspace) via OIDC/SCIM. A human seat can bind to an individual (`@jthomason`) or an on-call / ownership group (`github:payments-codeowners`, `legal:commercial-counsel`), routing `ASK_EXPERT` questions and Expert Briefs directly into Slack, Microsoft Teams, email, or Hermes Desktop with one-click authenticated approval.
- **FinOps & Quota Controller.** Tracks cached vs. uncached tokens, compute seconds, and total cost per run, department, and repository. Enforces soft alerts and hard circuit-breakers per risk tier while prioritizing persistent Actor session routing to maximize prompt-cache hit rates (typically 80% to 95% on multi-turn work).

### 3.2 Plane 2: Zero-Trust Execution Plane

When an enterprise scales EPAC beyond trusted developer laptops, worker isolation must move from process hooks to hardware-backed boundaries.

- **Ephemeral MicroVM Sandboxes.** Every Actor stage runs inside a fresh Firecracker MicroVM or gVisor-isolated Kubernetes pod provisioned with an ephemeral checkout of the target repo (on a dedicated branch `epac/<run_id>/<slug>`) or a read-scoped document workspace. When the stage ends, the filesystem snapshot and diff are captured and the VM is destroyed.
- **Deny-By-Default Network Egress & Credential Brokering.** Sandboxes have zero ambient network egress and zero static credentials. An outbound proxy permits only explicitly allowlisted package registries or internal test endpoints. Any required tool credential is minted dynamically as a short-lived, single-run SPIFFE/OIDC token scoped strictly to that run's branch or staging environment.
- **MCP / Tool Policy Gateway.** Mirrors EPAC's local `pre_tool_call` and `post_tool_call` hooks at the network boundary for every internal connector (GitHub Enterprise, Jira, Terraform, Snowflake, Google Drive, SharePoint, ServiceNow). Each worker receives a cryptographically signed role capability token (`role=planner`, `role=actor`, `role=critic`). The gateway mechanically enforces read-only access for Planner and Critic, blocks protected CI/IaC paths, scrubs sensitive secrets/PII via inline DLP before model egress, and emits immutable OpenTelemetry audit spans.
- **Enterprise Model Router.** Abstracts model procurement and data residency across AWS Bedrock, Google Vertex AI, Azure AI Foundry, and private VPC open-weight clusters (vLLM). Crucially, the router enforces **model-family diversity** natively inside the enterprise boundary (for example, pairing a private Claude endpoint with a private Gemini or frontier open-weight endpoint so Actor and Critic never share correlated training blind spots while keeping 100% of corporate data inside zero-retention enterprise tenants).

### 3.3 Plane 3: Intelligence, Critic Registry & Observability Plane

This plane turns EPAC from an orchestration runtime into a strategic organizational advantage.

#### A. Enterprise Critic Registry & Multi-Critic Panels

In an individual repo, one general-purpose Critic checks guidance adherence, correctness, and basic security. At enterprise scale, organizations maintain a versioned, centrally tested **Critic Registry** where specialist teams encode their institutional standards once and attach them to every relevant workflow.

| Specialist Critic Pack | Owned By | Grounded Tools & Signals | Blocking `MUST_FIX` Triggers |
|---|---|---|---|
| **Core Correctness Critic** | Engineering Platform | Real `git diff`, unit/integration tests, typecheckers | Unmet Expert guidance, broken edge cases, unverified assertions |
| **AppSec Critic** | Security Engineering | Semgrep, CodeQL, Bandit, gitleaks, internal auth rules | Injection flaws, missing authz checks, secret exposure, OWASP Agentic Top 10 |
| **Infra & FinOps Critic** | Cloud Platform / SRE | `terraform plan`, OPA Conftest, Infracost | Wildcard IAM roles, unencrypted stores, unexpected monthly cost spikes |
| **Architecture & API Critic** | Staff / Principal Eng | OpenAPI diffs, protobuf compatibility, internal ADRs | Breaking wire contracts, forbidden service coupling, deprecated SDK usage |
| **Legal & MSA Critic** | General Counsel | Corporate contract playbook, approved fallback clauses | Uncapped liability, silent auto-renewal, non-standard IP assignment, DPA gaps |
| **Regulatory & Brand Critic** | Risk / Compliance | FINRA / SEC / HIPAA / GDPR checklists, citation verifier | Unsubstantiated claims, missing disclosures, unapproved customer promises |

At higher risk tiers, EPAC supports **Multi-Critic Fan-Out**: parallel Critics inspect the exact same immutable Plan or Actor diff simultaneously in isolated fresh contexts. A deterministic **Verdict Aggregator** merges their outputs cleanly:
- Any `ASK_EXPERT` pauses for the Expert.
- Any `REPLAN` (or recurring `MUST_FIX` fingerprint across passes) routes back to the Planner.
- Any non-empty union of `MUST_FIX` findings triggers `REFINE` with deduplicated, owner-tagged feedback.
- Only unanimous `SATISFIED` across all required Critics clears the stage.

#### B. Cryptographic Provenance & Signed Ship Gates

Before an EPAC output merges into a protected branch or deploys to production, EPAC generates a **Signed Provenance Bundle** (modeled on SLSA / in-toto attestations) cryptographically binding:
1. Hash of verbatim `GuidanceVersion` (`v1..vN`) and authenticated Expert identity.
2. Hashes of every `PlanArtifact`, `ActorOutput`, unified diff, and `CritiqueArtifact` (plus SARIF 2.1.0 scan reports).
3. Exact model identifiers, provider tenant IDs, prompt hashes, and tool-audit Merkle root.
4. Authenticated Expert sign-off signature.

CI/CD admission controllers (GitHub branch protection, ArgoCD, Spinnaker) can verify this attestation automatically, replacing manual compliance checklists with mathematical proof that an independent Critic panel and accountable human Expert verified the exact commit being deployed.

#### C. Zero-Token Enterprise Observability ("Mission Control")

Extending the exact `live.json` + `trace.py` + BPMN/Gantt model built for Hermes Desktop, Enterprise Mission Control provides:
- **Live Operations View.** Real-time BPMN diagrams, cascading Gantt execution waterfalls, and expandable tool traces across every active run in a team or business unit, backed by OpenTelemetry spans streamed into Datadog, Grafana, or Splunk.
- **Executive & Risk Dashboards.** Defect capture ratio (`Plan Critic catches` vs. `Output Critic catches` vs. `Post-ship escaped defects`), cycle-time distribution, cache-adjusted token spend per merged PR or reviewed contract, and human review time saved.

#### D. The Compounding Moat: Defect-to-Skill Distillation

Every `CritiqueFinding` carries a normalized `fingerprint` (`category:location:message`). Across thousands of enterprise runs, recurring fingerprints expose structural drag across the entire company.

- If the AppSec Critic flags the same internal OAuth library misuse 40 times in a month, the platform automatically surfaces a **Systemic Defect Digest** to the Platform team and drafts a PR updating the internal SDK documentation, Semgrep rule, and shared Hermes Skill.
- Once merged, future Planners and Actors inherit that institutional knowledge on Pass 1, steadily collapsing revision rounds and driving down cost while raising baseline quality across every team.

---

## 4. Risk-Tiered Autonomy & Dynamic Seat Policy Matrix

A single rigid autonomy policy fails in every enterprise. Instead, EPAC maps every workload to one of five risk tiers enforced automatically by the Policy Engine.

| Risk Tier | Example Workloads | Execution Isolation | Required Critics | Human Seat Policy | Promotion Gate |
|---|---|---|---|---|---|
| **Tier 0 (Sandbox)** | Prototypes, throwaway scripts, personal research | Local Hermes worktree / doc folder | Optional single Critic | Optional (LLM Expert allowed) | Local only |
| **Tier 1 (Internal)** | Internal dashboards, test backfill, internal docs | Ephemeral container | Core Correctness Critic (diverse model) | Human Expert async sign-off | Standard PR / Doc merge |
| **Tier 2 (Product)** | Customer-facing backend/UI features, public docs | Firecracker MicroVM, allowlisted egress | Plan Critic + Core Critic + SAST | Mandatory Human Expert (`CODEOWNERS`) | Signed EPAC Provenance + CI green |
| **Tier 3 (High-Risk)** | Auth, billing, PII pipelines, IaC, customer MSAs | MicroVM, deny-egress, SPIFFE short-lived creds | Multi-Critic Panel (Core + AppSec/Legal/FinOps) | Mandatory Human Expert + Dual Control (2nd human approver or Human Critic) | Signed Provenance + Dual Signature |
| **Tier 4 (Critical)** | Core ledger migrations, prod root IAM, regulatory filings | Air-gapped / read-only analysis | Specialist Critic Panel | Human occupies Actor or Critic (`pair` / `reviewer` preset) while AI drafts and audits only | Manual human execution |

---

## 5. Systematizing Across Enterprise Functions

Because EPAC cleanly separates `code` and `doc` workspace tracks, the exact same control plane, Critic registry, and observability stack systematizes work across the entire company.

1. **Software Engineering (`code` track).** Triggered directly from a Jira/Linear issue or Hermes chat. Planner reads the real monorepo, Plan Critic catches concurrency or API contract breaks, Actor builds and tests in an ephemeral MicroVM, AppSec + Core Critics verify the diff, and GitHub opens a crisp PR containing the Expert Brief, Refinement Log, and signed provenance bundle.
2. **Security Engineering & Vulnerability Remediation.** A CVE or CodeQL alert spawns an autonomous Tier 2 remediation loop: Planner scopes blast radius, Actor patches and adds a regression exploit test, AppSec Critic verifies the exploit fails cleanly, and the Security Engineer reviews a 30-second Expert Brief instead of triaging manually.
3. **Legal & Commercial Contracting (`doc` track).** Incoming vendor or customer MSAs trigger a Legal EPAC workflow. Planner maps clauses against the corporate playbook, Actor drafts redlines (`iter-1.md`, `iter-2.md`), Legal Critic checks every deviation against approved fallback language and risk caps, and Counsel reviews color redlines ready to email back.
4. **Finance, Corporate Development & Investment Research (`doc` track).** Analysts run EPAC over filings, data rooms, and financial models. A skeptical Investment Committee Critic independently verifies every numerical claim against primary source filings and flags unsupported extrapolations before a memo ever reaches partners.
5. **Operations & SRE.** Incident timelines and telemetry feed a Post-Mortem & Runbook EPAC loop where an SRE Critic verifies root-cause claims against real logs and validates proposed runbook commands in staging before publishing.

---

## 6. Critic Calibration & Evaluation Infrastructure

An enterprise EPAC deployment is only as strong as its Critics. Left unmeasured, Critics drift in two opposite directions: **rubber-stamping** (passing subtle bugs to appear cooperative) or **pedantic nitpicking** (inflating latency and training humans to ignore warnings).

To keep Critics sharp at enterprise scale, the Platform team operates a continuous **Critic Calibration Harness**:

- **Golden Defect Injection Suites.** A curated corpus of real historical company incidents, reverted PRs, subtle security bugs, and bad contract clauses with known ground-truth defects. Every candidate Critic model upgrade, prompt revision, or specialist pack is benchmarked on precision, recall, `MUST_FIX` false-positive rate, and `REPLAN` accuracy before rollout.
- **Shadow Mode Rollouts.** New specialist Critics run in non-blocking shadow mode across live traffic for 1 to 2 weeks, measuring agreement with human reviewers before being promoted to blocking status.
- **Human Override Telemetry.** Whenever a human Expert ships despite a Critic warning (or rejects an output a Critic passed), EPAC logs the disagreement as a high-value calibration example to refine Critic packs and playbooks.

---

## 7. Phased Enterprise Rollout Playbook

Attempting a big-bang enterprise rollout guarantees failure. Systematizing EPAC succeeds through four progressive phases where each phase pays for the next.

### Phase 1 (Days 1 to 30): Developer Vanguard (Zero Infrastructure)
- Deploy the existing open-source Hermes Agent EPAC plugin (`hermes plugins install jthomason/epac`) to 15 to 30 senior builders across 3 pilot repositories using existing corporate LLM API keys/routers.
- Establish shared `.epac.yaml` rosters (cross-family Planner/Actor vs. Critic) and measure baseline metrics: defects caught at Plan Critique, defects caught at Output Critique, revision rounds to ship, and qualitative developer pull.
- **Exit gate:** Pilot builders voluntarily keep EPAC turned on for complex work without mandates.

### Phase 2 (Days 31 to 90): Shared Control Plane & Golden Critics
- Stand up EPAC Central (Postgres ledger, SSO/RBAC, central Model Router with corporate zero-retention tenants) and Mission Control web dashboard.
- Ship the first three curated Enterprise Critic packs (Core Engineering, AppSec, Architecture) backed by real Semgrep/Bandit/CI checks.
- Wire Slack/Teams and GitHub Enterprise triggers so runs can start from issues or chat and post Expert Briefs directly onto PRs.
- **Exit gate:** Measurable reduction in senior-engineer PR review rework and zero secret/policy leaks across pilot business units.

### Phase 3 (Days 91 to 180): Zero-Trust Fleet & Cross-Functional Expansion
- Roll out ephemeral Firecracker/gVisor Actor sandboxes, the MCP Tool Policy Gateway, SPIFFE credential brokering, and Signed Provenance verification in CI/CD for Tier 2 and Tier 3 systems.
- Launch non-code `doc`-track workflows with Legal (MSA Playbook Critic), Finance (IC Memo Fact-Check Critic), and Product/Security teams.
- **Exit gate:** Compliance and InfoSec accept Signed EPAC Provenance Bundles as primary audit evidence for SOC 2, ISO 42001, and EU AI Act Art. 14 oversight.

### Phase 4 (Months 6 to 12): Closed-Loop Institutional Compounding
- Activate automated Defect-to-Skill Distillation pipelines turning recurring `MUST_FIX` fingerprints into org-wide Hermes skills, linter rules, and SDK fixes.
- Run continuous Critic Calibration benchmarks on every new frontier model release so the enterprise can adopt faster, cheaper, or stronger models in any seat with quantitative proof instead of guesswork.

---

## 8. Key Risks, Failure Modes, and Mitigations

| Enterprise Risk | Failure Mechanism | Structural EPAC Mitigation |
|---|---|---|
| **Prompt Injection via Untrusted Data** | Malicious text inside a third-party repo, PR comment, or vendor PDF attempts to instruct the Critic to return `SATISFIED` or the Actor to exfiltrate secrets. | Critic runs in an isolated fresh context with pinned North Star guidance. Actor runs in a deny-egress MicroVM with short-lived scoped tokens. Inline DLP and the Tool Policy Gateway block exfiltration mechanically. |
| **Human Approval Fatigue** | Experts rubber-stamp long diffs after seeing too many notifications. | Concise **Expert Brief** and **Refinement Log** highlight only what changed and what the Critic caught. Risk-Tiered Autonomy removes human gates on Tier 0 and Tier 1 work so human attention stays focused on Tier 2 through Tier 4 decisions. |
| **Model Monoculture / Vendor Lock-In** | Relying on one provider creates correlated errors, pricing risk, and outage fragility. | Seat abstraction and the Enterprise Model Router decouple workflows from any single model vendor. Cross-family Critic policies and live seat hot-swapping allow instant failover or model upgrades per stage. |
| **Runaway Token & Compute Spend** | Unbounded revision loops burn millions of tokens on deadlocked tasks. | Hard round caps (`plan_max_rounds`, `actor_max_rounds`, `replan_max_rounds`), fingerprint stall detection, persistent Actor prompt-cache locality, `fast` runner tiering for lightweight checks, and FinOps circuit breakers. |
| **Sovereign Data Residency** | Regulated industries cannot send proprietary code or PII to external multi-tenant APIs. | All four seats run seamlessly against private VPC-hosted endpoints (Bedrock, Vertex, Azure, or self-hosted vLLM open-weight clusters), maintaining zero external data egress. |

---

## 9. Executive Success Metrics (Enterprise KPI Scorecard)

Measure Enterprise EPAC on **verified business outcomes**, never raw prompt volume:

1. **Pre-Execution Defect Capture Rate:** Share of architectural/policy defects caught during `Plan Critique` before Actor compute is spent.
2. **Escaped Defect Reduction:** Drop in post-merge bugs, security findings, and contract rework compared to single-agent and unassisted baselines.
3. **Human Review Leverage:** Reduction in senior engineer, counsel, or analyst review minutes per accepted deliverable (time spent reading a verified Expert Brief vs. hunting raw diffs).
4. **First-Pass Quality Trend (Compounding Metric):** Downward trend in average Critic `REFINE` rounds over quarters as Defect-to-Skill Distillation upgrades organizational playbooks and skills.
5. **Cost per Verified Deliverable:** Total cache-adjusted inference + sandbox cost divided by shipped, Critic-verified outputs (tracking net ROI against avoided rework and incident cost).
6. **Audit Readiness Coverage:** Percentage of Tier 2–4 production changes backed by complete, cryptographically signed EPAC Provenance Bundles.
