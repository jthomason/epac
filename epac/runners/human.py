"""HumanRunner — parks the run durably with a plain-language/Markdown prompt (zero JSON)."""

from __future__ import annotations

from ..models import HumanWait
from . import RunnerRequest, RunnerResult


class HumanRunner:
    """Non-blocking human seat runner. Never calls input()."""

    def run(self, req: RunnerRequest) -> RunnerResult:
        draft_dir = req.run_dir / "human"
        draft_dir.mkdir(parents=True, exist_ok=True)
        draft_path = draft_dir / f"{req.phase.value}_c{req.cycle}_r{req.round_num}.md"
        if not draft_path.exists():
            draft_path.write_text(
                f"# EPAC Human Seat ({req.stage.title()})\n\n"
                f"{req.human_summary or req.prompt[:1200]}\n",
                encoding="utf-8",
            )

        wait = HumanWait(
            stage=req.stage,  # type: ignore[arg-type]
            phase=req.phase,
            prompt=req.human_summary or f"Waiting for human {req.stage} input.",
            expected_actions=list(req.expected_actions),
            workspace_path=req.state.workspace_path,
            draft_path=str(draft_path),
            context=dict(req.human_context),
        )
        return RunnerResult(status="awaiting_human", human_wait=wait)
