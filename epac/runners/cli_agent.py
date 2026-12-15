"""CliAgentRunner — optional local external coding harness runner (codex, claude, opencode)."""

from __future__ import annotations

import shutil
import subprocess
import time

from ..models import StageProvenance
from . import RunnerRequest, RunnerResult

_CLI_TEMPLATES: dict[str, list[str]] = {
    "codex": ["codex", "exec", "{prompt}"],
    "claude": ["claude", "-p", "{prompt}", "--output-format", "text"],
    "claude-code": ["claude", "-p", "{prompt}", "--output-format", "text"],
    "opencode": ["opencode", "run", "{prompt}"],
}


class CliAgentRunner:
    """Delegates a stage to an installed external CLI coding agent inside the run workspace."""

    def run(self, req: RunnerRequest) -> RunnerResult:
        tool = (req.stage_config.cli_tool or req.stage_config.model or "").strip().lower()
        template = _CLI_TEMPLATES.get(tool)
        if not template:
            return RunnerResult(
                status="error",
                error=f"Unknown external CLI runner '{tool}'. Supported: {', '.join(sorted(_CLI_TEMPLATES))}.",
            )

        binary = template[0]
        if not shutil.which(binary):
            return RunnerResult(status="error", error=f"External CLI '{binary}' is not installed on PATH.")

        argv = [part.format(prompt=req.prompt) for part in template]
        timeout_s = max(60, req.stage_config.run_budget_seconds)
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                argv,
                cwd=req.state.workspace_path,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return RunnerResult(status="error", error=f"CLI runner '{tool}' timed out after {timeout_s}s.")

        duration_ms = int((time.monotonic() - t0) * 1000)
        if proc.returncode != 0 and not req.staging_path.exists():
            return RunnerResult(
                status="error",
                error=f"CLI runner '{tool}' exited {proc.returncode}: {(proc.stderr or proc.stdout)[:400]}",
            )

        raw_out = (
            req.staging_path.read_text(encoding="utf-8").strip()
            if req.staging_path.exists()
            else (proc.stdout or "").strip()
        )
        prov = StageProvenance(
            performer_kind="llm",
            stage=req.stage,  # type: ignore[arg-type]
            performer=f"cli:{tool}",
            runner="cli",
            model=tool,
            duration_ms=duration_ms,
        )
        return RunnerResult(status="ok", raw_output=raw_out, provenance=prov)
