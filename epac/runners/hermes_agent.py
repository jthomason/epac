"""HermesAgentRunner — spawns an isolated `hermes chat --oneshot --format stream-json` worker."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ..models import StageProvenance, TokenUsage
from . import RunnerRequest, RunnerResult


def resolve_hermes_binary() -> str:
    found = shutil.which("hermes")
    if found:
        return found
    candidate = Path(sys.executable).parent / "hermes"
    if candidate.exists():
        return str(candidate)
    return "hermes"


class HermesAgentRunner:
    """Runs an LLM stage as a full tool-using Hermes subprocess with pre_tool_call role guards."""

    def __init__(self, hermes_bin: str | None = None) -> None:
        self._hermes_bin = hermes_bin

    def _binary(self) -> str:
        return self._hermes_bin or resolve_hermes_binary()

    def build_argv(self, req: RunnerRequest, prompt_file: Path) -> list[str]:
        cfg = req.stage_config
        argv = [
            self._binary(),
            "chat",
            "--oneshot",
            "--format",
            "stream-json",
            "--source",
            "tool",
            "--in",
            req.state.workspace_path,
            "--query-file",
            str(prompt_file),
        ]
        if cfg.model and cfg.model.lower() != "default":
            argv.extend(["-m", cfg.model])
        if cfg.provider and cfg.provider.lower() != "auto":
            argv.extend(["--provider", cfg.provider])
        if cfg.reasoning:
            argv.extend(["--reasoning", cfg.reasoning])
        if cfg.base_url:
            argv.extend(["--base-url", cfg.base_url])
        if cfg.toolsets:
            argv.extend(["-t", ",".join(cfg.toolsets)])
        if cfg.max_turns > 0:
            argv.extend(["--max-turns", str(cfg.max_turns)])
        if cfg.session == "persistent":
            argv.extend(["--continue", f"epac-{req.state.run_id}-{req.stage}", "--create-if-missing"])
        return argv

    def build_env(self, req: RunnerRequest) -> dict[str, str]:
        env = dict(os.environ)
        env["EPAC_ACTIVE_ROLE"] = req.stage
        env["EPAC_RUN_ID"] = req.state.run_id
        env["EPAC_STAGING_PATH"] = str(req.staging_path.resolve())
        env["EPAC_WORKTREE_ROOT"] = str(Path(req.state.workspace_path).resolve())
        env["EPAC_AUDIT_LOG_PATH"] = str((req.run_dir / "tool_audit.jsonl").resolve())
        return env

    def run(self, req: RunnerRequest) -> RunnerResult:
        prompts_dir = req.run_dir / "prompts"
        logs_dir = req.run_dir / "logs"
        prompts_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        req.staging_path.parent.mkdir(parents=True, exist_ok=True)
        if req.staging_path.exists():
            req.staging_path.unlink()

        prompt_file = prompts_dir / f"{req.stage}_c{req.cycle}_r{req.round_num}.md"
        prompt_file.write_text(req.prompt, encoding="utf-8")

        log_file = logs_dir / f"{req.stage}_c{req.cycle}_r{req.round_num}.jsonl"
        argv = self.build_argv(req, prompt_file)
        env = self.build_env(req)

        timeout_s = max(60, req.stage_config.run_budget_seconds + 60)
        t0 = time.monotonic()

        try:
            proc = subprocess.run(
                argv,
                cwd=req.state.workspace_path,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except FileNotFoundError as exc:
            return RunnerResult(status="error", error=f"Hermes CLI binary not found: {exc}")
        except subprocess.TimeoutExpired:
            return RunnerResult(
                status="error",
                error=f"EPAC {req.stage} worker timed out after {timeout_s}s.",
            )

        duration_ms = int((time.monotonic() - t0) * 1000)
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        log_file.write_text(stdout + ("\n--- STDERR ---\n" + stderr if stderr else ""), encoding="utf-8")

        session_id = ""
        final_text = ""
        text_chunks: list[str] = []
        usage = TokenUsage()
        result_error = ""
        model_used = req.stage_config.model or req.stage_config.performer

        for line in stdout.splitlines():
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                ev: dict[str, Any] = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev_type = ev.get("type")
            if ev_type == "system" and ev.get("subtype") == "init":
                session_id = str(ev.get("session_id") or session_id)
                model_used = str(ev.get("model") or model_used)
            elif ev_type == "text":
                text_chunks.append(str(ev.get("text") or ""))
            elif ev_type == "result":
                session_id = str(ev.get("session_id") or session_id)
                final_text = str(ev.get("text") or "")
                result_error = str(ev.get("error") or "")
                tok = ev.get("tokens") or {}
                if isinstance(tok, dict):
                    usage = TokenUsage(
                        input_tokens=int(tok.get("input") or 0),
                        output_tokens=int(tok.get("output") or 0),
                        total_tokens=int(tok.get("total") or 0),
                        cache_read_tokens=int(tok.get("cache_read") or 0),
                        cache_write_tokens=int(tok.get("cache_write") or 0),
                    )
                if ev.get("duration_ms"):
                    duration_ms = int(ev["duration_ms"])

        if not final_text:
            final_text = "".join(text_chunks).strip() or stdout.strip()

        if proc.returncode != 0 and not req.staging_path.exists():
            err_msg = result_error or stderr.strip() or f"hermes chat exited {proc.returncode}"
            return RunnerResult(status="error", error=f"EPAC {req.stage} worker failed: {err_msg[:500]}")

        raw_output: Any = final_text
        if req.staging_path.exists():
            staged = req.staging_path.read_text(encoding="utf-8").strip()
            if staged:
                raw_output = staged

        prov = StageProvenance(
            performer_kind="llm",
            stage=req.stage,  # type: ignore[arg-type]
            performer=req.stage_config.display_name,
            runner="agent",
            provider=req.stage_config.provider,
            model=model_used,
            reasoning=req.stage_config.reasoning,
            session_id=session_id,
            duration_ms=duration_ms,
            usage=usage,
        )
        return RunnerResult(status="ok", raw_output=raw_output, provenance=prov)
