"""HermesAgentRunner — streams an isolated `hermes chat --oneshot --format stream-json` worker in real time."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from ..live import LiveTracker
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
    """Runs an LLM stage as a full tool-using Hermes subprocess with live streaming telemetry."""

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

        file_stem = f"{req.phase.value}_c{req.cycle}_r{req.round_num}"
        prompt_file = prompts_dir / f"{file_stem}.md"
        prompt_file.write_text(req.prompt, encoding="utf-8")

        log_file = logs_dir / f"{file_stem}.jsonl"
        argv = self.build_argv(req, prompt_file)
        env = self.build_env(req)

        tracker = LiveTracker(
            run_dir=req.run_dir,
            run_id=req.state.run_id,
            stage=req.stage,
            performer=req.stage_config.display_name,
            phase=req.phase.value,
            cycle=req.cycle,
            round_num=req.round_num,
            plugin_ctx=req.plugin_ctx,
        )

        timeout_s = max(60, req.stage_config.run_budget_seconds + 60)
        t0 = time.monotonic()

        session_id = ""
        final_text = ""
        text_chunks: list[str] = []
        usage = TokenUsage()
        result_error = ""
        model_used = req.stage_config.model or req.stage_config.performer
        stdout_lines: list[str] = []
        stderr_chunks: list[str] = []

        def _process_line(raw_line: str) -> None:
            nonlocal session_id, final_text, usage, result_error, model_used
            stdout_lines.append(raw_line)
            line = raw_line.strip()
            if not line or not line.startswith("{"):
                return
            try:
                ev: dict[str, Any] = json.loads(line)
            except json.JSONDecodeError:
                return
            ev_type = ev.get("type")
            if ev_type == "system" and ev.get("subtype") == "init":
                session_id = str(ev.get("session_id") or session_id)
                model_used = str(ev.get("model") or model_used)
            elif ev_type == "tool_use":
                tracker.on_tool_use(str(ev.get("name") or "tool"), ev.get("input"))
            elif ev_type == "tool_result":
                tracker.on_tool_result(
                    str(ev.get("name") or "tool"),
                    int(ev.get("duration_ms") or 0),
                    bool(ev.get("is_error", False)),
                )
            elif ev_type == "text":
                delta = str(ev.get("text") or "")
                text_chunks.append(delta)
                tracker.on_text_delta(delta)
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

        # Support unit tests that monkeypatch subprocess.run while using streaming Popen in production
        if subprocess.run is not _ORIG_SUBPROCESS_RUN:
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
                tracker.finish(f"Binary not found: {exc}")
                return RunnerResult(status="error", error=f"Hermes CLI binary not found: {exc}")
            except subprocess.TimeoutExpired:
                tracker.finish(f"Timed out after {timeout_s}s")
                return RunnerResult(status="error", error=f"EPAC {req.stage} worker timed out after {timeout_s}s.")
            for ln in (proc.stdout or "").splitlines():
                _process_line(ln)
            stderr = proc.stderr or ""
            returncode = proc.returncode
            log_file.write_text((proc.stdout or "") + ("\n--- STDERR ---\n" + stderr if stderr else ""), encoding="utf-8")
        else:
            try:
                popen = subprocess.Popen(
                    argv,
                    cwd=req.state.workspace_path,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
            except FileNotFoundError as exc:
                tracker.finish(f"Binary not found: {exc}")
                return RunnerResult(status="error", error=f"Hermes CLI binary not found: {exc}")

            def _drain_stderr() -> None:
                if popen.stderr is None:
                    return
                for line in popen.stderr:
                    stderr_chunks.append(line)

            err_thread = threading.Thread(target=_drain_stderr, daemon=True)
            err_thread.start()

            timed_out = False

            def _watchdog() -> None:
                nonlocal timed_out
                if popen.poll() is None:
                    timed_out = True
                    try:
                        popen.kill()
                    except Exception:
                        pass

            timer = threading.Timer(timeout_s, _watchdog)
            timer.daemon = True
            timer.start()

            try:
                with log_file.open("w", encoding="utf-8") as log_fh:
                    if popen.stdout is not None:
                        for raw_line in popen.stdout:
                            log_fh.write(raw_line)
                            log_fh.flush()
                            _process_line(raw_line)
                    returncode = popen.wait()
                    err_thread.join(timeout=2.0)
                    stderr = "".join(stderr_chunks)
                    if stderr:
                        log_fh.write("\n--- STDERR ---\n" + stderr)
                        log_fh.flush()
            finally:
                timer.cancel()

            if timed_out:
                tracker.finish(f"Timed out after {timeout_s}s")
                return RunnerResult(
                    status="error",
                    error=f"EPAC {req.stage} worker timed out after {timeout_s}s.",
                )

        duration_ms = int((time.monotonic() - t0) * 1000)
        if not final_text:
            final_text = "".join(text_chunks).strip() or "\n".join(stdout_lines).strip()

        raw_output: Any = final_text
        has_valid_output = False
        if req.staging_path.exists():
            staged = req.staging_path.read_text(encoding="utf-8").strip()
            if staged:
                raw_output = staged
                has_valid_output = True

        if not has_valid_output and final_text and not result_error:
            from ..prompts import extract_json_object

            try:
                extract_json_object(final_text)
                has_valid_output = True
            except ValueError:
                has_valid_output = False

        if returncode != 0 and not has_valid_output:
            # Strip harmless Hermes session-id banners from stderr so real errors surface cleanly
            clean_stderr_lines = [
                ln.strip()
                for ln in stderr.splitlines()
                if ln.strip()
                and not ln.strip().startswith(("Session:", "session_id:", "hermes:", "→", "✓"))
            ]
            clean_stderr = "\n".join(clean_stderr_lines).strip()
            if result_error:
                err_msg = result_error
            elif clean_stderr:
                err_msg = clean_stderr
            else:
                err_msg = (
                    f"{req.stage.title()} ({req.stage_config.display_name}) exited with code {returncode} "
                    f"before producing its final structured summary (likely hit max_turns={req.stage_config.max_turns} "
                    "or a transient provider drop). Click Retry to resume from the saved workspace."
                )
            tracker.finish(f"Failed: {err_msg[:160]}")
            return RunnerResult(status="error", error=err_msg[:600])

        tracker.finish(f"{req.stage.title()} finished in {duration_ms / 1000:.1f}s ({usage.total_tokens:,} tokens)")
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


_ORIG_SUBPROCESS_RUN = subprocess.run
