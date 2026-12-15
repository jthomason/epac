"""Real-workspace Critic scanners (bandit, semgrep, sarif) and test command runner."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from .models import CritiqueFinding, FindingSeverity, VerificationCheck


def run_scanners(
    workspace_path: str | Path,
    scanners: list[str],
    changed_files: list[str] | None = None,
) -> list[CritiqueFinding]:
    """Run configured static-analysis scanners directly against the real workspace."""
    ws = Path(workspace_path).resolve()
    findings: list[CritiqueFinding] = []
    for name in scanners:
        key = name.strip().lower()
        if key == "bandit":
            findings.extend(_run_bandit(ws, changed_files))
        elif key == "semgrep":
            findings.extend(_run_semgrep(ws, changed_files))
        elif key == "sarif":
            findings.extend(_load_workspace_sarif(ws))
    return findings


def run_test_commands(
    workspace_path: str | Path,
    commands: list[str],
    timeout_s: int = 180,
) -> list[VerificationCheck]:
    """Execute explicit verification commands in the run workspace and capture real outcomes."""
    ws = Path(workspace_path).resolve()
    results: list[VerificationCheck] = []
    for cmd in commands:
        cmd = cmd.strip()
        if not cmd:
            continue
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(ws),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            tail = combined[-3000:] if len(combined) > 3000 else combined
            results.append(
                VerificationCheck(
                    name=cmd.split()[0],
                    command=cmd,
                    passed=(proc.returncode == 0),
                    summary=f"exit {proc.returncode}",
                    output=tail,
                )
            )
        except subprocess.TimeoutExpired:
            results.append(
                VerificationCheck(
                    name=cmd.split()[0],
                    command=cmd,
                    passed=False,
                    summary=f"timed out after {timeout_s}s",
                )
            )
        except Exception as exc:
            results.append(
                VerificationCheck(
                    name=cmd.split()[0],
                    command=cmd,
                    passed=False,
                    summary=f"error: {exc}",
                )
            )
    return results


def _run_bandit(ws: Path, changed_files: list[str] | None) -> list[CritiqueFinding]:
    targets = (
        [str(ws / f) for f in changed_files if f.endswith(".py") and (ws / f).exists()]
        if changed_files
        else [str(ws)]
    )
    if not targets:
        return []
    try:
        proc = subprocess.run(
            ["bandit", "-r", "-f", "json", *targets],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=90,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    if not proc.stdout:
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []

    findings: list[CritiqueFinding] = []
    for issue in data.get("results", []):
        sev_raw = str(issue.get("issue_severity", "LOW")).upper()
        severity = FindingSeverity.MUST_FIX if sev_raw == "HIGH" else FindingSeverity.SUGGESTION
        fname = _rel_path(ws, str(issue.get("filename", "")))
        line = issue.get("line_number")
        loc = f"{fname}:{line}" if (fname and line) else fname
        findings.append(
            CritiqueFinding(
                severity=severity,
                category="security",
                message=f"[bandit/{issue.get('test_id', 'B000')}] {issue.get('issue_text', '')}",
                location=loc,
                source="bandit",
            )
        )
    return findings


def _run_semgrep(ws: Path, changed_files: list[str] | None) -> list[CritiqueFinding]:
    targets = (
        [str(ws / f) for f in changed_files if (ws / f).exists()]
        if changed_files
        else [str(ws)]
    )
    if not targets:
        return []
    config = os.environ.get("EPAC_SEMGREP_CONFIG", "auto")
    try:
        proc = subprocess.run(
            ["semgrep", "--config", config, "--json", *targets],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    if not proc.stdout:
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []

    findings: list[CritiqueFinding] = []
    for match in data.get("results", []):
        extra = match.get("extra", {})
        sev_raw = str(extra.get("severity", "WARNING")).upper()
        severity = FindingSeverity.MUST_FIX if sev_raw == "ERROR" else FindingSeverity.SUGGESTION
        fname = _rel_path(ws, str(match.get("path", "")))
        line = match.get("start", {}).get("line")
        loc = f"{fname}:{line}" if (fname and line) else fname
        findings.append(
            CritiqueFinding(
                severity=severity,
                category="security",
                message=f"[semgrep/{match.get('check_id', 'rule')}] {extra.get('message', '')}",
                location=loc,
                source="semgrep",
            )
        )
    return findings


def _load_workspace_sarif(ws: Path) -> list[CritiqueFinding]:
    sarif_env = os.environ.get("EPAC_SARIF_PATH", "").strip()
    candidates = [Path(sarif_env)] if sarif_env else list(ws.glob("*.sarif"))
    findings: list[CritiqueFinding] = []
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for run in data.get("runs", []):
            for res in run.get("results", []):
                level = str(res.get("level", "warning")).lower()
                severity = FindingSeverity.MUST_FIX if level == "error" else FindingSeverity.SUGGESTION
                loc_obj = (res.get("locations") or [{}])[0].get("physicalLocation", {})
                uri = str(loc_obj.get("artifactLocation", {}).get("uri", ""))
                line = loc_obj.get("region", {}).get("startLine")
                loc = f"{uri}:{line}" if (uri and line) else uri
                findings.append(
                    CritiqueFinding(
                        severity=severity,
                        category="security",
                        message=f"[{res.get('ruleId', 'sarif')}] {res.get('message', {}).get('text', '')}",
                        location=loc,
                        source="sarif",
                    )
                )
    return findings


def _rel_path(ws: Path, path_str: str) -> str:
    try:
        return str(Path(path_str).resolve().relative_to(ws))
    except Exception:
        return path_str
