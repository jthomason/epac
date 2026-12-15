"""Tests for pre_tool_call role guards, post_tool_call audit, and scanners."""

from __future__ import annotations

import json
from pathlib import Path

from epac.guard import post_tool_call_audit, pre_tool_call_guard
from epac.scanners import run_scanners, run_test_commands


def test_guard_noop_outside_epac(monkeypatch):
    monkeypatch.delenv("EPAC_ACTIVE_ROLE", raising=False)
    assert pre_tool_call_guard("write_file", {"path": "/tmp/x.py"}) is None
    assert pre_tool_call_guard("epac_start", {}) is None


def test_guard_blocks_recursive_epac_tools(monkeypatch):
    monkeypatch.setenv("EPAC_ACTIVE_ROLE", "actor")
    res = pre_tool_call_guard("epac_start", {})
    assert res is not None and res["action"] == "block"


def test_guard_planner_and_critic_readonly(monkeypatch, tmp_path: Path):
    staging = tmp_path / "staging" / "plan.json"
    monkeypatch.setenv("EPAC_WORKTREE_ROOT", str(tmp_path))
    monkeypatch.setenv("EPAC_STAGING_PATH", str(staging))

    for role in ("planner", "critic", "expert"):
        monkeypatch.setenv("EPAC_ACTIVE_ROLE", role)
        # Reading allowed
        assert pre_tool_call_guard("read_file", {"path": str(tmp_path / "app.py")}) is None
        # Staging artifact write allowed
        assert pre_tool_call_guard("write_file", {"path": str(staging)}) is None
        # Repo mutation blocked
        blocked = pre_tool_call_guard("write_file", {"path": str(tmp_path / "app.py")})
        assert blocked is not None and blocked["action"] == "block"
        blocked_patch = pre_tool_call_guard("patch", {"path": str(tmp_path / "app.py")})
        assert blocked_patch is not None and blocked_patch["action"] == "block"
        # Mutating shell blocked, read-only pytest allowed
        blocked_cmd = pre_tool_call_guard("terminal", {"command": "git commit -m 'sneaky'"})
        assert blocked_cmd is not None and blocked_cmd["action"] == "block"
        assert pre_tool_call_guard("terminal", {"command": "pytest -q"}) is None


def test_guard_actor_containment_and_ci_protection(monkeypatch, tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    staging = tmp_path / "staging.json"
    monkeypatch.setenv("EPAC_ACTIVE_ROLE", "actor")
    monkeypatch.setenv("EPAC_WORKTREE_ROOT", str(ws))
    monkeypatch.setenv("EPAC_STAGING_PATH", str(staging))

    # Normal workspace edit allowed
    assert pre_tool_call_guard("write_file", {"path": str(ws / "app.py")}) is None
    # Staging allowed
    assert pre_tool_call_guard("write_file", {"path": str(staging)}) is None
    # Path traversal outside workspace blocked
    escape = pre_tool_call_guard("write_file", {"path": str(ws / ".." / "escape.py")})
    assert escape is not None and escape["action"] == "block"
    # GitHub workflow modification blocked
    wf = pre_tool_call_guard("write_file", {"path": str(ws / ".github" / "workflows" / "ci.yml")})
    assert wf is not None and wf["action"] == "block"
    # git push blocked
    push = pre_tool_call_guard("terminal", {"command": "git push origin main"})
    assert push is not None and push["action"] == "block"


def test_post_tool_call_audit_writes_jsonl(monkeypatch, tmp_path: Path):
    audit_file = tmp_path / "audit.jsonl"
    monkeypatch.setenv("EPAC_ACTIVE_ROLE", "critic")
    monkeypatch.setenv("EPAC_RUN_ID", "r123")
    monkeypatch.setenv("EPAC_AUDIT_LOG_PATH", str(audit_file))

    post_tool_call_audit("read_file", {"path": "app.py"}, result="ok")
    lines = audit_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["role"] == "critic" and row["run_id"] == "r123" and row["tool"] == "read_file"


def test_scanners_sarif_and_test_commands(tmp_path: Path):
    sarif_file = tmp_path / "scan.sarif"
    sarif_file.write_text(
        json.dumps(
            {
                "version": "2.1.0",
                "runs": [
                    {
                        "results": [
                            {
                                "ruleId": "CWE-798",
                                "level": "error",
                                "message": {"text": "Secret in code"},
                                "locations": [
                                    {
                                        "physicalLocation": {
                                            "artifactLocation": {"uri": "app.py"},
                                            "region": {"startLine": 7},
                                        }
                                    }
                                ],
                            }
                        ]
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    findings = run_scanners(tmp_path, ["sarif"])
    assert len(findings) == 1
    assert findings[0].location == "app.py:7"

    checks = run_test_commands(tmp_path, ["python3 -c 'print(42)'", "python3 -c 'import sys; sys.exit(1)'"])
    assert checks[0].passed is True and "42" in checks[0].output
    assert checks[1].passed is False
