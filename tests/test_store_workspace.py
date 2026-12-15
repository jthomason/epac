"""Tests for durable SQLite EPACStore and real git worktree / doc workspaces."""

from __future__ import annotations

import subprocess
from pathlib import Path

from epac.models import RunPhase, RunState, RunStatus
from epac.store import EPACStore
from epac.workspace import (
    prepare_workspace,
    remove_worktree,
    ship_worktree,
    snapshot_code_changes,
    snapshot_doc_iteration,
)


def test_store_roundtrip_across_instances(tmp_path: Path):
    store1 = EPACStore(data_dir=tmp_path / "data")
    state = RunState(run_id="r001", title="Rate limiter", status=RunStatus.RUNNING, phase=RunPhase.ACTING)
    store1.save_run(state)
    store1.save_artifact("r001", "planner", "plan", "p1", {"summary": "Do it"})

    store2 = EPACStore(data_dir=tmp_path / "data")
    loaded = store2.load_run("r001")
    assert loaded is not None
    assert loaded.title == "Rate limiter"
    assert loaded.phase == RunPhase.ACTING

    latest = store2.load_run("latest")
    assert latest is not None and latest.run_id == "r001"
    assert len(store2.list_runs()) == 1


def test_code_worktree_isolation_diff_and_ship(git_repo: Path, tmp_path: Path):
    run_dir = tmp_path / "run_code"
    run_dir.mkdir()
    ws = prepare_workspace(
        workdir=git_repo,
        run_id="abc12345",
        title="Add rate limiting",
        run_dir=run_dir,
        requested_track="auto",
        use_worktree=True,
    )
    assert ws.track == "code"
    assert ws.is_worktree is True
    assert ws.worktree_branch.startswith("epac/abc12345/")

    # Edit inside worktree — main repo must remain untouched
    wt = Path(ws.workspace_path)
    (wt / "app.py").write_text("def greet():\n    return 'hello world'\n", encoding="utf-8")
    (wt / "rate.py").write_text("LIMIT = 100\n", encoding="utf-8")
    assert "hello world" not in (git_repo / "app.py").read_text(encoding="utf-8")

    deltas, diff_text, sha = snapshot_code_changes(wt, ws.base_commit, cycle=1, actor_round=1)
    paths = {d.path for d in deltas}
    assert paths == {"app.py", "rate.py"}
    assert "hello world" in diff_text
    assert sha and sha != ws.base_commit

    # Ship merges worktree branch cleanly into main
    ok, msg = ship_worktree(git_repo, ws.worktree_branch, mode="merge")
    assert ok is True, msg
    assert "hello world" in (git_repo / "app.py").read_text(encoding="utf-8")
    assert (git_repo / "rate.py").exists()

    remove_worktree(git_repo, wt)
    assert not wt.exists()


def test_doc_track_auto_detect_and_redlines(tmp_path: Path):
    non_git = tmp_path / "contracts"
    non_git.mkdir()
    run_dir = tmp_path / "run_doc"
    run_dir.mkdir()

    ws = prepare_workspace(
        workdir=non_git,
        run_id="doc11111",
        title="Review MSA",
        run_dir=run_dir,
        requested_track="auto",
    )
    assert ws.track == "doc"
    assert ws.is_worktree is False

    p1, diff1 = snapshot_doc_iteration(ws.workspace_path, cycle=1, actor_round=1, content="# Review\n- Liability uncapped\n")
    assert p1.exists()
    assert "+# Review" in diff1

    p2, diff2 = snapshot_doc_iteration(
        ws.workspace_path,
        cycle=1,
        actor_round=2,
        content="# Review\n- Liability uncapped\n- Section 7.4 force majeure carve-out\n",
        previous_artifact_path=str(p1),
    )
    assert p2.exists()
    assert "+- Section 7.4 force majeure carve-out" in diff2
    assert "Section 7.4" in (Path(ws.workspace_path) / "latest.md").read_text(encoding="utf-8")
