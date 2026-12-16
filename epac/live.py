"""Real-time live activity feed (`live.json`) for streaming EPAC workers and Desktop UI."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_ACTIVITY_EVENTS = 30


def _now_ms() -> int:
    return int(time.time() * 1000)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_live_state(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "live.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def write_live_state(run_dir: Path, payload: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "live.json"
    tmp = run_dir / f".live.{os.getpid()}.tmp"
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


def emit_plugin_update(plugin_ctx: Any, run_id: str, payload: dict[str, Any]) -> None:
    """Broadcast `plugin.epac.updated` to connected Hermes Desktop clients when running in gateway."""
    if plugin_ctx is None:
        return
    emit_fn = getattr(plugin_ctx, "emit", None)
    if callable(emit_fn):
        try:
            emit_fn("updated", {"run_id": run_id, **payload})
        except Exception:
            pass


class LiveTracker:
    """Tracks real-time worker activity (tool calls, text deltas, elapsed time) for one EPAC stage."""

    def __init__(
        self,
        *,
        run_dir: Path,
        run_id: str,
        stage: str,
        performer: str,
        phase: str,
        cycle: int,
        round_num: int,
        plugin_ctx: Any = None,
    ) -> None:
        self.run_dir = run_dir
        self.run_id = run_id
        self.stage = stage
        self.performer = performer
        self.phase = phase
        self.cycle = cycle
        self.round_num = round_num
        self.plugin_ctx = plugin_ctx
        self._last_emit_s = 0.0

        existing = read_live_state(run_dir)
        raw_tail = existing.get("activity_tail")
        prior_tail: list[dict[str, Any]] = list(raw_tail[-MAX_ACTIVITY_EVENTS:]) if isinstance(raw_tail, list) else []
        self._state: dict[str, Any] = {
            "run_id": run_id,
            "active": True,
            "phase": phase,
            "stage": stage,
            "performer": performer,
            "cycle": cycle,
            "round_num": round_num,
            "stage_started_at_ms": _now_ms(),
            "updated_at_ms": _now_ms(),
            "tool_count": 0,
            "last_activity": f"Starting {stage} ({performer})...",
            "text_preview": "",
            "activity_tail": prior_tail,
        }
        self._append("stage_start", f"{stage.title()} ({performer}) started c{cycle} r{round_num}", force_emit=True)

    def _append(self, kind: str, text: str, *, force_emit: bool = False) -> None:
        now_ms = _now_ms()
        self._state["updated_at_ms"] = now_ms
        self._state["last_activity"] = text[:200]
        tail: list[dict[str, Any]] = self._state["activity_tail"]
        tail.append(
            {
                "ts": _now_iso(),
                "ts_ms": now_ms,
                "stage": self.stage,
                "performer": self.performer,
                "kind": kind,
                "text": text[:240],
            }
        )
        if len(tail) > MAX_ACTIVITY_EVENTS:
            del tail[:-MAX_ACTIVITY_EVENTS]
        write_live_state(self.run_dir, self._state)

        now_s = time.monotonic()
        if force_emit or (now_s - self._last_emit_s) >= 0.75:
            self._last_emit_s = now_s
            emit_plugin_update(
                self.plugin_ctx,
                self.run_id,
                {
                    "phase": self.phase,
                    "stage": self.stage,
                    "performer": self.performer,
                    "kind": kind,
                    "last_activity": self._state["last_activity"],
                    "tool_count": self._state["tool_count"],
                },
            )

    def on_tool_use(self, name: str, tool_input: Any = None) -> None:
        self._state["tool_count"] = int(self._state.get("tool_count", 0)) + 1
        detail = ""
        if isinstance(tool_input, dict):
            for k in ("path", "pattern", "command", "query", "url"):
                if tool_input.get(k):
                    detail = f" {str(tool_input[k])[:90]}"
                    break
        self._append("tool_use", f"{name}{detail}", force_emit=True)

    def on_tool_result(self, name: str, duration_ms: int = 0, is_error: bool = False) -> None:
        suffix = " (error)" if is_error else (f" ({duration_ms}ms)" if duration_ms else "")
        self._append("tool_result", f"{name} done{suffix}")

    def on_text_delta(self, delta: str) -> None:
        if not delta:
            return
        cur = (self._state.get("text_preview") or "") + delta
        self._state["text_preview"] = cur[-400:]
        now_s = time.monotonic()
        if (now_s - self._last_emit_s) >= 1.5:
            self._state["updated_at_ms"] = _now_ms()
            write_live_state(self.run_dir, self._state)
            self._last_emit_s = now_s
            emit_plugin_update(
                self.plugin_ctx,
                self.run_id,
                {"phase": self.phase, "stage": self.stage, "kind": "text"},
            )

    def finish(self, summary: str, *, active: bool = False) -> None:
        self._state["active"] = active
        self._append("stage_done", summary, force_emit=True)
