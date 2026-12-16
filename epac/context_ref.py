"""Hermes @epac:<run_id|latest> ContextReferenceProvider."""

from __future__ import annotations

from typing import Any

from .render import render_expert_brief
from .store import EPACStore

try:
    from agent.context_references import ContextCompletionItem as _HermesCompletionItem
    from agent.context_references import ContextReferenceProvider as _HermesProvider
    ContextCompletionItem: Any = _HermesCompletionItem
    ContextReferenceProvider: Any = _HermesProvider
except ImportError:  # Allows standalone unit tests outside Hermes runtime
    from abc import ABC, abstractmethod
    from dataclasses import dataclass

    @dataclass
    class _FallbackCompletionItem:
        text: str
        display: str = ""
        meta: str = ""

    class _FallbackProvider(ABC):
        prefix: str = ""
        description: str = ""

        @abstractmethod
        async def autocomplete(self, query: str, *, limit: int = 10) -> list[Any]: ...

        @abstractmethod
        async def expand(self, target: str) -> str | None: ...

    ContextCompletionItem = _FallbackCompletionItem
    ContextReferenceProvider = _FallbackProvider


class EPACContextReferenceProvider(ContextReferenceProvider):
    """Expands `@epac:latest` or `@epac:<run_id>` into the run's brief + latest diff excerpt."""

    prefix = "epac"
    description = "EPAC loop run brief, refinement log, and diff"

    def __init__(self, store: EPACStore | None = None) -> None:
        self._store = store or EPACStore()

    async def autocomplete(self, query: str, *, limit: int = 10) -> list[Any]:
        q = query.strip().lower()
        items: list[Any] = []
        if not q or "latest".startswith(q):
            items.append(ContextCompletionItem(text="latest", display="latest", meta="Most recent EPAC run"))
        for row in self._store.list_runs(limit=limit):
            rid = row["run_id"]
            if not q or q in rid.lower() or q in (row.get("title") or "").lower():
                items.append(
                    ContextCompletionItem(
                        text=rid,
                        display=rid,
                        meta=f"{row.get('status')} | {(row.get('title') or '')[:48]}",
                    )
                )
        return items[:limit]

    async def expand(self, target: str) -> str | None:
        key = target.strip() or "latest"
        state = self._store.load_run(key)
        if state is None:
            return None
        parts: list[Any] = [render_expert_brief(state)]
        if state.latest_output and state.latest_output.diff_text:
            diff = state.latest_output.diff_text[:8000]
            parts.append("\n```diff\n" + diff + "\n```")
        return "\n".join(parts)
