"""FastLlmRunner — lightweight single-shot structured completion via Hermes `ctx.llm`."""

from __future__ import annotations

import time
from typing import Any

from ..models import StageProvenance, TokenUsage
from . import RunnerRequest, RunnerResult


class FastLlmRunner:
    """Uses Hermes's host-owned `ctx.llm` facade (no subprocess startup, no tools)."""

    def run(self, req: RunnerRequest) -> RunnerResult:
        ctx = req.plugin_ctx
        if ctx is None or not hasattr(ctx, "llm"):
            return RunnerResult(
                status="error",
                error=(
                    "Fast runner requires Hermes PluginContext `ctx.llm`. "
                    "Switch this stage to `runner: agent` for standalone CLI runs."
                ),
            )

        cfg = req.stage_config
        kwargs: dict[str, Any] = {
            "prompt": req.prompt,
            "response_format": "json",
        }
        # Probe capabilities gracefully (fail-closed per Hermes plugin contract)
        has_cap = getattr(ctx, "has_capability", None)
        if cfg.provider and cfg.provider.lower() != "auto":
            if callable(has_cap) and has_cap("llm.provider_override"):
                kwargs["provider"] = cfg.provider
        if cfg.model and cfg.model.lower() != "default":
            if callable(has_cap) and has_cap("llm.model_override"):
                kwargs["model"] = cfg.model

        t0 = time.monotonic()
        try:
            llm = ctx.llm
            if hasattr(llm, "complete_structured"):
                resp = llm.complete_structured(**kwargs)
            else:
                kwargs.pop("response_format", None)
                resp = llm.complete(**kwargs)
        except Exception as exc:
            return RunnerResult(status="error", error=f"Fast LLM call failed for {req.stage}: {exc}")

        duration_ms = int((time.monotonic() - t0) * 1000)
        parsed = getattr(resp, "parsed", None)
        raw_out = parsed if parsed is not None else getattr(resp, "text", str(resp))

        resp_usage = getattr(resp, "usage", None)
        usage = TokenUsage(
            input_tokens=int(getattr(resp_usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(resp_usage, "output_tokens", 0) or 0),
            total_tokens=int(getattr(resp_usage, "total_tokens", 0) or 0),
            cache_read_tokens=int(getattr(resp_usage, "cache_read_tokens", 0) or 0),
            cache_write_tokens=int(getattr(resp_usage, "cache_write_tokens", 0) or 0),
        )

        prov = StageProvenance(
            performer_kind="llm",
            stage=req.stage,  # type: ignore[arg-type]
            performer=cfg.display_name,
            runner="fast",
            provider=str(getattr(resp, "provider", cfg.provider) or ""),
            model=str(getattr(resp, "model", cfg.model) or ""),
            reasoning=cfg.reasoning,
            duration_ms=duration_ms,
            usage=usage,
        )
        return RunnerResult(status="ok", raw_output=raw_out, provenance=prov)
