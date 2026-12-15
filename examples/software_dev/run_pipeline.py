"""EPAC v1.0.0 Quickstart Example (Hermes Plugin & Python API).

Preferred usage inside Hermes chat:
  "Hey, let's use EPAC on this repo. Add per-client Redis rate limiting (100 req/min,
   HTTP 429 with Retry-After), fail open if Redis is down, never log raw API keys."

Or via zero-token slash command / CLI:
  hermes epac project set --p google/gemini-2.5-pro --a google/gemini-2.5-pro --c anthropic/claude-opus-4-6
  hermes epac start "Add per-client Redis rate limiting with fail-open handling"
  hermes epac status
  hermes epac ship

This script demonstrates invoking the exact same EPACEngine directly from Python.
"""

from __future__ import annotations

from epac import EPACEngine, EPACStore
from epac.render import render_expert_brief


def main() -> None:
    engine = EPACEngine(store=EPACStore())
    state = engine.start_run(
        guidance=(
            "Add per-API-key Redis rate limiting (100 req/min sliding window, HTTP 429 "
            "with Retry-After). Fail open with a warning if Redis is unreachable, and "
            "never log raw API keys."
        ),
        workdir=".",
        overrides={
            "stages": {
                "expert": "human",
                "planner": "default",
                "actor": "default",
                "critic": "default",
            }
        },
    )
    state = engine.advance(state.run_id)
    print(render_expert_brief(state))


if __name__ == "__main__":
    main()
