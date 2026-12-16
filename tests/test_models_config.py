"""Tests for EPAC models, 3-layer config resolution, presets, and `.epac.yaml`."""

from __future__ import annotations

from pathlib import Path

import pytest

from epac.config import (
    EPACSettings,
    StageConfig,
    load_project_config,
    parse_stage_spec,
    resolve_settings,
    save_project_config,
)
from epac.models import CriticVerdict, CritiqueArtifact, CritiqueFinding, FindingSeverity


def test_parse_stage_specs():
    assert parse_stage_spec("human").is_human is True

    g = parse_stage_spec("google/gemini-2.5-pro@high", stage="planner")
    assert g.is_human is False
    assert g.runner == "agent"
    assert g.model == "google/gemini-2.5-pro"
    assert g.reasoning == "high"

    c = parse_stage_spec("anthropic/claude-opus-4-6", stage="critic")
    assert c.provider == ""
    assert c.model == "anthropic/claude-opus-4-6"

    or_spec = parse_stage_spec("openrouter/anthropic/claude-opus-4-6", stage="critic")
    assert or_spec.provider == "openrouter"
    assert or_spec.model == "anthropic/claude-opus-4-6"

    codex = parse_stage_spec("openai-codex/gpt-5.3-codex", stage="actor")
    assert codex.provider == "openai-codex"
    assert codex.model == "gpt-5.3-codex"

    f = parse_stage_spec("fast:haiku", stage="critic")
    assert f.runner == "fast"
    assert f.model == "haiku"

    cli = parse_stage_spec("cli:codex", stage="actor")
    assert cli.runner == "cli"
    assert cli.cli_tool == "codex"


def test_three_layer_config_precedence(git_repo: Path):
    global_cfg = {
        "plan_max_rounds": 3,
        "stages": {
            "planner": "sonnet",
            "actor": "codex",
            "critic": "gemini",
        },
    }
    save_project_config(
        git_repo,
        {
            "stages": {
                "planner": "google/gemini-2.5-pro",
                "actor": "google/gemini-2.5-pro",
                "critic": "anthropic/claude-opus-4-6",
            }
        },
    )
    loaded = load_project_config(git_repo)
    assert loaded["stages"]["critic"] == "anthropic/claude-opus-4-6"

    # Project overrides global; per-run overrides project
    resolved = resolve_settings(
        workdir=git_repo,
        global_settings=global_cfg,
        overrides={"stages": {"critic": "human"}},
    )
    assert resolved.plan_max_rounds == 3
    assert resolved.stages.get("planner").model == "google/gemini-2.5-pro"
    assert resolved.stages.get("actor").model == "google/gemini-2.5-pro"
    assert resolved.stages.get("critic").is_human is True


def test_presets_and_diversity_warning():
    s = resolve_settings(
        overrides={"stages": {"actor": "sonnet", "critic": "sonnet"}},
    )
    assert len(s.diversity_warnings()) == 1

    s2 = resolve_settings(
        overrides={"stages": {"actor": "codex", "critic": "gemini"}},
    )
    assert s2.diversity_warnings() == []

    pair = resolve_settings(preset="pair")
    assert pair.stages.get("expert").is_human is True
    assert pair.stages.get("actor").is_human is True
    assert pair.stages.get("critic").is_human is False

    auto = resolve_settings(preset="autonomous")
    assert auto.stages.get("expert").is_human is False

    with pytest.raises(ValueError):
        resolve_settings(preset="nonexistent")


def test_critique_verdict_invariant_and_sarif():
    c = CritiqueArtifact(
        target="output",
        verdict=CriticVerdict.SATISFIED,
        findings=[
            CritiqueFinding(
                severity=FindingSeverity.MUST_FIX,
                category="security",
                message="Hardcoded API key",
                location="app/config.py:12",
                suggested_fix="Read from os.environ",
            )
        ],
    )
    # Invariant: MUST_FIX finding forces REFINE even if SATISFIED was passed
    assert c.verdict == CriticVerdict.REFINE
    sarif = c.to_sarif_dict()
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["results"][0]["level"] == "error"
    assert sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]["startLine"] == 12
