"""EPAC — Expert-Planner-Actor-Critic iterative refinement plugin for Hermes Agent."""

from .config import EPACSettings, StageConfig, StageRoster, resolve_settings, save_project_config
from .engine import EPACEngine
from .models import (
    ActorOutput,
    CriticVerdict,
    CritiqueArtifact,
    CritiqueFinding,
    FindingSeverity,
    GuidanceVersion,
    PlanArtifact,
    RefinementEvent,
    RunPhase,
    RunState,
    RunStatus,
    StageProvenance,
)
from .plugin import register
from .store import EPACStore

__all__ = [
    "ActorOutput",
    "CriticVerdict",
    "CritiqueArtifact",
    "CritiqueFinding",
    "EPACEngine",
    "EPACSettings",
    "EPACStore",
    "FindingSeverity",
    "GuidanceVersion",
    "PlanArtifact",
    "RefinementEvent",
    "RunPhase",
    "RunState",
    "RunStatus",
    "StageConfig",
    "StageProvenance",
    "StageRoster",
    "register",
    "resolve_settings",
    "save_project_config",
]

__version__ = "1.0.0"
