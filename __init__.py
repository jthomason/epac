"""Hermes native plugin entry point for EPAC."""

from __future__ import annotations

from .epac.plugin import register

__all__ = ["register"]
