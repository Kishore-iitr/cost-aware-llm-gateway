"""OpenAI-compatible gateway (M4): cache -> router -> tier (+ 3-sample check) -> usage log."""

from .app import create_app

__all__ = ["create_app"]
