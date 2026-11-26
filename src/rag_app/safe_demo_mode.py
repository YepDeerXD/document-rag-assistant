"""Explicit opt-in safe demonstration mode; no global default is changed.

The dedicated launcher sets the flag for its own process. The service enforces
extractive-only requests even if a caller bypasses the visual selector.
"""
import os


def enabled() -> bool:
    return os.environ.get("RAG_EXTRACTIVE_DEMO", "0") == "1"


def allowed_mode(mode: str) -> str:
    if enabled() and mode != "extractive":
        raise ValueError(
            "В безопасном демо доступен только строгий режим точных выдержек."
        )
    return mode
