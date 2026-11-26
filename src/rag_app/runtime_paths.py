"""Consistent per-user persistence roots in source and frozen Windows builds.

Bundled Python resources and PyInstaller's temporary extraction directory are
never suitable defaults for mutable document, chat or incident databases.
"""

import os
from pathlib import Path
import sys


def default_data_root(source_root: Path, *, demo: bool = False) -> Path:
    """Resolve a writable-location candidate without creating any directory.

    Explicit --data-root remains the responsibility of the CLI caller.
    Existing source-tree defaults are kept; frozen builds use a user profile.
    """
    name = "demo_data" if demo else "data"
    if not getattr(sys, "frozen", False):
        return Path(source_root) / name
    local = os.environ.get("LOCALAPPDATA", "")
    base = Path(local) if local.strip() else Path()
    if not local.strip() or not base.is_absolute():
        base = Path.home() / "AppData" / "Local"
    return base / "RagKnowledgeAssistant" / name
