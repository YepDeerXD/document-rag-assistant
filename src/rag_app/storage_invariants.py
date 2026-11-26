"""Shared integrity checks for persisted document metadata.

These guards validate stored SQLite values, not untrusted public file uploads.
"""

from pathlib import Path


_WINDOWS_FORBIDDEN = frozenset('<>:"|?*')
_WINDOWS_DEVICES = frozenset({"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
                             | {f"COM{number}" for number in range(1, 10)}
                             | {f"LPT{number}" for number in range(1, 10)}
                             | {f"{prefix}{number}" for prefix in ("COM", "LPT")
                                for number in "¹²³"})


def valid_original_filename(value: object) -> bool:
    """Return whether metadata names one plain file, never a path or control text."""
    return (isinstance(value, str)
            and bool(value.strip())
            and len(value) <= 1024
            and value not in {".", ".."}
            and not any(char in value for char in "/\\")
            and not any(char in value for char in _WINDOWS_FORBIDDEN)
            and not any(ord(char) < 32 for char in value)
            and not value.endswith((".", " "))
            and value.split(".", 1)[0].rstrip(" ").upper() not in _WINDOWS_DEVICES
            and Path(value).name == value)
