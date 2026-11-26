"""Safe user-facing errors and incident IDs without exception messages or source data."""
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid


class UserActionError(ValueError):
    """Only raise with application-authored messages, never parser/model text."""


def record_incident(root, exception, stage="operation"):
    reference = uuid.uuid4().hex[:12]
    event = dict(id=reference, at=datetime.now(timezone.utc).isoformat(),
                 stage=stage if stage in {"operation", "startup", "interface"} else "operation",
                 error_type=type(exception).__name__)
    try:
        folder = Path(root) / "desktop"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "incidents.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")
    except OSError:
        pass  # Error reporting must not prevent a controlled message or application close.
    return reference
