"""Free-space readings for the disk checks of the backup job and the health monitor."""

from __future__ import annotations

import shutil
from pathlib import Path

GB = 1024**3


def free_bytes(path: Path) -> int:
    """Bytes available to this user on the filesystem holding ``path``."""
    return shutil.disk_usage(path).free
