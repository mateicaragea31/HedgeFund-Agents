"""Where the data archive lives: $AIHF_DATA/<name>.

Each dataset has its own folder, so collecting a new window never overwrites the files an
earlier experiment read (E1 must stay reproducible):
    archive                 the paper window (2024), used by E1
    archive_sep-nov_2026    Phase 1b (Sep-Nov 2026)
An experiment names its folder in its yaml (`archive:`); collectors and reports take --archive.
"""

import os
import re
from pathlib import Path

DEFAULT_ARCHIVE = "archive"


def archive_root(name: str = DEFAULT_ARCHIVE) -> Path:
    """$AIHF_DATA/<name>, e.g. archive_root("archive_sep-nov_2026")."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError(f"archive must be a plain folder name, got {name!r}")
    data = os.environ.get("AIHF_DATA")
    if not data:
        raise RuntimeError("set AIHF_DATA (e.g. in ~/.bashrc)")
    return Path(data) / name
