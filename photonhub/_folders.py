"""Folders the client creates, never writable by other users.

``Path.mkdir(mode=..., parents=True)`` gives the parents it makes the default
mode, so under a umask of 0002 (Ubuntu's default) a missing ``~/.config`` or
``~/.cache/photonhub`` came out group-writable, and whoever can write a
folder can put another folder in place of one inside it. :func:`make_folders`
makes each missing level itself, with a mode that has no group or other write
bit, so the umask can only make it stricter.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union

#: The mode of each missing parent, under the umask: no group or other write.
PARENT_MODE = 0o755


def make_folders(path: Union[str, Path], mode: int = PARENT_MODE) -> Path:
    """``mkdir -p path``, with ``path`` made with ``mode`` and each missing
    parent with :data:`PARENT_MODE`, both under the umask.

    Folders that exist are left as they are. Something at ``path`` that is not
    a folder raises :class:`FileExistsError`, as ``Path.mkdir`` does. Returns
    ``path``.
    """
    path = Path(path)
    missing = []
    probe = path
    while not os.path.lexists(probe) and probe.parent != probe:
        missing.append(probe)
        probe = probe.parent
    for folder in reversed(missing):
        try:
            folder.mkdir(mode=mode if folder == path else PARENT_MODE)
        except FileExistsError:
            pass  # made meanwhile by another process; checked below for path
    path.mkdir(mode=mode, exist_ok=True)
    return path
