"""Small helpers for durable, atomic persistence of local learning state."""
from __future__ import annotations

import os
from pathlib import Path


def sync_directory(directory: str | Path) -> None:
    """Best-effort sync of a directory entry after a rename on POSIX systems."""
    if os.name == "nt":
        return
    try:
        descriptor = os.open(
            directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        # Some filesystems do not support syncing directory descriptors.
        pass
    finally:
        os.close(descriptor)


def sync_file(path: str | Path) -> None:
    """Flush a completed file to storage before publishing its name."""
    with Path(path).open("rb+") as stream:
        stream.flush()
        os.fsync(stream.fileno())


def durable_replace(source: str | Path, destination: str | Path) -> None:
    """Flush a completed temporary file before atomically publishing it."""
    source = Path(source)
    destination = Path(destination)
    sync_file(source)
    os.replace(source, destination)
    sync_directory(destination.parent)
