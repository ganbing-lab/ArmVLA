"""Publish completed local directories without replacing concurrent exports."""

import os
from time import sleep


def publish(source, destination):
    if os.name == "nt":
        # Windows rename refuses any existing destination.
        # A just-written file can briefly be held open by another Windows process.
        for delay in (0.025, 0.05, 0.1, 0.2, 0.4, None):
            try:
                source.rename(destination)
                return
            except PermissionError as exc:
                if delay is None or getattr(exc, "winerror", None) not in (5, 32) or os.path.lexists(destination):
                    raise
                sleep(delay)

    # POSIX rename can replace an empty directory. Reserve the name exclusively
    # first, then atomically replace our empty placeholder with the full dataset.
    destination.mkdir()
    try:
        source.rename(destination)
    except OSError:
        # rmdir cannot remove a directory populated by another process.
        try:
            destination.rmdir()
        except OSError:
            pass
        raise
