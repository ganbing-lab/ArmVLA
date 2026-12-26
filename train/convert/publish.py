"""Publish completed local directories without replacing concurrent exports."""

import os


def publish(source, destination):
    if os.name == "nt":
        # Windows rename refuses any existing destination.
        source.rename(destination)
        return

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
