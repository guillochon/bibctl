"""The converted library on disk, so that a new process need not parse the .bib file again.

It only holds a copy, and any problem with it means parsing as usual. It is a pickle, which is
as safe as the program itself: it lies in the user's own folder and is never shared.
"""

from __future__ import annotations

import contextlib
import gc
import os
import pickle
from pathlib import Path

from . import __version__

#: The modules that decide what is in the cache. A change to any of them makes it out of date.
_CODE = ("bibfile.py", "tex.py", "bdsk.py", "library.py")


def _made_by() -> tuple:
    stats = [Path(__file__).with_name(n).stat() for n in _CODE]
    return (__version__, *((st.st_mtime_ns, st.st_size) for st in stats))


@contextlib.contextmanager
def _no_gc():
    """Collecting garbage while making many objects at once only costs time."""
    was = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was:
            gc.enable()


def load(path: Path) -> tuple | None:
    """What save() was given, if this version of the program wrote it."""
    try:
        with _no_gc(), open(path, "rb") as fh:
            if pickle.load(fh) != _made_by():
                return None
            return pickle.load(fh)
    except Exception:  # missing, damaged, or from other code
        return None


def save(path: Path, content: tuple) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with contextlib.suppress(OSError):  # another process may be reading it
        path.parent.mkdir(parents=True, exist_ok=True)
        with _no_gc(), open(tmp, "wb") as fh:
            pickle.dump(_made_by(), fh, protocol=5)
            pickle.dump(content, fh, protocol=5)
        os.replace(tmp, path)
    with contextlib.suppress(OSError):
        tmp.unlink()
