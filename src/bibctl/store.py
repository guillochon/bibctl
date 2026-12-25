"""Safe writes: a lock, a backup, a verified atomic replace, and undo."""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import BibctlError
from .bibfile import Document, Entry, Item
from .config import Config

KEEP_BACKUPS = 100


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


@contextlib.contextmanager
def file_lock(path: Path, timeout: float = 20) -> Iterator[None]:
    """An OS lock, released even if the process dies. It covers this computer only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as fh:
        deadline = time.monotonic() + timeout
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as e:
                if time.monotonic() > deadline:
                    raise BibctlError("another bibctl command is changing the library") from e
                time.sleep(0.1)
        try:
            yield
        finally:
            if os.name == "nt":
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


def _retry(fn: Callable, *args) -> None:
    """Network drives and virus scanners hold files briefly; give them a moment."""
    for attempt in range(6):
        try:
            return fn(*args)
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.3 * (attempt + 1))


def _new_file(src: Path | bytes, dest: Path) -> None:
    """Write dest, refusing to overwrite anything."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(dest, "xb") as out:
            if isinstance(src, bytes):
                out.write(src)
            else:
                with open(src, "rb") as fh:
                    shutil.copyfileobj(fh, out)
    except FileExistsError as e:
        raise BibctlError(f"{dest} already exists") from e
    except BaseException:
        with contextlib.suppress(OSError):
            dest.unlink()
        raise


@dataclass
class Transaction:
    doc: Document
    cfg: Config
    op_id: str
    files: list[dict] = field(default_factory=list)
    _content: list[Path | bytes | None] = field(default_factory=list)

    def add_file(self, src: Path | bytes, dest: Path) -> None:
        self.files.append({"action": "add", "path": str(dest)})
        self._content.append(src)

    def trash_file(self, path: Path) -> None:
        dest = self.cfg.trash_dir / self.op_id / path.name
        self.files.append({"action": "trash", "path": str(path), "trash": str(dest)})
        self._content.append(None)


def _do(action: dict, content: Path | bytes | None) -> None:
    if action["action"] == "add":
        _new_file(content, Path(action["path"]))
    else:
        dest = Path(action["trash"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        _retry(os.replace, action["path"], dest)


def _revert_file(action: dict, op_id: str, cfg: Config) -> None:
    path = Path(action["path"])
    if action["action"] == "add":
        # Undoing an addition also goes through the trash, so no PDF is ever destroyed.
        if path.exists():
            dest = cfg.trash_dir / f"undone-{op_id}" / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            _retry(os.replace, path, dest)
    elif Path(action["trash"]).exists():
        if path.exists():
            raise BibctlError(f"can't restore {path.name}: a file with that name exists")
        _retry(os.replace, action["trash"], path)


def _anchor(it: Item) -> str:
    """A name for an item that survives edits to it."""
    return it.key if isinstance(it, Entry) else it.raw[:60]


def _diff(before: list[Item], after: list[Item], raw_before: dict[int, str]) -> list[dict]:
    """Per-item changes, so an undo can still work after unrelated later edits."""
    changes = []
    kept = {id(it) for it in after}
    known = {id(it) for it in before}
    prev = None
    for it in before:
        if it.kind == "text":
            continue
        if id(it) not in kept:
            changes.append({"before": raw_before[id(it)], "after": None, "follows": prev})
        elif it.raw != raw_before[id(it)]:
            changes.append({"before": raw_before[id(it)], "after": it.raw})
        if id(it) in kept:
            prev = _anchor(it)
    for it in after:
        if it.kind != "text" and id(it) not in known:
            changes.append({"before": None, "after": it.raw})
    return changes


class Store:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dir = cfg.state_dir
        self.history = self.dir / "history"
        self.mirror = self.dir / "mirror.bib"
        self._cached: tuple[tuple, bytes, Document] | None = None
        self.parse: Callable[[bytes], Document] = Document.from_bytes  # used for reading only

    # Reading

    def _stamp(self) -> tuple:
        st = self.cfg.bib.stat()
        return st.st_mtime_ns, st.st_size

    def read(self) -> tuple[Document, bool]:
        """The library, and whether it came from the real file or an offline copy.

        The document is shared and must not be modified; use transaction() for that.
        """
        try:
            stamp = self._stamp()
            if not self._cached or self._cached[0] != stamp:
                data = self.cfg.bib.read_bytes()
                self._cached = (stamp, data, self.parse(data))
                self._save_mirror(data)
            return self._cached[2], True
        except OSError as e:
            if self._cached:
                return self._cached[2], False
            if self.mirror.is_file():
                data = self.mirror.read_bytes()
                self._cached = ((), data, self.parse(data))
                return self._cached[2], False
            raise BibctlError(f"can't read {self.cfg.bib}: {e}") from e

    def data_sha(self) -> str:
        self.read()
        return sha(self._cached[1])

    def _save_mirror(self, data: bytes) -> None:
        with contextlib.suppress(OSError):
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.mirror.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, self.mirror)

    # Writing

    def _write(self, data: bytes, expected: bytes) -> None:
        """Replace the library with data, provided it still holds expected."""
        bib = self.cfg.bib
        tmp = bib.with_name(f".{bib.name}.{os.getpid()}.tmp")
        try:
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            if tmp.read_bytes() != data:
                raise BibctlError("the new library did not read back correctly; nothing changed")
            if bib.read_bytes() != expected:
                raise BibctlError("the library changed on disk during this edit; try again")
            _retry(os.replace, tmp, bib)
        finally:
            with contextlib.suppress(OSError):
                tmp.unlink()
        self._cached = None

    def _journal(self, op: dict) -> None:
        self.history.mkdir(parents=True, exist_ok=True)
        path = self.history / f"{op['id']}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(op, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    def _recover(self, current: bytes) -> None:
        """Settle an operation that a crash left half done."""
        for path in sorted(self.history.glob("*.json"), reverse=True):
            data = path.read_bytes()  # large, so only parsed if it may be unfinished
            if b'"status": "pending"' not in data:
                continue
            op = json.loads(data)
            if op["status"] != "pending":
                continue
            if sha(current) == op["after_sha"]:
                op["status"] = "done"
            else:
                for f in reversed(op["files"]):
                    _revert_file(f, op["id"], self.cfg)
                op["status"] = "failed"
            self._journal(op)

    @contextlib.contextmanager
    def transaction(self, name: str, detail: str = "") -> Iterator[Transaction]:
        """Edit a fresh copy of the library; it is saved when the block ends without error."""
        with file_lock(self.dir / "lock"):
            try:
                before = self.cfg.bib.read_bytes()
            except OSError as e:
                raise BibctlError(f"can't change the library, {self.cfg.bib}: {e}") from e
            self._recover(before)
            doc = Document.from_bytes(before)
            original = list(doc.items)
            raws = {id(it): it.raw for it in original}
            op_id = f"{time.time_ns() // 1000:x}"
            tx = Transaction(doc, self.cfg, op_id)
            yield tx
            after = doc.to_bytes()
            if after == before and not tx.files:
                return
            self._verify(doc, after)
            op = {
                "id": op_id,
                "time": datetime.now().astimezone().isoformat(timespec="seconds"),
                "name": name,
                "detail": detail,
                "status": "pending",
                "before_sha": sha(before),
                "after_sha": sha(after),
                "files": [],
                "changes": _diff(original, doc.items, raws),
            }
            self.history.mkdir(parents=True, exist_ok=True)
            with gzip.open(self.history / f"{op_id}.bib.gz", "wb", compresslevel=6) as fh:
                fh.write(before)
            self._journal(op)
            try:
                for action, content in zip(tx.files, tx._content, strict=True):
                    if action["action"] == "add" and Path(action["path"]).exists():
                        raise BibctlError(f"{action['path']} already exists")
                    op["files"].append(action)
                    self._journal(op)
                    _do(action, content)
                if after != before:
                    self._write(after, before)
            except BaseException:
                for f in reversed(op["files"]):
                    _revert_file(f, op_id, self.cfg)
                op["status"] = "failed"
                self._journal(op)
                raise
            op["status"] = "done"
            self._journal(op)
            self._prune()

    @staticmethod
    def _verify(doc: Document, data: bytes) -> None:
        again = Document.from_bytes(data)
        want = [it.raw for it in doc.items if it.kind != "text"]
        got = [it.raw for it in again.items if it.kind != "text"]
        if want != got:
            raise BibctlError("internal check failed: the edited library does not parse back")

    def _prune(self) -> None:
        for old in sorted(self.history.glob("*.bib.gz"))[:-KEEP_BACKUPS]:
            old.unlink()

    # History

    def operations(self) -> Iterator[dict]:
        """Recorded operations, newest first, read as they are needed."""
        for p in sorted(self.history.glob("*.json"), reverse=True):
            yield json.loads(p.read_text(encoding="utf-8"))

    def undo(self, op_id: str | None = None) -> dict:
        with file_lock(self.dir / "lock"):
            current = self.cfg.bib.read_bytes()
            self._recover(current)
            op = next((op for op in self.operations()
                       if op["status"] == "done" and op_id in (None, "", op["id"])), None)  # fmt: skip
            if not op:
                raise BibctlError("nothing to undo" + (f" with id {op_id}" if op_id else ""))
            backup = self.history / f"{op['id']}.bib.gz"
            if sha(current) == op["after_sha"] and backup.is_file():
                restored = gzip.decompress(backup.read_bytes())
            else:
                restored = self._undo_items(current, op)
            reverted: list[dict] = []
            try:
                for f in reversed(op["files"]):
                    _revert_file(f, op["id"], self.cfg)
                    reverted.append(f)
                if restored != current:
                    self._write(restored, current)
            except BaseException:
                for f in reversed(reverted):  # put the files back as they were
                    if f["action"] == "add":
                        src = self.cfg.trash_dir / f"undone-{op['id']}" / Path(f["path"]).name
                        os.replace(src, f["path"])
                    else:
                        os.replace(f["path"], f["trash"])
                raise
            op["status"] = "undone"
            self._journal(op)
            return op

    @staticmethod
    def _undo_items(current: bytes, op: dict) -> bytes:
        doc = Document.from_bytes(current)

        def find(raw: str) -> Item:
            for it in doc.items:
                if it.raw == raw:
                    return it
            raise BibctlError(
                f"can't undo '{op['name']}' ({op['id']}): what it changed was edited again since. "
                "Undo the later change first."
            )

        for ch in op["changes"]:
            if ch["after"] is None:
                item = Document.parse(ch["before"]).items[0]
                spot = (i for i, it in enumerate(doc.items) if _anchor(it) == ch["follows"])
                at = next(spot, None)
                if at is None and isinstance(item, Entry):
                    doc.insert_entry(item.raw)
                else:
                    at = len(doc.items) if at is None else at + 1
                    doc.items[at:at] = [Item("\n\n"), item]
            else:
                item = find(ch["after"])
                if ch["before"] is None:
                    if isinstance(item, Entry):
                        doc.remove_entry(item)
                    else:
                        doc.items.remove(item)
                else:
                    item.raw = ch["before"]
        return doc.to_bytes()
