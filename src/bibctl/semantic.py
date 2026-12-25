"""Search by meaning, with a local embedding model. Needs the 'semantic' extra."""

from __future__ import annotations

import importlib.util
import re
import sqlite3
import threading
from collections.abc import Callable

from .index import Index

CHUNK = 1200
OVERLAP = 200
CATCH_UP = 500  # passages worth embedding on the CPU during a search
_REFERENCES = re.compile(r"^\s*(?:\d+\.?\s*)?(REFERENCES|References|BIBLIOGRAPHY|Bibliography)\s*$", re.M)
#: What each model family wants in front of a question.
QUERY_PREFIX = {"bge": "Represent this sentence for searching relevant passages: "}


def split_text(text: str) -> list[str]:
    """Overlapping pieces that break at sentence or line ends where possible."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    out, i = [], 0
    while i < len(text):
        end = min(i + CHUNK, len(text))
        if end < len(text):
            cut = max(text.rfind(". ", i + CHUNK // 2, end), text.rfind("\n", i + CHUNK // 2, end))
            end = cut + 1 if cut > 0 else end
        out.append(text[i:end].strip())
        if end == len(text):
            break
        i = max(end - OVERLAP, i + 1)
    return [c for c in out if len(c) > 80]


def body_pages(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Pages without the reference list, which matches everything and explains nothing."""
    for i, (n, text) in enumerate(pages):
        if i >= len(pages) * 0.4 and (m := _REFERENCES.search(text)):
            return [*pages[:i], (n, text[: m.start()])]
    return pages


class Semantic:
    def __init__(self, index: Index, model: str):
        self.index = index
        self.name = model
        self._models: dict[str, object] = {}
        self._matrix = None
        self._lock = threading.Lock()

    @staticmethod
    def installed() -> bool:
        return all(importlib.util.find_spec(m) for m in ("numpy", "torch", "sentence_transformers"))

    def _model(self, device: str):
        if device not in self._models:
            from sentence_transformers import SentenceTransformer

            try:  # the cached copy, so that searching needs no network
                model = SentenceTransformer(self.name, device=device, local_files_only=True)
            except Exception:
                model = SentenceTransformer(self.name, device=device)
            if device == "cuda":
                model.half()  # twice as fast, half the memory, same ranking
            self._models[device] = model
        return self._models[device]

    def unavailable(self, db: sqlite3.Connection) -> str | None:
        if not self.installed():
            return "the 'semantic' extra is not installed"
        row = db.execute("SELECT value FROM meta WHERE name='model'").fetchone()
        if not row:
            return "not indexed yet; run: bibctl index"
        if row[0] != self.name:
            return f"indexed with {row[0]}, but {self.name} is configured; run: bibctl index"
        return None

    # Indexing

    def _plan(self, db: sqlite3.Connection) -> list[tuple]:
        """(file_id, uid, page, text, title) for everything not embedded yet."""
        titles = dict(db.execute("SELECT uid, title FROM papers"))
        todo = []
        for uid, title, abstract in db.execute(
            "SELECT uid, title, abstract FROM papers WHERE uid NOT IN"
            " (SELECT uid FROM chunks WHERE uid IS NOT NULL)").fetchall():  # fmt: skip
            todo.append((None, uid, None, abstract or title, title))
        files = db.execute(
            "SELECT f.id, min(l.uid) FROM files f JOIN links l ON l.file_id=f.id WHERE f.status IN ('ok', 'ocr')"
            " AND f.id NOT IN (SELECT file_id FROM chunks WHERE file_id IS NOT NULL) GROUP BY f.id"
        ).fetchall()  # fmt: skip
        for fid, uid in files:
            pages = db.execute("SELECT page, text FROM pages WHERE file_id=? ORDER BY page",
                               (fid,)).fetchall()  # fmt: skip
            for page, text in body_pages(pages):
                todo += [(fid, None, page, c, titles.get(uid, "")) for c in split_text(text)]
        return todo

    def update(self, progress: Callable[[int, int], None] | None = None) -> int:
        """Embed everything new. Uses the GPU if there is one. Safe to interrupt."""
        import numpy as np
        import torch

        with self.index.connect() as db:
            self.index.sync_papers(db)
            row = db.execute("SELECT value FROM meta WHERE name='model'").fetchone()
            if row and row[0] != self.name:
                db.execute("DELETE FROM chunks")
            db.execute("INSERT OR REPLACE INTO meta VALUES('model', ?)", (self.name,))
            db.commit()
            todo = self._plan(db)
            if not todo:
                return 0
            cuda = torch.cuda.is_available()
            device = "cuda" if cuda else "mps" if torch.backends.mps.is_available() else "cpu"
            # A small addition is not worth starting the GPU for.
            model = self._model("cpu" if len(todo) < 200 else device)
            done = 0
            for batch in _whole_files(todo, 4096):
                vectors = model.encode([f"{t[4]}\n{t[3]}" for t in batch], batch_size=64,
                                       normalize_embeddings=True, show_progress_bar=False)  # fmt: skip
                db.executemany(
                    "INSERT INTO chunks(file_id, uid, page, text, vector) VALUES(?,?,?,?,?)",
                    [(*t[:4], v.astype(np.float16).tobytes())
                     for t, v in zip(batch, vectors, strict=True)])  # fmt: skip
                db.commit()
                done += len(batch)
                if progress:
                    progress(done, len(todo))
            if device == "cuda" and "cuda" in self._models:
                del self._models["cuda"], model
                torch.cuda.empty_cache()
        return done

    # Searching

    def catch_up(self, db: sqlite3.Connection) -> str | None:
        """Embed a few papers added since the last indexing, or say that many are waiting."""
        todo = len(self._plan(db))
        if todo > CATCH_UP:
            return f"{todo} new passages are not searchable by meaning yet; run: bibctl index"
        if todo:
            with self._lock:
                self.update()
        return None

    def _load(self, db: sqlite3.Connection):
        import numpy as np

        stamp = db.execute("SELECT count(*), max(id) FROM chunks").fetchone()
        if self._matrix is None or self._matrix[0] != stamp:
            rows = db.execute("SELECT id, vector FROM chunks ORDER BY id").fetchall()
            ids = np.array([r[0] for r in rows])
            m = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float16)
            self._matrix = (stamp, ids, m.reshape(len(rows), -1).astype(np.float32))
        return self._matrix[1], self._matrix[2]

    def search(self, db: sqlite3.Connection, query: str, allowed: set[str], limit: int = 100) -> dict:
        """The best passage of each paper: {uid: (page, file name, text)}, best first."""
        import numpy as np

        prefix = next((v for k, v in QUERY_PREFIX.items() if k in self.name.lower()), "")
        with self._lock:
            ids, matrix = self._load(db)
            if not len(ids):
                return {}
            vector = self._model("cpu").encode(prefix + query, normalize_embeddings=True)
        order = np.argsort(-(matrix @ vector.astype(np.float32)))[:20000]
        links: dict[int, list[str]] = {}
        for uid, fid in db.execute("SELECT uid, file_id FROM links"):
            links.setdefault(fid, []).append(uid)
        where = {r[0]: r[1:] for r in db.execute("SELECT id, file_id, uid FROM chunks")}
        out: dict[str, int] = {}
        for i in order:
            cid = int(ids[i])
            fid, uid = where[cid]
            for u in [uid] if uid else links.get(fid, []):
                if u in allowed and u not in out:
                    out[u] = cid
            if len(out) >= limit:
                break
        found = {}
        for u, cid in out.items():
            page, text, path = db.execute(
                "SELECT c.page, c.text, f.path FROM chunks c LEFT JOIN files f ON f.id=c.file_id"
                " WHERE c.id=?", (cid,)).fetchone()  # fmt: skip
            text = " ".join(text.split())
            found[u] = (page, (path or "").rsplit("/", 1)[-1], text[:300] + "…" * (len(text) > 300))
        return found


def _whole_files(todo: list[tuple], size: int):
    """Batches that never split a file, so an interrupted run leaves no half-done files."""
    batch: list[tuple] = []
    for i, t in enumerate(todo):
        if len(batch) >= size and (t[0] is None or t[0] != todo[i - 1][0]):
            yield batch
            batch = []
        batch.append(t)
    if batch:
        yield batch
