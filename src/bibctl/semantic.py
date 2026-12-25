"""Search by meaning, with a local embedding model. Needs the 'semantic' extra."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .index import Index

CHUNK = 1200
OVERLAP = 200
CATCH_UP = 500  # passages worth embedding on the CPU during a search
_REFERENCES = re.compile(r"^\s*(?:\d+\.?\s*)?(REFERENCES|References|BIBLIOGRAPHY|Bibliography)\s*$", re.M)
#: What each model family wants in front of a question.
QUERY_PREFIX = {"bge": "Represent this sentence for searching relevant passages: "}


def downloaded(name: str, files: tuple[str, ...]) -> list[Path] | None:
    """A model's files in Hugging Face's cache, or None if they are not all where they should be."""
    env = os.environ.get
    home = env("HF_HOME") or os.path.join(env("XDG_CACHE_HOME") or "~/.cache", "huggingface")
    hub = env("HF_HUB_CACHE") or env("HUGGINGFACE_HUB_CACHE") or os.path.join(home, "hub")
    repo = Path(os.path.expandvars(os.path.expanduser(hub)), "models--" + name.replace("/", "--"))
    try:
        folder = repo / "snapshots" / (repo / "refs" / "main").read_text("utf-8").strip()
    except OSError:
        return None
    paths = [folder / f for f in files]
    return paths if all(p.is_file() for p in paths) else None


class OnnxEncoder:
    """The same model for one question at a time, without the seconds PyTorch takes to load.

    Models that don't publish an ONNX version, or pool in an unusual way, raise an error here
    and are run by sentence-transformers instead.
    """

    FILES = ("onnx/model.onnx", "tokenizer.json", "1_Pooling/config.json", "sentence_bert_config.json")

    def __init__(self, name: str, download: bool = False):
        import onnxruntime
        from tokenizers import Tokenizer

        paths = None if download else downloaded(name, self.FILES)
        if not paths:
            from huggingface_hub import hf_hub_download  # half a second to load

            paths = [Path(hf_hub_download(name, f, local_files_only=not download)) for f in self.FILES]
        model, tokenizer, pooling, config = paths
        modes = {k for k, v in json.loads(pooling.read_text("utf-8")).items() if k.startswith("pooling_mode_") and v is True}
        if modes not in ({"pooling_mode_cls_token"}, {"pooling_mode_mean_tokens"}):
            raise ValueError(f"unsupported pooling: {modes}")
        self.mean = modes == {"pooling_mode_mean_tokens"}
        config = json.loads(config.read_text("utf-8"))
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(config["max_seq_length"])
        self.session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def encode(self, text: str):
        import numpy as np

        enc = self.tokenizer.encode(text)
        given = {"input_ids": enc.ids, "attention_mask": enc.attention_mask, "token_type_ids": enc.type_ids}
        out = self.session.run(None, {k: np.array([v], dtype=np.int64) for k, v in given.items()
                                      if k in self.inputs})[0][0]  # fmt: skip
        vector = out.mean(axis=0) if self.mean else out[0]
        return vector / np.linalg.norm(vector)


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
        self._encoder = None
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

    def _encode(self, text: str):
        """The vector of a question."""
        if self._encoder is None:
            try:
                self._encoder = OnnxEncoder(self.name)
            except Exception:  # not downloaded, or not offered for this model
                self._encoder = False
        if self._encoder:
            return self._encoder.encode(text)
        return self._model("cpu").encode(text, normalize_embeddings=True)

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

        with contextlib.suppress(Exception):  # searches work without it, only more slowly
            OnnxEncoder(self.name, download=True)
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
                # Row numbers can be used again, so a count alone would not show every change.
                db.execute("INSERT OR REPLACE INTO meta VALUES('chunks_rev', ?)", (str(time.time_ns()),))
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
        """Ids, file ids, paper keys and vectors of all passages, by way of a file that loads fast."""
        import numpy as np

        rev = db.execute("SELECT value FROM meta WHERE name='chunks_rev'").fetchone()
        stamp = [*db.execute("SELECT count(*), max(id) FROM chunks").fetchone(), rev and rev[0], self.name]
        if self._matrix is not None and self._matrix[0] == stamp:
            return self._matrix[1:]
        path = self.index.path.with_name("vectors.npz")
        parts = None
        with contextlib.suppress(Exception), np.load(path, allow_pickle=False) as z:
            if json.loads(str(z["stamp"])) == stamp:
                parts = [z[n] for n in ("ids", "files", "uids", "vectors")]
        if parts is None:
            rows = db.execute("SELECT id, file_id, uid, vector FROM chunks ORDER BY id").fetchall()
            m = np.frombuffer(b"".join(r[3] for r in rows), dtype=np.float16).reshape(len(rows), -1)
            parts = [np.array([r[0] for r in rows], dtype=np.int64),
                     np.array([r[1] or 0 for r in rows], dtype=np.int64),
                     np.array([r[2] or "" for r in rows], dtype=str), m]  # fmt: skip
            tmp = path.with_name(f"vectors.{os.getpid()}.tmp")
            with contextlib.suppress(OSError):  # only a copy: another process may be reading it
                with open(tmp, "wb") as fh:
                    np.savez(fh, stamp=json.dumps(stamp), ids=parts[0], files=parts[1],
                             uids=parts[2], vectors=m)  # fmt: skip
                os.replace(tmp, path)
            with contextlib.suppress(OSError):
                tmp.unlink()
        self._matrix = (stamp, *parts[:3], parts[3].astype(np.float32))
        return self._matrix[1:]

    def search(self, db: sqlite3.Connection, query: str, allowed: set[str], limit: int = 100) -> dict:
        """The best passage of each paper: {uid: (page, file name, text)}, best first."""
        import numpy as np

        prefix = next((v for k, v in QUERY_PREFIX.items() if k in self.name.lower()), "")
        with self._lock:
            ids, files, uids, matrix = self._load(db)
            if not len(ids):
                return {}
            vector = self._encode(prefix + query)
        order = np.argsort(-(matrix @ vector.astype(np.float32)))[:20000]
        links: dict[int, list[str]] = {}
        for uid, fid in db.execute("SELECT uid, file_id FROM links"):
            links.setdefault(fid, []).append(uid)
        out: dict[str, int] = {}
        for i in order:
            uid = str(uids[i])
            for u in [uid] if uid else links.get(int(files[i]), []):
                if u in allowed and u not in out:
                    out[u] = int(ids[i])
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
