"""Search by meaning, with a local embedding model. Needs the 'semantic' extra."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import re
import sqlite3
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from . import BibctlError
from .index import Index

CHUNK = 1200
OVERLAP = 200
CATCH_UP = 500  # passages worth embedding on the CPU during a search
_REFERENCES = re.compile(r"^\s*(?:\d+\.?\s*)?(REFERENCES|References|BIBLIOGRAPHY|Bibliography)\s*$", re.M)
#: What each model family wants in front of a question.
QUERY_PREFIX = {
    "bge": "Represent this sentence for searching relevant passages: ",
    "arctic-embed-m-v1.5": "Represent this sentence for searching relevant passages: ",
}


def downloaded(name: str, files: tuple[str, ...]) -> list[Path] | None:
    """A model's files in its own folder or Hugging Face's cache, or None if any is missing."""
    if Path(name).is_dir():
        paths = [Path(name, f) for f in files]
        return paths if all(p.is_file() for p in paths) else None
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


def model_files(name: str, files: tuple[str, ...]) -> list[Path]:
    """A model's files, downloaded if they are not here yet."""
    if paths := downloaded(name, files):
        return paths
    if Path(name).is_dir():
        raise BibctlError(f"the model in {name} is incomplete")
    from huggingface_hub import hf_hub_download  # half a second to load
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    try:
        return [Path(hf_hub_download(name, f)) for f in files]
    except LocalEntryNotFoundError:  # no network
        raise
    except EntryNotFoundError as e:
        raise BibctlError(f"{name} can't be used: it doesn't publish all of {', '.join(files)}") from e


def read_settings(name: str) -> tuple:
    """A model's tokenizer, and whether it averages its output instead of taking the first token."""
    from tokenizers import Tokenizer

    tokens, pooling, config = model_files(name, OnnxEncoder.FILES[1:])
    pooling = json.loads(pooling.read_text("utf-8"))
    modes = {k for k, v in pooling.items() if k.startswith("pooling_mode_") and v is True}
    if mode := pooling.get("pooling_mode"):  # as sentence-transformers 6 writes it
        modes = {f"pooling_mode_{mode}_token" + "s" * (mode == "mean")}
    if modes not in ({"pooling_mode_cls_token"}, {"pooling_mode_mean_tokens"}):
        raise BibctlError(f"{name} can't be used: unsupported pooling {modes}")
    limit = json.loads(config.read_text("utf-8")).get("max_seq_length")
    if not limit:  # sentence-transformers 6 leaves it to the tokenizer's own settings
        with contextlib.suppress(OSError, ValueError):
            own = tokens.with_name("tokenizer_config.json").read_text("utf-8")
            limit = json.loads(own).get("model_max_length")
    tokenizer = Tokenizer.from_file(str(tokens))
    tokenizer.no_padding()
    tokenizer.enable_truncation(min(limit or 512, 8192))
    return tokenizer, modes == {"pooling_mode_mean_tokens"}


class OnnxEncoder:
    """An embedding model run by ONNX Runtime, which loads in a moment."""

    FILES = ("onnx/model.onnx", "tokenizer.json", "1_Pooling/config.json", "sentence_bert_config.json")

    def __init__(self, name: str, gpu: bool = False):
        import onnxruntime

        model = model_files(name, self.FILES)[0]
        self.tokenizer, self.mean = read_settings(name)
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        there = onnxruntime.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if gpu and p in there]
        if providers:
            options.enable_mem_pattern = False  # DirectML can't use it
        try:
            self.session = onnxruntime.InferenceSession(str(model), options, providers=[*providers, "CPUExecutionProvider"])
        except Exception:
            if not providers:
                raise
            self.session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def encode_many(self, texts: list[str], batch: int = 32):
        import numpy as np

        encoded = self.tokenizer.encode_batch(texts)
        order = sorted(range(len(texts)), key=lambda i: len(encoded[i].ids))
        out = None
        for i in range(0, len(order), batch):
            part = order[i : i + batch]
            ids = np.zeros((len(part), len(encoded[part[-1]].ids)), np.int64)
            mask = np.zeros_like(ids)
            for row, j in enumerate(part):
                n = len(encoded[j].ids)
                ids[row, :n], mask[row, :n] = encoded[j].ids, 1
            given = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            got = self.session.run(None, {k: v for k, v in given.items() if k in self.inputs})[0]
            got = (got * mask[:, :, None]).sum(1) / mask.sum(1)[:, None] if self.mean else got[:, 0]
            if out is None:
                out = np.zeros((len(texts), got.shape[1]), np.float32)
            out[part] = got / np.linalg.norm(got, axis=1, keepdims=True)
        return out

    def encode(self, text: str):
        return self.encode_many([text])[0]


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
        self._matrix = None
        self._encoder = None
        self._lock = threading.Lock()

    @staticmethod
    def installed() -> bool:
        return all(importlib.util.find_spec(m) for m in ("numpy", "onnxruntime", "tokenizers"))

    def _small(self) -> OnnxEncoder:
        """The model on the CPU, for questions and small additions."""
        if self._encoder is None:
            self._encoder = OnnxEncoder(self.name)
        return self._encoder

    def _large(self):
        """The fastest way there is to run the model over many passages."""
        if importlib.util.find_spec("torch"):
            with contextlib.suppress(Exception):  # not a BERT model, or PyTorch doesn't work here
                from . import bert

                if (device := bert.device()) != "cpu":
                    return bert.Bert(self.name, device)
        return OnnxEncoder(self.name, gpu=True)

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

        small = self._small()  # before the old passages go, in case the model can't be had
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
            # A small addition is not worth starting the GPU for.
            model = small if len(todo) < 200 else self._large()
            done = 0
            for batch in _whole_files(todo, 4096):
                vectors = model.encode_many([f"{t[4]}\n{t[3]}" for t in batch])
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
            if model is not small:
                del model
                if torch := sys.modules.get("torch"):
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
        self._matrix = (stamp, *parts)
        return self._matrix[1:]

    def search(self, db: sqlite3.Connection, query: str, allowed: set[str], limit: int = 100) -> dict:
        """The best passage of each paper: {uid: (page, file name, text)}, best first."""
        import numpy as np

        prefix = next((v for k, v in QUERY_PREFIX.items() if k in self.name.lower()), "")
        with self._lock:
            ids, files, uids, matrix = self._load(db)
            if not len(ids):
                return {}
            vector = self._small().encode(prefix + query)
        # The vectors stay in half precision, which halves the memory, and are widened a few at a time.
        sims = np.concatenate([matrix[i : i + 8192].astype(np.float32) @ vector for i in range(0, len(matrix), 8192)])
        order = np.argsort(-sims)[:20000]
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
