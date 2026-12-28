"""The search index: metadata and PDF text in a local SQLite database.

It only ever holds copies, so it can be deleted and rebuilt at any time.
"""

from __future__ import annotations

import contextlib
import os
import re
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from . import BibctlError, ocr
from .library import Library, Paper, norm

SCHEMA_VERSION = 1
SCHEMA = """
CREATE TABLE meta(name TEXT PRIMARY KEY, value TEXT);
CREATE TABLE papers(id INTEGER PRIMARY KEY, uid TEXT UNIQUE, title TEXT, authors TEXT,
    abstract TEXT, keywords TEXT, notes TEXT);
CREATE VIRTUAL TABLE papers_fts USING fts5(title, authors, abstract, keywords, notes,
    content='papers', content_rowid='id', tokenize='porter unicode61 remove_diacritics 2');
CREATE TABLE files(id INTEGER PRIMARY KEY, path TEXT UNIQUE, size INTEGER, mtime INTEGER,
    status TEXT, pages INTEGER, error TEXT, ocr TEXT);
CREATE TABLE links(uid TEXT, file_id INTEGER, PRIMARY KEY(uid, file_id));
CREATE INDEX links_file ON links(file_id);
CREATE TABLE pages(id INTEGER PRIMARY KEY, file_id INTEGER, page INTEGER, text TEXT,
    UNIQUE(file_id, page));
CREATE VIRTUAL TABLE pages_fts USING fts5(text, content='pages', content_rowid='id',
    tokenize='porter unicode61 remove_diacritics 2');
CREATE TABLE chunks(id INTEGER PRIMARY KEY, file_id INTEGER, uid TEXT, page INTEGER,
    text TEXT, vector BLOB);
CREATE INDEX chunks_file ON chunks(file_id);
CREATE INDEX chunks_uid ON chunks(uid);
"""

_LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}
_pdfium_lock = threading.Lock()  # PDFium is not thread-safe


def lower_priority() -> None:
    """Keep long jobs from slowing the computer down. Child processes inherit this."""
    with contextlib.suppress(Exception):
        if os.name == "nt":
            import ctypes

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()), 0x4000)
        else:
            os.nice(10)


def clean_text(s: str) -> str:
    s = re.sub(r"(?:\ufffe|\x02|\u00ad)\s*", "", s)  # hyphens PDFium marks at line ends
    s = re.sub("[ﬀ-ﬆ]", lambda m: _LIGATURES[m.group()], s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[\x00-\x08\x0b-\x1f\ufffd]", " ", s)
    return s.encode("utf-8", "ignore").decode()  # drops lone surrogates


def pdf_pages(source: Path | bytes, only: Iterable[int] | None = None) -> list[str]:
    """Text of each page (or of the given 1-based pages)."""
    import pypdfium2 as pdfium

    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    if b"%PDF" not in data[:1024]:
        raise ValueError("not a PDF")
    with _pdfium_lock:
        doc = pdfium.PdfDocument(data)
        try:
            numbers = [n - 1 for n in only if 0 < n <= len(doc)] if only else range(len(doc))
            out = []
            for n in numbers:
                page = doc[n]
                tp = page.get_textpage()
                out.append(clean_text(tp.get_text_bounded()))
                tp.close()
                page.close()
            return out
        finally:
            doc.close()


def has_text(pages: list[str]) -> bool:
    """Whether a PDF's text is more than what SciX and others stamp on every page of a scan."""
    lines = [[s for line in p.splitlines() if (s := line.strip())] for p in pages]
    if len(pages) > 2:
        count = Counter(s for page in lines for s in set(page))
        lines = [[s for s in page if count[s] <= len(pages) / 2] for page in lines]
    return sum(len(s) for page in lines for s in page) > 100 * max(1, len(pages)) ** 0.5


def _extract(path: str) -> tuple[str, list[str], str]:
    try:
        pages = pdf_pages(Path(path))
    except Exception as e:  # damaged or encrypted files must not stop the run
        return ("unsupported" if "not a PDF" in str(e) else "error"), [], str(e)[:200]
    return ("ok" if has_text(pages) else "no_text"), pages, ""


def _ocr(path: str, engine: str) -> tuple[str, list[str], str]:
    """Text of a scan. Its status becomes 'ocr', or stays 'no_text' if nothing was read."""
    try:
        with _pdfium_lock:
            pages = ocr.ocr_pdf(Path(path).read_bytes(), engine)
    except Exception as e:
        return _scan(e)
    return _scan(pages)


def _scan(pages: list[str] | Exception) -> tuple[str, list[str], str]:
    if isinstance(pages, Exception):
        return "no_text", [], f"OCR failed: {pages}"[:200]
    pages = [clean_text(p) for p in pages]
    # Rejoin words split at line ends, which OCR leaves as they were printed.
    pages = [re.sub(r"(?<=[a-z])[-¬]\n(?=[a-z])", "", p) for p in pages]
    return ("ocr" if sum(len(p.strip()) for p in pages) > 100 else "no_text"), pages, ""


class Index:
    def __init__(self, lib: Library):
        self.lib = lib
        self.path = lib.cfg.state_dir / "index.sqlite"

    @contextlib.contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=60)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version != SCHEMA_VERSION:
                if version:
                    raise BibctlError(f"the index is from another version; delete {self.path}")
                with contextlib.suppress(sqlite3.OperationalError):  # another process made it
                    db.executescript(f"BEGIN IMMEDIATE;{SCHEMA}PRAGMA user_version={SCHEMA_VERSION};COMMIT;")
            yield db
            db.commit()
        finally:
            db.close()

    @staticmethod
    def _begin(db: sqlite3.Connection) -> None:
        """Keep other processes from writing between what is read next and what is written."""
        if not db.in_transaction:
            db.execute("BEGIN IMMEDIATE")

    # Metadata

    def sync_papers(self, db: sqlite3.Connection) -> None:
        """Bring titles, notes and links up to date with the .bib file."""

        def current() -> bool:
            row = db.execute("SELECT value FROM meta WHERE name='bib_sha'").fetchone()
            return bool(row) and row[0] == self.lib.store.data_sha()

        if current():
            return
        self._begin(db)
        if current():  # another process did it while this one waited
            db.commit()
            return
        old = {r[1]: r for r in db.execute(
            "SELECT id, uid, title, authors, abstract, keywords, notes FROM papers")}  # fmt: skip
        digest = self.lib.store.data_sha()  # before the papers: if the file changes now, this runs again
        papers = self.lib.papers()
        for uid, p in papers.items():
            who = "; ".join([*p.authors, p.year, p.journal, p.uid])
            notes = f"{p.notes}\n{p.summary_text}".strip() if p.summary_text else p.notes
            row = (p.title, who, p.abstract, p.keywords, notes)
            prev = old.pop(uid, None)
            if prev and prev[2:] == row:
                continue
            if prev:
                self._drop_paper(db, prev)
            if not prev or (prev[2], prev[4]) != (row[0], row[2]):
                db.execute("DELETE FROM chunks WHERE uid=?", (uid,))
            cur = db.execute("INSERT INTO papers(uid,title,authors,abstract,keywords,notes)"
                             " VALUES(?,?,?,?,?,?)", (uid, *row))  # fmt: skip
            db.execute("INSERT INTO papers_fts(rowid,title,authors,abstract,keywords,notes)"
                       " VALUES(?,?,?,?,?,?)", (cur.lastrowid, *row))  # fmt: skip
        for prev in old.values():
            self._drop_paper(db, prev)
            db.execute("DELETE FROM chunks WHERE uid=?", (prev[1],))
        self._sync_links(db, papers)
        db.execute("INSERT OR REPLACE INTO meta VALUES('bib_sha', ?)", (digest,))
        db.commit()

    @staticmethod
    def _drop_paper(db: sqlite3.Connection, row: tuple) -> None:
        db.execute("INSERT INTO papers_fts(papers_fts,rowid,title,authors,abstract,keywords,notes)"
                   " VALUES('delete',?,?,?,?,?,?)", (row[0], *row[2:]))  # fmt: skip
        db.execute("DELETE FROM papers WHERE id=?", (row[0],))

    @staticmethod
    def _sync_links(db: sqlite3.Connection, papers: dict[str, Paper]) -> None:
        ids = {path.lower(): i for i, path in db.execute("SELECT id, path FROM files")}
        rows = {
            (uid, ids[norm(rel).lower()])
            for uid, p in papers.items() for _, rel in p.files
            if rel and norm(rel).lower() in ids
        }  # fmt: skip
        db.execute("DELETE FROM links")
        db.executemany("INSERT INTO links VALUES(?,?)", rows)

    # PDFs

    @staticmethod
    def _drop_file(db: sqlite3.Connection, file_id: int) -> None:
        db.execute("INSERT INTO pages_fts(pages_fts,rowid,text) SELECT 'delete',id,text FROM pages"
                   " WHERE file_id=?", (file_id,))  # fmt: skip
        for table in ("pages", "chunks", "links"):
            db.execute(f"DELETE FROM {table} WHERE file_id=?", (file_id,))
        db.execute("DELETE FROM files WHERE id=?", (file_id,))

    def _store_file(self, db: sqlite3.Connection, path: str, size: int, mtime: int,
                    result: tuple, engine: str | None = None) -> None:  # fmt: skip
        status, pages, error = result
        self._begin(db)
        row = db.execute("SELECT id FROM files WHERE path=?", (path,)).fetchone()
        if row:
            self._drop_file(db, row[0])
        fid = db.execute("INSERT INTO files(path,size,mtime,status,pages,error,ocr) VALUES(?,?,?,?,?,?,?)",
                         (path, size, mtime, status, len(pages), error, engine)).lastrowid  # fmt: skip
        for n, text in enumerate(pages, 1):
            rid = db.execute("INSERT INTO pages(file_id,page,text) VALUES(?,?,?)",
                             (fid, n, text)).lastrowid  # fmt: skip
            db.execute("INSERT INTO pages_fts(rowid,text) VALUES(?,?)", (rid, text))

    def update(self, progress: Callable[[int, int, str], None] | None = None,
               workers: int = 4, engine: str = "auto", redo_ocr: bool = False,
               force: Iterable[str] = ()) -> dict:  # fmt: skip
        """Index new and changed PDFs, and forget removed ones. Safe to interrupt.

        Scans are then read with OCR. `redo_ocr` repeats that for scans read by another engine.
        `force` names papers whose PDFs are read with OCR even if they hold text, which may be garbled.
        """
        chosen = ocr.choose(engine)
        forced = self._pdfs_of(force)
        if forced and not chosen:
            raise BibctlError("no OCR engine to read these papers with: OCR is off, or none is installed")
        with self.connect() as db:
            self.sync_papers(db)
            disk = self.lib.disk_files()
            known = {p: (i, s, m) for i, p, s, m in db.execute("SELECT id,path,size,mtime FROM files")}
            for path, (fid, _, _) in known.items():
                if path not in disk:
                    self._drop_file(db, fid)
            todo = {}
            for path, item in disk.items():
                st = item.stat()
                if path not in known or known[path][1:] != (st.st_size, int(st.st_mtime)):
                    todo[path] = (item.path, st)
            db.commit()
            done = 0
            for path, result in self._run_all(_extract, {p: (v[0],) for p, v in todo.items()}, workers):
                st = todo[path][1]
                self._store_file(db, path, st.st_size, int(st.st_mtime), result)
                done += 1
                db.commit()
                if progress:
                    progress(done, len(todo), Path(path).name)
            self._find_scans(db)
            read = self._read_scans(db, disk, chosen, redo_ocr, forced, workers, progress) if chosen else 0
            self._sync_links(db, self.lib.papers())
        return {"indexed": done, "scans_read": read, **self.status()}

    def _pdfs_of(self, keys: Iterable[str]) -> set[str]:
        """The PDFs of some papers, as lower-case paths in the PDF folder."""
        out = set()
        for key in keys:
            paper = self.lib.find(key)
            pdfs = {norm(rel).lower() for _, rel in paper.files if rel and rel.lower().endswith(".pdf")}
            if not pdfs:
                raise BibctlError(f"{paper.uid} has no PDF")
            out |= pdfs
        return out

    @staticmethod
    def _find_scans(db: sqlite3.Connection) -> None:
        """Mark scans that has_text() would not have let through, but earlier versions did."""
        few = db.execute("SELECT f.id FROM files f JOIN pages g ON g.file_id=f.id WHERE f.status='ok'"
                         " AND f.pages > 2 GROUP BY f.id HAVING sum(length(g.text)) < 200*f.pages").fetchall()  # fmt: skip
        for (fid,) in few:
            if not has_text([t for (t,) in db.execute("SELECT text FROM pages WHERE file_id=?", (fid,))]):
                db.execute("UPDATE files SET status='no_text' WHERE id=?", (fid,))
        db.commit()

    def _read_scans(self, db, disk: dict, engine: str, redo: bool, forced: set[str], workers: int,
                    progress) -> int:  # fmt: skip
        rows = db.execute(
            "SELECT path, size, mtime, (status='no_text' AND ocr IS NULL)"
            " OR (? AND status IN ('no_text', 'ocr') AND ocr IS NOT ?) FROM files ORDER BY pages",
            (redo, engine)).fetchall()  # fmt: skip
        scans = {path: (size, mtime) for path, size, mtime, due in rows
                 if path in disk and (due or path.lower() in forced)}  # fmt: skip
        jobs = {path: (disk[path].path, engine) for path in scans}
        done = 0
        if engine == "rapidocr" and jobs:  # it reads pages of several files at once
            read = ocr.rapid_reader().read({path: str(file) for path, (file, _) in jobs.items()}, workers)
            results = ((path, _scan(pages)) for path, pages in read)
        else:
            results = self._run_all(_ocr, jobs, workers)
        for path, result in results:
            done += 1
            # Keep earlier text if a second engine fails, or finds nothing in a PDF that held text.
            if result[0] == "ocr" if path.lower() in forced else result[1] or not redo:
                self._store_file(db, path, *scans[path], result, engine)
                db.commit()
            if progress:
                progress(done, len(scans), f"{engine} OCR: {Path(path).name}")
        return done

    @staticmethod
    def _run_all(job: Callable, args: dict[str, tuple], workers: int) -> Iterator[tuple[str, tuple]]:
        """Run job(*args) for every path in worker processes, as results come in."""
        left = dict(args)
        if not left:
            return
        from concurrent.futures import ProcessPoolExecutor, as_completed  # slow to load
        from concurrent.futures.process import BrokenProcessPool

        try:
            with ProcessPoolExecutor(workers, initializer=lower_priority) as pool:
                jobs = {pool.submit(job, *a): path for path, a in left.items()}
                for one in as_completed(jobs):
                    result = one.result()
                    left.pop(jobs[one])
                    yield jobs[one], result
        except BrokenProcessPool:
            # One PDF crashed the reader. Do the rest one by one to find out which.
            for path, a in list(left.items()):
                try:
                    with ProcessPoolExecutor(1, initializer=lower_priority) as pool:
                        yield path, pool.submit(job, *a).result()
                except BrokenProcessPool:
                    yield path, ("error", [], "the PDF reader crashed on this file")

    def add_file(self, path: Path) -> None:
        """Index one PDF right after filing it."""
        result, engine = _extract(str(path)), None
        if result[0] == "no_text" and len(result[1]) <= 60:  # leave whole books to 'index'
            with contextlib.suppress(BibctlError):  # a missing engine must not spoil an addition
                engine = ocr.choose(self.lib.cfg.ocr)
            if engine:
                result = _ocr(str(path), engine)
        st = path.stat()
        with self.connect() as db:
            self.sync_papers(db)
            self._store_file(db, norm(self.lib.relative(path)), st.st_size, int(st.st_mtime),
                             result, engine)  # fmt: skip
            self._sync_links(db, self.lib.papers())

    def status(self, names: bool = False) -> dict:
        with self.connect() as db:
            self.sync_papers(db)
            count = dict(db.execute("SELECT status, count(*) FROM files GROUP BY status"))
            listing = lambda s: [Path(p).name for (p,) in db.execute(  # noqa: E731
                "SELECT path FROM files WHERE status=? ORDER BY path", (s,))]  # fmt: skip
            one = lambda q: db.execute(q).fetchone()[0]  # noqa: E731
            out = {
                "papers": one("SELECT count(*) FROM papers"),
                "files": sum(count.values()),
                "searchable_files": count.get("ok", 0) + count.get("ocr", 0),
                "read_with_ocr": dict(db.execute(
                    "SELECT ocr, count(*) FROM files WHERE status='ocr' GROUP BY ocr")),
                "pages": one("SELECT count(*) FROM pages"),
                "scans_without_text": count.get("no_text", 0),
                "unreadable": listing("error") + listing("unsupported"),
                "meaning_chunks": one("SELECT count(*) FROM chunks WHERE vector IS NOT NULL"),
                "suggestion": ocr.suggestion({"x"} if count.get("ocr") else set(), count.get("no_text", 0)),
                "updated": time.strftime("%Y-%m-%d %H:%M", time.localtime(self.path.stat().st_mtime)),
            }
            if names:
                out["scans"] = listing("no_text")
            return out

    # Reading

    def read(self, uid: str, pages: str | None = None, file: int = 1,
             max_chars: int = 60_000) -> dict:  # fmt: skip
        """Text of some pages of a paper's PDF, from the index or else from the file."""
        paper = self.lib.find(uid)
        rels = [norm(r) for _, r in paper.files if r]
        if not rels:
            raise BibctlError(f"{paper.uid} has no PDF")
        if not 1 <= file <= len(rels):
            raise BibctlError(f"{paper.uid} has {len(rels)} file(s)")
        path = self.lib.path_of(rels[file - 1])
        with self.connect() as db:
            row = db.execute("SELECT id, status, ocr FROM files WHERE path=? COLLATE NOCASE",
                             (rels[file - 1],)).fetchone()  # fmt: skip
            text = {}
            if row:
                text = dict(db.execute("SELECT page, text FROM pages WHERE file_id=?", (row[0],)))
        if not text:
            try:
                text = dict(enumerate(pdf_pages(path), 1))
            except Exception as e:
                raise BibctlError(f"can't read {path}: {e}") from e
        wanted = parse_pages(pages, len(text)) if pages else list(range(1, len(text) + 1))
        out, size, last = [], 0, None
        for n in wanted:
            body = text[n]
            if out and size + len(body) > max_chars:
                break
            out.append({"page": n, "text": body[:max_chars]})
            size += len(body)
            last = n
        result = {**paper.summary(), "file": str(path), "files": len(rels),
                  "page_count": len(text), "pages": out}  # fmt: skip
        if out and last != wanted[-1]:
            result["more"] = f"stopped at the size limit; continue with pages {last + 1}-{wanted[-1]}"
        if row and row[2]:
            result["note"] = f"text read by {row[2]} OCR; check numbers and formulas against the PDF"
        if sum(len(p["text"].strip()) for p in out) < 50 * len(out):
            result["warning"] = "little or no text: probably a scan that OCR has not read. View the file itself."
        return result


def parse_pages(spec: str, count: int) -> list[int]:
    out: list[int] = []
    for part in str(spec).split(","):
        m = re.fullmatch(r"\s*(\d+)?\s*(-)?\s*(\d+)?\s*", part)
        if not m or not (m.group(1) or m.group(3)):
            raise BibctlError(f"can't read the page range {spec!r}; use e.g. 1-3,7")
        a = int(m.group(1) or 1)
        b = int(m.group(3) or (count if m.group(2) else a))
        out += [n for n in range(a, min(b, count) + 1) if n >= 1 and n not in out]
    if not out:
        raise BibctlError(f"no pages {spec}: the PDF has {count}")
    return out
