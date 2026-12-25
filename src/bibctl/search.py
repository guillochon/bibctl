"""Search: keyword and meaning rankings, merged per paper."""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass

from . import tex
from .index import Index
from .library import Paper

_STOP = set("a an and are as at be been by can do does for from has have how i in into is it its "
            "of on or that the their these they this to was were what when where which who why "
            "will with about any papers paper".split())  # fmt: skip
_TOKEN = re.compile(r'"([^"]+)"|(\S+)')


@dataclass
class Filters:
    author: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    journal: str | None = None
    group: str | None = None
    has_pdf: bool | None = None

    def ok(self, p: Paper) -> bool:
        if self.author:
            names = [tex.ascii_fold(a).lower() for a in p.authors]
            for want in re.split(r"\s*[;&]\s*|\s+and\s+", self.author):
                want = tex.ascii_fold(want).lower().strip()
                if not any(re.search(rf"(?<!\w){re.escape(want)}(?!\w)", n) for n in names):
                    return False
        if self.year_from or self.year_to:
            if not p.year.isdigit():
                return False
            if not (self.year_from or 0) <= int(p.year) <= (self.year_to or 9999):
                return False
        if self.journal and self.journal.lower() not in p.journal.lower():
            return False
        if self.group and self.group.lower() not in [g.lower() for g in p.groups]:
            return False
        return self.has_pdf is None or bool(p.files) == self.has_pdf


def fts_query(query: str, any_word: bool = False) -> str:
    """User text to FTS5 syntax: quoted phrases, OR, NOT and trailing * are understood."""
    parts: list[str] = []
    for phrase, word in _TOKEN.findall(query):
        if word in ("OR", "AND", "NOT"):
            if not any_word and parts and parts[-1] not in ("OR", "AND", "NOT"):
                parts.append(word)
            continue
        body = re.sub(r"[^\w]+", " ", phrase or word).strip()
        if not body or (any_word and body.lower() in _STOP):
            continue
        if parts and parts[-1] not in ("OR", "AND", "NOT"):
            parts.append("OR" if any_word else "AND")
        parts.append(f'"{body}"' + ("*" if word.endswith("*") else ""))
    while parts and parts[-1] in ("OR", "AND", "NOT"):
        parts.pop()
    return " ".join(parts)


class Searcher:
    def __init__(self, index: Index, semantic=None):
        self.index = index
        self.semantic = semantic

    def search(self, query: str = "", filters: Filters | None = None, limit: int = 10,
               mode: str = "auto") -> dict:  # fmt: skip
        """mode is 'auto' (both), 'keyword' or 'meaning'."""
        lib = self.index.lib
        papers = lib.papers()
        filters = filters or Filters()
        allowed = {u for u, p in papers.items() if filters.ok(p)}
        notes = []
        if not query.strip():
            hits = sorted((papers[u] for u in allowed), key=lambda p: p.year, reverse=True)
            return {"total": len(hits), "results": [p.summary() for p in hits[:limit]]}
        rankings: list[tuple[float, list[str]]] = []
        found: dict[str, list[dict]] = defaultdict(list)
        with self.index.connect() as db:
            self.index.sync_papers(db)
            if mode != "meaning":
                strict = fts_query(query)
                meta, pages = self._keyword(db, strict, allowed)
                exact = {"NOT", "OR"} & set(query.split())
                if not meta and not pages and not exact and (loose := fts_query(query, any_word=True)) != strict:
                    meta, pages = self._keyword(db, loose, allowed)
                    if (meta or pages) and mode == "keyword":
                        notes.append("no paper has all the words; showing papers with some of them")
                rankings += [(1.5, [u for u, _ in meta]), (1, list(pages))]
                for u, snippet in meta:
                    found[u].append({"in": "record", "text": snippet})
                for u, (page, name, snippet) in pages.items():
                    found[u].append({"in": name, "page": page, "text": snippet})
            if mode != "keyword":
                why = self.semantic.unavailable(db) if self.semantic else "not installed"
                if why:
                    notes.append(f"search by meaning is off: {why}")
                else:
                    db.commit()
                    if waiting := self.semantic.catch_up(db):
                        notes.append(waiting)
                    near = self.semantic.search(db, query, allowed)
                    rankings.append((1.2, list(near)))
                    for u, (page, name, text) in near.items():
                        if not any(m.get("page") == page for m in found[u]) and len(found[u]) < 3:
                            where = {"in": name, "page": page} if page else {"in": "abstract"}
                            found[u].append({**where, "text": text, "by": "meaning"})
        score: dict[str, float] = defaultdict(float)
        for weight, ranking in rankings:
            for i, u in enumerate(ranking):
                score[u] += weight / (30 + i)
        order = sorted(score, key=score.get, reverse=True)
        out = {"total": len(order),
               "results": [{**papers[u].summary(), "matches": found[u]} for u in order[:limit]]}  # fmt: skip
        if notes:
            out["note"] = "; ".join(notes)
        return out

    @staticmethod
    def _keyword(db: sqlite3.Connection, match: str, allowed: set[str]) -> tuple[list, dict]:
        if not match:
            return [], {}
        meta = [
            (u, " ".join(s.split())) for u, s in db.execute(
                "SELECT p.uid, snippet(papers_fts, -1, '**', '**', '…', 30) FROM papers_fts"
                " JOIN papers p ON p.id = papers_fts.rowid WHERE papers_fts MATCH ?"
                " ORDER BY bm25(papers_fts, 10, 8, 3, 4, 3) LIMIT 2000", (match,))
            if u in allowed
        ][:200]  # fmt: skip
        pages: dict[str, tuple] = {}
        ranked = db.execute(
            "SELECT pages_fts.rowid, l.uid, g.page, f.path FROM pages_fts"
            " JOIN pages g ON g.id = pages_fts.rowid JOIN files f ON f.id = g.file_id"
            " JOIN links l ON l.file_id = g.file_id"
            " WHERE pages_fts MATCH ? ORDER BY bm25(pages_fts) LIMIT 5000", (match,)).fetchall()  # fmt: skip
        for rowid, uid, page, path in ranked:
            if uid in allowed and uid not in pages:
                pages[uid] = (rowid, page, path.rsplit("/", 1)[-1])
                if len(pages) == 200:
                    break
        for uid, (rowid, page, name) in list(pages.items())[:50]:
            text = db.execute("SELECT snippet(pages_fts, 0, '**', '**', '…', 40) FROM pages_fts"
                              " WHERE pages_fts MATCH ? AND rowid=?", (match, rowid)).fetchone()[0]  # fmt: skip
            pages[uid] = (page, name, " ".join(text.split()))
        return meta, {u: v if isinstance(v[1], str) else (v[1], v[2], "") for u, v in pages.items()}
