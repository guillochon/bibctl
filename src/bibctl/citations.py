"""Which papers in the library cite which, from the reference lists in SciX and Crossref.

Whole reference lists are kept, not only the matches, so a paper added later is linked to the
ones that already cite it without asking again. Like the search index, this only holds copies.
"""

from __future__ import annotations

import contextlib
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Iterator
from datetime import date, timedelta

from . import BibctlError, tex
from .library import Library, Paper
from .sources import Sources, same_paper

SCHEMA = """
CREATE TABLE IF NOT EXISTS records(id INTEGER PRIMARY KEY, source TEXT, fetched TEXT, refs INTEGER);
CREATE TABLE IF NOT EXISTS aliases(alias TEXT PRIMARY KEY, record INTEGER);
CREATE TABLE IF NOT EXISTS refs(record INTEGER, ref TEXT, PRIMARY KEY(record, ref)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS refs_ref ON refs(ref);
"""
BATCH = 25
RETRY_DAYS = 30  # before asking again about a paper that had no reference list
MAX_EDGES = 2000


def _title_alias(p: Paper) -> str:
    return f"title:{tex.norm_title(p.title)}:{p.year}"


def _names(p: Paper) -> list[str]:
    """What identifies a paper here. The title serves only when there is nothing better."""
    return [v.lower() for v in p.ids.values()] or [_title_alias(p)]


class Citations:
    def __init__(self, lib: Library, sources: Callable[[], Sources]):
        self.lib = lib
        self._sources = sources
        self.path = lib.cfg.state_dir / "citations.sqlite"
        self._cache: tuple | None = None

    @contextlib.contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=60)
        try:
            db.executescript(SCHEMA)
            yield db
            db.commit()
        finally:
            db.close()

    @staticmethod
    def _records(db: sqlite3.Connection, papers: dict[str, Paper]) -> dict[str, int]:
        """The stored record of each paper that has one."""
        known = dict(db.execute("SELECT alias, record FROM aliases"))
        out = {}
        for uid, p in papers.items():
            for name in _names(p):
                if name in known:
                    out[uid] = known[name]
                    break
        return out

    # Fetching

    def update(self, keys: list[str] = (), refresh: bool = False,
               progress: Callable[[int, int], None] | None = None) -> dict:  # fmt: skip
        """Fetch reference lists not seen yet, or those of `keys`. What is fetched is kept even
        if a later request fails. `refresh` fetches again what is already there."""
        papers = self.lib.papers()
        wanted = {self.lib.find(k).uid for k in keys} or set(papers)
        old = (date.today() - timedelta(days=RETRY_DAYS)).isoformat()
        with self.connect() as db:
            have = self._records(db, papers)
            fine = {i for (i,) in db.execute(
                "SELECT id FROM records WHERE refs > 0 OR fetched > ?", (old,))}  # fmt: skip
            todo = [u for u in papers if u in wanted and (refresh or have.get(u) not in fine)]
            sources = self._sources()
            notes = [] if sources.token else ["no SciX token, so only Crossref was used"]
            done = 0
            from concurrent.futures import ThreadPoolExecutor  # slow to load

            with ThreadPoolExecutor(4) as pool:
                parts = [todo[i : i + BATCH] for i in range(0, len(todo), BATCH)]
                jobs = [pool.submit(self._fetch, sources, {u: papers[u] for u in part}) for part in parts]
                try:
                    for job in jobs:
                        for uids, source, names, refs in job.result():
                            self._save(db, [papers[u] for u in uids], source, names, refs)
                            done += len(uids)
                        db.commit()
                        if progress:
                            progress(done, len(todo))
                finally:
                    for job in jobs:
                        job.cancel()
        self._cache = None
        out = {"fetched": done, **self.status()}
        return {**out, "notes": notes} if notes else out

    @staticmethod
    def _fetch(sources: Sources, part: dict[str, Paper]) -> list[tuple]:
        """(uids, source, identifiers, references) covering every paper in the batch."""
        docs: dict[str, dict] = {}
        if sources.token:
            terms = [f'"{v}"' for p in part.values() for v in p.ids.values()]
            found = sources.scix_search(f"identifier:({' OR '.join(terms)})", 200,
                                        "bibcode,title,author,identifier,reference") if terms else []  # fmt: skip
            by_name = {i.lower().removeprefix("arxiv:"): d for d in found
                       for i in [d["bibcode"], *(d.get("identifier") or [])]}  # fmt: skip
            for uid, p in part.items():
                doc = next((by_name[v.lower()] for v in p.ids.values() if v.lower() in by_name), None)
                if doc and not same_paper(p, doc):
                    doc = None
                doc = doc or sources.scix_by_title(p, "bibcode,title,author,identifier,reference")
                if doc:
                    docs[uid] = doc
        out = []
        groups: dict[str, list[str]] = defaultdict(list)
        for uid in part:
            groups[docs[uid]["bibcode"] if uid in docs else uid].append(uid)
        for uids in groups.values():
            doc = docs.get(uids[0], {})
            refs, source = doc.get("reference") or [], "SciX" if doc else "none"
            if not refs:
                for uid in uids:
                    if doi := part[uid].ids.get("doi"):
                        if refs := sources.crossref_references(doi):
                            source = "Crossref"
                            break
            names = [doc["bibcode"], *(doc.get("identifier") or [])] if doc else []
            out.append((uids, source, names, refs))
        return out

    @staticmethod
    def _save(db: sqlite3.Connection, papers: list[Paper], source: str, names: list[str],
              refs: list[str]) -> None:  # fmt: skip
        aliases = {n.lower().removeprefix("arxiv:") for n in names}
        for p in papers:
            aliases.update(_names(p))
        marks = ",".join("?" * len(aliases))
        stale = [i for (i,) in db.execute(
            f"SELECT DISTINCT record FROM aliases WHERE alias IN ({marks})", list(aliases))]  # fmt: skip
        for i in stale:
            db.execute("DELETE FROM refs WHERE record=?", (i,))
            db.execute("DELETE FROM aliases WHERE record=?", (i,))
            db.execute("DELETE FROM records WHERE id=?", (i,))
        refs = {r.lower() for r in refs}
        rid = db.execute("INSERT INTO records(source, fetched, refs) VALUES(?,?,?)",
                         (source, date.today().isoformat(), len(refs))).lastrowid  # fmt: skip
        db.executemany("INSERT INTO aliases VALUES(?,?)", [(a, rid) for a in aliases])
        db.executemany("INSERT INTO refs VALUES(?,?)", [(rid, r) for r in refs])

    # Reading

    def links(self) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, int]]:
        """Cited papers by citing one, the reverse, and the length of each known reference list."""
        papers = self.lib.papers()
        stamp = self.path.stat().st_mtime_ns if self.path.exists() else 0
        if self._cache and self._cache[0] is papers and self._cache[1] == stamp:
            return self._cache[2]
        cites: dict[str, set[str]] = defaultdict(set)
        with self.connect() as db:
            records = self._records(db, papers)
            sizes = dict(db.execute("SELECT id, refs FROM records"))
            owners: dict[int, list[str]] = defaultdict(list)
            for uid, rid in records.items():
                owners[rid].append(uid)
            pairs = db.execute("SELECT DISTINCT r.record, a.record FROM refs r"
                               " JOIN aliases a ON a.alias = r.ref").fetchall()  # fmt: skip
            for a, b in pairs:
                if a != b:
                    for uid in owners.get(a, ()):
                        cites[uid].update(owners.get(b, ()))
            for uid, p in papers.items():  # papers whose own references are not fetched yet
                if uid not in records:
                    for name in _names(p):
                        for (rid,) in db.execute("SELECT record FROM refs WHERE ref=?", (name,)):
                            for citing in owners.get(rid, ()):
                                cites[citing].add(uid)
        cited_by: dict[str, set[str]] = defaultdict(set)
        for a, targets in cites.items():
            for b in targets:
                cited_by[b].add(a)
        out = ({u: sorted(v) for u, v in cites.items() if v},
               {u: sorted(v) for u, v in cited_by.items()},
               {u: sizes[r] for u, r in records.items() if sizes[r]})  # fmt: skip
        stamp = self.path.stat().st_mtime_ns
        self._cache = (papers, stamp, out)
        return out

    def status(self) -> dict:
        cites, _, sizes = self.links()
        with self.connect() as db:
            waiting = len(self.lib.papers()) - len(self._records(db, self.lib.papers()))
        return {
            "papers": len(self.lib.papers()),
            "with_reference_list": len(sizes),
            "not_fetched_yet": waiting,
            "links": sum(map(len, cites.values())),
        }

    def of(self, key: str, limit: int = 40) -> dict:
        """What one paper cites within the library, and what cites it, most cited first."""
        paper = self.lib.find(key)
        cites, cited_by, sizes = self.links()
        papers = self.lib.papers()

        def listing(uids: list[str]) -> list[dict]:
            best = sorted(uids, key=lambda u: (-len(cited_by.get(u, ())), u))
            return [papers[u].summary() for u in best[: max(1, limit)]]

        ours, theirs = cites.get(paper.uid, []), cited_by.get(paper.uid, [])
        out = {
            **paper.summary(),
            "cites_count": len(ours) if paper.uid in sizes else None,
            "cites": listing(ours),
            "cited_by_count": len(theirs),
            "cited_by": listing(theirs),
            "reference_list_length": sizes.get(paper.uid),
        }
        if paper.uid not in sizes:
            out["note"] = ("no reference list is stored for this paper, so `cites` is unknown rather "
                           "than empty; fetching it may help")  # fmt: skip
        return out

    def graph(self, keys: list[str] = (), group: str | None = None, neighbours: bool = False,
              limit: int = 20) -> dict:  # fmt: skip
        """The citation graph of the library, or of some papers and optionally those linked to them."""
        papers = self.lib.papers()
        cites, cited_by, sizes = self.links()
        chosen = {self.lib.find(k).uid for k in keys}
        if group:
            members = {u for u, p in papers.items() if group.lower() in [g.lower() for g in p.groups]}
            if not members:
                raise BibctlError(f"no papers in a group called {group!r}")
            chosen |= members
        whole = not chosen
        if whole:
            chosen = set(papers)
        elif neighbours:
            for u in list(chosen):
                chosen.update(cites.get(u, []), cited_by.get(u, []))
        inside = {u: [v for v in cites.get(u, []) if v in chosen] for u in chosen}
        count: dict[str, int] = defaultdict(int)
        for targets in inside.values():
            for v in targets:
                count[v] += 1
        total = sum(map(len, inside.values()))
        linked = {u for u, t in inside.items() if t} | set(count)
        top = sorted(count, key=lambda u: (-count[u], u))[: max(1, limit)]
        out = {
            "papers": len(chosen),
            "links": total,
            "unlinked_papers": len(chosen) - len(linked),
            "without_reference_list": sum(u not in sizes for u in chosen),
            "most_cited": [{**papers[u].summary(), "cited_by_count": count[u]} for u in top],
        }
        if not whole:
            if total <= MAX_EDGES:
                out["cites"] = {u: t for u, t in sorted(inside.items()) if t}
            else:
                out["note"] = f"{total} links are too many to list; ask about fewer papers"
        return out
