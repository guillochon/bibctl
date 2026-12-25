"""Everything the command line and the MCP server share."""

from __future__ import annotations

from itertools import islice

from . import BibctlError, config, fixes, texfile
from .add import Adder
from .citations import Citations
from .index import Index
from .library import Library
from .search import Filters, Searcher
from .semantic import Semantic
from .summaries import Summaries, parse

REPORT_ITEMS = 25


class App:
    def __init__(self, bib: str | None = None):
        self.cfg = config.load(bib)
        self.lib = Library(self.cfg)
        self.index = Index(self.lib)
        self.semantic = Semantic(self.index, self.cfg.model)
        self.searcher = Searcher(self.index, self.semantic)
        self.adder = Adder(self.lib, self.index)
        self.fixer = fixes.Fixer(self.lib, self.index, None)
        self.citations = Citations(self.lib, lambda: self.fixer.sources)
        self.summaries = Summaries(self.lib, self.citations)

    def add(self, identifier: str, pdf: str | None = None, groups: list[str] = (), fetch: bool = True,
            allow_duplicate: bool = False) -> dict:  # fmt: skip
        """Add a paper, and link it to the ones it cites or is cited by."""
        out = self.adder.add(identifier, pdf, list(groups), fetch, allow_duplicate)
        if out.get("added"):
            try:
                self.citations.update([out["key"]])
            except BibctlError as e:  # the paper is in; its links can wait
                out.setdefault("notes", []).append(f"citations not fetched: {e}")
            cites, cited_by, _ = self.citations.links()
            out |= {"cites": cites.get(out["key"], []), "cited_by": cited_by.get(out["key"], []),
                    "has_abstract": bool(self.lib.find(out["key"]).abstract)}  # fmt: skip
        return out

    def search(self, query: str = "", limit: int = 10, mode: str = "auto", **filters) -> dict:
        return self.searcher.search(query, Filters(**filters), max(1, min(limit, 100)), mode)

    def show(self, key: str) -> list[dict]:
        """Full details. A repeated key gives every entry that has it."""
        paper = self.lib.find(key)
        same = [p for p in self.lib.papers().values() if p.key == paper.key] if "#" not in key else [paper]
        hide = ("bdsk-", "author", "title", "year", "journal", "abstract", "n2", "annote", "keywords",
                "summary")  # fmt: skip
        cites, cited_by, sizes = self.citations.links()
        out = []
        for p in same:
            out.append({
                "key": p.uid, "type": p.entry.type, "title": p.title, "authors": p.authors,
                "year": p.year, "journal": p.journal, "ids": p.ids, "abstract": p.abstract,
                "summary": parse(p.summary_text), "summary_source": p.entry.get("summary-source"),
                "cites": cites.get(p.uid, []) if p.uid in sizes else None,  # None means unknown
                "cited_by": cited_by.get(p.uid, []),
                "keywords": p.keywords, "notes": p.notes, "groups": p.groups,
                "files": [str(self.lib.path_of(r)) if r else "unreadable link" for _, r in p.files],
                "other_fields": {n: p.entry.get(n) for n in p.entry.names() if not n.startswith(hide)},
            })  # fmt: skip
        return out

    def groups(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for p in self.lib.papers().values():
            for g in p.groups:
                out.setdefault(g, []).append(p.uid)
        return out

    def doctor(self, section: str | None = None) -> dict:
        """Counts and the first few of each problem, or the whole of one section."""
        report = self.lib.doctor()
        if section:
            if section not in report:
                raise BibctlError(f"no section {section!r}; there are {', '.join(report)}")
            return {"section": section, "count": len(report[section]), "items": report[section]}
        return {
            "entries": len(self.lib.papers()),
            "problems": {k: {"count": len(v), "examples": v[:REPORT_ITEMS // 5]}
                         for k, v in report.items() if v},
            "fixable": fixes.KINDS,
        }  # fmt: skip

    def check_tex(self, path: str) -> dict:
        return texfile.check(self.lib, path)

    def export(self, **kw) -> dict:
        return texfile.export(self.lib, **kw)

    def history(self, limit: int = 20) -> list[dict]:
        return [{k: op[k] for k in ("id", "time", "name", "detail", "status")}
                for op in islice(self.lib.store.operations(), limit)]  # fmt: skip

    def undo(self, op_id: str | None = None) -> dict:
        op = self.lib.store.undo(op_id)
        return {"undone": op["name"], "detail": op["detail"], "id": op["id"], "time": op["time"]}
