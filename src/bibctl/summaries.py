"""Abstracts and structured summaries, both kept in the .bib file.

An abstract is the paper's own. A summary is written by whoever read the paper, under fixed
headings, and says what it was based on.
"""

from __future__ import annotations

import re
from datetime import date

from . import BibctlError, tex
from .library import Library, Paper

SECTIONS = {"question": "Question", "method": "Method", "findings": "Findings",
            "caveats": "Caveats", "useful_for": "Useful for"}  # fmt: skip
ABSTRACT_SOURCES = {
    "valency": "Valency",
    "pdf": "copied from the PDF",
    "written": "written from the PDF, which has no abstract",
}
BASES = {"pdf": "the PDF", "abstract": "the abstract only"}
_HEADING = re.compile(rf"^({'|'.join(SECTIONS.values())}): ", re.M)


def parse(text: str) -> dict[str, str]:
    """The sections of a stored summary. Text without headings comes back as one part."""
    parts = _HEADING.split(text.strip())
    names = {v: k for k, v in SECTIONS.items()}
    out = {names[h]: body.strip() for h, body in zip(parts[1::2], parts[2::2], strict=True)}
    return ({"text": parts[0].strip()} if parts[0].strip() else {}) | out


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


class Summaries:
    def __init__(self, lib: Library, citations=None):
        self.lib = lib
        self.citations = citations

    def get(self, key: str) -> dict:
        p = self.lib.find(key)
        return {
            **p.summary(),
            "abstract": p.abstract or None,
            "abstract_source": p.entry.get("abstract-source") or None,
            "summary": parse(p.summary_text) or None,
            "summary_source": p.entry.get("summary-source") or None,
            "ids": p.ids,
            "has_pdf": bool(p.files),
        }

    def set_abstract(self, key: str, text: str, source: str, replace: bool = False) -> dict:
        text = _clean(text)
        if source not in ABSTRACT_SOURCES:
            raise BibctlError(f"source must be one of {', '.join(ABSTRACT_SOURCES)}")
        if len(text) < 40:
            raise BibctlError("that is too short to be an abstract")
        with self.lib.store.transaction("abstract", key) as tx:
            e = self.lib.entry_in(tx.doc, key)
            if (tex.to_text(e.get("abstract")) or tex.to_text(e.get("n2"))) and not replace:
                raise BibctlError(f"{key} already has an abstract; pass replace to overwrite it")
            e.set("abstract", text)
            e.set("abstract-source", ABSTRACT_SOURCES[source])
            self.lib.touch(e)
        return {"key": key, "abstract": text, "source": ABSTRACT_SOURCES[source], "undo_id": tx.op_id}

    def set_summary(self, key: str, sections: dict[str, str], based_on: str,
                    replace: bool = False, written_by: str = "") -> dict:  # fmt: skip
        if based_on not in BASES:
            raise BibctlError(f"based_on must be one of {', '.join(BASES)}")
        clean = {k: _clean(sections.get(k, "")) for k in SECTIONS}
        if missing := [k for k, v in clean.items() if not v]:
            raise BibctlError(f"the summary needs text for {', '.join(missing)}")
        if len(text := "\n".join(f"{SECTIONS[k]}: {v}" for k, v in clean.items())) > 6000:
            raise BibctlError("the summary is too long; aim for 150 to 250 words")
        with self.lib.store.transaction("summary", key) as tx:
            e = self.lib.entry_in(tx.doc, key)
            if e.get("summary").strip() and not replace:
                raise BibctlError(f"{key} already has a summary; pass replace to overwrite it")
            e.set("summary", text)
            e.set("summary-source", f"{_clean(written_by)[:60] or 'AI agent'}, from {BASES[based_on]}, {date.today().isoformat()}")
            self.lib.touch(e)
        return {"key": key, "summary": clean, "source": e.get("summary-source"), "undo_id": tx.op_id}

    def missing(self, what: str, keys: list[str] = (), group: str | None = None, limit: int = 20) -> dict:
        """Papers without an abstract or summary, those most cited within the library first."""
        if what not in ("abstract", "summary"):
            raise BibctlError("say 'abstract' or 'summary'")
        only = {self.lib.find(k).uid for k in keys}
        cited_by = self.citations.links()[1] if self.citations else {}

        def wanted(u: str, p: Paper) -> bool:
            if (only and u not in only) or (group and group.lower() not in [g.lower() for g in p.groups]):
                return False
            return not (p.abstract if what == "abstract" else p.summary_text)

        found = [(u, p) for u, p in self.lib.papers().items() if wanted(u, p)]
        found.sort(key=lambda x: -len(cited_by.get(x[0], ())))
        return {
            "missing": what,
            "total": len(found),
            "papers": [{**p.summary(), "ids": p.ids, "has_pdf": bool(p.files),
                        "has_abstract": bool(p.abstract), "cited_by_count": len(cited_by.get(u, ()))}
                       for u, p in found[: max(1, min(limit, 200))]],
        }  # fmt: skip
