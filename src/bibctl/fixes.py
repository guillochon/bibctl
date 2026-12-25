"""Cleaning up old entries: propose a batch of fixes, then apply the approved ones."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import BibctlError, bdsk, tex
from .bibfile import MONTHS
from .index import Index
from .library import TYPOS, Library, norm, published
from .sources import Record, Sources, retitled, same_surname
from .store import sha

KINDS = {
    "doi": "add missing DOIs, from other fields or from SciX",
    "abstract": "add missing abstracts from SciX",
    "published": "update preprint records whose paper has been published",
    "fields": "correct misspelled field names",
    "links": "repair or remove links to PDFs that are not there",
    "keys": "give a new key to later entries that repeat one",
}


def _plain(value: str) -> str:
    """For comparing field values: page dashes and letter case don't matter."""
    return re.sub(r"[-–]+", "-", value).lower()


class Fixer:
    def __init__(self, lib: Library, index: Index, sources: Sources | None = None):
        self.lib = lib
        self.index = index
        self._sources = sources
        self.dir = lib.cfg.state_dir / "plans"

    @property
    def sources(self) -> Sources:
        if self._sources is None:
            self._sources = Sources()
        return self._sources

    def propose(self, kind: str, limit: int = 20, keys: list[str] = ()) -> dict:
        """Work out up to `limit` fixes of one kind, and save them as a plan. Changes nothing."""
        if kind not in KINDS:
            raise BibctlError(f"unknown kind {kind!r}; use one of {', '.join(KINDS)}")
        only = {self.lib.find(k).uid for k in keys}
        papers = {u: p for u, p in self.lib.papers().items() if not only or u in only}
        self._in_library: list[dict] = []
        items, unsolved = getattr(self, f"_{kind}")(papers, max(1, min(limit, 200)))
        for n, item in enumerate(items, 1):
            item["n"] = n
            item["title"] = self.lib.papers()[item["key"]].title
        plan_id = f"{time.time_ns() // 1_000_000:x}"
        out = {"plan": plan_id, "kind": kind, "fixes": items}
        if items:
            self.dir.mkdir(parents=True, exist_ok=True)
            stored = [{**i, "sha": sha(self.lib.papers()[i["key"]].entry.raw)} for i in items]
            (self.dir / f"{plan_id}.json").write_text(
                json.dumps({"kind": kind, "fixes": stored}, ensure_ascii=False), encoding="utf-8")  # fmt: skip
        else:
            out["plan"] = None
        if unsolved:
            out["no_fix_found"] = unsolved
        if self._in_library:
            out["already_in_library"] = self._in_library
        return out

    def apply(self, plan_id: str, accept: list[int] | None = None) -> dict:
        """Apply a saved plan, or only its fixes numbered in `accept`, as one undoable change."""
        path = self.dir / f"{Path(plan_id).name}.json"
        if not path.is_file():
            raise BibctlError(f"no plan {plan_id!r}; it may have been applied already")
        plan = json.loads(path.read_text(encoding="utf-8"))
        chosen = [i for i in plan["fixes"] if accept is None or i["n"] in accept]
        if accept and (unknown := set(accept) - {i["n"] for i in plan["fixes"]}):
            raise BibctlError(f"the plan has no fix {sorted(unknown)}")
        if not chosen:
            raise BibctlError("no fixes chosen")
        done, skipped = [], []
        with self.lib.store.transaction("fix", f"{plan['kind']}, {len(chosen)} entries") as tx:
            # Find every entry first: giving one a new key would renumber the rest.
            entries = {}
            for item in chosen:
                key, _, nth = item["key"].partition("#")
                same = [e for e in tx.doc.entries() if e.key == key]
                i = int(nth or 1) - 1
                entries[item["n"]] = same[i] if i < len(same) else None
            for item in chosen:
                e = entries[item["n"]]
                if e is None or sha(e.raw) != item["sha"]:
                    skipped.append({"key": item["key"], "why": "changed since the plan was made"})
                    continue
                for name, value in item["set"].items():
                    if value is None:
                        e.remove(name)
                    else:
                        e.set(name, value)
                if item.get("new_key"):
                    e.rekey(item["new_key"])
                self.lib.touch(e)
                done.append(item.get("new_key") or item["key"])
        path.unlink()
        out = {"applied": len(done), "keys": done, "undo_id": tx.op_id if done else None}
        if skipped:
            out["skipped"] = skipped
        return out

    # One method per kind. Each returns (fixes, keys with no fix found).

    def _records(self, wanted: dict[str, dict[str, str]]) -> dict[str, Record]:
        """SciX records for {uid: ids}, looked up in bulk."""
        out: dict[str, Record] = {}
        todo = list(wanted.items())
        for i in range(0, len(todo), 25):
            part = todo[i : i + 25]
            terms = [f'"{ids[k]}"' for _, ids in part
                     for k in ("bibcode", "doi", "arxiv") if k in ids]  # fmt: skip
            docs = self.sources.scix_search(f"identifier:({' OR '.join(terms)})", 100)
            for rec in self.sources.scix_records(docs):
                for uid, ids in part:
                    if uid not in out and any(
                        rec.ids.get(k, "").lower() == v.lower() for k, v in ids.items()
                    ):
                        out[uid] = rec
            for uid, ids in part:  # SciX renames bibcodes when a paper is published
                if uid not in out:
                    for d in docs:
                        names = {x.lower().removeprefix("arxiv:") for x in d.get("identifier", [])}
                        if names & {v.lower() for v in ids.values()}:
                            out[uid] = self.sources.scix_records([d])[0]
                            break
        return out

    def _found(self, todo: dict, limit: int) -> tuple[dict[str, Record], list[str]]:
        part = dict(list(todo.items())[:limit])
        found = self._records({u: p.ids for u, p in part.items() if p.ids})
        for u, p in part.items():
            if u not in found and (doc := self.sources.scix_by_title(p)):
                found[u] = self.sources.scix_records([doc])[0]
        # A wrong identifier in an old entry must not pull in another paper's data. Journals do
        # retitle papers, though, so the same arXiv ID and first author are enough.
        for u in list(found):
            p, r = part[u], found[u]
            same_arxiv = "arxiv" in p.ids and p.ids["arxiv"] == r.ids.get("arxiv")
            if retitled(p.title, r.title) and not (
                same_arxiv and p.authors and same_surname(p.authors[0], r.first_author)
            ):
                del found[u]
        return found, [u for u in part if u not in found]

    def _doi(self, papers: dict, limit: int):
        todo = {u: p for u, p in papers.items() if "doi" not in p.entry and p.entry.type == "article"}
        local = [
            {"key": u, "set": {"doi": p.ids["doi"]}, "why": "already in the entry's other fields"}
            for u, p in todo.items() if "doi" in p.ids
        ][:limit]  # fmt: skip
        if local:
            return local, []
        found, missing = self._found(todo, limit)
        fixes = [{"key": u, "set": {"doi": r.ids["doi"]}, "why": f"SciX {r.ids['bibcode']}"}
                 for u, r in found.items() if "doi" in r.ids]  # fmt: skip
        return fixes, missing + [u for u, r in found.items() if "doi" not in r.ids]

    def _abstract(self, papers: dict, limit: int):
        found, missing = self._found({u: p for u, p in papers.items() if not p.abstract}, limit)
        fixes = [{"key": u, "set": {"abstract": r.fields["abstract"]}, "why": f"SciX {r.ids['bibcode']}"}
                 for u, r in found.items() if r.fields.get("abstract")]  # fmt: skip
        return fixes, missing + [u for u, r in found.items() if not r.fields.get("abstract")]

    def _published(self, papers: dict, limit: int):
        def preprint(p) -> bool:
            wrong = [p.entry.get(n) for n in p.entry.names() if TYPOS.get(n) == "journal"]
            return not published(p.entry) and all("arxiv" in w.lower() for w in wrong)

        found, missing = self._found({u: p for u, p in papers.items() if preprint(p)}, limit)
        owners: dict[str, list[str]] = {}
        for u, p in self.lib.papers().items():
            if doi := (found[u].ids.get("doi") if u in found else p.ids.get("doi")):
                owners.setdefault(doi.lower(), []).append(u)
        fixes = []
        for u, r in found.items():
            journal = r.fields.get("journal", "")
            if not journal or "arxiv" in journal.lower():
                missing.append(u)
                continue
            others = [o for o in owners.get(r.ids.get("doi", "").lower(), []) if o != u]
            if others:
                self._in_library.append({"key": u, "same_paper": others,
                                         "published_as": r.ids["bibcode"]})  # fmt: skip
                continue
            old = papers[u].entry
            new: dict[str, str | None] = {}
            for n in ("journal", "volume", "number", "pages", "eid", "year", "month", "doi", "adsurl"):
                value, before = r.fields.get(n), old.get(n)
                if n == "month" and (value or "")[:3].lower() not in MONTHS:
                    continue
                if value and _plain(value) != _plain(before):
                    if n == "pages" and _plain(before).startswith(_plain(value) + "-"):
                        continue  # the entry already has the whole range
                    new[n] = value
                elif not value and "arxiv" in before.lower() and n in ("pages", "eid"):
                    new[n] = None
            for n in old.names():
                if TYPOS.get(n) == "journal":
                    new[n] = None
            why = f"published as {r.ids['bibcode']}"
            if retitled(papers[u].title, r.title):
                new["title"] = r.fields["title"]
                why += ", with a new title"
            fixes.append({"key": u, "set": new, "why": why,
                          "was": {n: old.get(n) for n in new if old.get(n)}})  # fmt: skip
        return fixes, missing

    def _fields(self, papers: dict, limit: int):
        fixes = []
        for u, p in papers.items():
            change: dict[str, str | None] = {}
            for n in p.entry.names():
                if n in TYPOS and TYPOS[n] not in p.entry:
                    change |= {TYPOS[n]: p.entry.get(n), n: None}
            if change:
                fixes.append({"key": u, "set": change, "why": "misspelled field name"})
        return fixes[:limit], []

    def _links(self, papers: dict, limit: int):
        disk = {Path(p).name.lower(): p for p in self.lib.disk_files()}
        used = {norm(r).lower() for p in self.lib.papers().values() for _, r in p.files if r}
        fixes = []
        for u, p in papers.items():
            change: dict[str, str | None] = {}
            for name, rel in p.files:
                if rel and self.lib.path_of(rel).is_file():
                    continue
                there = disk.get(Path(rel or "").name.lower())
                free = there and there.lower() not in used
                change[name] = bdsk.encode_link(there) if free else None
            if change:
                why = "file found in the PDF folder" if any(change.values()) else (
                    "the linked file is gone; the link would be removed")  # fmt: skip
                fixes.append({"key": u, "set": change, "why": why,
                              "was": {n: r for n, r in p.files if n in change}})  # fmt: skip
        return fixes[:limit], []

    def _keys(self, papers: dict, limit: int):
        doc, _ = self.lib.store.read()
        fixes, reserved = [], set()
        for u, p in papers.items():
            if "#" in u and p.authors:
                new = self.lib.new_key(doc, tex.split_authors(p.entry.get("author"))[0], p.year, reserved)
                reserved.add(new)
                other = self.lib.papers()[p.key]
                fixes.append({"key": u, "set": {}, "new_key": new,
                              "why": f"{p.key} stays with {other.title!r}. Manuscripts that meant "
                                     "this paper need the new key"})  # fmt: skip
        return fixes[:limit], []
