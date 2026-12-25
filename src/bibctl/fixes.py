"""Cleaning up old entries: propose a batch of fixes, then apply the approved ones."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import BibctlError, bdsk, tex
from .add import raw_fields
from .bibfile import MONTHS
from .index import Index
from .library import TYPOS, Library, norm, published
from .sources import Record, Sources
from .store import sha

KINDS = {
    "doi": "add missing DOIs, from other fields or from SciX",
    "abstract": "add missing abstracts from SciX",
    "published": "update preprint records whose paper has been published",
    "fields": "correct misspelled field names",
    "links": "repair or remove links to PDFs that are not there",
    "keys": "give a new key to later entries that repeat one",
}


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

    def _by_title(self, paper) -> Record | None:
        """An exact match on title, first author and year."""
        if not paper.authors or not paper.year.isdigit() or len(tex.norm_title(paper.title)) < 15:
            return None
        title = re.sub(r"[^\w\s-]", " ", tex.ascii_fold(paper.title))
        author = re.sub(r'["\\]', "", tex.last_name(paper.authors[0]))
        y = int(paper.year)
        docs = self.sources.scix_search(f'title:"{title}" author:"^{author}" year:{y - 1}-{y + 1}', 5)
        same = [d for d in docs
                if tex.norm_title((d.get("title") or [""])[0]) == tex.norm_title(paper.title)]  # fmt: skip
        return self.sources.scix_records(same)[0] if len(same) == 1 else None

    def _found(self, todo: dict, limit: int) -> tuple[dict[str, Record], list[str]]:
        part = dict(list(todo.items())[:limit])
        found = self._records({u: p.ids for u, p in part.items() if p.ids})
        for u, p in part.items():
            if u not in found and (rec := self._by_title(p)):
                found[u] = rec
        # A wrong identifier in an old entry must not pull in another paper's data.
        for u in list(found):
            a, b = tex.norm_title(part[u].title), tex.norm_title(found[u].title)
            if a[:25] != b[:25] and a not in b and b not in a:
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
        todo = {u: p for u, p in papers.items()
                if not published(p.entry) and not any(n in p.entry for n in TYPOS)}  # fmt: skip
        found, missing = self._found(todo, limit)
        fixes = []
        for u, r in found.items():
            if "arxiv" in r.ids["bibcode"].lower() or not r.fields.get("journal"):
                missing.append(u)
                continue
            raw = raw_fields(r)
            new = {n: r.fields[n] for n in ("journal", "volume", "number", "pages", "eid", "year",
                                            "month", "doi", "adsurl") if n in raw}  # fmt: skip
            if "month" in new and new["month"][:3].lower() not in MONTHS:
                del new["month"]
            old = papers[u].entry
            new = {n: v for n, v in new.items() if old.get(n) != v}
            if new:
                fixes.append({"key": u, "set": new, "why": f"published as {r.ids['bibcode']}",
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
