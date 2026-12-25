"""The library as a set of papers: lookup, identifiers, editing and health checks."""

from __future__ import annotations

import contextlib
import os
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from . import BibctlError, bdsk, cache, tex
from .bibfile import Document, Entry, balanced, unquote
from .config import Config
from .store import Store, sha

DOI = re.compile(r"10\.\d{4,9}/[^\s\"<>{}|\\^`]+")
ARXIV_NEW = r"\d{4}\.\d{4,5}"
ARXIV_OLD = r"[a-z][a-z-]+(?:\.[A-Z]{2})?/\d{7}"
ARXIV = re.compile(rf"(?:arxiv(?:\.org/|[:/.\s])*(?:abs/|pdf/|html/)?|^)({ARXIV_NEW}|{ARXIV_OLD})(?:v\d+)?", re.I)
BIBCODE = re.compile(r"(?<![\w&.])([12]\d{3}[A-Za-z][A-Za-z0-9.&]{13}[A-Z.])(?![\w&])")

#: Field names seen misspelled, and what was meant.
TYPOS = {"jornal": "journal", "journel": "journal", "auther": "author", "tilte": "title",
         "volumne": "volume", "abstact": "abstract", "pubisher": "publisher"}  # fmt: skip


def norm(name: str) -> str:
    return unicodedata.normalize("NFC", name)


def clean_doi(value: str) -> str | None:
    m = DOI.search(tex.to_text(value).replace("%2F", "/"))
    return m.group().rstrip(".,;)").lower() if m else None


def identifiers(e: Entry) -> dict[str, str]:
    """DOI, arXiv ID and bibcode, from whichever field holds them."""
    ids: dict[str, str] = {}
    urls = [e.get(n) for n in e.names() if n.startswith("bdsk-url") or n in ("url", "adsurl")]
    for value in [e.get("doi"), e.get("m3"), *(u for u in urls if "doi.org" in u)]:
        if value and (doi := clean_doi(value)) and not doi.startswith("10.48550/"):
            ids["doi"] = doi
            break
    eprint = e.get("eprint")
    m = re.fullmatch(rf"(?:arxiv:)?({ARXIV_NEW}|{ARXIV_OLD}|\d{{7}})(?:v\d+)?", eprint, re.I)
    if m:
        ids["arxiv"] = m.group(1)
        if m.group(1).isdigit():  # 'eprint = 0412345' with the archive in its own field
            ids["arxiv"] = f"{e.get('archiveprefix') or 'astro-ph'}/{m.group(1)}"
            if ids["arxiv"].lower().startswith("arxiv/"):
                ids["arxiv"] = f"{e.get('primaryclass') or 'astro-ph'}/{m.group(1)}"
    else:
        for value in [e.get("arxivurl"), *(u for u in urls if "arxiv" in u.lower())]:
            if value and (m := ARXIV.search(value)):
                ids["arxiv"] = m.group(1)
                break
    for u in urls:
        m = BIBCODE.search(u.replace("%26", "&").replace("\\&", "&"))
        if m:
            ids["bibcode"] = m.group(1)
            break
    return ids


def published(e: Entry) -> bool:
    """Whether the record describes a published version rather than only a preprint."""
    if e.type != "article":
        return True
    journal = e.get("journal").lower()
    return bool(journal) and "arxiv" not in journal and "submitted" not in journal


@dataclass
class Paper:
    """A read-only view of one entry."""

    uid: str  # the cite key, or 'key#2' for a later entry that repeats a key
    key: str
    entry: Entry
    title: str
    authors: list[str]
    year: str
    journal: str
    abstract: str
    notes: str
    summary_text: str
    keywords: str
    ids: dict[str, str]
    files: list[tuple[str, str | None]]
    groups: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        names = [tex.last_name(a) for a in self.authors[:3]]
        return {
            "key": self.uid,
            "title": self.title,
            "authors": ", ".join(names) + (" et al." if len(self.authors) > 3 else ""),
            "year": self.year,
            "journal": self.journal,
        }


class Library:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.store = Store(cfg)
        self.store.parse = self._parse
        self._papers: tuple[Document, dict[str, Paper]] | None = None
        self._strings: dict[str, str] = {}
        self._cache = cfg.state_dir / "library.pickle"
        self._to_cache: str | None = None  # hash of the library, if it should be saved once converted

    # Reading

    def _parse(self, data: bytes) -> Document:
        """Parse the library, or the first time in a process, take it from the cache."""
        if self._papers is None:
            digest = sha(data)
            if saved := cache.load(self._cache):
                made_from, doc, papers, self._strings = saved
                self._papers = doc, papers  # if out of date, papers() still reuses most of it
                if made_from == digest:
                    return doc
            self._to_cache = digest
        else:
            self._to_cache = None  # once per process is enough: later changes convert quickly
        return Document.from_bytes(data)

    def papers(self) -> dict[str, Paper]:
        doc, _ = self.store.read()
        if self._papers and self._papers[0] is doc:
            return self._papers[1]
        strings = doc.strings()
        try:
            groups = bdsk.read_groups(doc)
        except BibctlError:
            groups = {}
        member: dict[str, list[str]] = defaultdict(list)
        for name, keys in groups.items():
            for k in keys:
                member[k].append(name)
        # Entries that have not changed since the last reading need no new conversion.
        same = self._papers and self._strings == strings
        old = {p.entry.raw: p for p in self._papers[1].values()} if same else {}
        out: dict[str, Paper] = {}
        seen: Counter = Counter()
        for e in doc.entries():
            seen[e.key] += 1
            uid = e.key if seen[e.key] == 1 else f"{e.key}#{seen[e.key]}"
            if prev := old.get(e.raw):
                out[uid] = replace(prev, uid=uid, entry=e, groups=member.get(e.key, []))
                continue

            def text(name: str, e: Entry = e) -> str:
                return tex.to_text(e.get(name, strings))

            out[uid] = Paper(
                uid=uid,
                key=e.key,
                entry=e,
                title=text("title") or text("booktitle"),
                authors=[tex.to_text(a) for a in tex.split_authors(e.get("author", strings))],
                year=text("year"),
                journal=text("journal") or text("jornal") or text("booktitle"),
                abstract=text("abstract") or text("n2"),
                notes=e.get("annote"),
                summary_text=e.raw_value("summary").strip()[1:-1].replace("\r\n", "\n"),
                keywords=text("keywords"),
                ids=identifiers(e),
                files=bdsk.link_fields(e),
                groups=member.get(e.key, []),
            )
        self._papers, self._strings = (doc, out), strings
        if self._to_cache:
            cache.save(self._cache, (self._to_cache, doc, out, strings))
            self._to_cache = None
        return out

    def find(self, key: str) -> Paper:
        papers = self.papers()
        key = key.strip().removesuffix("#1")  # the first of several is listed under the bare key
        if key in papers:
            return papers[key]
        folded = [p for u, p in papers.items() if u.lower() == key.lower()]
        if len(folded) == 1:
            return folded[0]
        squashed = re.sub(r"[^a-z0-9]", "", key.lower())
        near = [u for u in papers if squashed and squashed in re.sub(r"[^a-z0-9]", "", u.lower())]
        hint = f" Did you mean {', '.join(near[:5])}?" if near else ""
        raise BibctlError(f"no entry with the key {key!r}.{hint}")

    def path_of(self, relative: str) -> Path:
        return Path(os.path.normpath(self.cfg.bib.parent / norm(relative)))

    def pdf_paths(self, paper: Paper) -> list[Path]:
        return [self.path_of(rel) for _, rel in paper.files if rel]

    def relative(self, path: Path) -> str:
        try:
            return Path(os.path.relpath(path, self.cfg.bib.parent)).as_posix()
        except ValueError as e:
            raise BibctlError("the PDF folder must be on the same drive as the library") from e

    def disk_files(self) -> dict[str, os.DirEntry]:
        """Files in the PDF folder by relative path. Uses one directory scan, for slow drives."""
        base = self.relative(self.cfg.pdf_dir)
        try:
            with os.scandir(self.cfg.pdf_dir) as it:
                return {f"{base}/{norm(f.name)}": f for f in it if f.is_file()
                        and not f.name.startswith(".")}  # fmt: skip
        except OSError as e:
            raise BibctlError(f"can't read the PDF folder {self.cfg.pdf_dir}: {e}") from e

    # Finding what is already there

    def match(self, ids: dict[str, str], title: str = "", year: str = "") -> list[tuple[str, str]]:
        """Entries that look like the same paper, as (uid, reason)."""
        hits = []
        wanted = tex.norm_title(title)
        for uid, p in self.papers().items():
            for kind in ("doi", "arxiv", "bibcode"):
                if ids.get(kind) and ids[kind].lower() == p.ids.get(kind, "").lower():
                    hits.append((uid, f"same {kind}"))
                    break
            else:
                if len(wanted) > 15 and wanted == tex.norm_title(p.title):
                    if not (year.isdigit() and p.year.isdigit()) or abs(int(year) - int(p.year)) < 3:
                        hits.append((uid, "same title"))
        return hits

    def new_key(self, doc: Document, author: str, year: str, reserved: set[str] = frozenset()) -> str:
        """Author:YYYYa in the library's style, after the last letter already used."""
        name = tex.ascii_fold(tex.last_name(author)).replace(". ", ".")
        name = re.sub(r"[^A-Za-z0-9.-]", "", re.sub(r"\s+", "-", name)).strip(".-") or "Anonymous"
        year = year or "0000"
        used = [0]
        names = [e.key for e in doc.entries()] + list(reserved)
        with contextlib.suppress(BibctlError):
            names += [Path(p).name for p in self.disk_files()]
        pattern = re.compile(rf"{re.escape(name)}:?{re.escape(year)}([a-z]+)(?:-\d+\.\w+)?$", re.I)
        for k in names:
            if m := pattern.match(k):
                n = 0
                for c in m.group(1).lower():
                    n = n * 26 + ord(c) - 96
                if n < 5000:  # longer suffixes are words, not counters
                    used.append(n)
        n, suffix = max(used) + 1, ""
        while n:
            n, r = divmod(n - 1, 26)
            suffix = chr(97 + r) + suffix
        return f"{name}:{year}{suffix}"

    def new_pdf_path(self, key: str, planned: set[str] = frozenset()) -> Path:
        stem = re.sub(r'[<>:"/\\|?*\s]', "", key)
        taken = {Path(p).name.lower() for p in self.disk_files()} | {p.lower() for p in planned}
        for i in range(100):
            name = f"{stem}-{i:02d}.pdf"
            if name.lower() not in taken:
                return self.cfg.pdf_dir / name
        raise BibctlError(f"too many files for {key}")

    # Editing

    @staticmethod
    def entry_in(doc: Document, uid: str) -> Entry:
        """The entry to edit. A repeated key must be named as key#1, key#2."""
        key, _, n = uid.partition("#")
        found = [e for e in doc.entries() if e.key == key]
        if not found:
            found = [e for e in doc.entries() if e.key.lower() == key.lower()]
        if not found:
            raise BibctlError(f"no entry with the key {key!r}")
        if n:
            if not n.isdigit() or not 1 <= int(n) <= len(found):
                raise BibctlError(f"no entry {uid!r}")
            return found[int(n) - 1]
        if len(found) > 1:
            raise BibctlError(
                f"{len(found)} entries use the key {key}. Say which one with {key}#1 to "
                f"{key}#{len(found)}, or give one a new key with 'fix'."
            )
        return found[0]

    @staticmethod
    def now() -> str:
        return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")

    def touch(self, e: Entry) -> None:
        e.set("date-modified", self.now())

    def edit(self, uid: str, changes: dict[str, str | None]) -> dict:
        """Set fields, or remove those given as None."""
        if not changes:
            raise BibctlError("no changes given")
        for name in changes:
            if not re.fullmatch(r"[A-Za-z][\w-]*", name):
                raise BibctlError(f"{name!r} is not a field name")
            if name.lower().startswith("bdsk-file") or name.lower() in ("key", "citekey"):
                raise BibctlError(f"{name} can't be edited: PDF links and cite keys are managed")
        with self.store.transaction("edit", f"{uid}: {', '.join(changes)}") as tx:
            e = self.entry_in(tx.doc, uid)
            before = {n: e.get(n) for n in changes}
            for name, value in changes.items():
                if value is None:
                    e.remove(name)
                else:
                    e.set(name, str(value))
            self.touch(e)
            after = {n: e.get(n) for n in changes}
        return {"key": uid, "before": before, "after": after}

    def note(self, uid: str, text: str) -> dict:
        text = text.strip()
        if not text:
            raise BibctlError("the note is empty")
        with self.store.transaction("note", uid) as tx:
            e = self.entry_in(tx.doc, uid)
            old = e.raw_value("annote")
            old = old[1:-1].strip() if old[:1] in ('{', '"') else e.get("annote")
            stamp = datetime.now().strftime("%Y-%m-%d")
            e.set("annote", f"{old}\n\n[{stamp}] {text}" if old else f"[{stamp}] {text}")
            self.touch(e)
        return {"key": uid, "notes": e.raw_value("annote")[1:-1]}

    def group(self, name: str, add: list[str] = (), remove: list[str] = (),
              delete: bool = False) -> dict:  # fmt: skip
        """Change a static group, creating it if needed."""
        with self.store.transaction("group", name) as tx:
            groups = bdsk.read_groups(tx.doc)
            if delete:
                if name not in groups:
                    raise BibctlError(f"no static group called {name!r}")
                del groups[name]
            else:
                if not add and name not in groups:
                    raise BibctlError(f"no static group called {name!r}")
                keys = groups.setdefault(name, [])
                for uid in add:
                    key = self.entry_in(tx.doc, uid).key
                    if key not in keys:
                        keys.append(key)
                drop = {u.partition("#")[0] for u in remove}
                groups[name] = [k for k in keys if k not in drop]
            bdsk.write_groups(tx.doc, groups)
        return {"group": name, "keys": groups.get(name), "deleted": delete}

    def delete_token(self, e: Entry) -> str:
        return sha("delete" + e.raw)[:8]

    def delete(self, uid: str, token: str | None = None) -> dict:
        """Without a token, describe what would go. With the right one, do it."""
        paper = self.find(uid)
        if "#" not in uid and f"{paper.key}#2" in self.papers():
            self.entry_in(self.store.read()[0], paper.key)  # raises, asking which one
        target = uid if "#" in uid else paper.uid
        shared = {r for u, p in self.papers().items() if u != paper.uid for _, r in p.files}
        going = [p for (_, r), p in zip(((n, r) for n, r in paper.files if r),
                 self.pdf_paths(paper), strict=True) if r not in shared and p.is_file()]  # fmt: skip
        going = [p for p in going if p.parent == Path(os.path.normpath(self.cfg.pdf_dir))]
        expected = self.delete_token(paper.entry)
        info = {**paper.summary(), "pdfs": [str(p) for p in going], "groups": paper.groups}
        if token != expected:
            if token:
                info["error"] = "wrong or outdated token; the entry may have changed"
            return {"deleted": False, "would_delete": info, "confirm_token": expected}
        with self.store.transaction("delete", paper.uid) as tx:
            e = self.entry_in(tx.doc, target)
            if self.delete_token(e) != token:
                raise BibctlError("the entry changed since it was confirmed")
            tx.doc.remove_entry(e)
            if paper.groups and not any(x.key == e.key for x in tx.doc.entries()):
                groups = bdsk.read_groups(tx.doc)
                groups = {n: [k for k in ks if k != e.key] for n, ks in groups.items()}
                bdsk.write_groups(tx.doc, groups)
            for p in going:
                tx.trash_file(p)
        return {"deleted": True, **info, "undo_id": tx.op_id}

    # Health check

    def doctor(self) -> dict[str, list]:
        doc, live = self.store.read()
        papers = self.papers()
        report: dict[str, list] = {}
        report["broken_entries"] = [
            {"text": it.raw[:80].strip(), "error": it.error} for it in doc.items if it.kind == "broken"
        ]
        # JabRef skips these entries; BibTeX accepts them
        report["uneven_braces"] = [
            {"key": u, "field": f.name} for u, p in papers.items() for f in p.entry.fields
            if not balanced(unquote(f.raw))
        ]  # fmt: skip
        counts = Counter(p.key for p in papers.values())
        report["repeated_keys"] = [
            {"key": k, "titles": [p.title for p in papers.values() if p.key == k]}
            for k, c in counts.items() if c > 1
        ]  # fmt: skip
        report["duplicates"] = self._duplicates()
        report["no_file"] = [u for u, p in papers.items() if not p.files]
        if live:
            disk = self.disk_files()
            folded = {p.lower() for p in disk}
            linked, broken = set(), []
            for u, p in papers.items():
                for _, rel in p.files:
                    rel = norm(rel) if rel else ""
                    if rel.lower() in folded:
                        linked.add(rel.lower())
                    elif not rel or not self.path_of(rel).is_file():
                        broken.append({"key": u, "link": rel or "unreadable link"})
            report["broken_links"] = broken
            report["unlinked_files"] = sorted(
                Path(p).name for p in disk if p.lower() not in linked
            )
        report["no_doi"] = [u for u, p in papers.items()
                            if p.entry.type == "article" and "doi" not in p.entry]  # fmt: skip
        report["no_abstract"] = [u for u, p in papers.items() if not p.abstract]
        report["misspelled_fields"] = [
            {"key": u, "field": n, "meant": TYPOS[n]}
            for u, p in papers.items() for n in p.entry.names() if n in TYPOS
        ]  # fmt: skip
        report["preprint_only"] = [u for u, p in papers.items() if not published(p.entry)
                                   and not any(n in p.entry for n in TYPOS)]  # fmt: skip
        return report

    def _duplicates(self) -> list[dict]:
        by: dict[tuple, list[str]] = defaultdict(list)
        for u, p in self.papers().items():
            for kind, v in p.ids.items():
                by[(kind, v.lower())].append(u)
            t = tex.norm_title(p.title)
            if len(t) > 15 and p.authors:
                by[("title and first author", t + tex.ascii_fold(tex.last_name(p.authors[0])).lower())
                   ].append(u)  # fmt: skip
        merged: dict[tuple, set] = defaultdict(set)
        for (kind, _), uids in by.items():
            if len(uids) > 1:
                merged[tuple(uids)].add(kind)
        return [{"keys": list(u), "same": sorted(k)} for u, k in merged.items()]
