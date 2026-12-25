"""Adding papers and filing their PDFs."""

from __future__ import annotations

import re
from pathlib import Path

from . import BibctlError, bdsk, tex
from .bibfile import MONTHS, build_entry, quote
from .index import Index, pdf_pages
from .library import DOI, Library, identifiers
from .sources import Record, Sources, parse_identifier

STAGES = ("publisher", "scix", "arxiv")
#: Values of the Pdf-Source field. 'user' is a PDF supplied by hand.
PREPRINT = "arxiv"


def raw_fields(rec: Record) -> dict[str, str]:
    out = {}
    for name, value in rec.fields.items():
        if name == "month" and value.lower()[:3] in MONTHS:
            out[name] = value.lower()[:3]
        else:
            out[name] = quote(value, name)
    return out


class Adder:
    def __init__(self, lib: Library, index: Index, sources: Sources | None = None):
        self.lib = lib
        self.index = index
        self._sources = sources

    @property
    def sources(self) -> Sources:
        if self._sources is None:
            self._sources = Sources()
        return self._sources

    # PDFs

    def fetch_pdf(self, ids: dict[str, str], title: str, page_count: int = 0,
                  stages: tuple[str, ...] = STAGES) -> tuple[bytes, str, list[str]] | tuple[None, None, list[str]]:  # fmt: skip
        """Try each source in order. Returns the PDF, where it came from, and what failed."""
        tried = []
        candidates = self.sources.pdf_candidates(ids, stages)
        while True:
            try:
                stage, url = next(candidates)
            except StopIteration:
                return None, None, tried
            except BibctlError as e:
                # A generator stops after raising, so continue with the stages not yet reached.
                tried.append(str(e))
                rest = tuple(s for s in stages if s == PREPRINT)
                if stages == rest or not rest:
                    return None, None, tried
                stages, candidates = rest, self.sources.pdf_candidates(ids, rest)
                continue
            try:
                data = self.sources.download(url)
                problem = check_pdf(data, title, page_count if stage != PREPRINT else 0)
                if problem:
                    raise BibctlError(problem)
                return data, stage, tried
            except BibctlError as e:
                tried.append(f"{stage}: {e}")

    def identify_pdf(self, path: Path) -> dict[str, str]:
        """Find a PDF's own DOI or arXiv ID on its first pages."""
        try:
            text = "\n".join(pdf_pages(path, only=[1, 2]))
        except Exception as e:
            raise BibctlError(f"can't read {path}: {e}") from e
        if m := re.search(r"arXiv:\s*(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})", text):
            return {"arxiv": m.group(1)}
        if m := DOI.search(text):
            return {"doi": m.group().rstrip(".,;)").lower()}
        raise BibctlError(f"no DOI or arXiv ID found in {path.name}; give one along with the file")

    def add(self, what: str, pdf: str | None = None, groups: list[str] = (), fetch: bool = True,
            allow_duplicate: bool = False) -> dict:  # fmt: skip
        """Add a paper from an identifier, a URL, or a local PDF."""
        given = Path(what.strip().strip('"')).expanduser()
        ids = {}
        if given.suffix.lower() == ".pdf" and given.is_file():
            pdf = str(given)
            ids = self.identify_pdf(given)
        else:
            ids = parse_identifier(what)
            if not ids:
                raise BibctlError(f"{what!r} is not a DOI, arXiv ID, bibcode, URL or PDF file I can use")
        if found := self._existing(ids):
            if not allow_duplicate:
                return found
        rec, notes = self.sources.metadata(ids)
        if not rec.first_author and not rec.title:
            raise BibctlError("the record found has no title or author")
        if not allow_duplicate and (found := self._existing(rec.ids, rec.title, rec.year)):
            return found
        data, origin = None, None
        if pdf:
            data, origin = read_pdf_file(pdf), "user"
            if pdf == str(given) and (problem := check_pdf(data, rec.title)):
                raise BibctlError(
                    f"{given.name} seems to be a different paper from the identifier in it "
                    f"({rec.title!r}): {problem}. Give the right identifier with the file."
                )
        elif fetch:
            data, origin, tried = self.fetch_pdf(rec.ids, rec.title, rec.page_count)
            notes += tried
        fields = raw_fields(rec)
        now = self.lib.now()
        fields["date-added"] = fields["date-modified"] = "{" + now + "}"
        if "doi" in rec.ids:
            fields.setdefault("doi", "{" + rec.ids["doi"] + "}")
            fields["bdsk-url-1"] = "{https://doi.org/" + rec.ids["doi"] + "}"
        with self.lib.store.transaction("add", what) as tx:
            if not allow_duplicate and (found := self._existing(rec.ids, rec.title, rec.year)):
                return found  # added by another session meanwhile
            key = self.lib.new_key(tx.doc, rec.first_author or "Anonymous", rec.year)
            path = None
            if data:
                path = self.lib.new_pdf_path(key)
                fields["bdsk-file-1"] = "{" + bdsk.encode_link(self.lib.relative(path)) + "}"
                fields["pdf-source"] = "{" + origin + "}"
                tx.add_file(data, path)
            tx.doc.insert_entry(build_entry(rec.kind, key, fields))
            if groups:
                have = bdsk.read_groups(tx.doc)
                for g in groups:
                    have.setdefault(g, []).append(key)
                bdsk.write_groups(tx.doc, have)
        if path:
            self.index.add_file(path)
        out = {"added": True, **self.lib.find(key).summary(), "metadata_from": rec.source,
               "pdf": str(path) if path else None, "pdf_source": origin, "undo_id": tx.op_id}  # fmt: skip
        if origin == PREPRINT and "doi" in rec.ids:
            out["pdf_note"] = ("this is the arXiv version; for the journal's, download "
                               f"https://doi.org/{rec.ids['doi']} and attach it")  # fmt: skip
        if notes:
            out["notes"] = notes
        return out

    def _existing(self, ids: dict, title: str = "", year: str = "") -> dict | None:
        hits = self.lib.match(ids, title, year)
        if not hits:
            return None
        papers = self.lib.papers()
        return {"added": False, "reason": "already in the library",
                "existing": [{**papers[u].summary(), "why": why, "has_pdf": bool(papers[u].files)}
                             for u, why in hits]}  # fmt: skip

    def attach(self, uid: str, pdf: str | None = None, replace: bool | None = None) -> dict:
        """File a PDF on an entry, or fetch one. A known preprint copy is replaced by default."""
        paper = self.lib.find(uid)
        have = [r for _, r in paper.files if r and self.lib.path_of(r).is_file()]
        current = paper.entry.get("pdf-source")
        tried: list[str] = []
        existing = None
        data: bytes | None = None
        if pdf:
            src = Path(pdf.strip().strip('"')).expanduser().absolute()
            data, origin = read_pdf_file(str(src)), "user"
            if src.parent == self.lib.cfg.pdf_dir.absolute():
                existing = src  # already in the PDF folder: just link it
                if self.lib.relative(src).lower() in [r.lower() for r in have]:
                    raise BibctlError(f"{src.name} is already linked to {paper.uid}")
        else:
            if have and current != PREPRINT and not replace:
                raise BibctlError(f"{paper.uid} already has a PDF; pass replace to fetch another")
            stages = tuple(s for s in STAGES if s != PREPRINT) if current == PREPRINT else STAGES
            ids = self.lookup_ids(paper.entry, paper.title)
            data, origin, tried = self.fetch_pdf(ids, paper.title, stages=stages)
            if not data:
                return {"attached": False, **paper.summary(), "tried": tried,
                        "doi_link": f"https://doi.org/{ids['doi']}" if "doi" in ids else None}  # fmt: skip
        swap = bool(have) and (current == PREPRINT if replace is None else replace)
        with self.lib.store.transaction("attach", paper.uid) as tx:
            e = self.lib.entry_in(tx.doc, uid if "#" in uid else paper.uid)
            links = [(n, r) for n, r in bdsk.link_fields(e)]
            dead = [n for n, r in links if not r or not self.lib.path_of(r).is_file()]
            alive = [(n, r) for n, r in links if n not in dead]
            if existing:
                path = existing
            else:
                path = self.lib.new_pdf_path(e.key)
                tx.add_file(data, path)
            slot = None
            if swap and alive:
                slot, old = alive[0]
                shared = [u for u, p in self.lib.papers().items() if u != paper.uid
                          and old in [r for _, r in p.files]]  # fmt: skip
                if not shared:
                    tx.trash_file(self.lib.path_of(old))
            elif dead:
                slot = dead[0]
            slot = slot or bdsk.next_link_field(e)
            e.set(slot, bdsk.encode_link(self.lib.relative(path)))
            e.set("pdf-source", origin)
            self.lib.touch(e)
        self.index.add_file(path)
        out = {"attached": True, **paper.summary(), "pdf": str(path), "pdf_source": origin,
               "replaced": swap, "undo_id": tx.op_id}  # fmt: skip
        if problem := check_pdf(data, paper.title):
            out["warning"] = f"check this is the right paper: {problem}"
        if tried:
            out["tried"] = tried
        return out

    def lookup_ids(self, entry, title: str) -> dict[str, str]:
        """An entry's identifiers, completed from SciX when possible."""
        ids = identifiers(entry)
        if self.sources.token and ids:
            for kind in ("bibcode", "doi", "arxiv"):
                if kind in ids:
                    docs = self.sources.scix_search(f'identifier:"{ids[kind]}"', 1)
                    if docs:
                        return {**ids, **self.sources.doc_ids(docs[0])}
        if not ids:
            raise BibctlError("this entry has no DOI, arXiv ID or bibcode to look up")
        return ids


def read_pdf_file(path: str) -> bytes:
    p = Path(path.strip().strip('"')).expanduser()
    if not p.is_file():
        raise BibctlError(f"no such file: {p}")
    data = p.read_bytes()
    if b"%PDF" not in data[:1024]:
        raise BibctlError(f"{p.name} is not a PDF")
    return data


def check_pdf(data: bytes, title: str, page_count: int = 0) -> str | None:
    """A reason to doubt that this PDF is the whole paper with that title, or None."""
    try:
        pages = pdf_pages(data)
    except Exception as e:
        return f"unreadable PDF ({e})"
    if page_count >= 4 and len(pages) * 2 < page_count:
        return f"only {len(pages)} of {page_count} pages (probably a preview)"
    text = re.sub(r"[^a-z0-9]", "", tex.ascii_fold(" ".join(pages[:3])).lower())
    if len(text) < 200:
        return None  # a scan; nothing to compare with
    words = [w for w in re.findall(r"[a-z0-9]{4,}", tex.ascii_fold(tex.to_text(title)).lower())]
    missing = [w for w in words if w not in text]
    if words and len(missing) > len(words) * 0.4:
        return "the title is not on its first pages"
    return None
