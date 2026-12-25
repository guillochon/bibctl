"""Online sources: SciX (ADS), Crossref and arXiv, for metadata and PDFs."""

from __future__ import annotations

import html
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote, unquote, urlparse

from . import BibctlError, __version__, tex
from .bibfile import MONTHS, Document, balanced
from .library import ARXIV, BIBCODE, Paper, clean_doi

if TYPE_CHECKING:
    import httpx

SCIX = "https://api.adsabs.harvard.edu/v1"
TOKEN_VARS = ("SCIX_API_TOKEN", "ADS_API_TOKEN", "ADS_DEV_KEY", "ADS_TOKEN")
TOKEN_FILES = (".config/scix/token", ".ads/dev_key")
MAX_PDF = 300 * 2**20
FIELDS = "bibcode,title,author,year,identifier,doi,abstract,esources,page_count,doctype,pub"


def scix_token() -> str | None:
    for var in TOKEN_VARS:
        if value := os.environ.get(var, "").strip():
            return value
    for name in TOKEN_FILES:
        path = Path.home() / name
        if path.is_file() and (value := path.read_text(encoding="utf-8").strip()):
            return value
    return None


@dataclass
class Record:
    """Metadata for one paper. Field values are BibTeX text without delimiters."""

    source: str
    kind: str
    fields: dict[str, str]
    ids: dict[str, str]
    title: str
    year: str
    esources: list[str] = field(default_factory=list)
    page_count: int = 0

    @property
    def first_author(self) -> str:
        names = tex.split_authors(self.fields.get("author") or self.fields.get("editor", ""))
        return names[0] if names else ""


def parse_identifier(text: str) -> dict[str, str]:
    """A DOI, arXiv ID, bibcode or a URL holding one."""
    text = unquote(text.strip())
    if (doi := clean_doi(text)) and not doi.startswith("10.48550/arxiv."):
        doi = re.sub(r"/(pdf|full|abstract|epdf|meta)$", "", doi)
        return {"doi": doi}
    if m := re.search(r"10\.48550/arxiv\.(.+)", text, re.I):
        text = "arXiv:" + m.group(1)
    if m := BIBCODE.search(text):
        return {"bibcode": m.group(1)}
    if m := ARXIV.search(text):
        return {"arxiv": m.group(1)}
    return {}


def strip_markup(s: str) -> str:
    """Plain text from a title or abstract that may hold HTML, MathML or JATS."""
    s = re.sub(r"<(mml:)?annotation.*?</(mml:)?annotation>", "", s, flags=re.S)
    s = html.unescape(html.unescape(re.sub(r"</?[A-Za-z][^<>]*>", "", s)))
    s = re.sub(r"\s+", " ", s).strip()
    if balanced(s):
        return s
    s = s.rstrip("\\").replace("\\{", "\\lbrace ").replace("\\}", "\\rbrace ")
    return s if balanced(s) else s.replace("{", "(").replace("}", ")")


def escape(s: str) -> str:
    return re.sub(r"(?<!\\)([&%#])", r"\\\1", strip_markup(s))


def retitled(old: str, new: str) -> bool:
    a, b = tex.norm_title(old), tex.norm_title(new)
    return a[:25] != b[:25] and a not in b and b not in a


def same_surname(a: str, b: str) -> bool:
    a, b = (re.sub(r"[^a-z]", "", tex.ascii_fold(tex.last_name(x)).lower()) for x in (a, b))
    return bool(a and b) and (a in b or b in a)


def same_paper(paper: Paper, doc: dict) -> bool:
    """Whether a SciX result found by identifier is really the paper. Old entries hold wrong
    identifiers, but journals also retitle papers: the same arXiv ID and first author will do."""
    if not retitled(paper.title, strip_markup((doc.get("title") or [""])[0])):
        return True
    arxiv = paper.ids.get("arxiv", "").lower()
    names = {i.lower().removeprefix("arxiv:") for i in doc.get("identifier") or []}
    authors = doc.get("author") or [""]
    return bool(arxiv) and arxiv in names and bool(paper.authors) and same_surname(paper.authors[0], authors[0])


def _month(n) -> str:
    return MONTHS[int(n) - 1] if n and 1 <= int(n) <= 12 else ""


class Sources:
    def __init__(self, client: httpx.Client | None = None, token: str | None = None):
        global httpx
        import httpx  # slow to load, and most commands never go online

        self.http = client or httpx.Client(
            follow_redirects=True, timeout=httpx.Timeout(60, connect=15),
            headers={"User-Agent": f"bibctl/{__version__}"},
        )  # fmt: skip
        self.token = token if token is not None else scix_token()
        self._last_arxiv = 0.0

    # SciX

    def scix(self, method: str, path: str, **kw) -> dict | None:
        """Call SciX. None means not found."""
        if not self.token:
            raise BibctlError("no SciX token: set SCIX_API_TOKEN or save it in ~/.config/scix/token")
        for attempt in range(3):
            try:
                r = self.http.request(method, SCIX + path,
                                      headers={"Authorization": f"Bearer {self.token}"}, **kw)  # fmt: skip
            except httpx.HTTPError as e:
                if attempt == 2:
                    raise BibctlError(f"can't reach SciX: {type(e).__name__}") from e
                time.sleep(2**attempt)
                continue
            if r.status_code == 404:
                return None
            if r.status_code in (401, 403):
                raise BibctlError("SciX rejected the token")
            if r.status_code == 429:
                raise BibctlError("the SciX daily request limit is used up")
            if r.status_code >= 500 and attempt < 2:
                time.sleep(2**attempt)
                continue
            if r.status_code >= 400:
                raise BibctlError(f"SciX error {r.status_code}: {r.text[:200]}")
            return r.json()
        return None

    def scix_search(self, query: str, rows: int = 10, fields: str = FIELDS) -> list[dict]:
        r = self.scix("GET", "/search/query", params={"q": query, "fl": fields, "rows": rows})
        return r["response"]["docs"] if r else []

    def scix_by_title(self, paper: Paper, fields: str = FIELDS) -> dict | None:
        """An exact match on title, first author and year."""
        if not paper.authors or not paper.year.isdigit() or len(tex.norm_title(paper.title)) < 15:
            return None
        title = re.sub(r"[^\w\s-]", " ", tex.ascii_fold(paper.title))
        author = re.sub(r'["\\]', "", tex.last_name(paper.authors[0]))
        y = int(paper.year)
        docs = self.scix_search(f'title:"{title}" author:"^{author}" year:{y - 1}-{y + 1}', 5, fields)
        same = [d for d in docs
                if tex.norm_title((d.get("title") or [""])[0]) == tex.norm_title(paper.title)]  # fmt: skip
        return same[0] if len(same) == 1 else None

    @staticmethod
    def doc_ids(doc: dict) -> dict[str, str]:
        ids = {"bibcode": doc["bibcode"]}
        for d in doc.get("doi") or []:
            if not d.lower().startswith("10.48550/"):
                ids["doi"] = d.lower()
                break
        for i in doc.get("identifier") or []:
            if m := re.fullmatch(r"arXiv:(.+?)(v\d+)?", i, re.I):
                ids["arxiv"] = m.group(1)
        return ids

    def scix_records(self, docs: list[dict]) -> list[Record]:
        """Full records for search results, using SciX's BibTeX export."""
        if not docs:
            return []
        codes = [d["bibcode"] for d in docs]
        exported = self.scix("POST", "/export/bibtex", json={"bibcode": codes})
        by_key = {e.key: e for e in Document.parse((exported or {}).get("export", "")).entries()}
        out = []
        for d in docs:
            e = by_key.get(d["bibcode"])
            if e is None:
                continue
            fields = {n: e.get(n) for n in e.names()}
            fields["title"] = "{" + fields.get("title", "").strip("{}") + "}" if balanced(
                fields.get("title", "").strip("{}")) else fields["title"]  # fmt: skip
            if abstract := strip_markup(d.get("abstract") or ""):
                fields["abstract"] = abstract
            out.append(Record("SciX", e.type, fields, self.doc_ids(d),
                              strip_markup((d.get("title") or [""])[0]), str(d.get("year", "")),
                              d.get("esources") or [], d.get("page_count") or 0))  # fmt: skip
        return out

    def scix_find(self, ids: dict[str, str]) -> Record | None:
        for kind in ("bibcode", "doi", "arxiv"):
            if kind in ids:
                docs = self.scix_search(f'identifier:"{ids[kind]}"', 2)
                if docs:
                    return self.scix_records(docs[:1])[0]
        return None

    # Crossref

    def crossref(self, doi: str) -> tuple[Record, list[str]] | None:
        """Metadata and any PDF links for a DOI."""
        try:
            r = self.http.get(f"https://api.crossref.org/works/{quote(doi, safe='/')}")
        except httpx.HTTPError as e:
            raise BibctlError(f"can't reach Crossref: {type(e).__name__}") from e
        if r.status_code != 200:
            return None
        m = r.json()["message"]

        def first(name: str) -> str:
            v = m.get(name)
            return escape((v[0] if v else "") if isinstance(v, list) else str(v or ""))

        def people(name: str) -> str:
            return " and ".join(
                f"{{{escape(p['family'])}}}, {escape(p.get('given', ''))}".rstrip(", ")
                if "family" in p else "{" + escape(p.get("name", "")) + "}"
                for p in m.get(name, [])
            )  # fmt: skip

        date = next((m[k]["date-parts"][0] for k in ("published-print", "published", "issued")
                     if m.get(k, {}).get("date-parts", [[None]])[0][0]), [])  # fmt: skip
        kind = {"journal-article": "article", "proceedings-article": "inproceedings",
                "book": "book", "monograph": "book", "book-chapter": "incollection",
                "report": "techreport", "dissertation": "phdthesis",
                "posted-content": "article"}.get(m.get("type"), "misc")  # fmt: skip
        container = "journal" if kind == "article" else "booktitle"
        fields = {
            "title": "{" + first("title") + "}", "author": people("author"),
            "editor": people("editor"), container: first("container-title"),
            "volume": first("volume"), "number": first("issue"),
            "pages": first("page"), "eid": first("article-number"),
            "publisher": first("publisher") if kind != "article" else "",
            "doi": m["DOI"], "abstract": strip_markup(m.get("abstract", "")),
            "year": str(date[0]) if date else "",
            "month": _month(date[1]) if len(date) > 1 else "",
        }  # fmt: skip
        links = [x["URL"] for x in m.get("link", []) if x.get("content-type") == "application/pdf"
                 and x.get("content-version") == "vor"]  # fmt: skip
        rec = Record("Crossref", kind, {k: v for k, v in fields.items() if v.strip("{}")},
                     {"doi": m["DOI"].lower()}, strip_markup((m.get("title") or [""])[0]),
                     fields["year"])  # fmt: skip
        return rec, links

    def crossref_references(self, doi: str) -> list[str]:
        """DOIs in a paper's reference list, where the publisher shares it."""
        try:
            r = self.http.get(f"https://api.crossref.org/works/{quote(doi, safe='/')}")
        except httpx.HTTPError as e:
            raise BibctlError(f"can't reach Crossref: {type(e).__name__}") from e
        if r.status_code == 429 or r.status_code >= 500:
            raise BibctlError(f"Crossref error {r.status_code}; try again later")
        refs = r.json()["message"].get("reference") or [] if r.status_code == 200 else []
        return [x["DOI"].lower() for x in refs if x.get("DOI")]

    # arXiv

    def _arxiv_pause(self) -> None:
        """arXiv asks for at least three seconds between requests."""
        wait = self._last_arxiv + 3 - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_arxiv = time.monotonic()

    def arxiv(self, arxiv_id: str) -> Record | None:
        self._arxiv_pause()
        try:
            r = self.http.get("https://export.arxiv.org/api/query", params={"id_list": arxiv_id})
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise BibctlError(f"can't reach arXiv: {type(e).__name__}") from e
        a, x = "{http://www.w3.org/2005/Atom}", "{http://arxiv.org/schemas/atom}"
        import xml.etree.ElementTree as ET

        entry = ET.fromstring(r.text).find(f"{a}entry")
        if entry is None or not entry.findtext(f"{a}published"):
            return None
        names = [tex.to_text(n.text or "") for n in entry.iterfind(f"{a}author/{a}name")]
        authors = []
        for n in names:
            last = tex.last_name(n)
            authors.append(f"{{{last}}}, {n[: len(n) - len(last)].strip()}".rstrip(", "))
        date = entry.findtext(f"{a}published")
        primary = entry.find(f"{x}primary_category")
        title = strip_markup(entry.findtext(f"{a}title"))
        fields = {
            "title": "{" + escape(title) + "}", "author": " and ".join(authors),
            "journal": "arXiv e-prints", "year": date[:4], "month": _month(date[5:7]),
            "eid": f"arXiv:{arxiv_id}", "eprint": arxiv_id, "archiveprefix": "arXiv",
            "primaryclass": primary.get("term") if primary is not None else "",
            "abstract": strip_markup(entry.findtext(f"{a}summary") or ""),
        }  # fmt: skip
        ids = {"arxiv": arxiv_id}
        if doi := entry.findtext(f"{x}doi"):
            ids["doi"] = doi.lower()
        return Record("arXiv", "article", {k: v for k, v in fields.items() if v}, ids, title, date[:4])

    # Putting them together

    def metadata(self, ids: dict[str, str]) -> tuple[Record, list[str]]:
        """The best record for some identifiers, and notes on anything skipped."""
        notes = []
        if self.token:
            try:
                if rec := self.scix_find(ids):
                    rec.ids = {**ids, **rec.ids}
                    return rec, notes
                notes.append("not in SciX")
            except BibctlError as e:
                notes.append(str(e))
        else:
            notes.append("no SciX token, so SciX was skipped")
        if "arxiv" in ids and "doi" not in ids:
            if rec := self.arxiv(ids["arxiv"]):
                if "doi" in rec.ids and (found := self.crossref(rec.ids["doi"])):
                    better = found[0]
                    for k in ("eprint", "archiveprefix", "primaryclass", "abstract"):
                        better.fields.setdefault(k, rec.fields.get(k, ""))
                    better.ids = {**rec.ids, **better.ids}
                    return better, notes
                return rec, notes
        if "doi" in ids and (found := self.crossref(ids["doi"])):
            found[0].ids = {**ids, **found[0].ids}
            return found[0], notes
        shown = ", ".join(f"{k} {v}" for k, v in ids.items())
        raise BibctlError(f"no record found for {shown}" + (f" ({'; '.join(notes)})" if notes else ""))

    def _resolver(self, bibcode: str, kind: str) -> str | None:
        r = self.scix("GET", f"/resolver/{quote(bibcode, safe='')}/{kind}")
        if not r:
            return None
        records = (r.get("links") or {}).get("records") or [{}]
        return r.get("link") or records[0].get("url")

    def pdf_candidates(self, ids: dict[str, str], stages: tuple[str, ...]):
        """Yield (stage, url), lazily, in the order to try them."""
        for stage in stages:
            if stage == "publisher":
                if self.token and "bibcode" in ids:
                    if url := self._resolver(ids["bibcode"], "pub_pdf"):
                        yield stage, url
                if "doi" in ids and (found := self.crossref(ids["doi"])):
                    for url in dict.fromkeys(found[1]):
                        yield stage, url
            elif stage == "scix" and self.token and "bibcode" in ids:
                for kind in ("ads_pdf", "author_pdf"):
                    if url := self._resolver(ids["bibcode"], kind):
                        yield stage, url
            elif stage == "arxiv" and "arxiv" in ids:
                yield stage, f"https://arxiv.org/pdf/{ids['arxiv']}"

    def download(self, url: str) -> bytes:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not re.fullmatch(r"[\w.-]+", parsed.hostname or ""):
            raise BibctlError("no usable link")
        if parsed.hostname.endswith("arxiv.org"):
            self._arxiv_pause()
        data = bytearray()
        try:
            with self.http.stream("GET", url, headers={"Accept": "application/pdf"}) as r:
                if r.status_code != 200:
                    raise BibctlError(f"HTTP {r.status_code}")
                for block in r.iter_bytes():
                    data += block
                    if len(data) > 1024 and b"%PDF" not in data[:1024]:
                        raise BibctlError("a web page, not a PDF (probably a paywall or sign-in)")
                    if len(data) > MAX_PDF:
                        raise BibctlError("the file is too large")
        except httpx.HTTPError as e:
            raise BibctlError(f"download failed: {type(e).__name__}") from e
        if b"%PDF" not in data[:1024]:
            raise BibctlError("not a PDF")
        return bytes(data)
