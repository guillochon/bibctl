import json

import httpx
import pytest

from bibctl.add import Adder
from bibctl.app import App
from bibctl.bdsk import encode_link
from bibctl.sources import Sources

BIB = """%% This BibTeX bibliography file was created using BibDesk.
%% Saved with string encoding Unicode (UTF-8)

@string{{myj = "Journal of Tests"}}

@article{{Newton:2001b,
\tAbstract = {{We study falling apples and the tides they raise.}},
\tAuthor = {{{{Newton}}, I. and {{H{{\\o}}yle}}, F.}},
\tDate-Added = {{2015-01-01 00:00:00 +0000}},
\tDate-Modified = {{2015-01-01 00:00:00 +0000}},
\tJournal = myj,
\tM3 = {{10.1234/apple.1}},
\tMonth = dec,
\tTitle = {{{{Falling Apples and Other Tides}}}},
\tYear = 2001,
\tBdsk-File-1 = {{{apple}}}}}

@article{{Curie:2010a,
\tAuthor = {{Curie, Marie}},
\tArchiveprefix = {{arXiv}},
\tEprint = {{1001.00001}},
\tJornal = {{ArXiv e-prints}},
\tTitle = {{Glowing in the Dark: a Radium Survey}},
\tYear = {{2010}},
\tBdsk-File-1 = {{{gone}}}}}

@book{{Twin:1999a,
\tAuthor = "Twin, A.",
\tTitle = "The First of Two Books",
\tYear = 1999}}

@book{{Twin:1999a,
\tAuthor = "Twin, A.",
\tTitle = "The Second of Two Books",
\tYear = 1999}}

@comment{{BibDesk Static Groups{{
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<array>
\t<dict>
\t\t<key>group name</key>
\t\t<string>Tides &amp; Co</string>
\t\t<key>keys</key>
\t\t<string>Newton:2001b</string>
\t</dict>
</array>
</plist>
}}}}
"""


def make_pdf(*pages: str) -> bytes:
    """A minimal PDF with one line of Helvetica per input line."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]  # fmt: skip
    kids = []
    for text in pages:
        lines = "".join(
            f"({ln.replace('(', '').replace(')', '')}) Tj T* " for ln in text.split("\n")
        )
        stream = f"BT /F1 12 Tf 14 TL 50 750 Td {lines}ET"
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {len(objs)} 0 R"
                    " /Resources << /Font << /F1 3 0 R >> >> >>")  # fmt: skip
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    return out + f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()


APPLE = make_pdf(
    "Falling Apples and Other Tides\nWe measure how apples fall from trees in an orchard, and\n"
    "compare the results with the ocean tides on both sides of the channel.",
    "The quadrupole moment of the pippin variety is large, which\nexplains the zanzibar effect"
    " seen by earlier authors in windy conditions.",
)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("BIBCTL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("BIBCTL_BIB", raising=False)
    for var in ("SCIX_API_TOKEN", "ADS_API_TOKEN", "ADS_DEV_KEY", "ADS_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "BibDesk").mkdir()
    (tmp_path / "BibDesk" / "Newton2001b-00.pdf").write_bytes(APPLE)
    (tmp_path / "BibDesk" / "Stray1990a-00.pdf").write_bytes(make_pdf("stray"))
    text = BIB.format(apple=encode_link("BibDesk/Newton2001b-00.pdf"),
                      gone=encode_link("../.Trash/Curie2010a-00.pdf"))  # fmt: skip
    (tmp_path / "library.bib").write_bytes(text.encode())
    return tmp_path


@pytest.fixture
def app(folder):
    return App(str(folder / "library.bib"))


class FakeWeb:
    """Stands in for SciX, Crossref, arXiv and a publisher."""

    def __init__(self):
        self.papers = {}
        self.crossref = {}  # DOI to the DOIs it cites
        self.pdfs = {}
        self.calls = []

    def paper(self, bibcode, title, author, year, doi=None, arxiv=None, journal="\\apj",
              abstract="An abstract with 50% more text.", page_count=2, refs=()):  # fmt: skip
        ids = [bibcode] + ([doi] if doi else []) + ([f"arXiv:{arxiv}"] if arxiv else [])
        self.papers[bibcode] = {
            "doc": {"bibcode": bibcode, "title": [title], "author": [author], "year": year,
                    "identifier": ids, "doi": [doi] if doi else [], "abstract": abstract,
                    "page_count": page_count, "reference": list(refs)},
            "bib": f"@ARTICLE{{{bibcode},\n author = {{{author}}},\n title = \"{{{title}}}\",\n"
                   f" journal = {{{journal}}},\n year = {year},\n month = apr,\n volume = {{7}},\n"
                   + (f" doi = {{{doi}}},\n" if doi else "")
                   + (f" archivePrefix = {{arXiv}},\n eprint = {{{arxiv}}},\n" if arxiv else "")
                   + f" adsurl = {{https://scixplorer.org/abs/{bibcode}}}\n}}\n",
        }  # fmt: skip

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.calls.append(url)
        if url in self.pdfs:
            return httpx.Response(200, content=self.pdfs[url])
        if "/search/query" in url:
            q = request.url.params["q"].lower()
            docs = [p["doc"] for p in self.papers.values()
                    if any(f'"{i.lower().removeprefix("arxiv:")}"' in q for i in p["doc"]["identifier"])
                    or f'title:"{p["doc"]["title"][0].lower()}"' in q]  # fmt: skip
            return httpx.Response(200, json={"response": {"docs": docs}})
        if "/export/bibtex" in url:
            codes = json.loads(request.content)["bibcode"]
            return httpx.Response(200, json={"export": "\n".join(self.papers[c]["bib"] for c in codes)})
        for doi, refs in self.crossref.items():
            if url == f"https://api.crossref.org/works/{doi}":
                return httpx.Response(200, json={"message": {"reference": [{"DOI": r} for r in refs]}})
        if "/resolver/" in url and url.endswith("pub_pdf"):
            return httpx.Response(200, json={"link": "https://journal.example/paper.pdf"})
        if "journal.example" in url:
            return httpx.Response(200, text="<html>Please sign in" + " " * 2000)
        return httpx.Response(404, json={})


@pytest.fixture
def web(app, monkeypatch):
    fake = FakeWeb()
    client = httpx.Client(transport=httpx.MockTransport(fake), follow_redirects=True)
    sources = Sources(client, token="test-token")
    monkeypatch.setattr(sources, "_arxiv_pause", lambda: None)
    app.adder = Adder(app.lib, app.index, sources)
    app.fixer._sources = sources
    return fake
