import pytest

from bibctl import BibctlError, bdsk
from bibctl.bibfile import Document, Entry, balanced, quote
from bibctl.library import clean_doi, identifiers
from bibctl.sources import parse_identifier, strip_markup
from bibctl.tex import last_name, norm_title, to_text

ODD = """\ufeffstray text, me@example.org {not an entry}
@Article(Paren:1, title = {In (parens)}, year = 2000)
@misc{Concat, title = "a" # { b} # jan, note = "say {"}hi{"}" ,}
@misc{NoFields,}
@article{Broken, title = {never closed,
@article{After:1, title={Still found}}\r\n\r\n@preamble{"\\newcommand{\\x}{y}"}
"""


def test_any_file_is_reproduced_exactly():
    doc = Document.parse(ODD)
    assert doc.text() == ODD
    assert [e.key for e in doc.entries()] == ["Paren:1", "Concat", "NoFields", "After:1"]
    assert [i.error for i in doc.items if i.kind == "broken"] == ["unclosed brace"]
    assert doc.entries()[1].get("title") == "a bjan"


def test_latin1_files_survive():
    data = "@misc{A, title = {Tschüß}}".encode("latin-1")
    doc = Document.from_bytes(data)
    assert doc.to_bytes() == data
    doc.entries()[0].set("title", "漢字")
    with pytest.raises(BibctlError, match="encoding"):
        doc.to_bytes()


def test_edits_touch_only_their_field():
    raw = "@article{K,\n\tAuthor = {A},\n\tYear = 2001,\n\tBdsk-Url-1 = {u}}"
    e = Entry(raw)
    e.set("journal", "J")
    assert e.raw == raw.replace("\tYear", "\tJournal = {J},\n\tYear")
    e.remove("journal")
    assert e.raw == raw
    e.set("abstract", "first")
    assert e.raw.startswith("@article{K,\n\tAbstract = {first},\n\tAuthor")
    e.set("bdsk-file-1", "x")
    assert e.names()[-2:] == ["bdsk-file-1", "bdsk-url-1"]
    e.remove("bdsk-url-1")
    assert e.raw.endswith("Bdsk-File-1 = {x}}")
    with pytest.raises(BibctlError, match="unbalanced"):
        e.set("title", "oops }")
    assert quote("December", "month") == "dec"


def test_links_round_trip():
    assert bdsk.decode_link(bdsk.encode_link("BibDesk/Å b.pdf")) == "BibDesk/Å b.pdf"
    assert bdsk.decode_link("not base64!") is None


@pytest.mark.parametrize("tex, text", [
    (r"{\"o}pik {\'\i} \v{s} \c{c} {\ss}", "öpik í š ç ß"),
    (r"The $\alpha$ {CO} \& M$_{\odot}$", "The α CO & M_☉"),
    (r"{H{\o}yle}, F.~R.", "Høyle, F. R."),
])  # fmt: skip
def test_tex_to_text(tex, text):
    assert to_text(tex) == text


def test_names():
    assert last_name("{van der Berg}, A.") == "van der Berg"
    assert last_name("Ludwig van Beethoven") == "van Beethoven"
    assert last_name("{The Big Collaboration}") == "The Big Collaboration"
    assert norm_title("{{A $B$: c-d}}") == "abcd"


@pytest.mark.parametrize("text, ids", [
    ("https://doi.org/10.3847/1538-4357/AA9b7c", {"doi": "10.3847/1538-4357/aa9b7c"}),
    ("https://iopscience.iop.org/article/10.1088/0004-637X/767/1/25/pdf",
     {"doi": "10.1088/0004-637x/767/1/25"}),
    ("https://arxiv.org/abs/1206.2350v2", {"arxiv": "1206.2350"}),
    ("https://arxiv.org/pdf/astro-ph/0412345", {"arxiv": "astro-ph/0412345"}),
    ("arXiv:2205.01679", {"arxiv": "2205.01679"}),
    ("2205.01679", {"arxiv": "2205.01679"}),
    ("10.48550/arXiv.2205.01679", {"arxiv": "2205.01679"}),
    ("https://ui.adsabs.harvard.edu/abs/1973A%26A....24..337S/abstract", {"bibcode": "1973A&A....24..337S"}),
    ("just some words", {}),
])  # fmt: skip
def test_parse_identifier(text, ids):
    assert parse_identifier(text) == ids


def test_identifiers_come_from_any_field():
    e = Entry("@article{K, M3 = {10.1/x}, Arxivurl = {http://arXiv.org/abs/1502.05792},"
              " Adsurl = {http://adsabs.harvard.edu/abs/2015ApJ...806..164P},"
              " Url = {http://dx.doi.org/10.1088/ABC}}")  # fmt: skip
    assert identifiers(e) == {"doi": "10.1088/abc", "arxiv": "1502.05792", "bibcode": "2015ApJ...806..164P"}
    assert clean_doi("doi:10.1000/a(b)c.") == "10.1000/a(b)c"


def test_deep_braces_and_repeated_parsing():
    deep = "{" * 12 + "x" + "}" * 12
    text = f"@misc{{A:1, title = {deep}, note = {{ok}}}}\n@misc{{B:1, title = {{b}}}}\n"
    a, b = Document.parse(text), Document.parse(text)
    assert a.entries()[0].raw_value("title") == deep and a.entries()[0].get("note") == "ok"
    a.entries()[1].set("title", "changed")  # must not leak into another copy
    assert b.entries()[1].get("title") == "b" and b.text() == text


@pytest.mark.parametrize("value, ok", [
    (r"20\{\%} of galaxies", False),  # BibTeX counts \{, JabRef doesn't
    (r"ends in a backslash\\"[:-1], False),
    (r"$\{x\}$ and {Kepler}", True),
    (r"$\left\lbrace x \right.$", True),
])  # fmt: skip
def test_braces_must_pair_up_for_every_program(value, ok):
    assert balanced(value) == ok
    if not ok:
        with pytest.raises(BibctlError, match="unbalanced"):
            quote(value)
        assert balanced(strip_markup(value))
