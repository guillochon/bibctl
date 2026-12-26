import sys
import threading

import pytest
from conftest import make_pdf

from bibctl import BibctlError, ocr
from bibctl.app import App
from bibctl.index import _extract, parse_pages
from bibctl.search import fts_query


def keys(result):
    return [r["key"] for r in result["results"]]


@pytest.fixture
def indexed(app):
    status = app.index.update(workers=1, engine="off")
    assert status["files"] == 2
    return app


def test_index_and_search(indexed):
    r = indexed.search("zanzibar pippin", mode="keyword")
    assert keys(r) == ["Newton:2001b"]
    assert r["results"][0]["matches"][0]["page"] == 2
    assert keys(indexed.search('"radium survey"', mode="keyword")) == ["Curie:2010a"]
    assert keys(indexed.search("radium NOT survey", mode="keyword")) == []
    assert "some of them" in indexed.search("radium quasar", mode="keyword")["note"]
    assert keys(indexed.search("Newton 2001", mode="keyword"))[0] == "Newton:2001b"
    assert keys(indexed.search(author="hoyle")) == ["Newton:2001b"]
    assert keys(indexed.search(author="hoy")) == []
    assert keys(indexed.search(year_from=2005)) == ["Curie:2010a"]
    assert keys(indexed.search("tides", group="tides & co", mode="keyword")) == ["Newton:2001b"]
    assert indexed.search('"(*', mode="keyword")["total"] == 0


def test_index_follows_changes(indexed, folder):
    indexed.lib.note("Curie:2010a", "mentions a kumquat")
    assert keys(indexed.search("kumquat", mode="keyword")) == ["Curie:2010a"]
    indexed.undo()
    assert keys(indexed.search("kumquat", mode="keyword")) == []
    (folder / "BibDesk" / "Newton2001b-00.pdf").write_bytes(make_pdf("persimmon " * 12))
    assert indexed.index.update(workers=1, engine="off")["indexed"] == 1
    assert keys(indexed.search("persimmon", mode="keyword")) == ["Newton:2001b"]
    assert keys(indexed.search("zanzibar", mode="keyword")) == []


def test_read_pages(indexed):
    r = indexed.index.read("Newton:2001b", "2")
    assert r["page_count"] == 2 and "zanzibar" in r["pages"][0]["text"]
    assert "pages 2-2" in indexed.index.read("Newton:2001b", max_chars=50)["more"]
    with pytest.raises(BibctlError, match="has no PDF"):
        indexed.index.read("Twin:1999a")
    assert parse_pages("3-,1", 5) == [3, 4, 5, 1]
    with pytest.raises(BibctlError):
        parse_pages("9", 5)


def test_fts_query():
    assert fts_query('"dark matter" halo* OR x-ray') == '"dark matter" AND "halo"* OR "x ray"'
    assert fts_query("how do stars form", any_word=True) == '"stars" OR "form"'


def test_two_columns_are_read_in_order():
    boxes = [(0, 0, 100, 5, "title"), (0, 10, 45, 15, "a1"), (55, 10, 100, 15, "b1"),
             (0, 20, 45, 25, "a2"), (55, 20, 100, 25, "b2"), (0, 30, 100, 35, "figure"),
             (0, 40, 45, 45, "c1"), (55, 40, 100, 45, "d1")]  # fmt: skip
    assert ocr.reading_order(boxes).split() == "title a1 a2 b1 b2 figure c1 d1".split()


def test_ocr_choice(monkeypatch):
    monkeypatch.setattr(ocr, "available", lambda: ["windows"])
    assert ocr.choose() == "windows" and ocr.choose("off") is None
    assert "rapidocr" in ocr.suggestion({"windows"}, 0).lower()
    with pytest.raises(BibctlError, match="install the 'rapidocr' extra"):
        ocr.choose("rapidocr")
    monkeypatch.setattr(ocr, "available", lambda: [])
    assert ocr.choose() is None and "No OCR engine" in ocr.suggestion(set(), 3)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows OCR")
def test_scans_are_read_by_windows_ocr(app, folder):
    import io

    import pypdfium2 as pdfium
    from conftest import APPLE

    if "windows" not in ocr.available():
        pytest.skip("no OCR language installed")
    page = pdfium.PdfDocument(APPLE)[1].render(scale=3)  # turn a page into a picture of itself
    doc = pdfium.PdfDocument.new()
    image = pdfium.PdfImage.new(doc)
    image.set_bitmap(page)
    image.set_matrix(pdfium.PdfMatrix().scale(612, 792))
    new = doc.new_page(612, 792)
    new.insert_obj(image)
    new.gen_content()
    buffer = io.BytesIO()
    doc.save(buffer)
    (folder / "BibDesk" / "Newton2001b-00.pdf").write_bytes(buffer.getvalue())
    status = app.index.update(workers=1, engine="windows")
    assert status["read_with_ocr"] == {"windows": 1}
    assert keys(app.search("zanzibar", mode="keyword")) == ["Newton:2001b"]
    assert "windows OCR" in app.index.read("Newton:2001b")["note"]
    # A second run leaves it alone; the stray one-word page stays unread but is not retried.
    assert app.index.update(workers=1, engine="windows")["scans_read"] == 0


def test_meaning_search(indexed):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    assert "not indexed yet" in indexed.search("fruit")["note"]
    try:
        indexed.semantic.update()
    except OSError:
        pytest.skip("the embedding model can't be downloaded")
    r = indexed.search("radioactive elements that shine at night", mode="meaning")
    assert keys(r)[0] == "Curie:2010a"
    indexed.lib.edit("Twin:1999a#2", {"abstract": "Baking sourdough bread at home"})
    assert keys(indexed.search("recipes for loaves", mode="meaning"))[0] == "Twin:1999a#2"


STAMP = "1993ARA&A..31..345R"


def test_a_stamp_on_every_page_is_not_the_text_of_a_scan(app, folder):
    path = folder / "BibDesk" / "Newton2001b-00.pdf"
    path.write_bytes(make_pdf(*[STAMP] * 40))
    assert _extract(str(path))[0] == "no_text"
    path.write_bytes(make_pdf(*[f"{STAMP}\nPage {n} says something new about falling apples" for n in range(40)]))
    assert _extract(str(path))[0] == "ok"


def test_scans_taken_for_text_earlier_are_found_again(app, folder):
    path = folder / "BibDesk" / "Newton2001b-00.pdf"
    path.write_bytes(make_pdf(*[STAMP] * 40))
    app.index.update(workers=1, engine="off")
    with app.index.connect() as db:  # as earlier versions left it
        db.execute("UPDATE files SET status='ok' WHERE pages=40")
    assert app.index.update(workers=1, engine="off")["scans_without_text"] >= 1
    with app.index.connect() as db:
        assert db.execute("SELECT status, ocr FROM files WHERE pages=40").fetchall() == [("no_text", None)]


def test_two_processes_can_index_new_papers_at_once(app, folder, monkeypatch):
    app.index.status()
    app.lib.edit("Newton:2001b", {"title": "Rising Pears"})
    other = App(str(folder / "library.bib"))
    failed = []

    def sync():
        try:
            other.index.status()
        except Exception as e:
            failed.append(e)

    thread, papers = threading.Thread(target=sync), app.lib.papers

    def meanwhile():
        if not thread.ident:  # the other one starts when this one has read the old state
            thread.start()
            thread.join(0.5)
        return papers()

    monkeypatch.setattr(app.lib, "papers", meanwhile)
    assert app.index.status()["papers"] == 4
    thread.join()
    assert not failed
    assert keys(app.search("pears", mode="keyword")) == ["Newton:2001b"]
