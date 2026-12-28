import sys
import threading

import pytest
from conftest import make_pdf

from bibctl import BibctlError, index, ocr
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


def test_forced_ocr_replaces_garbled_text(app, monkeypatch):
    app.index.update(workers=1, engine="off")
    with app.index.connect() as db:
        path, uid = db.execute("SELECT f.path, l.uid FROM files f JOIN links l ON l.file_id=f.id"
                               " WHERE f.status='ok'").fetchone()  # fmt: skip
    kept = lambda: "".join(p["text"] for p in app.index.read(uid)["pages"])  # noqa: E731
    before = kept()
    seen = []

    def run(result):
        def fake(job, args, workers):
            if job is index._ocr:
                seen.extend(args)
                yield from ((p, result) for p in args)

        monkeypatch.setattr(app.index, "_run_all", fake)
        return app.index.update(workers=1, engine="tesseract", force=[uid])

    monkeypatch.setattr(ocr, "available", lambda: ["tesseract"])
    run(("no_text", [], "OCR failed"))
    assert path in seen and kept() == before  # a failure keeps the text
    run(("ocr", ["三月隕星如月" * 30], ""))
    assert "隕星如月" in kept()
    seen.clear()
    app.index.update(workers=1, engine="tesseract")
    assert path not in seen  # only when asked
    with pytest.raises(BibctlError, match="no OCR engine"):
        app.index.update(workers=1, engine="off", force=[uid])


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


def test_reading_order_of_other_scripts():
    # A Japanese page: notes above, and columns that run from right to left.
    boxes = [(10, 100, 30, 900, "左の行"), (50, 100, 70, 500, "右の上"), (51, 520, 71, 900, "右の下"),
             (50, 10, 65, 80, "注一"), (10, 10, 25, 80, "注二")]  # fmt: skip
    assert ocr.arrange(boxes, "usual").split() == ["右の上", "右の下", "左の行", "注一", "注二"]
    # Arabic comes as it stands on the page, with numbers from left to right.
    assert ocr.right_to_left("(193) ةنس يف") == "في سنة (193)"
    assert ocr.right_to_left("1) C. P. et B.") == "1) C. P. et B."
    words = [(10, 0, 40, 10, "ةنس"), (50, 1, 90, 11, "يف"), (10, 20, 90, 30, "هللا")]
    assert ocr.arrange(words, "arabic").splitlines() == ["في  سنة", "الله"]


def test_pages_with_two_blocks_of_columns():
    # A scan of two pages, each with an upper and a lower block, and the shadow between them.
    def page(left: int, name: str) -> list[tuple]:
        return [(left + 60 * (4 - n), top, left + 60 * (4 - n) + 40, top + 400, f"{name}{block}{n}")
                for block, top in (("上", 100), ("下", 530)) for n in range(5)]  # fmt: skip

    spread = [*page(0, "左"), *page(900, "右"), (700, 0, 740, 1000, "影")]
    names = [f"{p}{block}{n}" for p in "右左" for block in "上下" for n in range(5)]
    assert [w for w in ocr.arrange(spread, "usual").split() if w != "影"] == names
    # One page is read as one, and a few lines in two pieces are not blocks.
    assert ocr.arrange(page(0, "左"), "usual").split() == names[10:]
    columns = [(60 * n, 100, 60 * n + 40, 930, f"列{n}") for n in range(4, 10)]
    broken = [b for b in page(-180, "左") if b[0] >= 0]
    assert ocr.arrange([*columns, *broken], "usual").split()[-4:] == ["左上0", "左下0", "左上1", "左下1"]
    # Boxes that are wider than the space between them do not make blocks without end.
    assert ocr.blocks([(0, 10 * n, 90, 10 * n + 12, "短") for n in range(12)]) is not None


def test_lines_of_korean_papers():
    from bibctl.rapid import korean_or_usual

    korean, chinese = ("진()나라 조정", 0.87), ("十月二十九日，小流星如雨.", 0.98)
    assert korean_or_usual(korean, ("(晉)，", 0.91)) == korean
    assert korean_or_usual(("+.", 0.76), chinese) == chinese
    assert korean_or_usual(("the l6th century", 0.97), ("the 16th century", 1.0))[0] == "the 16th century"


def test_middle_pages_are_drawn_first():
    from bibctl.rapid import page_order

    assert page_order(3) == [0, 1, 2]
    assert page_order(100)[:5] == [30, 50, 60, 70, 0] and sorted(page_order(100)) == list(range(100))
    assert all(sorted(page_order(n)) == list(range(n)) for n in range(12))


def test_a_model_can_pick_the_best_characters():
    np = pytest.importorskip("numpy")
    onnxruntime = pytest.importorskip("onnxruntime")
    from bibctl.rapid import with_best

    # The smallest model there is: "y" is a copy of "x", which has three dimensions.
    def data(field, value):
        value = value.encode() if isinstance(value, str) else value
        return bytes([field << 3 | 2, len(value)]) + value

    shape = data(2, b"".join(data(1, data(2, n)) for n in "abc"))
    port = lambda name: data(1, name) + data(2, data(1, b"\x08\x01" + shape))  # noqa: E731
    graph = data(1, data(1, "x") + data(2, "y") + data(4, "Identity")) + data(2, "g")
    given = np.random.default_rng(0).random((2, 5, 7), np.float32)
    for version in (13, 18):
        raw = b"\x08\x08" + data(7, graph + data(11, port("x")) + data(12, port("y"))) + data(8, bytes([0x10, version]))
        model = with_best(raw, "y", axis_as_input=version == 18)
        session = onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])
        best, score = session.run(["best", "score"], {"x": given})
        assert (best == given.argmax(2)).all() and (score == given.max(2)).all()


def test_pages_of_several_files_are_read_together(tmp_path):
    pdfium = pytest.importorskip("pypdfium2")
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from bibctl import rapid

    sources = {}
    for name, pages in {"long": 21, "short": 1, "manuscript": 9, "blank": 2}.items():
        doc = pdfium.PdfDocument.new()
        for n in range(pages):
            doc.new_page(200 + 100 * n, 3000)  # the width tells the pages apart
        doc.save(tmp_path / f"{name}.pdf")
        sources[name] = str(tmp_path / f"{name}.pdf")
    (tmp_path / "damaged.pdf").write_bytes(b"%PDF-1.4 nothing")
    sources["damaged"] = str(tmp_path / "damaged.pdf")

    class Fake(rapid.Reader):
        def __init__(self):
            self.prepare = lambda picture: picture
            self.pages = type("Pages", (), {"run": staticmethod(lambda outputs, given: [given])})

        def lines(self, picture, found):
            return [(0, 0, 9, 9)], [np.zeros((48, picture.shape[1], 3), np.uint8)]

        def language(self, lines):
            return "usual"

        def recogniser(self, name):
            return type("R", (), {"read": staticmethod(lambda lines: [(str(p.shape[1]), 0.9) for p in lines])})

    out = dict(Fake().read(sources, workers=2))
    assert set(out) == set(sources) and isinstance(out["damaged"], Exception)
    widths = [int(t) for t in out["long"]]
    assert len(widths) == 21 and widths == sorted(widths) and widths[0] < widths[-1]
    assert [len(out[n]) for n in ("short", "manuscript", "blank")] == [1, 9, 2]

    reader = Fake()
    reader.language = lambda lines: None
    out = dict(reader.read(sources, workers=2))
    assert all(isinstance(result, Exception) for result in out.values()) and len(out) == 5
