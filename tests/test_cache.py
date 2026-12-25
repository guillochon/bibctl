from dataclasses import asdict

import pytest

from bibctl import cache, semantic
from bibctl.app import App
from bibctl.bibfile import Document


def view(app):
    """Everything about every paper, with entries compared by their source and parsed fields."""
    return {
        u: {
            **asdict(p),
            "entry": (p.entry.raw, p.entry.type, p.entry.key, p.entry.fields, p.entry._by_name),
        }
        for u, p in app.lib.papers().items()
    }


@pytest.fixture
def parses(monkeypatch):
    """Counts how often a whole library is parsed."""
    calls = []
    real = Document.parse.__func__

    def parse(cls, text, encoding="utf-8"):
        calls.append(len(text))
        return real(cls, text, encoding)

    monkeypatch.setattr(Document, "parse", classmethod(parse))
    return calls


def again(folder):
    return App(str(folder / "library.bib"))


def test_a_new_process_gets_the_same_library_without_parsing(app, folder, parses):
    fresh = view(app)
    assert len(parses) == 1 and app.lib._cache.is_file()
    second = again(folder)
    assert view(second) == fresh and len(parses) == 1
    papers = second.lib.papers()
    assert all(
        a is b.entry
        for a, b in zip(second.lib.store.read()[0].entries(), papers.values(), strict=True)
    )
    assert second.lib.store.read()[0].to_bytes() == (folder / "library.bib").read_bytes()


def test_the_cache_follows_changes(app, folder, parses):
    app.lib.papers()
    app.lib.edit("Newton:2001b", {"title": "Rising Pears"})
    app.lib.group("New", add=["Curie:2010a"])
    path = folder / "library.bib"
    path.write_bytes(path.read_bytes().replace(b"Journal of Tests", b"Journal of Trials"))
    changed = again(folder)
    assert changed.lib.find("Newton:2001b").title == "Rising Pears"
    assert changed.lib.find("Newton:2001b").journal == "Journal of Trials"
    assert changed.lib.find("Curie:2010a").groups == ["New"]
    got, count = view(changed), len(parses)
    assert view(again(folder)) == got and len(parses) == count  # it was saved again
    changed.lib._cache.unlink()
    assert view(again(folder)) == got  # and is what a full conversion gives


def test_a_bad_or_outdated_cache_is_ignored(app, folder, parses, monkeypatch):
    fresh, path = view(app), app.lib._cache
    good = path.read_bytes()
    for bad in (b"", b"junk", good[: len(good) // 2]):
        path.write_bytes(bad)
        assert view(again(folder)) == fresh
        assert path.read_bytes() == good
    count = len(parses)
    monkeypatch.setattr(cache, "__version__", "0.0.0")
    assert view(again(folder)) == fresh and len(parses) == count + 1


def test_edits_after_a_cached_start(app, folder):
    before = (folder / "library.bib").read_bytes()
    app.lib.papers()
    second = again(folder)
    second.lib.papers()
    second.lib.edit("Newton:2001b", {"volume": "3"})
    assert second.lib.find("Newton:2001b").entry.get("volume") == "3"
    second.undo()
    assert (folder / "library.bib").read_bytes() == before


def test_downloaded_model_files(tmp_path, monkeypatch):
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert semantic.downloaded("a/b", ("x.json",)) is None
    repo = tmp_path / "hub" / "models--a--b"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("abc")
    (repo / "snapshots" / "abc" / "sub").mkdir(parents=True)
    path = repo / "snapshots" / "abc" / "sub" / "x.json"
    path.write_text("{}")
    assert semantic.downloaded("a/b", ("sub/x.json",)) == [path]
    assert semantic.downloaded("a/b", ("sub/x.json", "y")) is None
