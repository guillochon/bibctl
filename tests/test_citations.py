import pytest

from bibctl import BibctlError


def newton(web, refs=(), **kw):
    web.paper("2001JTst....1....1N", "Falling Apples and Other Tides", "{Newton}, I.", "2001",
              "10.1234/apple.1", refs=refs, **kw)  # fmt: skip


def curie(web, refs=(), title="Glowing in the Dark: a Radium Survey", author="{Curie}, M."):
    web.paper("2010arXiv100100001C", title, author, "2010", arxiv="1001.00001", refs=refs)


def test_links_between_papers(app, web, folder):
    newton(web, ["1687pnpm.book.....N"])
    curie(web, ["2001JTst....1....1N", "1900ApJ....11....1X"])
    before = (folder / "library.bib").read_bytes()
    r = app.citations.update()
    assert r["links"] == 1 and r["with_reference_list"] == 2 and r["not_fetched_yet"] == 0
    c = app.citations.of("Curie:2010a")
    assert c["cites_count"] == 1 and c["cited_by_count"] == 0
    assert [x["key"] for x in c["cites"]] == ["Newton:2001b"] and c["reference_list_length"] == 2
    assert app.show("Newton:2001b")[0]["cited_by"] == ["Curie:2010a"]
    assert app.show("Newton:2001b")[0]["cites"] == []
    assert app.show("Twin:1999a#2")[0]["cites"] is None  # unknown, not none
    assert "unknown" in app.citations.of("Twin:1999a")["note"]
    assert (folder / "library.bib").read_bytes() == before
    n = len(web.calls)
    assert app.citations.update()["fetched"] == 0 and len(web.calls) == n


def test_a_new_paper_is_linked_both_ways(app, web):
    newton(web, ["2020ApJ...900....1H"])
    app.citations.update()
    web.paper("2020ApJ...900....1H", "Harmonic Pippins", "{Hooke}, R.", "2020", "10.5555/hooke",
              refs=["2001JTst....1....1N"])  # fmt: skip
    r = app.add("10.5555/hooke", fetch=False)
    assert r["cites"] == ["Newton:2001b"] and r["cited_by"] == ["Newton:2001b"] and r["has_abstract"]


def test_crossref_fills_in_and_identifiers_are_checked(app, web):
    # SciX has the paper without references, and the arXiv ID belongs to something else.
    newton(web)
    curie(web, ["2001JTst....1....1N"], "Volcanoes of the Deep Sea", "{Smith}, J.")
    app.lib.edit("Curie:2010a", {"doi": "10.7777/radium"})
    web.crossref["10.1234/apple.1"] = ["10.7777/RADIUM"]
    app.citations.update()
    assert app.citations.links()[0] == {"Newton:2001b": ["Curie:2010a"]}


def test_links_survive_a_new_key_and_new_identifiers(app, web):
    newton(web)
    curie(web, ["2001JTst....1....1N"])
    app.citations.update()
    app.lib.edit("Curie:2010a", {"doi": "10.8888/published"})
    assert app.citations.links()[0] == {"Curie:2010a": ["Newton:2001b"]}
    assert app.citations.update()["links"] == 1


def test_graph(app, web):
    newton(web)
    curie(web, ["2001JTst....1....1N"])
    app.citations.update()
    g = app.citations.graph()
    assert g["links"] == 1 and g["most_cited"][0]["key"] == "Newton:2001b" and "cites" not in g
    assert g["unlinked_papers"] == 2
    assert app.citations.graph(group="tides & co")["links"] == 0
    g = app.citations.graph(["Newton:2001b"], neighbours=True)
    assert g["cites"] == {"Curie:2010a": ["Newton:2001b"]}
    with pytest.raises(BibctlError, match="no papers in a group"):
        app.citations.graph(group="nope")
