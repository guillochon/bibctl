import pytest

from bibctl import BibctlError
from bibctl.cli import main

PARTS = {
    "question": "Do apples   follow\nthe tides? Method: not a heading here",
    "method": "Watching {\\it many} trees, 50% of them pippins.",
    "findings": "The zorblax effect is real (p. 2).",
    "caveats": "One orchard (p. 1).",
    "useful_for": "Orchard design.",
}


def test_summary_round_trip(app, folder):
    before = (folder / "library.bib").read_bytes()
    r = app.summaries.set_summary("Newton:2001b", PARTS, "pdf", written_by="Some Model 5")
    got = app.summaries.get("Newton:2001b")
    assert got["summary"] == r["summary"] and list(got["summary"]) == list(PARTS)
    assert got["summary"]["question"] == "Do apples follow the tides? Method: not a heading here"
    assert got["summary_source"].startswith("Some Model 5, from the PDF")
    assert got["abstract"].startswith("We study") and got["abstract_source"] is None
    assert app.show("Newton:2001b")[0]["summary"]["caveats"] == "One orchard (p. 1)."
    assert app.search("zorblax", mode="keyword")["results"][0]["key"] == "Newton:2001b"
    assert "zorblax" not in app.export(keys=["Newton:2001b"])["bibtex"]
    with pytest.raises(BibctlError, match="already has a summary"):
        app.summaries.set_summary("Newton:2001b", PARTS, "pdf")
    app.summaries.set_summary("Newton:2001b", PARTS, "abstract", replace=True)
    assert "abstract only" in app.summaries.get("Newton:2001b")["summary_source"]
    app.undo()
    app.undo()
    assert (folder / "library.bib").read_bytes() == before


def test_bad_summaries_change_nothing(app, folder):
    before = (folder / "library.bib").read_bytes()
    with pytest.raises(BibctlError, match="needs text for caveats"):
        app.summaries.set_summary("Newton:2001b", {**PARTS, "caveats": " "}, "pdf")
    with pytest.raises(BibctlError, match="unbalanced"):
        app.summaries.set_summary("Newton:2001b", {**PARTS, "caveats": "a } b"}, "pdf")
    with pytest.raises(BibctlError, match="too long"):
        app.summaries.set_summary("Newton:2001b", {**PARTS, "method": "x" * 7000}, "pdf")
    with pytest.raises(BibctlError, match="entries use the key"):
        app.summaries.set_summary("Twin:1999a", PARTS, "pdf")
    assert (folder / "library.bib").read_bytes() == before


def test_abstracts(app):
    text = "We survey radium and find that it glows in the dark for a long time."
    assert app.summaries.set_abstract("Curie:2010a", text, "valency")["source"] == "Valency"
    assert app.lib.find("Curie:2010a").abstract == text
    with pytest.raises(BibctlError, match="already has an abstract"):
        app.summaries.set_abstract("Curie:2010a", text, "pdf")
    assert app.search("radium glows", mode="keyword")["results"][0]["key"] == "Curie:2010a"
    out = app.export(keys=["Curie:2010a"])["bibtex"].lower()
    assert "abstract" not in out and "valency" not in out


def test_missing_lists_the_most_cited_first(app, web):
    web.paper("2001JTst....1....1N", "Falling Apples and Other Tides", "{Newton}, I.", "2001",
              "10.1234/apple.1", refs=["2010arXiv100100001C"])  # fmt: skip
    web.paper("2010arXiv100100001C", "Glowing in the Dark: a Radium Survey", "{Curie}, M.", "2010",
              arxiv="1001.00001")  # fmt: skip
    app.citations.update()
    r = app.summaries.missing("abstract")
    assert r["total"] == 3 and r["papers"][0]["key"] == "Curie:2010a"
    assert r["papers"][0]["ids"]["arxiv"] == "1001.00001" and r["papers"][0]["cited_by_count"] == 1
    assert app.summaries.missing("summary", group="Tides & Co")["total"] == 1


def test_commands(app, capsys):
    app.summaries.set_summary("Newton:2001b", PARTS, "pdf")
    base = ["--bib", str(app.cfg.bib)]
    for args in (["summary", "Newton:2001b"], ["summary", "--missing", "abstract"],
                 ["cites", "Newton:2001b"], ["graph"], ["graph", "Newton:2001b", "--neighbours"]):  # fmt: skip
        assert main([*base, *args]) == 0, args
    assert "zorblax" in capsys.readouterr().out
    assert main([*base, "summary"]) == 1
