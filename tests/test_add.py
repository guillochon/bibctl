import json

import pytest
from conftest import make_pdf

from bibctl import BibctlError
from bibctl.cli import main
from bibctl.library import Library

TITLE = "Quiet Pulsars in Loud Places"
GOOD = make_pdf(TITLE + "\n" + "body text of the paper " * 3 + "\n" + "more words here " * 6, "two")


@pytest.fixture
def pulsar(web):
    web.paper("2020ApJ...900....1B", TITLE, "{Bell}, J.", "2020", "10.5555/bell.1", "2001.00001")
    web.pdfs["https://arxiv.org/pdf/2001.00001"] = GOOD
    return web


def test_add_falls_back_to_arxiv_then_takes_the_journal_pdf(app, folder, pulsar):
    before = (folder / "library.bib").read_bytes()
    r = app.adder.add("https://doi.org/10.5555/BELL.1", groups=["Pulsars"])
    assert (r["added"], r["key"], r["pdf_source"]) == (True, "Bell:2020a", "arxiv")
    assert any("paywall" in n for n in r["notes"])
    e = app.lib.find("Bell:2020a").entry
    assert e.get("month") == "apr" and e.get("title") == "{" + TITLE + "}"
    assert app.groups()["Pulsars"] == ["Bell:2020a"]
    assert [x["key"] for x in app.search("quiet pulsars body", mode="keyword")["results"]] == ["Bell:2020a"]

    again = app.adder.add("arXiv:2001.00001")
    assert not again["added"] and again["existing"][0]["why"] == "same arxiv"

    journal = folder / "download.pdf"
    journal.write_bytes(make_pdf(TITLE + "\npublished version " * 9))
    r = app.adder.attach("Bell:2020a", str(journal))
    assert r["replaced"] and r["pdf_source"] == "user" and journal.exists()
    paper = app.lib.find("Bell:2020a")
    assert [p.name for p in app.lib.pdf_paths(paper)] == ["Bell2020a-01.pdf"]
    assert not (folder / "BibDesk" / "Bell2020a-00.pdf").exists()

    app.undo()
    assert (folder / "BibDesk" / "Bell2020a-00.pdf").exists()
    app.undo()
    assert (folder / "library.bib").read_bytes() == before
    assert not (folder / "BibDesk" / "Bell2020a-00.pdf").exists()


def test_previews_and_wrong_papers_are_refused(app, web):
    web.paper("2020ApJ...900....1B", TITLE, "{Bell}, J.", "2020", "10.5555/bell.1", "2001.00001", page_count=20)
    web.pdfs["https://journal.example/paper.pdf"] = GOOD  # 2 of 20 pages
    web.pdfs["https://arxiv.org/pdf/2001.00001"] = make_pdf("Something else entirely\n" * 12)
    r = app.adder.add("10.5555/bell.1")
    assert r["added"] and r["pdf"] is None
    assert "preview" in r["notes"][0] and "title is not on" in r["notes"][-1]


def test_add_a_local_pdf_by_its_own_doi(app, folder, pulsar):
    mine = folder / "mine.pdf"
    mine.write_bytes(make_pdf(TITLE + "\nhttps://doi.org/10.5555/bell.1\n" + "text of the paper " * 12))
    r = app.adder.add(str(mine))
    assert r["key"] == "Bell:2020a" and r["pdf_source"] == "user"
    other = folder / "other.pdf"
    other.write_bytes(make_pdf("no identifiers here"))
    with pytest.raises(BibctlError, match="no DOI or arXiv ID"):
        app.adder.add(str(other))


def test_attach_links_a_stray_file_in_place(app, folder):
    r = app.adder.attach("Twin:1999a#1", str(folder / "BibDesk" / "Stray1990a-00.pdf"))
    assert r["pdf"].endswith("Stray1990a-00.pdf") and not r["replaced"]
    assert app.lib.doctor()["unlinked_files"] == []


def test_without_a_token_crossref_is_used(app, web):
    app.adder._sources.token = ""
    with pytest.raises(BibctlError, match="no SciX token"):
        app.adder.add("10.5555/none")
    assert all("adsabs" not in c for c in web.calls)


def test_fixes(app, folder, web):
    before = (folder / "library.bib").read_bytes()
    web.paper("2011ApJ...700....1C", "Glowing in the Dark: a Radium Survey", "{Curie}, M.", "2011",
              "10.5555/curie", "1001.00001")  # fmt: skip
    plan = app.fixer.propose("doi")
    assert plan["fixes"][0]["set"] == {"doi": "10.1234/apple.1"}
    app.fixer.apply(plan["plan"])
    app.fixer.apply(app.fixer.propose("fields")["plan"])
    app.fixer.apply(app.fixer.propose("links")["plan"])
    app.fixer.apply(app.fixer.propose("published")["plan"])
    app.fixer.apply(app.fixer.propose("keys")["plan"])
    p = app.lib.find("Curie:2010a")
    assert (p.year, p.journal, p.files) == ("2011", "ApJ", [])
    assert app.lib.find("Twin:1999b").title == "The Second of Two Books"
    plan = app.fixer.propose("abstract", keys=["Curie:2010a"])
    app.lib.edit("Curie:2010a", {"note": "changed"})
    assert app.fixer.apply(plan["plan"])["skipped"][0]["why"].startswith("changed since")
    while any(o["status"] == "done" for o in app.history()):
        app.undo()
    assert (folder / "library.bib").read_bytes() == before


def test_a_wrong_identifier_does_not_pull_in_another_paper(app, web):
    web.paper("2011ApJ...700....1S", "Unrelated Work on Volcanoes", "{Smith}, J.", "2011", "10.5/c", "1001.00001")
    r = app.fixer.propose("abstract", keys=["Curie:2010a"])
    assert r["fixes"] == [] and r["no_fix_found"] == ["Curie:2010a"]


def test_published_versions(app, web):
    app.lib.edit("Curie:2010a", {"pages": "5--9", "eid": "arXiv:1001.00001"})
    web.paper("2011ApJ...700....5C", "Radium Glows", "{Curie}, M.", "2011", "10.5555/curie", "1001.00001")
    web.papers["2011ApJ...700....5C"]["bib"] = web.papers["2011ApJ...700....5C"]["bib"].replace(
        " year", " pages = {5},\n year")  # fmt: skip
    r = app.fixer.propose("published")
    change = r["fixes"][0]["set"]
    assert change["title"] == "{Radium Glows}" and "new title" in r["fixes"][0]["why"]
    assert "pages" not in change  # SciX has only the first page
    assert change["eid"] is None and change["jornal"] is None and change["journal"] == "\\apj"
    # The published version is already another entry.
    app.lib.edit("Newton:2001b", {"doi": "10.5555/CURIE"})
    r = app.fixer.propose("published")
    assert r["fixes"] == [] and r["already_in_library"][0]["same_paper"] == ["Newton:2001b"]


def test_old_arxiv_records_are_not_publications(app, web):
    web.paper("2010astro.ph..0001C", "Glowing in the Dark: a Radium Survey", "{Curie}, M.", "2010",
              arxiv="1001.00001", journal="arXiv e-prints")  # fmt: skip
    assert app.fixer.propose("published")["no_fix_found"] == ["Curie:2010a"]


def test_tex(app, folder):
    (folder / "sec").mkdir()
    (folder / "paper.tex").write_text(
        "\\citep[see][p.~2]{Newton:2001b, Newtn:2001b} % \\cite{Commented:1}\n\\input{sec/two}",
        encoding="utf-8")  # fmt: skip
    (folder / "sec" / "two.tex").write_text("\\citet*{Curie:2010a}\\nocite{*}", encoding="utf-8")
    r = app.check_tex(str(folder / "paper.tex"))
    assert (r["cited"], r["found"]) == (3, 2)
    assert r["missing"] == [{"key": "Newtn:2001b", "similar": ["Newton:2001b"]}]
    app.lib.note("Newton:2001b", "private thought")
    out = folder / "refs.bib"
    app.export(tex_path=str(folder / "paper.tex"), output=str(out))
    text = out.read_text(encoding="utf-8")
    assert "@string{myj" in text and "Curie:2010a" in text
    assert not any(w in text for w in ("private", "Bdsk", "Abstract", "Date-Added"))
    with pytest.raises(BibctlError, match="exists"):
        app.export(keys=["Curie:2010a"], output=str(out))
    with pytest.raises(BibctlError, match="library itself"):
        app.export(keys=["Curie:2010a"], output=str(folder / "library.bib"), overwrite=True)


def test_command_line(folder, capsys):
    bib = str(folder / "library.bib")
    assert main(["init", bib]) == 0
    assert main(["index", "--no-meaning", "--ocr", "off", "--workers", "1"]) == 0
    capsys.readouterr()
    assert main(["--json", "search", "zanzibar", "-m", "keyword"]) == 0
    assert json.loads(capsys.readouterr().out)["results"][0]["key"] == "Newton:2001b"
    for args in (["show", "Newton:2001b"], ["read", "Newton:2001b", "1"], ["doctor"], ["group"],
                 ["edit", "Curie:2010a", "volume=3"], ["note", "Curie:2010a", "hi"], ["history"], ["undo"],
                 ["rm", "Curie:2010a", "-y"], ["export", "Newton:2001b"], ["search", "apples"]):  # fmt: skip
        assert main(args) == 0, args
    assert "Falling" in capsys.readouterr().out
    assert main(["show", "Nobody:1"]) == 1
    assert "no entry" in capsys.readouterr().err


def test_mcp_server(app):
    import anyio
    from mcp import Client

    from bibctl.server import build

    async def go():
        async with Client(build(app)) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            assert tools["search"].annotations.read_only_hint
            assert tools["delete_entry"].annotations.destructive_hint
            r = await c.call_tool("get_entry", {"key": "Newton:2001b"})
            assert "Falling Apples" in r.content[0].text
            r = await c.call_tool("edit_entry", {"key": "Newton:2001b", "fields": {"month": None, "volume": "9"}})
            assert not r.is_error
            parts = dict.fromkeys(["question", "method", "findings", "caveats", "useful_for"], "Pears.")
            r = await c.call_tool("set_summary", {"key": "Newton:2001b", "based_on": "pdf", **parts})
            assert not r.is_error
            for name in ("get_summary", "get_citations"):
                r = await c.call_tool(name, {"key": "Newton:2001b"})
                assert not r.is_error and "Newton:2001b" in r.content[0].text
            r = await c.call_tool("get_entry", {"key": "Nope"})
            assert r.is_error and "no entry" in r.content[0].text

    anyio.run(go)
    assert Library(app.cfg).find("Newton:2001b").entry.get("volume") == "9"
