import threading

import pytest

from bibctl import BibctlError
from bibctl.store import Store


def data(folder):
    return (folder / "library.bib").read_bytes()


def test_doctor(app):
    r = app.lib.doctor()
    assert r["repeated_keys"][0]["key"] == "Twin:1999a"
    assert r["broken_links"] == [{"key": "Curie:2010a", "link": "../.Trash/Curie2010a-00.pdf"}]
    assert r["unlinked_files"] == ["Stray1990a-00.pdf"]
    assert r["misspelled_fields"][0]["meant"] == "journal"
    assert r["uneven_braces"] == []
    assert app.lib.find("newton:2001b").journal == "Journal of Tests"
    assert app.lib.find("Newton:2001b").groups == ["Tides & Co"]
    with pytest.raises(BibctlError, match="Did you mean Newton:2001b"):
        app.lib.find("newton2001")


def test_edits_and_undo_restore_every_byte(app, folder):
    before = data(folder)
    app.lib.edit("Newton:2001b", {"volume": "3", "month": None})
    app.lib.note("Newton:2001b", "Key {result}: apples fall")
    app.lib.note("Newton:2001b", "Second")
    app.lib.group("New", add=["Curie:2010a"])
    p = app.lib.find("Newton:2001b")
    assert "Key {result}: apples fall\n\n[" in p.entry.raw
    assert app.groups()["New"] == ["Curie:2010a"]
    # Everything outside the edited entry and the groups is untouched.
    assert before.split(b"@article{Curie")[1].split(b"@comment")[0] in data(folder)
    for _ in range(4):
        app.undo()
    assert data(folder) == before
    with pytest.raises(BibctlError, match="nothing to undo"):
        app.undo()


def test_undo_after_an_outside_edit(app, folder):
    app.lib.edit("Newton:2001b", {"volume": "3"})
    changed = data(folder).replace(b"Radium Survey", b"Radium Study")
    (folder / "library.bib").write_bytes(changed)
    app.undo()
    assert b"Radium Study" in data(folder) and b"Volume" not in data(folder)


def test_undo_refuses_when_the_entry_changed_since(app):
    app.lib.edit("Newton:2001b", {"volume": "3"})
    first = app.history()[0]["id"]
    app.lib.edit("Newton:2001b", {"volume": "4"})
    with pytest.raises(BibctlError, match="edited again"):
        app.undo(first)
    assert app.lib.find("Newton:2001b").entry.get("volume") == "4"


def test_repeated_keys_must_be_told_apart(app):
    with pytest.raises(BibctlError, match="2 entries use the key"):
        app.lib.edit("Twin:1999a", {"note": "x"})
    app.lib.edit("Twin:1999a#2", {"note": "x"})
    assert [e["other_fields"].get("note") for e in app.show("Twin:1999a")] == [None, "x"]


def test_delete_needs_a_token_and_can_be_undone(app, folder):
    before = data(folder)
    pdf = folder / "BibDesk" / "Newton2001b-00.pdf"
    plan = app.lib.delete("Newton:2001b")
    assert not plan["deleted"] and plan["would_delete"]["pdfs"] == [str(pdf)]
    assert not app.lib.delete("Newton:2001b", "wrong")["deleted"] and data(folder) == before
    assert app.lib.delete("Newton:2001b", plan["confirm_token"])["deleted"]
    assert not pdf.exists() and "Newton:2001b" not in app.lib.papers()
    assert app.groups() == {}
    app.undo()
    assert data(folder) == before and pdf.exists()


def test_delete_of_a_repeated_key_removes_only_that_one(app):
    with pytest.raises(BibctlError, match="Say which one"):
        app.lib.delete("Twin:1999a")
    token = app.lib.delete("Twin:1999a#2")["confirm_token"]
    app.lib.delete("Twin:1999a#2", token)
    assert app.lib.find("Twin:1999a").title == "The First of Two Books"
    assert "Twin:1999a#2" not in app.lib.papers()


def test_a_failed_write_changes_nothing(app, folder, monkeypatch):
    before = data(folder)

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(Store, "_write", fail)
    token = app.lib.delete("Newton:2001b")["confirm_token"]
    with pytest.raises(OSError):
        app.lib.delete("Newton:2001b", token)
    assert data(folder) == before
    assert (folder / "BibDesk" / "Newton2001b-00.pdf").exists()
    assert app.history()[0]["status"] == "failed"


def test_a_change_during_an_edit_is_not_overwritten(app, folder):
    with pytest.raises(BibctlError, match="changed on disk"):
        with app.lib.store.transaction("test") as tx:
            tx.doc.entries()[0].set("note", "mine")
            (folder / "library.bib").write_bytes(data(folder) + b"% theirs\n")
    assert data(folder).endswith(b"% theirs\n") and b"mine" not in data(folder)


def test_a_crash_midway_is_repaired(app, folder):
    before = data(folder)
    token = app.lib.delete("Newton:2001b")["confirm_token"]
    app.lib.delete("Newton:2001b", token)
    # As if the process died after moving the PDF but before writing the library.
    op = next(app.lib.store.operations())
    app.lib.store._journal({**op, "status": "pending"})
    (folder / "library.bib").write_bytes(before)
    app.lib.edit("Curie:2010a", {"note": "next edit"})
    assert (folder / "BibDesk" / "Newton2001b-00.pdf").exists()
    assert app.history()[1]["status"] == "failed"


def test_simultaneous_edits_all_land(folder):
    from bibctl.app import App

    def work(n):
        App(str(folder / "library.bib")).lib.edit("Curie:2010a", {f"field{n}": "x"})

    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    names = App(str(folder / "library.bib")).lib.find("Curie:2010a").entry.names()
    assert {f"field{n}" for n in range(6)} <= set(names)


def test_works_offline_from_the_last_copy(app, folder):
    app.lib.papers()
    (folder / "library.bib").rename(folder / "away.bib")
    from bibctl.app import App

    again = App(str(folder / "library.bib"))
    assert again.lib.find("Newton:2001b").year == "2001"
    with pytest.raises(BibctlError, match="can't change the library"):
        again.lib.edit("Newton:2001b", {"note": "x"})


def test_new_keys_follow_the_style(app):
    doc, _ = app.lib.store.read()
    assert app.lib.new_key(doc, "{Newton}, I.", "2001") == "Newton:2001c"
    assert app.lib.new_key(doc, "{Stray}, X.", "1990") == "Stray:1990b"  # a file has that name
    assert app.lib.new_key(doc, r"{van den H{\o}{\ss}}, X.", "2020") == "van-den-Hoss:2020a"
    assert app.lib.new_key(doc, "{O'Neill}, X.", "2020") == "ONeill:2020a"


def test_papers_follow_edits(app):
    first = app.lib.papers()["Newton:2001b"]
    app.lib.edit("Curie:2010a", {"title": "Radium Again"})
    app.lib.group("Tides & Co", [], ["Newton:2001b"], False)
    papers = app.lib.papers()
    assert papers["Curie:2010a"].title == "Radium Again"
    assert papers["Newton:2001b"].title == first.title and papers["Newton:2001b"].groups == []
