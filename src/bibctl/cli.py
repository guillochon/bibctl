"""The bibctl command."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import BibctlError, __version__, config
from .connect import AGENTS
from .fixes import KINDS
from .ocr import ENGINES


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bibctl", description="Manage a .bib library and its PDFs.")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--bib", help="use this library instead of the configured one")
    p.add_argument("--json", action="store_true", help="print results as JSON")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    def cmd(name: str, help: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=help, description=help)

    c = cmd("init", "Choose the library to use")
    c.add_argument("bib_file")
    c.add_argument("--pdf-dir", help="folder of PDFs (default: BibDesk, beside the .bib file)")
    c.add_argument("--model", help="embedding model for search by meaning")
    c.add_argument("--ocr", choices=["auto", "off", *ENGINES], default="auto", help="how to read scans")
    c = cmd("search", "Search records and PDF text")
    c.add_argument("query", nargs="*")
    c.add_argument("-a", "--author")
    c.add_argument("--from", dest="year_from", type=int, metavar="YEAR")
    c.add_argument("--to", dest="year_to", type=int, metavar="YEAR")
    c.add_argument("-j", "--journal")
    c.add_argument("-g", "--group")
    c.add_argument("--has-pdf", action=argparse.BooleanOptionalAction)
    c.add_argument("-n", "--limit", type=int, default=10)
    c.add_argument("-m", "--mode", choices=["auto", "keyword", "meaning"], default="auto")
    cmd("show", "Show an entry").add_argument("key")
    c = cmd("read", "Print the text of a paper's PDF")
    c.add_argument("key")
    c.add_argument("pages", nargs="?", help="e.g. 1-3,7")
    c.add_argument("--file", type=int, default=1)
    c = cmd("summary", "Show a paper's abstract and structured summary, or list papers without one")
    c.add_argument("key", nargs="?")
    c.add_argument("--missing", choices=["abstract", "summary"])
    c.add_argument("-g", "--group")
    c.add_argument("-n", "--limit", type=int, default=20)
    c = cmd("cites", "Show what a paper cites in the library, and what cites it")
    c.add_argument("key")
    c.add_argument("-n", "--limit", type=int, default=1000)
    c = cmd("graph", "Show how papers in the library cite each other")
    c.add_argument("keys", nargs="*")
    c.add_argument("-g", "--group")
    c.add_argument("--neighbours", action="store_true", help="include papers linked to the given ones")
    c.add_argument("-n", "--limit", type=int, default=20)
    c.add_argument("--update", action="store_true", help="first fetch missing reference lists")
    c.add_argument("--refresh", action="store_true", help="first fetch all reference lists again")
    c = cmd("open", "Open a paper's PDF")
    c.add_argument("key")
    c.add_argument("--file", type=int, default=1)
    c = cmd("add", "Add a paper from a DOI, arXiv ID, bibcode, URL or PDF")
    c.add_argument("identifier")
    c.add_argument("--pdf", help="file this PDF instead of downloading one")
    c.add_argument("--no-pdf", action="store_true", help="don't look for a PDF")
    c.add_argument("-g", "--group", action="append", default=[])
    c.add_argument("--allow-duplicate", action="store_true")
    c = cmd("attach", "File a PDF on an entry, or download one if no PDF is given")
    c.add_argument("key")
    c.add_argument("pdf", nargs="?")
    c.add_argument("--replace", action=argparse.BooleanOptionalAction)
    c = cmd("edit", "Set fields: name=value, or name= to remove")
    c.add_argument("key")
    c.add_argument("fields", nargs="+", metavar="NAME=VALUE")
    c = cmd("note", "Add a note to a paper")
    c.add_argument("key")
    c.add_argument("text", nargs="+")
    c = cmd("group", "List groups, or change one")
    c.add_argument("name", nargs="?")
    c.add_argument("--add", nargs="+", default=[], metavar="KEY")
    c.add_argument("--remove", nargs="+", default=[], metavar="KEY")
    c.add_argument("--delete", action="store_true", help="delete the group, not its papers")
    c = cmd("rm", "Delete an entry; its PDFs go to the trash")
    c.add_argument("key")
    c.add_argument("-y", "--yes", action="store_true", help="don't ask")
    c = cmd("export", "Write a clean .bib for a manuscript")
    c.add_argument("keys", nargs="*")
    c.add_argument("--tex", help="include everything this .tex file cites")
    c.add_argument("-o", "--output")
    c.add_argument("--overwrite", action="store_true")
    cmd("check-tex", "Check a .tex file's citations").add_argument("tex")
    cmd("doctor", "Report problems in the library").add_argument("section", nargs="?")
    c = cmd("fix", "Propose and apply a batch of fixes")
    c.add_argument("kind", choices=KINDS, help="; ".join(f"{k}: {v}" for k, v in KINDS.items()))
    c.add_argument("keys", nargs="*")
    c.add_argument("-n", "--limit", type=int, default=20)
    c.add_argument("-y", "--yes", action="store_true", help="apply all without asking")
    c = cmd("history", "List recent changes")
    c.add_argument("-n", "--limit", type=int, default=20)
    cmd("undo", "Reverse the last change, or a given one").add_argument("id", nargs="?")
    c = cmd("index", "Bring the search index up to date")
    c.add_argument("--status", action="store_true", help="only report")
    c.add_argument("--no-meaning", action="store_true", help="skip search by meaning")
    c.add_argument("--ocr", choices=["auto", "off", *ENGINES], help="how to read scans (default: the setting)")
    c.add_argument("--redo-ocr", action="store_true", help="read scans again if another engine did them")
    c.add_argument("--force-ocr", nargs="+", metavar="KEY", default=[],
                   help="read all PDFs of these papers with OCR, even if they hold text")  # fmt: skip
    c.add_argument("--workers", type=int, default=4)
    c = cmd("tune", "Fine-tune the model for search by meaning on this library")
    c.add_argument("--start", metavar="MODEL", help="the model to start from (default: snowflake-arctic-embed-m-v1.5)")
    c.add_argument("--epochs", type=int, help="passes over the training papers")
    c.add_argument("--use", metavar="MODEL", help="only switch to this model, tuned or published")
    c.add_argument("--list", action="store_true", help="only list the tuned models")
    c.add_argument("-y", "--yes", action="store_true", help="switch to the new model without asking")
    c = cmd("connect", "Set bibctl up in coding agents, or list those it can")
    c.add_argument("agents", nargs="*", metavar="AGENT", help=", ".join(AGENTS))
    c.add_argument("--no-skill", action="store_true", help="add only the MCP server")
    c.add_argument("--skill", metavar="FOLDER", help="only copy the skill, into this skills folder")
    cmd("mcp", "Run the MCP server on stdin and stdout")
    return p


def _plain(value, indent: int = 0) -> str:
    """Readable text for any result."""
    pad = "  " * indent
    if isinstance(value, dict):
        lines = []
        for k, v in value.items():
            if v in (None, "", [], {}):
                continue
            nested = isinstance(v, dict) or (isinstance(v, list) and any(isinstance(x, dict) for x in v))
            text = "\n" + _plain(v, indent + 1) if nested else " " + _plain(v)
            lines.append(f"{pad}{k}:{text}")
        return "\n".join(lines)
    if isinstance(value, list):
        if any(isinstance(x, dict) for x in value):
            return "\n\n".join(_plain(x, indent) for x in value)
        return ", ".join(str(x) for x in value)
    return str(value)


def _search_text(r: dict) -> str:
    lines = [f"{r['total']} found, showing {len(r['results'])}"]
    if r.get("note"):
        lines.append(f"({r['note']})")
    for x in r["results"]:
        lines.append(f"\n{x['key']}  {x['title']}\n    {x['authors']} {x['year']}, {x['journal']}")
        for m in x.get("matches", []):
            where = f"p. {m['page']}" if m.get("page") else m["in"]
            if m["text"]:
                lines.append(f"    [{where}] {m['text'].replace('**', '')}")
    return "\n".join(lines)


def _ask(question: str) -> str:
    try:
        return input(question).strip().lower()
    except EOFError:
        return ""


def _index(app, a) -> dict:
    if a.status:
        return app.index.status(names=True)
    from .index import lower_priority

    lower_priority()

    def show(done: int, total: int, name: str = "") -> None:
        if sys.stderr.isatty() or done == total or done % 200 == 0:
            end = "\r" if sys.stderr.isatty() and done < total else "\n"
            print(f"{done}/{total} {name:<40.40}", end=end, file=sys.stderr, flush=True)

    out = app.index.update(show, a.workers, a.ocr or app.cfg.ocr, a.redo_ocr, a.force_ocr)
    if not a.no_meaning and app.semantic.installed():
        print("Preparing search by meaning...", file=sys.stderr)
        app.semantic.update(lambda d, t: show(d, t, "passages"))
        out = {**out, **app.index.status()}
    return out


def _tune(app, a) -> dict | list:
    from .index import lower_priority
    from .tune import EPOCHS, Tuner

    tuner = Tuner(app.semantic, app.cfg)
    if a.list:
        return tuner.tuned()
    say = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731

    def show(done: int, total: int) -> None:
        if done == total or done % 50 == 0:
            say(f"{done}/{total} steps")

    def switch(name: str) -> str:
        name = tuner.use(name)
        lower_priority()
        say("Preparing search by meaning with this model...")
        tuner.semantic.update(lambda d, t: say(f"{d}/{t} passages"))
        return name

    if a.use:
        return {"model": switch(a.use)}
    out = tuner.run(a.start, a.epochs or EPOCHS, show, say)
    if not out["better"]:
        return {**out, "kept": "the model in use, because the new one is not clearly better"}
    print(_plain(out))
    if a.yes or _ask("\nSwitch to the new model? All passages are then embedded again. [y/N] ") in ("y", "yes"):
        return {"now_using": switch(Path(out["model"]).name)}
    return {"to_switch_later": f"bibctl tune --use {Path(out['model']).name}"}


def _progress(done: int, total: int) -> None:
    print(f"{done}/{total} reference lists", file=sys.stderr, flush=True)


def _fix(app, a) -> dict:
    plan = app.fixer.propose(a.kind, a.limit, a.keys)
    if not plan["fixes"]:
        return plan
    accept = None
    if not a.yes:
        print(_plain(plan))
        answer = _ask("\nApply? [a]ll, numbers such as 1,3, or Enter for none: ")
        if not answer:
            return {"applied": 0}
        if answer not in ("a", "all", "y", "yes"):
            try:
                accept = [int(x) for x in answer.replace(",", " ").split()]
            except ValueError as e:
                raise BibctlError("nothing applied: expected 'a' or numbers") from e
    return app.fixer.apply(plan["plan"], accept)


def _open(path: Path) -> None:
    if not path.is_file():
        raise BibctlError(f"not found: {path}")
    if os.name == "nt":
        os.startfile(path)
    else:
        subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(path)], check=False)


def run(a: argparse.Namespace):
    if a.cmd == "init":
        bib = Path(a.bib_file).expanduser().absolute()
        if not bib.is_file():
            raise BibctlError(f"no such file: {bib}")
        pdfs = Path(a.pdf_dir).expanduser().absolute() if a.pdf_dir else bib.parent / "BibDesk"
        if not pdfs.is_dir():
            raise BibctlError(f"no such folder: {pdfs}; give it with --pdf-dir")
        cfg = config.Config(bib, pdfs, a.model or config.DEFAULT_MODEL, a.ocr)
        return {"config": str(config.save(cfg)), "bib": str(bib), "pdf_dir": str(pdfs)}
    if a.cmd == "connect":
        from . import connect

        if a.skill:
            return {"skill": connect.install_skill(Path(a.skill).expanduser())}
        if unknown := [n for n in a.agents if n not in AGENTS]:
            raise BibctlError(f"unknown agent {unknown[0]!r}; there are {', '.join(AGENTS)}")
        return connect.connect(a.agents, not a.no_skill) if a.agents else connect.available()
    if a.cmd == "mcp":
        from .server import main as serve

        if a.bib:
            os.environ["BIBCTL_BIB"] = a.bib
        return serve()

    from .app import App

    app = App(a.bib)
    match a.cmd:
        case "search":
            return app.search(" ".join(a.query), a.limit, a.mode, author=a.author,
                              year_from=a.year_from, year_to=a.year_to, journal=a.journal,
                              group=a.group, has_pdf=a.has_pdf)  # fmt: skip
        case "show":
            return app.show(a.key)
        case "read":
            return app.index.read(a.key, a.pages, a.file, max_chars=10**9)
        case "summary":
            if a.missing:
                return app.summaries.missing(a.missing, [a.key] if a.key else [], a.group, a.limit)
            if not a.key:
                raise BibctlError("give a key, or --missing abstract or --missing summary")
            return app.summaries.get(a.key)
        case "cites":
            return app.citations.of(a.key, a.limit)
        case "graph":
            if a.update or a.refresh:
                app.citations.update(a.keys, a.refresh, _progress)
            return app.citations.graph(a.keys, a.group, a.neighbours, a.limit)
        case "open":
            paths = app.lib.pdf_paths(app.lib.find(a.key))
            if not 1 <= a.file <= len(paths):
                raise BibctlError(f"{a.key} has {len(paths)} file(s)")
            return _open(paths[a.file - 1])
        case "add":
            return app.add(a.identifier, a.pdf, a.group, not a.no_pdf, a.allow_duplicate)
        case "attach":
            return app.adder.attach(a.key, a.pdf, a.replace)
        case "edit":
            pairs = [f.partition("=") for f in a.fields]
            if bad := [n for n, eq, _ in pairs if not eq]:
                raise BibctlError(f"expected NAME=VALUE, got {bad[0]!r}")
            return app.lib.edit(a.key, {n.strip(): v or None for n, _, v in pairs})
        case "note":
            return app.lib.note(a.key, " ".join(a.text))
        case "group":
            if not a.name:
                return app.groups()
            if a.add or a.remove or a.delete:
                return app.lib.group(a.name, a.add, a.remove, a.delete)
            return app.search(group=a.name, limit=100)
        case "rm":
            plan = app.lib.delete(a.key)
            if not a.yes:
                print(_plain(plan["would_delete"]))
                if _ask("\nDelete this entry? [y/N] ") not in ("y", "yes"):
                    return {"deleted": False}
            return app.lib.delete(a.key, plan["confirm_token"])
        case "export":
            return app.export(keys=a.keys, tex_path=a.tex, output=a.output, overwrite=a.overwrite)
        case "check-tex":
            return app.check_tex(a.tex)
        case "doctor":
            return app.doctor(a.section)
        case "fix":
            return _fix(app, a)
        case "history":
            return app.history(a.limit)
        case "undo":
            return app.undo(a.id)
        case "index":
            return _index(app, a)
        case "tune":
            return _tune(app, a)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    a = _parser().parse_args(argv)
    try:
        result = run(a)
    except BibctlError as e:
        print(f"bibctl: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    if result is None:
        return 0
    if a.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    elif a.cmd == "search" or (isinstance(result, dict) and "results" in result):
        print(_search_text(result))
    elif a.cmd == "read":
        print("\n\n".join(f"--- page {p['page']} ---\n{p['text']}" for p in result["pages"]))
        if result.get("warning"):
            print(f"bibctl: {result['warning']}\n{result['file']}", file=sys.stderr)
    elif a.cmd == "export" and "bibtex" in result:
        print(result["bibtex"], end="")
        if result["missing"]:
            print(f"bibctl: not in the library: {', '.join(result['missing'])}", file=sys.stderr)
    elif a.cmd == "history":
        print("\n".join(f"{o['id']}  {o['time']}  {o['status']:<7} {o['name']}: {o['detail']}" for o in result))
    else:
        print(_plain(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
