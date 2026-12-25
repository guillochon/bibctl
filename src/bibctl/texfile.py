"""Manuscripts: which keys a .tex file cites, and .bib subsets for it."""

from __future__ import annotations

import difflib
import re
from pathlib import Path

from . import BibctlError
from .bibfile import Document, Entry
from .library import Library

_CITE = re.compile(r"\\(?:no)?[A-Za-z]*cite[A-Za-z]*\*?\s*(?:\[[^\]]*\]\s*){0,2}\{([^{}]*)\}")
_INPUT = re.compile(r"\\(?:input|include|subfile)\s*\{([^{}]+)\}")
#: Private or bulky fields that a manuscript's .bib does not need.
_DROP = re.compile(r"(bdsk-.*|abstract(-source)?|summary(-source)?|annote|n1|n2|date-added|date-modified|pdf-source|ty|"
                   r"adsnote|adscomment|rating|read|local-url)$", re.I)  # fmt: skip


def cited_keys(path: Path, _seen: set[Path] | None = None) -> list[str]:
    """Keys cited in a .tex file and the files it includes, in order of first use."""
    seen = _seen if _seen is not None else set()
    path = path.resolve()
    if path in seen:
        return []
    seen.add(path)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        raise BibctlError(f"can't read {path}: {e}") from e
    text = re.sub(r"(?<!\\)%.*", "", text)
    keys: dict[str, None] = {}
    for m in re.finditer(f"{_CITE.pattern}|{_INPUT.pattern}", text):
        if m.group(1) is not None:
            keys.update(dict.fromkeys(k.strip() for k in m.group(1).split(",") if k.strip()))
        else:
            name = m.group(2).strip()
            root = min(seen, key=lambda p: len(p.parts)).parent
            for base in (path.parent, root):
                child = base / (name if name.endswith(".tex") else name + ".tex")
                if child.is_file():
                    keys.update(dict.fromkeys(cited_keys(child, seen)))
                    break
    keys.pop("*", None)
    return list(keys)


def check(lib: Library, tex_path: str) -> dict:
    papers = lib.papers()
    keys = cited_keys(Path(tex_path).expanduser())
    by_lower = {u.lower(): u for u in papers}
    missing = []
    for k in keys:
        if k in papers:
            continue
        near = [by_lower[k.lower()]] if k.lower() in by_lower else difflib.get_close_matches(
            k, papers, n=3, cutoff=0.8)  # fmt: skip
        missing.append({"key": k, "similar": near})
    return {
        "cited": len(keys),
        "found": len(keys) - len(missing),
        "missing": missing,
        "ambiguous": [k for k in keys if f"{k}#2" in papers],
    }


def export(lib: Library, keys: list[str] = (), tex_path: str | None = None,
           output: str | None = None, overwrite: bool = False) -> dict:  # fmt: skip
    """A clean .bib with the given keys and/or those cited in a .tex file."""
    wanted = list(dict.fromkeys([*keys, *(cited_keys(Path(tex_path).expanduser()) if tex_path else [])]))
    if not wanted:
        raise BibctlError("nothing to export: give keys or a .tex file that cites something")
    papers = lib.papers()
    doc, _ = lib.store.read()
    missing, chosen = [], []
    queue = list(wanted)
    while queue:
        k = queue.pop(0)
        if k not in papers:
            missing.append(k)
            continue
        if papers[k] not in chosen:
            chosen.append(papers[k])
            if parent := papers[k].entry.get("crossref"):
                queue.append(parent)  # BibTeX needs cross-referenced entries after the others
    parts, used = [], ""
    for p in chosen:
        e = Entry(p.entry.raw)
        for name in e.names():
            if _DROP.match(name):
                e.remove(name)
        parts.append(e.raw)
        used += " " + " ".join(f.raw for f in e.fields if f.raw[0] not in '{"' or "#" in f.raw)
    strings = [it.raw for it in doc.items if it.kind == "string"
               and any(re.search(rf"\b{re.escape(n)}\b", used, re.I)
                       for n in Document([it]).strings())]  # fmt: skip
    text = "\n\n".join(strings + parts) + "\n"
    out = {"exported": len(chosen), "missing": missing}
    if repeated := [p.uid for p in chosen if f"{p.key}#2" in papers]:
        out["ambiguous"] = repeated
    if output:
        dest = Path(output).expanduser().absolute()
        if dest.suffix.lower() != ".bib":
            raise BibctlError("the output file must end in .bib")
        if dest == lib.cfg.bib:
            raise BibctlError("that is the library itself")
        if dest.exists() and not overwrite:
            raise BibctlError(f"{dest} exists; pass overwrite to replace it")
        dest.write_text(text, encoding="utf-8", newline="\n")
        out["output"] = str(dest)
    else:
        out["bibtex"] = text
    return out
