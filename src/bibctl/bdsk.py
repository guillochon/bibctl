"""BibDesk's own data inside a .bib file: PDF links and groups.

Bdsk-File-N holds a base64 binary property list, an NSKeyedArchiver dictionary with a
relativePath (from the .bib file's folder) and usually a macOS alias, which is no use here.
"""

from __future__ import annotations

import base64
import plistlib
import re

from . import BibctlError
from .bibfile import Document, Entry, Item

_FILE = re.compile(r"bdsk-file-(\d+)$")
_STATIC = re.compile(r"(@comment\s*\{\s*BibDesk Static Groups\s*\{\s*)(.*?)(\s*\}\s*\})$", re.S | re.I)


def decode_link(value: str) -> str | None:
    """The relative path stored in a Bdsk-File value, or None if it can't be read."""
    try:
        data = plistlib.loads(base64.b64decode(value))
        if "$objects" in data:
            objs = data["$objects"]
            root = objs[data["$top"]["root"].data]
            keys = [objs[u.data] for u in root["NS.keys"]]
            path = objs[root["NS.objects"][keys.index("relativePath")].data]
        else:
            path = data["relativePath"]
        return path if isinstance(path, str) else None
    except Exception:  # any malformed plist
        return None


def encode_link(relative_path: str) -> str:
    uid = plistlib.UID
    data = {
        "$version": 100000,
        "$archiver": "NSKeyedArchiver",
        "$top": {"root": uid(1)},
        "$objects": [
            "$null",
            {"$class": uid(4), "NS.keys": [uid(2)], "NS.objects": [uid(3)]},
            "relativePath",
            relative_path,
            {"$classname": "NSDictionary", "$classes": ["NSDictionary", "NSObject"]},
        ],
    }
    return base64.b64encode(plistlib.dumps(data, fmt=plistlib.FMT_BINARY)).decode()


def link_fields(entry: Entry) -> list[tuple[str, str | None]]:
    """(field name, relative path) for each linked file, in order."""
    found = [(int(m.group(1)), n) for n in entry.names() if (m := _FILE.match(n))]
    return [(n, decode_link(entry.get(n))) for _, n in sorted(found)]


def next_link_field(entry: Entry) -> str:
    used = {n for n, _ in link_fields(entry)}
    return next(f"bdsk-file-{i}" for i in range(1, 1000) if f"bdsk-file-{i}" not in used)


def _static_item(doc: Document) -> tuple[Item, re.Match] | None:
    for it in doc.items:
        if it.kind == "comment" and (m := _STATIC.match(it.raw)):
            return it, m
    return None


def read_groups(doc: Document) -> dict[str, list[str]]:
    found = _static_item(doc)
    if not found:
        return {}
    try:
        data = plistlib.loads(found[1].group(2).encode())
    except Exception as e:
        raise BibctlError(f"can't read the library's static groups: {e}") from e
    return {
        g["group name"]: [k for k in g.get("keys", "").split(",") if k]
        for g in data
        if "group name" in g
    }


def write_groups(doc: Document, groups: dict[str, list[str]]) -> None:
    data = [{"group name": n, "keys": ",".join(keys)} for n, keys in groups.items()]
    xml = plistlib.dumps(data, sort_keys=False).decode().strip()
    found = _static_item(doc)
    if found:
        item, m = found
        if "\r\n" in item.raw:
            xml = xml.replace("\n", "\r\n")
        item.raw = m.group(1) + xml + m.group(3)
        return
    item = Item(f"@comment{{BibDesk Static Groups{{\n{xml}\n}}}}", "comment")
    at = next((i for i, it in enumerate(doc.items) if it.kind == "comment"), len(doc.items))
    doc.items[at:at] = [Item("\n\n"), item] if at == len(doc.items) else [item, Item("\n\n")]
