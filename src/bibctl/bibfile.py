"""A lossless .bib parser.

The file is held as a list of items, each owning its exact source text. Editing an entry
rewrites only the touched field, so anything not edited is written back byte for byte.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import NamedTuple

from . import BibctlError

NON_ENTRIES = {"comment", "string", "preamble"}
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()

_START = re.compile(r"@([A-Za-z]+)\s*([{(])")
_KEY = re.compile(r"[^,\s})]*")
_LINE_START = re.compile(r"^@[A-Za-z]+\s*[{(]", re.M)
_BRACE = re.compile(r"[{}]")
_UNESCAPED_BRACE = re.compile(r"\\.|[{}]", re.S)
_BRACE_OR_QUOTE = re.compile(r'[{}"]')
_BRACE_OR_PAREN = re.compile(r"[{})]")
_NAME = re.compile(r"[^\s=,{}()\"#%]+")
_WS = re.compile(r"\s*")


def _nested(depth: int) -> str:
    inner = r"\{[^{}]*+\}" if depth == 1 else _nested(depth - 1)
    return rf"\{{(?:[^{{}}]++|{inner})*+\}}"


_GROUP = re.compile(_nested(6))  # a brace group up to this deep, matched in one step


class ParseError(ValueError):
    pass


class Field(NamedTuple):  # quicker to make and to unpickle than a dataclass
    name: str
    raw: str  # the value exactly as written, delimiters included
    start: int  # offset of the name within the entry
    value_start: int
    end: int


def _close_brace(s: str, i: int) -> int:
    """Offset just past the brace group that opens at s[i]. BibTeX counts escaped braces too."""
    if m := _GROUP.match(s, i):
        return m.end()
    depth = 0
    for m in _BRACE.finditer(s, i):
        depth += 1 if m.group() == "{" else -1
        if depth == 0:
            return m.end()
    raise ParseError("unclosed brace")


def _close_quote(s: str, i: int) -> int:
    depth = 0
    for m in _BRACE_OR_QUOTE.finditer(s, i + 1):
        c = m.group()
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif depth == 0:
            return m.end()
    raise ParseError("unclosed quote")


def _skip(s: str, i: int) -> int:
    return _WS.match(s, i).end()


def _value_end(s: str, i: int) -> int:
    while True:
        if i >= len(s):
            raise ParseError("missing value")
        if s[i] == "{":
            i = _close_brace(s, i)
        elif s[i] == '"':
            i = _close_quote(s, i)
        else:
            m = _NAME.match(s, i)
            if not m:
                raise ParseError(f"unexpected {s[i]!r} in a value")
            i = m.end()
        j = _skip(s, i)
        if j < len(s) and s[j] == "#":
            i = _skip(s, j + 1)
        else:
            return i


def parse_fields(s: str, i: int) -> tuple[list[Field], int]:
    """Parse 'name = value, ...' from s[i:]. Returns the fields and the closing offset."""
    fields = []
    while True:
        i = _skip(s, i)
        if i < len(s) and s[i] == ",":
            i += 1
            continue
        if i >= len(s):
            raise ParseError("entry is not closed")
        if s[i] in "})":
            return fields, i + 1
        m = _NAME.match(s, i)
        if not m:
            raise ParseError(f"unexpected {s[i]!r} where a field name should be")
        eq = _skip(s, m.end())
        if eq >= len(s) or s[eq] != "=":
            raise ParseError(f"no '=' after {m.group()!r}")
        start = _skip(s, eq + 1)
        end = _value_end(s, start)
        fields.append(Field(m.group(), s[start:end], i, start, end))
        i = _skip(s, end)
        if i < len(s) and s[i] not in ",})":
            raise ParseError(f"no comma after field {m.group()!r}")


@lru_cache(maxsize=65536)  # the file is read again after every edit, mostly unchanged
def _parse_entry(raw: str) -> tuple:
    """Type, key, key position, fields, and fields by name. Shared, so never modified."""
    m = _START.match(raw)
    key = _KEY.match(raw, _skip(raw, m.end()))
    fields, end = parse_fields(raw, key.end())
    if end != len(raw):
        raise ParseError("text after the closing brace")
    by_name: dict[str, Field] = {}
    for f in fields:
        by_name.setdefault(f.name.lower(), f)
    return m.group(1).lower(), key.group(), key.span(), tuple(fields), by_name


class Item:
    """Source text that is not a reference: free text, @comment, @string or broken entries."""

    def __init__(self, raw: str, kind: str = "text", error: str = ""):
        self.raw = raw
        self.kind = kind
        self.error = error


class Entry(Item):
    def __init__(self, raw: str):
        super().__init__(raw, "entry")
        self._parse()

    def _parse(self) -> None:
        self.type, self.key, self._key_span, self.fields, self._by_name = _parse_entry(self.raw)

    def __contains__(self, name: str) -> bool:
        return name.lower() in self._by_name

    def names(self) -> list[str]:
        return list(self._by_name)

    def raw_value(self, name: str) -> str:
        f = self._by_name.get(name.lower())
        return f.raw if f else ""

    def get(self, name: str, strings: dict[str, str] | None = None) -> str:
        """The field's text without its delimiters, macros expanded, whitespace folded."""
        return re.sub(r"\s+", " ", unquote(self.raw_value(name), strings)).strip()

    def _replace(self, raw: str) -> None:
        old = self.raw
        self.raw = raw
        try:
            self._parse()
        except ParseError as e:
            self.raw = old
            self._parse()
            raise BibctlError(f"that change would break the entry: {e}") from e

    def set(self, name: str, value: str, raw: bool = False) -> None:
        """Set a field. New fields go in BibDesk's order: alphabetical, then Bdsk-*."""
        text = value if raw else quote(value, name)
        nl = "\r\n" if "\r\n" in self.raw else "\n"
        f = self._by_name.get(name.lower())
        if f:
            self._replace(self.raw[: f.value_start] + text + self.raw[f.end :])
            return
        after = self._key_span[1]
        for g in self.fields:
            if _order(g.name) < _order(name):
                after = max(after, g.end)
        name = display_name(name)
        self._replace(f"{self.raw[:after]},{nl}\t{name} = {text}{self.raw[after:]}")

    def remove(self, name: str) -> bool:
        f = self._by_name.get(name.lower())
        if not f:
            return False
        i = self.fields.index(f)
        prev = self.fields[i - 1].end if i else self._key_span[1]
        self._replace(self.raw[:prev] + self.raw[f.end :])
        return True

    def rekey(self, key: str) -> None:
        a, b = self._key_span
        self._replace(self.raw[:a] + key + self.raw[b:])


def _order(name: str) -> tuple:
    name = name.lower()
    m = re.match(r"(bdsk-\w+-)(\d+)$", name)
    return (1, m.group(1), int(m.group(2))) if m else (name.startswith("bdsk-"), name, 0)


def display_name(name: str) -> str:
    return "-".join(p[:1].upper() + p[1:].lower() for p in name.split("-"))


def balanced(value: str) -> bool:
    """Whether braces pair up, both for BibTeX, which counts \\{ and \\}, and for JabRef, which doesn't."""
    if (len(value) - len(value.rstrip("\\"))) % 2:
        return False  # it would escape the closing brace
    for braces in (_BRACE, _UNESCAPED_BRACE):
        depth = 0
        for m in braces.finditer(value):
            depth += {"{": 1, "}": -1}.get(m.group(), 0)
            if depth < 0:
                return False
        if depth:
            return False
    return True


def quote(value: str, name: str = "") -> str:
    value = value.strip()
    if name.lower() == "month" and value.lower()[:3] in MONTHS:
        return value.lower()[:3]
    if not balanced(value):
        raise BibctlError(
            f"unbalanced braces in {name or 'value'}: {value[:80]!r} "
            "(\\{ and \\} must pair up too; use \\lbrace and \\rbrace for single ones)"
        )
    return "{" + value + "}"


def unquote(raw: str, strings: dict[str, str] | None = None) -> str:
    out, i = [], 0
    while i < len(raw):
        c = raw[i]
        if c in " \t\r\n#":
            i += 1
        elif c == "{":
            j = _close_brace(raw, i)
            out.append(raw[i + 1 : j - 1])
            i = j
        elif c == '"':
            j = _close_quote(raw, i)
            out.append(raw[i + 1 : j - 1])
            i = j
        else:
            m = _NAME.match(raw, i)
            word = m.group()
            out.append((strings or {}).get(word.lower(), word))
            i = m.end()
    return "".join(out)


class Document:
    def __init__(self, items: list[Item], encoding: str = "utf-8"):
        self.items = items
        self.encoding = encoding

    @classmethod
    def from_bytes(cls, data: bytes) -> Document:
        try:
            return cls.parse(data.decode("utf-8"), "utf-8")
        except UnicodeDecodeError:
            return cls.parse(data.decode("latin-1"), "latin-1")

    @classmethod
    def parse(cls, text: str, encoding: str = "utf-8") -> Document:
        items: list[Item] = []
        i = 0
        while True:
            m = _START.search(text, i)
            if not m:
                if i < len(text):
                    items.append(Item(text[i:]))
                return cls(items, encoding)
            if m.start() > i:
                items.append(Item(text[i : m.start()]))
            kind = m.group(1).lower()
            try:
                if m.group(2) == "{":
                    end = _close_brace(text, m.end() - 1)
                else:
                    end = cls._close_paren(text, m.end())
                raw = text[m.start() : end]
                items.append(Item(raw, kind) if kind in NON_ENTRIES else Entry(raw))
            except ParseError as e:
                # Keep a broken entry as opaque text and carry on at the next line-start '@'.
                nxt = _LINE_START.search(text, m.end())
                end = nxt.start() if nxt else len(text)
                items.append(Item(text[m.start() : end], "broken", str(e)))
            i = end

    @staticmethod
    def _close_paren(text: str, i: int) -> int:
        depth = 0
        for m in _BRACE_OR_PAREN.finditer(text, i):
            if m.group() == "{":
                depth += 1
            elif m.group() == "}":
                depth -= 1
            elif depth == 0:
                return m.end()
        raise ParseError("unclosed parenthesis")

    def text(self) -> str:
        return "".join(it.raw for it in self.items)

    def to_bytes(self) -> bytes:
        try:
            return self.text().encode(self.encoding)
        except UnicodeEncodeError as e:
            raise BibctlError(f"the library's encoding ({self.encoding}) can't hold: {e}") from e

    def entries(self) -> list[Entry]:
        return [it for it in self.items if isinstance(it, Entry)]

    def strings(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for it in self.items:
            if it.kind == "string":
                try:
                    for f in parse_fields(it.raw, _START.match(it.raw).end())[0]:
                        out[f.name.lower()] = unquote(f.raw, out)
                except ParseError:
                    pass
        return out

    def insert_entry(self, raw: str) -> Entry:
        """Add an entry ahead of the first one, where BibDesk keeps the newest."""
        nl = "\r\n" if any("\r\n" in it.raw for it in self.items[:5]) else "\n"
        entry = Entry(raw.strip().replace("\r\n", "\n").replace("\n", nl))
        for i, it in enumerate(self.items):
            if isinstance(it, Entry):
                self.items[i:i] = [entry, Item(nl + nl)]
                return entry
        at = next((i for i, it in enumerate(self.items) if it.kind == "comment"), len(self.items))
        self.items[at:at] = [entry, Item(nl + nl)]
        return entry

    def remove_entry(self, entry: Entry) -> None:
        i = next(i for i, it in enumerate(self.items) if it is entry)
        del self.items[i]
        if i < len(self.items) and self.items[i].kind == "text" and not self.items[i].raw.strip():
            del self.items[i]


def build_entry(kind: str, key: str, fields: dict[str, str]) -> str:
    """Source for a new entry. Field values are raw, delimiters included."""
    names = sorted(fields, key=_order)
    body = ",\n".join(f"\t{display_name(n)} = {fields[n]}" for n in names)
    return f"@{kind}{{{key},\n{body}}}"
