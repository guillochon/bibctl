"""Turning BibTeX's LaTeX markup into plain text for display, search and matching."""

from __future__ import annotations

import re
import unicodedata

_ACCENTS = {
    "'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "~": "\u0303", "=": "\u0304",
    ".": "\u0307", "u": "\u0306", "v": "\u030c", "H": "\u030b", "c": "\u0327", "k": "\u0328",
    "r": "\u030a", "d": "\u0323", "b": "\u0331",
}  # fmt: skip
_SYMBOLS = {
    "ss": "ß", "o": "ø", "O": "Ø", "l": "ł", "L": "Ł", "ae": "æ", "AE": "Æ", "oe": "œ",
    "OE": "Œ", "aa": "å", "AA": "Å", "i": "i", "j": "j", "dh": "ð", "th": "þ", "DH": "Ð",
    "TH": "Þ", "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "lambda": "λ", "Lambda": "Λ", "mu": "μ", "nu": "ν", "pi": "π", "rho": "ρ", "sigma": "σ",
    "tau": "τ", "phi": "φ", "omega": "ω", "Omega": "Ω", "Delta": "Δ", "Gamma": "Γ",
    "sim": "~", "approx": "≈", "times": "×", "pm": "±", "odot": "☉", "sun": "☉", "lt": "<",
    "gt": ">", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "lesssim": "≲", "gtrsim": "≳",
    "textendash": "–", "textemdash": "—", "textquoteright": "’", "textquoteleft": "‘",
    "ldots": "…", "dots": "…", "deg": "°", "infty": "∞", "propto": "∝", "rightarrow": "→",
    "apj": "ApJ", "apjl": "ApJL", "apjs": "ApJS", "aj": "AJ", "aap": "A&A", "aapr": "A&ARv",
    "aaps": "A&AS", "mnras": "MNRAS", "nat": "Nature", "pasp": "PASP", "pasj": "PASJ",
    "pasa": "PASA", "prd": "PhRvD", "prl": "PhRvL", "pre": "PhRvE", "pra": "PhRvA",
    "prb": "PhRvB", "prc": "PhRvC", "araa": "ARA&A", "icarus": "Icarus", "apss": "Ap&SS",
    "ssr": "SSRv", "physrep": "PhR", "jcap": "JCAP", "na": "NewA", "nar": "NewAR",
    "actaa": "AcA", "azh": "AZh", "sovast": "SvA", "baas": "BAAS", "memras": "MmRAS",
    "planss": "P&SS", "gca": "GeCoA", "jgr": "JGR", "grl": "GeoRL", "rmxaa": "RMxAA",
    "qjras": "QJRAS", "solphys": "SoPh", "ao": "ApOpt", "skytel": "S&T", "iaucirc": "IAUC",
}  # fmt: skip

_ACCENT = re.compile(
    r"\\(?:(['`^\"~=.])\s*|([uvHckrdb])(?:\s+|(?=\{)))"
    r"(?:\{\s*\\?([A-Za-z])\s*\}|\\([ij])(?![A-Za-z])|([A-Za-z]))"
)
_COMMAND = re.compile(r"\\([A-Za-z]+)\s?(?:\{\})?")


def _accent(m: re.Match) -> str:
    letter = m.group(3) or m.group(4) or m.group(5)
    return unicodedata.normalize("NFC", letter + _ACCENTS[m.group(1) or m.group(2)])


def to_text(s: str) -> str:
    if "\\" in s:
        s = _ACCENT.sub(_accent, s)
        s = _COMMAND.sub(lambda m: _SYMBOLS.get(m.group(1), ""), s)
        s = re.sub(r"\\([&%$#_{}])", r"\1", s)
        s = re.sub(r"\\[,;:! ]", " ", s)
    s = re.sub(r"(?<!\\)[{}$]", "", s)
    s = s.replace("~", " ").replace("``", "“").replace("''", "”").replace("---", "—")
    s = s.replace("\\", "")
    return re.sub(r"\s+", " ", s).strip()


def ascii_fold(s: str) -> str:
    for a, b in (("ß", "ss"), ("ø", "o"), ("Ø", "O"), ("ł", "l"), ("Ł", "L"), ("æ", "ae"),
                 ("Æ", "Ae"), ("œ", "oe"), ("Œ", "Oe"), ("ð", "d"), ("þ", "th")):  # fmt: skip
        s = s.replace(a, b)
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).encode("ascii", "ignore").decode()


def norm_title(title: str) -> str:
    """A form of a title for equality tests: letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", ascii_fold(to_text(title)).lower())


def split_authors(raw: str) -> list[str]:
    """Split an Author field on 'and' outside braces."""
    parts, depth, start = [], 0, 0
    for m in re.finditer(r"[{}]|\s+and\s+", raw):
        if m.group() == "{":
            depth += 1
        elif m.group() == "}":
            depth -= 1
        elif depth == 0:
            parts.append(raw[start : m.start()])
            start = m.end()
    parts.append(raw[start:])
    return [p.strip() for p in parts if p.strip()]


def last_name(author: str) -> str:
    """Family name, with any 'van der' part, as plain text."""
    if author.startswith("{") and author.endswith("}") and author.count("{") == 1:
        return to_text(author)  # a braced collaboration name
    text = to_text(author)
    if "," in text:
        return text.split(",")[0].strip()
    words = text.split()
    if not words:
        return ""
    i = next((i for i, w in enumerate(words[:-1]) if i and w[0].islower()), len(words) - 1)
    return " ".join(words[i:])
