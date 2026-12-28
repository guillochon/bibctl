"""OCR for scanned PDFs.

The default is what the operating system already has: Windows OCR, Apple Vision, or Tesseract
if it is installed. RapidOCR is an optional extra: better at formulas and poor scans, but slow
without a GPU.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import statistics
import subprocess
import sys
from itertools import pairwise

from . import BibctlError

SCALE = 3.0  # 216 dpi
MAX_SIDE = 6000
ENGINES = ("windows", "apple", "tesseract", "rapidocr")
INSTALL_RAPIDOCR = "install the 'rapidocr' extra, then run: bibctl index --ocr rapidocr --redo-ocr"

_rapid = None


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def available() -> list[str]:
    """Usable engines, the system's own first."""
    found = []
    if sys.platform == "win32" and _has("winrt.windows.media.ocr"):
        from winrt.windows.media.ocr import OcrEngine

        if OcrEngine.try_create_from_user_profile_languages():
            found.append("windows")
    if sys.platform == "darwin" and _has("ocrmac"):
        found.append("apple")
    if shutil.which("tesseract"):
        found.append("tesseract")
    if _has("rapidocr") and _has("onnxruntime"):
        found.append("rapidocr")
    return found


def choose(wanted: str = "auto") -> str | None:
    """The engine to use, or None if OCR is off or impossible."""
    if wanted == "off":
        return None
    have = available()
    if wanted == "auto":
        return have[0] if have else None
    if wanted not in ENGINES:
        raise BibctlError(f"unknown OCR engine {wanted!r}; use auto, off, {', '.join(ENGINES)}")
    if wanted not in have:
        hint = f"; {INSTALL_RAPIDOCR}" if wanted == "rapidocr" else ""
        raise BibctlError(f"the OCR engine {wanted!r} is not available here{hint}")
    return wanted


def suggestion(used: set[str], unread: int) -> str | None:
    """Advice about installing another engine, when it could help."""
    have = available()
    if not have:
        system = {"win32": "add an OCR language in Windows Settings (Language & region)",
                  "linux": "install Tesseract (e.g. apt install tesseract-ocr)"}.get(sys.platform)  # fmt: skip
        return "No OCR engine found, so scans can't be searched. " + " Or ".join(
            s[0].upper() + s[1:] + "." for s in (system, INSTALL_RAPIDOCR) if s)  # fmt: skip
    if "rapidocr" in have or not (used or unread):
        return None
    return (f"Scans are read with {have[0]} OCR. RapidOCR reads formulas and poor scans better, but "
            f"needs a GPU to be quick. To try it, {INSTALL_RAPIDOCR}")  # fmt: skip


def reading_order(boxes: list[tuple[float, float, float, float, str]]) -> str:
    """Join text boxes (x0, y0, x1, y1, text), reading a two-column page column by column."""
    if not boxes:
        return ""
    left, right = min(b[0] for b in boxes), max(b[2] for b in boxes)
    middle, slack = (left + right) / 2, (right - left) * 0.03
    out: list[str] = []
    columns: tuple[list, list] = ([], [])

    def flush() -> None:
        for column in columns:
            out.extend(b[4] for b in column)
            column.clear()

    for b in sorted(boxes, key=lambda b: (b[1], b[0])):
        if b[2] <= middle + slack:
            columns[0].append(b)
        elif b[0] >= middle - slack:
            columns[1].append(b)
        else:  # a line across both columns ends the columns above it
            flush()
            out.append(b[4])
    flush()
    return "\n".join(out)


def right_to_left(text: str) -> str:
    """A line as it is typed, from its letters as they stand on the page from left to right."""
    arabic = sum("\u0600" <= c <= "\u06ff" or "\ufb50" <= c <= "\ufeff" for c in text)
    if arabic * 2 < sum(c.isalpha() for c in text):
        return text  # a line in Latin letters
    text = text[::-1].translate(str.maketrans("()[]{}<>«»", ")(][}{><»«"))
    return re.sub(r"[0-9A-Za-z٠-٩۰-۹]+(?:[.,/:٫٬][0-9A-Za-z٠-٩۰-۹]+)*", lambda m: m[0][::-1], text)


def rows(boxes: list[tuple], backwards: bool = False) -> str:
    """Join text boxes row by row."""
    out: list[list[tuple]] = []
    for b in sorted(boxes, key=lambda b: b[1] + b[3]):
        if out and (b[1] + b[3]) / 2 < out[-1][0][3] - (out[-1][0][3] - out[-1][0][1]) * 0.35:
            out[-1].append(b)
        else:
            out.append([b])
    return "\n".join("  ".join(b[4] for b in sorted(r, key=lambda b: b[0], reverse=backwards)) for r in out)


def long_lines(boxes: list[tuple]) -> list[tuple]:
    """The lines of the main text, which are longer than notes and page numbers."""
    lengths = sorted(b[3] - b[1] for b in boxes)
    longest = lengths[-3] if len(boxes) > 20 else lengths[-1]
    # The shadow between two pages can pass for a line or two that are far longer than all others.
    return [b for b in boxes if longest * 0.6 < b[3] - b[1] < longest * 1.5]


def gutter(boxes: list[tuple]) -> float | None:
    """The place between the two pages of a scan that shows both, or None if it shows one."""
    left, right = min(b[0] for b in boxes), max(b[2] for b in boxes)
    if right - left < max(b[3] for b in boxes) - min(b[1] for b in boxes):
        return None
    lines = long_lines(boxes)
    width = statistics.median(b[2] - b[0] for b in lines)
    gaps = [(q - p, (p + q) / 2) for p, q in pairwise(sorted((b[0] + b[2]) / 2 for b in lines))]
    usual = statistics.median([gap for gap, _ in gaps if gap > width / 2] or [0])  # the others are in one column
    gap, middle = max((g for g in gaps if 0.35 < (g[1] - left) / (right - left) < 0.65), default=(0, 0))
    return middle if gap > usual * 1.8 else None


def blocks(lines: list[tuple]) -> list[float]:
    """Where a page is cut that prints its lines in two or more blocks, one above the other.

    Few lines may cross a cut, and each side needs a good part of the text: a column that OCR
    found in two pieces does not make a block.
    """
    if not lines:
        return []
    slack = statistics.median(b[2] - b[0] for b in lines) / 2
    total = sum(b[3] - b[1] for b in lines)
    best = None
    for y in {b[3] for b in lines}:
        above, below = ([b for b in lines if ((b[1] + b[3]) / 2 < y) == upper] for upper in (True, False))
        above, below = [b for b in above if b[3] <= y + slack], [b for b in below if b[1] >= y - slack]
        sizes = [sum(b[3] - b[1] for b in side) for side in (above, below)]
        if min(len(above), len(below)) >= 3 and min(sizes) > total / 5 and sum(sizes) > total * 0.9:
            best = max(best or (0, 0), (sum(sizes), y))
    if not best:
        return []
    y = best[1]
    parts = [[b for b in lines if ((b[1] + b[3]) / 2 < y) == upper] for upper in (True, False)]
    return [*blocks(parts[0]), y, *blocks(parts[1])]


def vertical_order(boxes: list[tuple]) -> str:
    """Join lines that run from top to bottom, from the right one to the left one.

    If the lines stand in blocks, one above the other, each page is read block by block.
    """
    pages = [boxes]
    if (middle := gutter(boxes)) is not None:
        pages = [[b for b in boxes if ((b[0] + b[2]) / 2 > middle) == right] for right in (True, False)]
    lines = long_lines(boxes)
    cuts = [blocks([b for b in page if b in lines]) for page in pages]
    if not any(cuts):
        return one_block(boxes)
    out = []
    for page, at in zip(pages, cuts, strict=True):
        for top, bottom in pairwise([float("-inf"), *at, float("inf")]):
            if block := [b for b in page if top <= (b[1] + b[3]) / 2 < bottom]:
                out.append(one_block(block))
    return "\n".join(out)


def one_block(boxes: list[tuple]) -> str:
    """Join the lines of a block. Notes above or below the main lines come after them."""
    longest = max(b[3] - b[1] for b in boxes)
    main = [b for b in boxes if b[3] - b[1] > longest * 0.6]
    top, bottom = min(b[1] for b in main), max(b[3] for b in main)
    groups: tuple[list, list, list] = ([], [], [])
    for b in boxes:
        middle = (b[1] + b[3]) / 2
        groups[0 if top <= middle <= bottom else 1 if middle < top else 2].append(b)
    out = []
    for group in groups:
        columns: list[list[tuple]] = []
        for b in sorted(group, key=lambda b: -(b[0] + b[2])):
            if columns and (b[0] + b[2]) / 2 > columns[-1][0][0] + (columns[-1][0][2] - columns[-1][0][0]) * 0.35:
                columns[-1].append(b)
            else:
                columns.append([b])
        out += [b[4] for column in columns for b in sorted(column, key=lambda b: b[1])]
    return "\n".join(out)


def arrange(boxes: list[tuple], language: str) -> str:
    """The text of a page from its boxes (x0, y0, x1, y1, text), in the order in which it is read."""
    if language == "arabic":
        return rows([(*b[:4], right_to_left(b[4])) for b in boxes], backwards=True)
    if language == "thai":
        return rows(boxes)
    tall = sum(len(b[4]) for b in boxes if b[3] - b[1] > 1.5 * (b[2] - b[0]))
    if tall * 2 > sum(len(b[4]) for b in boxes) and any("\u3040" <= c <= "\u9fff" for b in boxes for c in b[4]):
        return vertical_order(boxes)
    return reading_order(boxes)


def _windows(bitmap) -> str:
    import asyncio

    from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter

    async def go() -> str:
        writer = DataWriter()
        writer.write_bytes(bytes(bitmap.buffer))
        image = SoftwareBitmap.create_copy_from_buffer(
            writer.detach_buffer(), BitmapPixelFormat.BGRA8, bitmap.width, bitmap.height)  # fmt: skip
        result = await OcrEngine.try_create_from_user_profile_languages().recognize_async(image)
        return "\n".join(line.text for line in result.lines)

    return asyncio.run(go())


def _apple(bitmap) -> str:
    from ocrmac import ocrmac

    found = ocrmac.OCR(bitmap.to_pil().convert("RGB")).recognize()
    # Vision's boxes are (x, y, width, height) from the bottom left.
    return reading_order([(x, 1 - y - h, x + w, 1 - y, text) for text, _, (x, y, w, h) in found])


def _tesseract(bitmap) -> str:
    pixels = bytes(bitmap.buffer)
    rows = (pixels[i * bitmap.stride :][: bitmap.width] for i in range(bitmap.height))
    pgm = b"P5 %d %d 255\n" % (bitmap.width, bitmap.height) + b"".join(rows)
    done = subprocess.run(["tesseract", "stdin", "stdout"], input=pgm, capture_output=True, check=True)
    return done.stdout.decode("utf-8", "replace")


def rapid_reader():
    """The RapidOCR reader, which takes a moment to load."""
    global _rapid
    if _rapid is None:
        from .rapid import Reader

        _rapid = Reader()
    return _rapid


def ocr_pdf(data: bytes, engine: str) -> list[str]:
    """Recognised text of every page."""
    if engine == "rapidocr":
        for _, result in rapid_reader().read({"": data}, workers=1):
            if isinstance(result, Exception):
                raise result
            return result
    import pypdfium2 as pdfium

    read = {"windows": _windows, "apple": _apple, "tesseract": _tesseract}[engine]
    doc = pdfium.PdfDocument(data)
    try:
        out = []
        for n in range(len(doc)):
            page = doc[n]
            scale = min(SCALE, MAX_SIDE / max(page.get_size()))
            if engine == "tesseract":
                bitmap = page.render(scale=scale, grayscale=True)
            else:
                bitmap = page.render(scale=scale, prefer_bgrx=True, force_bitmap_format=4)
            out.append(read(bitmap).replace("\x00", ""))
            bitmap.close()
            page.close()
        return out
    finally:
        doc.close()
