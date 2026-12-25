"""OCR for scanned PDFs.

The default is what the operating system already has: Windows OCR, Apple Vision, or Tesseract
if it is installed. RapidOCR is an optional extra: better at formulas and poor scans, but slow
without a GPU.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys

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


def parallel(engine: str, workers: int) -> int:
    """RapidOCR uses the whole GPU or CPU by itself; the others handle one page per process."""
    return 1 if engine == "rapidocr" else workers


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


def _rapidocr(bitmap) -> str:
    global _rapid
    if _rapid is None:
        import onnxruntime
        from rapidocr import RapidOCR

        gpu = onnxruntime.get_available_providers()
        _rapid = RapidOCR(params={
            "Global.log_level": "warning",
            "EngineConfig.onnxruntime.use_dml": "DmlExecutionProvider" in gpu,
            "EngineConfig.onnxruntime.use_cuda": "CUDAExecutionProvider" in gpu,
        })  # fmt: skip
    result = _rapid(bitmap.to_numpy()[:, :, :3])
    if result.boxes is None:
        return ""
    return reading_order([
        (min(p[0] for p in box), min(p[1] for p in box), max(p[0] for p in box),
         max(p[1] for p in box), text)
        for box, text in zip(result.boxes.tolist(), result.txts, strict=True)
    ])  # fmt: skip


def ocr_pdf(data: bytes, engine: str) -> list[str]:
    """Recognised text of every page."""
    import pypdfium2 as pdfium

    read = {"windows": _windows, "apple": _apple, "tesseract": _tesseract, "rapidocr": _rapidocr}[engine]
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
