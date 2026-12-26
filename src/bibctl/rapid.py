"""Reading scans with RapidOCR, fast enough for whole libraries.

RapidOCR's own code reads a page at a time and finds the best character on the CPU, which leaves the GPU
idle most of the time. Here other processes draw the pages, lines of several pages share a batch, and the
model picks the characters itself. RapidOCR still provides the models and finds the lines.
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
import urllib.request
from collections import deque
from collections.abc import Iterable, Iterator
from pathlib import Path

from . import BibctlError, config, ocr

URL = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/"
#: Models for scripts that the usual one can't read. They are downloaded when a scan needs them.
MORE = {
    "arabic": ("arabic_PP-OCRv5_rec_mobile.onnx", "c1192e632d0baa9146ae5b756a0e635e3dc63c1733737ebfd1629e87144e9295"),
    "korean": ("korean_PP-OCRv5_rec_mobile.onnx", "cd6e2ea50f6943ca7271eb8c56a877a5a90720b7047fe9c41a2e541a25773c9b"),
    "thai": ("th_PP-OCRv5_rec_mobile.onnx", "de541dd83161c241ff426f7ecfd602a0ba77d686cf3ab9a6c255ea82fd08006e"),
}
#: Models that come with RapidOCR. The usual one reads Latin, Greek, Chinese and Japanese.
OWN = {"finder": "PP-OCRv6_det_small.onnx", "usual": "PP-OCRv6_rec_small.onnx"}
LONGEST = 2000  # pixels of a page's longer side, as in RapidOCR
WIDEST = 3200  # the same for scans wider than they are tall, which often show two pages of a book
CHUNK = 4  # pages drawn by one job
POOL = 8  # pages whose lines are read together
WIDTHS = (320, 640, 1024, 1600, 2560)  # pixels of a batch of lines
AREA = 10240  # the lines in a batch times their width: larger batches need more memory but are no faster
STEP = 256  # pages are padded to a multiple of this, so that they come in few sizes
SURE = 0.85  # a mean score above which no other model is tried
HOPELESS = 0.65  # a mean score below which nothing is read, as for handwriting

_gpu = threading.RLock()  # DirectML fails if two threads use it at once, even with different models


# Drawing, in other processes


def page_order(count: int) -> list[int]:
    """The middle pages first: they show the language, which covers and prefaces may not."""
    first = sorted({count * k // 10 for k in (3, 5, 6, 7)}) if count > CHUNK else []
    return first + [n for n in range(count) if n not in first]


_open: tuple = (None, None)  # the PDF that this process drew last


def _document(source: str | bytes):
    """The PDF, kept open so that a big file on a slow drive is not read again for every few pages."""
    global _open
    import pypdfium2 as pdfium

    if _open[0] != source:
        if _open[1]:
            _open[1].close()
        _open = (None, None)
        _open = (source, pdfium.PdfDocument(source))
    return _open[1]


def draw(source: str | bytes, start: int) -> tuple[int, list]:
    """The page count, and CHUNK pages as (number, picture)."""
    import cv2
    import numpy as np

    doc = _document(source)
    out = []
    for n in page_order(len(doc))[start : start + CHUNK]:
        page = doc[n]
        scale = min(ocr.SCALE, ocr.MAX_SIDE / max(page.get_size()))
        bitmap = page.render(scale=scale, prefer_bgrx=True, force_bitmap_format=4)
        picture = bitmap.to_numpy()[:, :, :3]
        limit = WIDEST if bitmap.width > bitmap.height else LONGEST
        shrink = min(1.0, limit / max(picture.shape))
        size = [max(32, round(side * shrink / 32) * 32) for side in (bitmap.width, bitmap.height)]
        how = cv2.INTER_AREA if shrink < 0.6 else cv2.INTER_LINEAR
        small = cv2.resize(picture, size, interpolation=how)
        paper = [int(c) for c in np.median(small[::16, ::16], axis=(0, 1))]
        out.append((n, cv2.copyMakeBorder(small, 0, -size[1] % STEP, 0, -size[0] % STEP,
                                          cv2.BORDER_CONSTANT, value=paper)))  # fmt: skip
        bitmap.close()
        page.close()
    return len(doc), out


# Models


def with_best(raw: bytes, output: str, axis_as_input: bool = False) -> bytes:
    """The model with two more outputs: the best character at each place, and its score.

    Appending to a Protobuf file adds to its lists, so this needs no ONNX package. `axis_as_input` is for
    models that use version 18 or later of the ONNX operators.
    """

    def number(n: int) -> bytes:
        out = b""
        while n > 127:
            out, n = out + bytes([n & 127 | 128]), n >> 7
        return out + bytes([n])

    def data(field: int, value: str | bytes) -> bytes:
        value = value.encode() if isinstance(value, str) else value
        return number(field << 3 | 2) + number(len(value)) + value

    def integer(field: int, value: int) -> bytes:
        return number(field << 3) + number(value)

    def attribute(name: str, value: int) -> bytes:
        return data(5, data(1, name) + integer(3, value) + integer(20, 2))

    def node(kind: str, name: str, inputs: list[str], attributes: bytes) -> bytes:
        return data(1, b"".join(data(1, i) for i in inputs) + data(2, name) + data(3, f"add_{name}")
                    + data(4, kind) + attributes)  # fmt: skip

    def result(name: str, kind: int) -> bytes:
        return data(12, data(1, name) + data(2, data(1, integer(1, kind))))

    keep = attribute("keepdims", 0)
    best = node("ArgMax", "best", [output], attribute("axis", 2) + keep)
    if axis_as_input:
        score = data(5, integer(1, 1) + integer(2, 7) + data(8, "last_axis") + data(9, (2).to_bytes(8, "little")))
        score += node("ReduceMax", "score", [output, "last_axis"], keep)
    else:
        score = node("ReduceMax", "score", [output], data(5, data(1, "axes") + integer(8, 2) + integer(20, 7)) + keep)
    return raw + data(7, best + score + result("best", 7) + result("score", 1))


def _session(raw: bytes, sizes: dict[str, int] | None = None):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    for name, size in (sizes or {}).items():
        options.add_free_dimension_override_by_name(name, size)
    there = onnxruntime.get_available_providers()
    gpu = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in there]
    if gpu:
        options.enable_mem_pattern = False  # DirectML can't use it
    return onnxruntime.InferenceSession(raw, options, providers=[*gpu, "CPUExecutionProvider"])


class Model:
    """A model with a session for each size of input.

    DirectML is several times faster if it knows the size beforehand. A session that takes any size also keeps
    memory for every size it meets, until the GPU is full and everything slows down.
    """

    def __init__(self, raw: bytes, shape: list, most: int):
        import onnxruntime

        self.raw, self.shape, self.most = raw, shape, most
        self.fixed = "DmlExecutionProvider" in onnxruntime.get_available_providers()
        self.sessions: dict[tuple, object] = {}

    def run(self, outputs: list[str] | None, batch) -> list:
        key = batch.shape if self.fixed else ()
        with _gpu:
            session = self.sessions.pop(key, None)
            if session is None:
                while len(self.sessions) >= self.most:
                    del self.sessions[next(iter(self.sessions))]  # the one not used for longest
                sizes = zip(self.shape, key, strict=False)
                session = _session(self.raw, {k: v for k, v in sizes if isinstance(k, str)})
            self.sessions[key] = session
            return session.run(outputs, {session.get_inputs()[0].name: batch})


def model_path(language: str) -> Path:
    """The file of a recognition model, downloaded if it is not there."""
    if language in OWN:
        import rapidocr

        path = Path(rapidocr.__file__).parent / "models" / OWN[language]
        if not path.is_file():
            raise BibctlError(f"this version of RapidOCR has no {OWN[language]}")
        return path
    name, digest = MORE[language]
    path = config.home() / "ocr-models" / name
    if not path.is_file():
        with urllib.request.urlopen(URL + name, timeout=60) as r:
            raw = r.read()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise BibctlError(f"the download of {name} is damaged or has changed")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}.part")
        part.write_bytes(raw)
        os.replace(part, path)
    return path


class Recogniser:
    """Turns pictures of lines into text."""

    def __init__(self, language: str):
        raw = model_path(language).read_bytes()
        import onnxruntime

        plain = onnxruntime.InferenceSession(raw, providers=["CPUExecutionProvider"])
        letters = plain.get_modelmeta().custom_metadata_map["character"].splitlines()
        self.letters = ["", *letters, " "]
        output = plain.get_outputs()[0].name
        model = with_best(raw, output)
        try:
            onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])
        except Exception:  # ONNX Runtime has no one type for a model it does not accept
            model = with_best(raw, output, axis_as_input=True)
        self.model = Model(model, plain.get_inputs()[0].shape, len(WIDTHS))

    def read(self, lines: list) -> list[tuple[str, float]]:
        """(text, score) of each line, given as a picture 48 pixels high and at most WIDTHS[-1] wide."""
        import numpy as np

        out: list[tuple[str, float]] = [("", 0.0)] * len(lines)
        groups: dict[int, list[int]] = {}
        for i, line in enumerate(lines):
            groups.setdefault(next(w for w in WIDTHS if w >= line.shape[1]), []).append(i)
        for width, members in groups.items():
            size = AREA // width
            for i in range(0, len(members), size):
                part = members[i : i + size]
                batch = np.zeros((size, 3, 48, width), np.float32)
                for row, j in enumerate(part):
                    batch[row, :, :, : lines[j].shape[1]] = lines[j].transpose(2, 0, 1) / np.float32(127.5) - 1
                best, score = self.model.run(["best", "score"], batch)
                for j, b, s in zip(part, best, score, strict=False):  # the batch may end in empty rows
                    keep = b != 0
                    keep[1:] &= b[1:] != b[:-1]
                    if keep.any():
                        out[j] = "".join(self.letters[c] for c in b[keep]), float(s[keep].mean())
        return out


# Reading


def korean_or_usual(korean: tuple[str, float], usual: tuple[str, float]) -> tuple[str, float]:
    """The better reading of a line in a Korean paper.

    The Korean model leaves out Chinese characters, which such papers use in quotations. The usual model leaves
    out the Korean ones, and can be sure of the little that remains.
    """
    hangul = sum("\uac00" <= c <= "\ud7a3" for c in korean[0])
    chinese = sum("\u4e00" <= c <= "\u9fff" for c in usual[0])
    if hangul and hangul >= chinese:
        return korean
    return max(korean, usual, key=lambda r: r[1])


class Reader:
    def __init__(self):
        import onnxruntime
        from rapidocr import RapidOCR

        # Only its steps before and after the model are used, so its own session stays on the CPU.
        self.finder = RapidOCR(params={"Global.log_level": "warning"})._load_det_model()
        raw = model_path("finder").read_bytes()
        plain = onnxruntime.InferenceSession(raw, providers=["CPUExecutionProvider"])
        self.pages = Model(raw, plain.get_inputs()[0].shape, 3)
        self.prepare = self.finder.get_preprocess()
        self.models: dict[str, Recogniser] = {}

    def recogniser(self, language: str) -> Recogniser:
        if language not in self.models:
            self.models[language] = Recogniser(language)
        return self.models[language]

    def lines(self, picture, found) -> tuple[list, list]:
        """The boxes of a page's lines, and their pictures turned upright, 48 pixels high."""
        import cv2
        import numpy as np
        from rapidocr.utils.process_img import get_rotate_crop_image

        boxes, _ = self.finder.postprocess_op(found, picture.shape[:2])
        corners = [np.array(b, np.float32) for b in boxes]
        boxes = [(*map(float, c.min(0)), *map(float, c.max(0))) for c in corners]
        cut = [get_rotate_crop_image(picture, c) for c in corners]
        return boxes, [cv2.resize(p, (min(WIDTHS[-1], math.ceil(48 * p.shape[1] / p.shape[0])), 48)) for p in cut]

    def language(self, lines: list) -> str | None:
        """The model that reads these lines best, or None if none can."""
        lines = sorted(lines, key=lambda p: -p.shape[1])[:24]

        def mean(name: str) -> float:
            return sum(s for _, s in self.recogniser(name).read(lines)) / len(lines)

        name, score = "usual", mean("usual")
        if score < SURE:
            for other in MORE:
                if (s := mean(other)) > score + 0.05:
                    name, score = other, s
        return None if score < HOPELESS and len(lines) >= 12 else name

    def read(self, sources: dict[str, str | bytes], workers: int = 4) -> Iterator[tuple[str, list[str] | Exception]]:
        """The text of every page of each PDF, or what went wrong, in the order they are done."""
        from concurrent.futures.process import BrokenProcessPool

        left = dict(sources)
        try:
            for name, result in self._read(left, workers):
                left.pop(name)
                yield name, result
        except BrokenProcessPool:  # one PDF crashed the reader: do the rest one by one to find out which
            for name, source in left.items():
                try:
                    yield from self._read({name: source}, 1)
                except BrokenProcessPool:
                    yield name, BibctlError("the PDF reader crashed on this file")

    def _read(self, sources: dict, workers: int) -> Iterator[tuple[str, list[str] | Exception]]:
        from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

        from .index import lower_priority

        jobs = deque((name, 0) for name in sources)
        live: deque = deque()
        count: dict[str, int] = {}
        texts: dict[str, dict[int, str]] = {name: {} for name in sources}
        language: dict[str, str | None] = {}
        waiting: list = []  # pages whose lines were found

        def finished(names: Iterable[str]) -> Iterator[tuple[str, list[str] | Exception]]:
            for name in names:
                if name in texts and language.get(name, "") is None:
                    del texts[name]
                    yield name, BibctlError("handwriting, or a script that no model here can read")
                elif name in texts and len(texts[name]) == count.get(name):
                    done = texts.pop(name)
                    yield name, [done[n] for n in sorted(done)]

        reading: deque = deque()  # one batch of pages is read while lines are found on the next ones

        def results(most: int) -> Iterator[tuple[str, list[str] | Exception]]:
            while len(reading) > most:
                names, future = reading.popleft()
                future.result()
                yield from finished(names)

        def recognise() -> None:
            names = dict.fromkeys(w[0] for w in waiting)
            reading.append((names, reader.submit(self._recognise, waiting.copy(), texts, language)))
            waiting.clear()

        with (ProcessPoolExecutor(workers, initializer=lower_priority) as drawing,
              ThreadPoolExecutor(4) as threads, ThreadPoolExecutor(1) as reader):  # fmt: skip
            while jobs or live:
                while jobs and len(live) < workers + 2:
                    name, start = jobs.popleft()
                    if name in texts:
                        live.append((name, start, drawing.submit(draw, sources[name], start)))
                name, start, future = live.popleft()
                try:
                    count[name], pages = future.result()
                except (OSError, RuntimeError, ValueError) as e:
                    if type(e).__name__ == "BrokenProcessPool":
                        raise
                    if texts.pop(name, None) is not None:
                        yield name, e
                    continue
                if name not in texts:
                    continue
                if start == 0:
                    jobs.extendleft((name, n) for n in reversed(range(CHUNK, count[name], CHUNK)))
                ready = threads.map(self.prepare, [picture for _, picture in pages])
                for (n, picture), given in zip(pages, ready, strict=True):
                    found = self.pages.run(None, given)[0]
                    waiting.append((name, n, threads.submit(self.lines, picture, found)))
                if len(waiting) >= POOL:
                    recognise()
                    yield from results(1)
                elif not count[name]:
                    yield from finished([name])
            recognise()
            yield from results(0)

    def _recognise(self, waiting: list, texts: dict, language: dict) -> None:
        pages = [(name, n, *future.result()) for name, n, future in waiting if name in texts]
        for name in dict.fromkeys(p[0] for p in pages):
            if name not in language and (lines := [x for p in pages if p[0] == name for x in p[3]]):
                language[name] = self.language(lines)
        for one in {language.get(p[0], "usual") for p in pages} - {None}:
            group = [p for p in pages if language.get(p[0], "usual") == one]
            lines = [x for p in group for x in p[3]]
            found = self.recogniser(one).read(lines) if lines else []
            if one == "korean" and lines:
                found = map(korean_or_usual, found, self.recogniser("usual").read(lines))
            read = iter(found)
            for name, n, boxes, _ in group:
                got = [(*box, *next(read)) for box in boxes]
                texts.get(name, {})[n] = ocr.arrange([b[:5] for b in got if b[5] >= 0.5 and b[4].strip()], one)
