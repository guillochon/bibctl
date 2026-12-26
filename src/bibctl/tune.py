"""Fine-tune the embedding model on the library's own papers. Needs the 'tune' extra.

A paper's abstract says in other words what its body says at length, so an abstract sentence and
a passage of the same paper make a training pair, with other papers' passages as the wrong answers.
Some papers are never trained on. Whether the result is any better is measured on those.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import random
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import BibctlError, config
from .index import lower_priority
from .semantic import QUERY_PREFIX, OnnxEncoder, Semantic

INFO = "bibctl.json"
MIN_PAPERS = 300
MAX_PASSAGES = 150  # of one paper, so that books don't take over
START = "Snowflake/snowflake-arctic-embed-m-v1.5"  # the best of those compared, tuned or not
BATCH = 32
PIECE = 8  # texts at once; with START, this needs about 4 GB on a GPU
TOKENS = 384  # of a passage
WRONG = 2  # similar passages from other papers, for each question
NEAR = slice(1, 40)  # which of the most similar papers they come from
EPOCHS = 1  # a second pass gains almost nothing
RATE = 2e-5
SCALE = 50.0  # cosine similarities are multiplied by this before the softmax
_SENTENCE = re.compile(r"(?<=[.?!])\s+(?=[A-Z])")


@dataclass
class Item:
    """One paper: what to ask, and the passages that should answer."""

    uid: str
    title: str
    asks: list[str]
    passages: list[str] = field(default_factory=list)
    vectors: list[bytes] = field(default_factory=list)  # the passages', from the index


def part(uid: str) -> str:
    """The paper's role. It depends only on the key, so that no later model has trained on a test paper."""
    n = int(hashlib.sha256(uid.encode()).hexdigest(), 16) % 100
    return "test" if n < 15 else "train"


def _shingles(text: str) -> set[tuple[str, ...]]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(w[i : i + 5]) for i in range(len(w) - 4)}


def sentences(abstract: str) -> list[str]:
    return [s for s in (x.strip() for x in _SENTENCE.split(abstract)) if 60 <= len(s) <= 400]


def collect(db) -> list[Item]:
    """Papers with an abstract and body text, without the passages that repeat the abstract."""
    out = []
    for uid, title, abstract in db.execute(
        "SELECT uid, title, abstract FROM papers WHERE length(abstract) > 200 ORDER BY uid").fetchall():  # fmt: skip
        if not (asks := sentences(abstract)):
            continue
        seen = _shingles(abstract)
        item = Item(uid, title, asks)
        for text, vector in db.execute(
            "SELECT c.text, c.vector FROM chunks c JOIN links l ON l.file_id = c.file_id"
            " WHERE l.uid = ? ORDER BY c.id", (uid,)):  # fmt: skip
            if len(seen & _shingles(text)) < 8:
                item.passages.append(text)
                item.vectors.append(vector)
        if len(item.passages) > MAX_PASSAGES:
            keep = sorted(random.Random(uid).sample(range(len(item.passages)), MAX_PASSAGES))
            item.passages = [item.passages[i] for i in keep]
            item.vectors = [item.vectors[i] for i in keep]
        if len(item.passages) >= 3:
            out.append(item)
    return out


def prefix(name: str) -> str:
    return next((v for k, v in QUERY_PREFIX.items() if k in name.lower()), "")


def ranks(encoder, pool: list[Item], pre: str) -> list[list[int]]:
    """The places each paper takes among all in the pool, asked for with its abstract's sentences."""
    import numpy as np

    passages = encoder.encode_many([p for it in pool for p in it.passages])
    starts = np.cumsum([0, *(len(it.passages) for it in pool)])[:-1]
    asks = [(i, a) for i, it in enumerate(pool)
            for a in random.Random(it.uid).sample(it.asks, min(4, len(it.asks)))]  # fmt: skip
    asked = encoder.encode_many([pre + a for _, a in asks])
    out: list[list[int]] = [[] for _ in pool]
    for (i, _), v in zip(asks, asked, strict=True):
        best = np.maximum.reduceat(passages @ v, starts)
        out[i].append(1 + int((best > best[i]).sum()))
    return out


def score(r: list[list[int]]) -> dict[str, float]:
    """Shares of questions, and the mean reciprocal rank. Every paper counts the same."""
    mean = lambda f: sum(sum(map(f, x)) / len(x) for x in r) / len(r)  # noqa: E731
    return {"right_paper_first": round(mean(lambda n: n == 1), 4),
            "in_top_5": round(mean(lambda n: n <= 5), 4),
            "mean_reciprocal_rank": round(mean(lambda n: 1 / n), 4)}  # fmt: skip


def gain(new: list[list[int]], old: list[list[int]], rounds: int = 2000) -> tuple[float, float, float]:
    """The change in mean reciprocal rank with its 95% interval, from resampling the papers."""
    d = [sum(1 / a - 1 / b for a, b in zip(x, y, strict=True)) / len(x)
         for x, y in zip(new, old, strict=True)]  # fmt: skip
    rng = random.Random(0)
    means = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(rounds))
    return sum(d) / len(d), means[int(rounds * 0.025)], means[int(rounds * 0.975)]


def info(name: str) -> dict | None:
    """What is known about a tuned model, or None for a published one."""
    with contextlib.suppress(OSError, ValueError):
        return json.loads(Path(name, INFO).read_text("utf-8"))
    return None


class Tuner:
    def __init__(self, semantic: Semantic, cfg: config.Config):
        self.semantic = semantic
        self.cfg = cfg

    @property
    def folder(self) -> Path:
        return self.cfg.state_dir / "models"

    def run(self, start: str | None = None, epochs: int = EPOCHS,
            progress: Callable[[int, int], None] | None = None,
            say: Callable[[str], None] = lambda s: None) -> dict:  # fmt: skip
        """Train a model, compare it with the one in use, and keep it if it is better."""
        if not (self.semantic.installed() and importlib.util.find_spec("torch")):
            raise BibctlError("the 'semantic' and 'tune' extras are not both installed")
        start = start or START
        with self.semantic.index.connect() as db:
            if why := self.semantic.unavailable(db):
                raise BibctlError(why)
            items = collect(db)
        roles = {r: [i for i in items if part(i.uid) == r] for r in ("train", "test")}
        if len(items) < MIN_PAPERS:
            raise BibctlError(f"only {len(items)} papers have both an abstract and a readable PDF; "
                              f"tuning needs at least {MIN_PAPERS}")  # fmt: skip
        from .bert import Bert, device

        lower_priority()
        model = Bert(start, device())
        places = model.places()  # now, because a model that can't be saved is not worth training
        if model.device == "cpu":
            say("There is no GPU to use, so this can take hours.")
        say(f"Training on {len(roles['train'])} papers; {len(roles['test'])} others are kept for the test.")
        began = time.time()
        self.train(model, roles["train"], epochs, progress=progress)
        say("Comparing it with the model in use...")
        new = ranks(model, roles["test"], prefix(start))
        old = ranks(self.semantic._large(), roles["test"], prefix(self.cfg.model))
        change, low, high = gain(new, old)
        out = {
            "start": start, "compared_with": self.cfg.model, "papers_trained_on": len(roles["train"]),
            "papers_tested_on": len(roles["test"]), "minutes": round((time.time() - began) / 60, 1),
            "before": score(old), "after": score(new),
            "gain_in_mean_reciprocal_rank": f"{change:+.3f} (95% interval {low:+.3f} to {high:+.3f})",
            "better": low > 0,
        }  # fmt: skip
        if out["better"]:
            # The name keeps the start model's, which decides how questions are put to it.
            path = self.folder / f"{Path(start).name}-tuned-{time.strftime('%Y%m%d-%H%M%S')}"
            model.save(path, places)
            probe = roles["test"][0].passages[:8]
            if (model.encode_many(probe) * OnnxEncoder(str(path)).encode_many(probe)).sum(1).min() < 0.999:
                shutil.rmtree(path)
                raise BibctlError("the tuned model could not be saved correctly, so nothing was changed")
            out["model"] = str(path)
            (path / INFO).write_text(json.dumps(out, indent=1), encoding="utf-8")
        return out

    def use(self, name: str) -> str:
        """Switch to a published model, or to a tuned one by its folder's name."""
        if (self.folder / name / INFO).is_file():
            name = str(self.folder / name)
        if not self.semantic.installed():
            raise BibctlError("the 'semantic' extra is not installed")
        try:  # before the passages of the old model are thrown away
            OnnxEncoder(name)
        except Exception as e:
            raise BibctlError(f"can't load the model {name}: {str(e).splitlines()[0]}") from e
        config.use_model(self.cfg, name)
        self.semantic = Semantic(self.semantic.index, name)
        return name

    def tuned(self) -> list[dict]:
        """The tuned models that are kept."""
        found = [(p.parent, info(str(p.parent)) or {}) for p in sorted(self.folder.glob(f"*/{INFO}"))]
        return [{"name": p.name, "in_use": str(p) == self.cfg.model, "start": i.get("start"),
                 "before": i.get("before"), "after": i.get("after")} for p, i in found]  # fmt: skip

    def pairs(self, items: list[Item]) -> list[tuple[int, str, list[int], list[tuple[int, int]]]]:
        """(paper, question, its own passages that fit best, the closest passages of other papers).

        The model in use finds them, with the vectors that are in the index.
        """
        import numpy as np

        asks = [(i, a) for i, it in enumerate(items)
                for a in ([*it.asks, it.title] if len(it.title) > 15 else it.asks)]  # fmt: skip
        pre = prefix(self.semantic.name)
        asked = self.semantic._large().encode_many([pre + a for _, a in asks])
        every = np.frombuffer(b"".join(v for it in items for v in it.vectors), np.float16)
        every = every.reshape(-1, asked.shape[1]).astype(np.float32)
        starts = np.cumsum([0, *(len(it.passages) for it in items)])
        owner = np.repeat(np.arange(len(items)), np.diff(starts))
        titles = [re.sub(r"\W", "", it.title.lower()) for it in items]
        out = []
        for first in range(0, len(asks), 64):
            for (i, ask), sims in zip(asks[first : first + 64], asked[first : first + 64] @ every.T, strict=True):
                own = np.argsort(-sims[starts[i] : starts[i + 1]])[:3].tolist()
                top = np.argpartition(-sims, min(200, len(sims) - 1))[:200]
                close: dict[int, int] = {}
                for t in top[np.argsort(-sims[top])]:
                    o = int(owner[t])
                    if titles[o] != titles[i]:  # nor another copy of the same paper
                        close.setdefault(o, int(t - starts[o]))
                out.append((i, ask, own, list(close.items())[NEAR]))
        return out

    def train(self, model, items: list[Item], epochs: int, seed: int = 0,
              progress: Callable[[int, int], None] | None = None) -> None:  # fmt: skip
        """Train the model on these papers."""
        import torch

        pre = prefix(model.name)
        torch.manual_seed(seed)
        rng = random.Random(seed)
        pairs = self.pairs(items)
        plans = [_batches(pairs, rng) for _ in range(epochs)]
        total = sum(map(len, plans))
        weights = [w.requires_grad_() for w in model.w.values()]
        optimizer = torch.optim.AdamW(weights, lr=RATE, weight_decay=0.01)
        warm = max(1, total // 10)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda n: min((n + 1) / warm, max(0.0, (total - n) / max(1, total - warm))))

        def passage(i: int, n: int, ask: str = "") -> str:
            # Passages are indexed with their title in front, but the title must not be the only clue.
            it = items[i]
            titled = ask != it.title and rng.random() < 0.5
            return f"{it.title}\n{it.passages[n]}" if titled else it.passages[n]

        limit = model.tokenizer.truncation["max_length"]
        model.tokenizer.enable_truncation(min(limit, TOKENS))
        model.training, step = True, 0
        for plan in plans:
            for batch in plan:
                asks = [pre + ask for _, ask, _, _ in batch]
                answers = [passage(i, rng.choice(own), ask) for i, ask, own, _ in batch]
                answers += [passage(*p) for *_, near in batch for p in rng.sample(near, min(WRONG, len(near)))]
                _backward(model, asks, answers)
                torch.nn.utils.clip_grad_norm_(weights, 1.0)
                optimizer.step()
                optimizer.zero_grad()
                schedule.step()
                step += 1
                if progress:
                    progress(step, total)
        model.training = False
        model.tokenizer.enable_truncation(limit)


def _backward(model, asks: list[str], answers: list[str]) -> None:
    """Work out the gradients of one batch a few texts at a time, so that it fits on most GPUs.

    All vectors are made once without gradients, to see which way each should move. Then they are
    made again, piece by piece with the same dropout, and moved that way.
    """
    import torch

    cuda = model.device == "cuda"
    half = torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda and torch.cuda.is_bf16_supported())
    pieces = [t[i : i + PIECE] for t in (asks, answers) for i in range(0, len(t), PIECE)]
    states, made = [], []
    with torch.no_grad(), half:
        for p in pieces:
            states.append((torch.get_rng_state(), torch.cuda.get_rng_state() if cuda else None))
            made.append(model.vectors(p))
    v = torch.cat(made).requires_grad_()
    right = torch.arange(len(asks), device=v.device)
    torch.nn.functional.cross_entropy(SCALE * v[: len(asks)] @ v[len(asks) :].T, right).backward()
    after = (torch.get_rng_state(), torch.cuda.get_rng_state() if cuda else None)
    done = 0
    for p, (cpu, gpu) in zip(pieces, states, strict=True):
        torch.set_rng_state(cpu)
        if cuda:
            torch.cuda.set_rng_state(gpu)
        with half:
            again = model.vectors(p)
        (again * v.grad[done : done + len(p)]).sum().backward()
        done += len(p)
    torch.set_rng_state(after[0])
    if cuda:
        torch.cuda.set_rng_state(after[1])


def _batches(pairs: list, rng: random.Random) -> list[list]:
    """Shuffled batches with no paper twice: its own passages are not wrong answers."""
    todo, out = rng.sample(pairs, len(pairs)), []
    while todo:
        batch, used, rest = [], set(), []
        for p in todo:
            if p[0] in used or len(batch) == BATCH:
                rest.append(p)
            else:
                batch.append(p)
                used.add(p[0])
        if len(batch) < BATCH // 2:
            break
        out.append(batch)
        todo = rest
    return out
