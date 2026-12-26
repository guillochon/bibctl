"""BERT in plain PyTorch, for tuning and for fast indexing. Needs the 'tune' extra.

This is all bibctl needs of sentence-transformers and transformers: reading a model's published
weights, running it, and writing changed weights back into copies of the published files.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import BibctlError
from .semantic import OnnxEncoder, model_files, read_settings

WEIGHTS = ("config.json", "model.safetensors")
_TYPES = {"F32": np.float32, "F16": np.float16}


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def _tensors(raw: bytes | bytearray) -> dict[str, tuple[str, list[int], int, int]]:
    """What a safetensors file holds: {name: (type, shape, start, end)}."""
    n = int.from_bytes(raw[:8], "little")
    head = json.loads(bytes(raw[8 : 8 + n]))
    return {k: (v["dtype"], v["shape"], *(8 + n + o for o in v["data_offsets"]))
            for k, v in head.items() if k != "__metadata__"}  # fmt: skip


def _plain(name: str) -> str:
    return name.removeprefix("bert.")


def _used(name: str) -> bool:
    return _plain(name).startswith(("embeddings.", "encoder.")) and not name.endswith("position_ids")


class Bert:
    """An embedding model of the BERT kind: BGE, MiniLM, E5, GTE and many others."""

    def __init__(self, name: str, device: str):
        config, weights = model_files(name, WEIGHTS)
        self.config = c = json.loads(config.read_text("utf-8"))
        if (c.get("model_type"), c.get("hidden_act"), c.get("position_embedding_type", "absolute")) != (
            "bert", "gelu", "absolute"):  # fmt: skip
            raise BibctlError(f"{name} is not a BERT model, the only kind that can be tuned")
        self.name, self.device, self.training = name, device, False
        self.tokenizer, self.mean = read_settings(name)
        self.tokenizer.enable_padding(pad_id=c.get("pad_token_id") or 0)
        raw = weights.read_bytes()
        self.w = {}
        for k, (kind, shape, a, b) in _tensors(raw).items():
            if _used(k):
                if kind not in _TYPES:
                    raise BibctlError(f"{name} has weights of an unsupported type: {kind}")
                values = np.frombuffer(raw[a:b], _TYPES[kind]).reshape(shape).astype(np.float32)
                self.w[_plain(k)] = torch.tensor(values, device=device)

    def _run(self, w: dict, texts: list[str]):
        enc = self.tokenizer.encode_batch(texts)
        ids = torch.tensor([e.ids for e in enc], device=self.device)
        mask = torch.tensor([e.attention_mask for e in enc], device=self.device)
        c, heads = self.config, self.config["num_attention_heads"]
        p = c.get("hidden_dropout_prob", 0.1) if self.training else 0.0
        pa = c.get("attention_probs_dropout_prob", 0.1) if self.training else 0.0

        def linear(x, name):
            return F.linear(x, w[name + ".weight"], w[name + ".bias"])

        def norm(x, name):
            return F.layer_norm(x, x.shape[-1:], w[name + ".weight"], w[name + ".bias"],
                                c.get("layer_norm_eps", 1e-12))  # fmt: skip

        h = (F.embedding(ids, w["embeddings.word_embeddings.weight"])
             + w["embeddings.position_embeddings.weight"][: ids.shape[1]]
             + w["embeddings.token_type_embeddings.weight"][0])  # fmt: skip
        h = F.dropout(norm(h, "embeddings.LayerNorm"), p, self.training)
        seen = mask[:, None, None, :].bool()
        for i in range(c["num_hidden_layers"]):
            at = f"encoder.layer.{i}."
            q, k, v = (linear(h, f"{at}attention.self.{n}").unflatten(2, (heads, -1)).transpose(1, 2)
                       for n in ("query", "key", "value"))  # fmt: skip
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=seen, dropout_p=pa)
            x = linear(x.transpose(1, 2).flatten(2), at + "attention.output.dense")
            h = norm(h + F.dropout(x, p, self.training), at + "attention.output.LayerNorm")
            x = linear(F.gelu(linear(h, at + "intermediate.dense")), at + "output.dense")
            h = norm(h + F.dropout(x, p, self.training), at + "output.LayerNorm")
        if self.mean:
            m = mask[:, :, None].float()
            h = (h.float() * m).sum(1) / m.sum(1)
        else:
            h = h[:, 0].float()
        return F.normalize(h, dim=1)

    def vectors(self, texts: list[str]):
        """Vectors that can be trained through."""
        return self._run(self.w, texts)

    def encode_many(self, texts: list[str], batch: int = 64) -> np.ndarray:
        # Half precision is twice as fast on a GPU and ranks the same.
        w = {k: v.detach().half() if self.device == "cuda" else v.detach() for k, v in self.w.items()}
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), self.config["hidden_size"]), np.float32)
        was, self.training = self.training, False
        try:
            with torch.inference_mode():
                for i in range(0, len(order), batch):
                    part = order[i : i + batch]
                    out[part] = self._run(w, [texts[j] for j in part]).cpu().numpy()
        finally:
            self.training = was
        return out

    def places(self) -> list[tuple[str, int, int, bool]]:
        """Where each weight is in the published ONNX file: (name, start, end, turned)."""
        onnx, _ = model_files(self.name, ("onnx/model.onnx", "tokenizer.json"))
        weights = model_files(self.name, WEIGHTS)[1]
        graph, raw = onnx.read_bytes(), weights.read_bytes()
        out = []
        for k, (kind, shape, a, b) in _tensors(raw).items():
            if not _used(k):
                continue
            v = np.frombuffer(raw[a:b], _TYPES[kind]).reshape(shape).astype(np.float32)
            found = []
            for turned in (False, True)[: v.ndim]:
                data = (v.T if turned else v).tobytes()
                at = graph.find(data)
                while at >= 0 and len(found) < 2:
                    found.append((_plain(k), at, at + len(data), turned))
                    at = graph.find(data, at + 1)
            if len(found) != 1:
                raise BibctlError(f"{self.name} can't be tuned: its ONNX version is not laid out like its weights")
            out += found
        return out

    def save(self, folder: Path, places: list[tuple[str, int, int, bool]]) -> None:
        """Write the model as copies of the published files with the new weights in them."""
        now = {k: v.detach().float().cpu().numpy() for k, v in self.w.items()}
        for f in (*WEIGHTS, *OnnxEncoder.FILES):
            (folder / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(model_files(self.name, (f,))[0], folder / f)
        weights = bytearray((folder / WEIGHTS[1]).read_bytes())
        for k, (kind, _, a, b) in _tensors(weights).items():
            if _used(k):
                weights[a:b] = now[_plain(k)].astype(_TYPES[kind]).tobytes()
        (folder / WEIGHTS[1]).write_bytes(weights)
        graph = bytearray((folder / "onnx/model.onnx").read_bytes())
        for k, a, b, turned in places:
            graph[a:b] = (now[k].T if turned else now[k]).tobytes()
        (folder / "onnx/model.onnx").write_bytes(graph)
