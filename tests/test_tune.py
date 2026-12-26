import json
import random

import pytest

from bibctl import BibctlError, config, tune
from bibctl.semantic import OnnxEncoder

ABSTRACT = (
    "Stars that wander too close to a massive black hole are pulled apart by its tides. "
    "We follow the debris of such a star for one year after the encounter took place. "
    "The light that the debris gives off fades more slowly than simple theory expects."
)


def test_roles_are_fixed_and_mostly_training():
    roles = [tune.part(f"Author:{y}{c}") for y in range(1950, 2020) for c in "abcdefgh"]
    assert roles == [tune.part(f"Author:{y}{c}") for y in range(1950, 2020) for c in "abcdefgh"]
    assert set(roles) == {"train", "test"}
    assert 0.1 < roles.count("test") / len(roles) < 0.2


def test_batches_never_hold_a_paper_twice():
    pairs = [(i % 60, f"q{i}", [0], []) for i in range(600)]
    batches = tune._batches(pairs, random.Random(0))
    assert all(len({p[0] for p in b}) == len(b) for b in batches)
    used = [p[1] for b in batches for p in b]
    assert len(used) == len(set(used)) > 500


def test_gain_and_score():
    assert tune.score([[1, 2], [10]]) == {"right_paper_first": 0.25, "in_top_5": 0.5,
                                          "mean_reciprocal_rank": 0.425}  # fmt: skip
    better, low, _ = tune.gain([[1]] * 50, [[2]] * 50)
    assert better == low == 0.5
    noisy = [[1], [4]] * 20
    _, low, high = tune.gain(noisy, noisy[::-1])
    assert low < 0 < high


@pytest.fixture
def filled(app):
    """An index whose one paper has an abstract, a passage that repeats it, and others that don't."""
    with app.index.connect() as db:
        db.execute("INSERT INTO papers(id, uid, title, abstract) VALUES(900, 'Star:2000a', 'A star undone', ?)",
                   (ABSTRACT,))  # fmt: skip
        db.execute("INSERT INTO links VALUES('Star:2000a', 900)")
        texts = [ABSTRACT, *(f"Section {n}: the stream returns to pericenter in orbit {n}." for n in range(4))]
        for t in texts:
            db.execute("INSERT INTO chunks(file_id, page, text, vector) VALUES(900, 1, ?, x'00')", (t,))
    return app


def test_collect_leaves_out_passages_that_repeat_the_abstract(filled):
    with filled.index.connect() as db:
        (item,) = tune.collect(db)
    assert item.uid == "Star:2000a"
    assert len(item.asks) == 3
    assert len(item.passages) == len(item.vectors) == 4
    assert all(p.startswith("Section") for p in item.passages)


def test_too_small_a_library_is_refused(filled, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(filled.semantic, "installed", lambda: True)
    monkeypatch.setattr(filled.semantic, "unavailable", lambda db: None)
    with pytest.raises(BibctlError, match="needs at least"):
        tune.Tuner(filled.semantic, filled.cfg).run()


@pytest.mark.parametrize("new_format", [False, True])
def test_onnx_loader_reads_both_pooling_formats(tmp_path, monkeypatch, new_format):
    ort = pytest.importorskip("onnxruntime")
    tokenizers = pytest.importorskip("tokenizers")
    folder = tmp_path / "bge-x-tuned"
    (folder / "1_Pooling").mkdir(parents=True)
    pooling = {"pooling_mode": "mean"} if new_format else {"pooling_mode_mean_tokens": True}
    (folder / "1_Pooling" / "config.json").write_text(json.dumps(pooling))
    limits = {} if new_format else {"max_seq_length": 77}
    (folder / "sentence_bert_config.json").write_text(json.dumps(limits))
    (folder / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 77}))
    words = tokenizers.Tokenizer(tokenizers.models.WordLevel({"a": 0, "[UNK]": 1}, unk_token="[UNK]"))
    words.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    words.save(str(folder / "tokenizer.json"))
    with pytest.raises(BibctlError, match="incomplete"):
        OnnxEncoder(str(folder))
    (folder / "onnx").mkdir()
    (folder / "onnx" / "model.onnx").write_bytes(b"")

    class Session:
        def __init__(self, *a, **k):
            pass

        def get_inputs(self):
            return []

    monkeypatch.setattr(ort, "InferenceSession", Session)
    encoder = OnnxEncoder(str(folder))
    assert encoder.mean
    assert encoder.tokenizer.truncation["max_length"] == 77


def test_a_missing_model_changes_nothing(app, monkeypatch):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    saved = []
    monkeypatch.setattr(config, "use_model", lambda *a: saved.append(a))
    with pytest.raises(BibctlError, match="can't load"):
        tune.Tuner(app.semantic, app.cfg).use("nobody/no-such-model")
    assert not saved


def test_our_bert_matches_the_published_model_and_saves_changes(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from bibctl.bert import Bert

    texts = ["Tidal disruption", "A star is torn apart by a black hole. " * 12, "Bread"]
    try:
        model = Bert(config.DEFAULT_MODEL, "cpu")
        published = OnnxEncoder(config.DEFAULT_MODEL).encode_many(texts)
        places = model.places()
    except OSError:
        pytest.skip("the embedding model can't be downloaded")
    assert (model.encode_many(texts) * published).sum(1).min() > 0.9999
    for name, w in model.w.items():
        if name.endswith("dense.weight"):
            w *= 1.1
    changed = model.encode_many(texts)
    assert (changed * published).sum(1).max() < 0.999
    model.save(tmp_path / "bge-x-tuned", places)
    for saved in (OnnxEncoder(str(tmp_path / "bge-x-tuned")), Bert(str(tmp_path / "bge-x-tuned"), "cpu")):
        assert (saved.encode_many(texts) * changed).sum(1).min() > 0.9999


def test_wrong_answers_come_from_other_papers(app, monkeypatch):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)

    def paper(uid, title):
        v = rng.standard_normal((4, 8)).astype(np.float16)
        return tune.Item(uid, title, ["a question"], [f"{uid} {n}" for n in range(4)], [x.tobytes() for x in v])

    items = [paper("A:1", "Tides"), paper("A:2", "TIDES."), *(paper(f"B:{n}", f"Title {n}") for n in range(5))]

    class Encoder:
        def encode_many(self, texts):
            return rng.standard_normal((len(texts), 8)).astype(np.float32)

    monkeypatch.setattr(app.semantic, "_large", Encoder)
    pairs = tune.Tuner(app.semantic, app.cfg).pairs(items)
    assert len(pairs) == 7
    for i, _, own, near in pairs:
        assert len(own) == 3
        assert i not in {o for o, _ in near}
        assert i > 1 or not {0, 1} & {o for o, _ in near}


def test_training_in_pieces_gives_the_same_gradients():
    torch = pytest.importorskip("torch")

    class Model:
        device = "cpu"
        w = torch.randn(6, 5, dtype=torch.float64, requires_grad=True)

        def vectors(self, texts):
            x = torch.tensor([[float(ord(c)) for c in t] for t in texts], dtype=torch.float64)
            return torch.nn.functional.normalize(torch.dropout(x / 100, 0.0, True) @ self.w, dim=1)

    model, asks, answers = Model(), ["abcdef"[i:] + "abcdef"[:i] for i in range(4)], []
    answers = [a[::-1] for a in asks] * 5
    tune._backward(model, asks, answers)
    pieces, model.w.grad = model.w.grad.clone(), None
    sims = tune.SCALE * model.vectors(asks) @ model.vectors(answers).T
    torch.nn.functional.cross_entropy(sims, torch.arange(4)).backward()
    assert torch.allclose(pieces, model.w.grad)
