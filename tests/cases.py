import json
import random
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from core import train, infer, utils
from data_processing import collect_code, make_fim, mix_datasets, prepare_data
from eval import eval_fim
from serving import web_server


def _with_argv(argv, fn):
    old = sys.argv[:]
    try:
        sys.argv = argv
        return fn()
    finally:
        sys.argv = old


def test_utils_vocab_encode_decode():
    vocab = utils.build_char_vocab("a b")
    ids = utils.encode("a<MASK>b", vocab)
    assert ids[0] == vocab[utils.BOS_TOKEN]
    assert ids[-1] == vocab[utils.EOS_TOKEN]
    assert vocab[utils.MASK_TOKEN] in ids
    id_to_tok = {i: t for t, i in vocab.items()}
    out = utils.decode(ids, id_to_tok)
    assert "a" in out


def test_utils_encode_unknown_falls_back_to_space():
    vocab = utils.build_char_vocab("a b")
    ids = utils.encode("az", vocab)
    assert ids.count(vocab[" "]) >= 1


def test_utils_save_and_load_json_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "data.json"
        payload = {"a": 1, "b": [1, 2]}
        utils.save_json(path, payload)
        loaded = utils.load_json(path)
        assert loaded == payload


def test_utils_decode_ignores_special_tokens():
    vocab = utils.build_char_vocab("a")
    id_to_tok = {i: t for t, i in vocab.items()}
    ids = [vocab[utils.BOS_TOKEN], vocab["a"], vocab[utils.EOS_TOKEN]]
    assert utils.decode(ids, id_to_tok) == "a"


def test_make_samples_small_text():
    random.seed(1)
    samples = make_fim.make_samples("hello world", 4, 8, 5)
    assert all(len(seg[0] + seg[1] + seg[2]) >= 4 for seg in samples)


def test_make_samples_long_text_has_splits():
    random.seed(2)
    text = "abcd" * 200
    samples = make_fim.make_samples(text, 32, 64, 5)
    assert samples
    for prefix, middle, suffix in samples:
        assert prefix
        assert middle
        assert suffix


def test_make_samples_short_segment_skips():
    random.seed(3)
    samples = make_fim.make_samples("short", 8, 12, 1)
    assert samples == []


def test_make_samples_redundant_case():
    random.seed(4)
    text = "xyz" * 100
    samples = make_fim.make_samples(text, 16, 32, 2)
    assert samples


def test_make_fim_main_writes_output():
    with tempfile.TemporaryDirectory() as tmp:
        inp = Path(tmp) / "input.txt"
        out = Path(tmp) / "out.tsv"
        inp.write_text("abcd" * 200, encoding="utf-8")
        argv = ["make_fim.py", "--input", str(inp), "--out", str(out), "--samples", "3"]
        _with_argv(argv, make_fim.main)
        data = out.read_text(encoding="utf-8").strip().splitlines()
        assert len(data) > 0


def test_mix_datasets_main():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.txt"
        fim = Path(tmp) / "fim.txt"
        out = Path(tmp) / "mixed.txt"
        base.write_text("a\n" * 10, encoding="utf-8")
        fim.write_text("b\n" * 10, encoding="utf-8")
        argv = [
            "mix_datasets.py",
            "--base",
            str(base),
            "--fim",
            str(fim),
            "--out",
            str(out),
            "--fim-ratio",
            "0.5",
        ]
        _with_argv(argv, mix_datasets.main)
        lines = [line for line in out.read_text(encoding="utf-8").splitlines() if line]
        assert lines


def test_prepare_data_main_writes_vocab_and_train():
    with tempfile.TemporaryDirectory() as tmp:
        inp = Path(tmp) / "input.txt"
        out = Path(tmp) / "out"
        inp.write_text("abc abc", encoding="utf-8")
        argv = ["prepare_data.py", "--input", str(inp), "--out", str(out)]
        _with_argv(argv, prepare_data.main)
        vocab_path = out / "vocab.json"
        train_path = out / "train.txt"
        assert vocab_path.exists()
        assert train_path.exists()


def test_collect_code_iter_files_and_main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "root"
        root.mkdir()
        (root / "subdir").mkdir()
        (root / "a.py").write_text("print('x')", encoding="utf-8")
        (root / "b.txt").write_text("skip", encoding="utf-8")
        (root / "c.js").write_text("console.log('x')", encoding="utf-8")
        (root / "big.py").write_text("x" * 200, encoding="utf-8")
        out = Path(tmp) / "out.txt"
        argv = [
            "collect_code.py",
            "--root",
            str(root),
            "--out",
            str(out),
            "--exts",
            ".py,.js",
            "--max-bytes",
            "20",
        ]
        orig_read = collect_code.Path.read_text

        def fake_read(path, encoding="utf-8", errors="ignore"):
            if path.name == "c.js":
                raise OSError("boom")
            return orig_read(path, encoding=encoding, errors=errors)

        with mock.patch("data_processing.collect_code.Path.read_text", side_effect=fake_read):
            _with_argv(argv, collect_code.main)
        data = out.read_text(encoding="utf-8")
        assert "console" not in data
        _with_argv(argv, collect_code.main)
        data = out.read_text(encoding="utf-8")
        assert "print" in data


def test_train_mask_schedule_and_gamma():
    assert train.mask_schedule(1, 10, "linear") == 0.1
    assert train.mask_schedule(0, 10, "cosine") == 0.0
    assert train.gamma_weight(1, 10) > 0


def test_train_forward_mask_token_and_span():
    import torch

    random.seed(5)
    torch.manual_seed(5)
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    mask_id = 9
    pad_id = 0
    bos_id = 1
    eos_id = 2
    out_token = train.forward_mask(x, mask_id, pad_id, bos_id, eos_id, 1, 10, "linear", "token")
    out_span = train.forward_mask(x, mask_id, pad_id, bos_id, eos_id, 1, 10, "linear", "span")
    assert out_token.shape == x.shape
    assert out_span.shape == x.shape


def test_text_dataset_len_and_getitem():
    import torch

    vocab = utils.build_char_vocab("abcd")
    ds = train.TextDataset("abcd" * 4, vocab, seq_len=4)
    assert len(ds) > 0
    item = ds[0]
    assert isinstance(item, torch.Tensor)
    assert item.shape[0] == 4


def test_tiny_diffusion_forward():
    import torch

    model = train.TinyDiffusionLM(vocab_size=10, model_dim=8, layers=1, heads=2, seq_len=4)
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    logits = model(x)
    assert logits.shape == (1, 4, 10)


def test_infer_conf_schedule_and_diffuse_generate():
    import torch

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            b, s = x.shape
            return torch.zeros((b, s, 6), dtype=torch.float32)

    vocab = {tok: i for i, tok in enumerate(utils.SPECIAL_TOKENS + ["a", "b", " "])}
    model = DummyModel()
    out, steps = infer.diffuse_generate(
        model,
        vocab,
        "",
        target_len=2,
        steps=2,
        prefix="a",
        suffix="b",
        return_steps=True,
        mask_placeholder="_",
        pin_text="a",
        pin_offset=0,
    )
    assert infer.conf_schedule(0, 2) > 0
    assert out
    assert len(steps) == 2

    out2, steps2 = infer.diffuse_generate(
        model,
        vocab,
        "ab",
        target_len=1,
        steps=1,
        prefix=None,
        suffix=None,
        return_steps=True,
        mask_placeholder=None,
        pin_text="z",
        pin_offset=0,
    )
    assert out2
    assert len(steps2) == 1


def test_eval_fim_main_minimal():
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        vocab = {tok: i for i, tok in enumerate(utils.SPECIAL_TOKENS + ["a", "b", " "])}
        vocab_path = tmp_path / "vocab.json"
        utils.save_json(vocab_path, vocab)

        cfg = {
            "model_dim": 8,
            "layers": 1,
            "heads": 2,
            "seq_len": 16,
            "schedule": "linear",
            "vocab_size": len(vocab),
        }
        out_dir = tmp_path / "model"
        out_dir.mkdir()
        model = train.TinyDiffusionLM(len(vocab), 8, 1, 2, 16)
        torch.save(model.state_dict(), out_dir / "model.pt")
        (out_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        fim_path = tmp_path / "fim.tsv"
        fim_path.write_text("a\tb\tb\n", encoding="utf-8")

        argv = [
            "eval_fim.py",
            "--vocab",
            str(vocab_path),
            "--model",
            str(out_dir / "model.pt"),
            "--fim",
            str(fim_path),
            "--limit",
            "1",
        ]
        _with_argv(argv, eval_fim.main)


def test_web_server_load_model():
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        vocab = {tok: i for i, tok in enumerate(utils.SPECIAL_TOKENS + ["a", "b"])}
        vocab_path = tmp_path / "vocab.json"
        utils.save_json(vocab_path, vocab)

        cfg = {
            "model_dim": 8,
            "layers": 1,
            "heads": 2,
            "seq_len": 16,
            "schedule": "linear",
            "vocab_size": len(vocab),
        }
        model_path = tmp_path / "model.pt"
        model = train.TinyDiffusionLM(len(vocab), 8, 1, 2, 16)
        torch.save(model.state_dict(), model_path)
        (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        _, vocab_out, cfg_out = web_server.load_model(model_path, vocab_path, device="cpu")
        assert vocab_out
        assert cfg_out["seq_len"] == 16


def test_web_server_handler_paths():
    import io

    class Dummy:
        def __init__(self):
            self.headers = {"Content-Length": "0"}
            self.path = "/index.html"
            self.wfile = io.BytesIO()
            self.rfile = io.BytesIO(b"")
            self.sent = []

        def send_response(self, code):
            self.sent.append(("code", code))

        def send_header(self, key, value):
            self.sent.append((key, value))

        def end_headers(self):
            self.sent.append(("end", True))

    dummy = Dummy()
    web_server.Handler._send(dummy, 200, "ok", "text/plain")
    assert dummy.wfile.getvalue()

    dummy.path = "/"
    dummy._send = lambda code, body, content_type="application/json": web_server.Handler._send(
        dummy, code, body, content_type
    )
    web_server.Handler.do_GET(dummy)
    assert dummy.wfile.getvalue()

    dummy.path = "/fast"
    web_server.Handler.do_GET(dummy)
    assert dummy.wfile.getvalue()

    dummy.path = "/missing"
    web_server.Handler.do_GET(dummy)
    assert b"not found" in dummy.wfile.getvalue()

    web_server.MODEL = None
    web_server.VOCAB = {"<BOS>": 0, "<EOS>": 1, "<MASK>": 2, "<PAD>": 3}
    web_server.CFG = {"seq_len": 8}

    def fake_generate(*args, **kwargs):
        return "", ["frame"]

    web_server.diffuse_generate = fake_generate
    payload = {"mode": "prompt", "prompt": "hi", "target_len": 1, "steps": 1}
    body = json.dumps(payload).encode("utf-8")
    dummy.headers = {"Content-Length": str(len(body))}
    dummy.rfile = io.BytesIO(body)
    dummy.path = "/infer"
    web_server.Handler.do_POST(dummy)
    assert b"frames" in dummy.wfile.getvalue()

    payload = {
        "mode": "fim",
        "prefix": "a" * 10,
        "suffix": "b" * 10,
        "target_len": 99,
        "steps": 1,
        "show_masks": False,
    }
    body = json.dumps(payload).encode("utf-8")
    dummy.headers = {"Content-Length": str(len(body))}
    dummy.rfile = io.BytesIO(body)
    dummy.path = "/infer"
    web_server.Handler.do_POST(dummy)
    assert b"frames" in dummy.wfile.getvalue()

    dummy.path = "/bad"
    body = json.dumps(payload).encode("utf-8")
    dummy.headers = {"Content-Length": str(len(body))}
    dummy.rfile = io.BytesIO(body)
    web_server.Handler.do_POST(dummy)
    assert b"not found" in dummy.wfile.getvalue()
