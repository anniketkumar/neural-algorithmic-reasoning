import io
import json
import os
import struct
import tarfile

import networkx as nx
import numpy as np
import pytest
import torch

from nar.clrs_data import (
    CLRSMismatch,
    convert,
    load_clrs_split,
    parse_example,
    read_tfrecord,
    to_record,
)
from nar.data import NARDataset
from nar.sample import ALGORITHMS
from nar.train import load_model, train

# ---------------------------------------------------------------- a tiny TFRecord writer


def _varint(x: int) -> bytes:
    x &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = x & 0x7F
        x >>= 7
        if x:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _ld(field: int, payload: bytes) -> bytes:  # length-delimited field
    return _varint(field << 3 | 2) + _varint(len(payload)) + payload


def _feature(arr: np.ndarray) -> bytes:
    arr = np.asarray(arr).ravel()
    if arr.dtype.kind == "f":
        return _ld(2, _ld(1, struct.pack(f"<{arr.size}f", *arr.astype(np.float32))))
    return _ld(3, _ld(1, b"".join(_varint(int(v)) for v in arr)))


def _example(sample: dict) -> bytes:
    entries = b"".join(_ld(1, _ld(1, k.encode()) + _ld(2, _feature(v))) for k, v in sample.items())
    return _ld(1, entries)


def _tfrecord(examples: list[bytes]) -> bytes:
    return b"".join(struct.pack("<Q", len(e)) + b"\0" * 4 + e + b"\0" * 4 for e in examples)


def _features_json(sample: dict) -> bytes:
    feats = {
        k: {"tensor": {"shape": {"dimensions": [str(d) for d in np.shape(v)]}}}
        for k, v in sample.items()
    }
    return json.dumps({"featuresDict": {"features": feats}}).encode()


def clrs_like_sample(rng, n: int, algo: str, wrong: bool = False) -> dict:
    """A sample laid out like CLRS's: dense A with some self-loops, s, pos, pi, lengths."""
    A = np.triu(rng.random((n, n)) < 0.3, 1).astype(float)
    if algo == "bellman_ford":
        A *= rng.uniform(0.05, 1.0, size=(n, n))
    A = A + A.T
    A[np.diag_indices(n)] = (rng.random(n) < 0.5) * 0.7  # self-loops, as in CLRS
    s = int(rng.integers(n))
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for u, v in zip(*np.nonzero(np.triu(A, 1)), strict=True):
        G.add_edge(int(u), int(v), w=float(A[u, v]))
    tr = ALGORITHMS[algo](G, s)
    pi = tr.output.copy()
    if wrong:
        pi[(s + 1) % n] = (s + 2) % n
    return {
        "input_A": A.astype(np.float32),
        "input_s": np.eye(n)[s].astype(np.float32),
        "input_pos": (np.arange(n) / n).astype(np.float32),
        "output_pi": pi.astype(np.int64),
        "lengths": np.array(float(tr.T), dtype=np.float32),
    }


SIZES = {"train": 8, "val": 4, "test": 12}


def write_archive(path, count=6, wrong=None):
    sizes = SIZES
    rng = np.random.default_rng(0)
    with tarfile.open(path, "w:gz") as tar:
        for algo in ("bfs", "bellman_ford"):
            for split, n in sizes.items():
                samples = [
                    clrs_like_sample(rng, n, algo, wrong=(wrong == (algo, split, i)))
                    for i in range(count)
                ]
                base = f"clrs_dataset/{algo}_{split}/1.0.0/"
                files = {
                    "features.json": _features_json(samples[0]),
                    f"clrs_dataset-{split}.tfrecord-00000-of-00001": _tfrecord(
                        [_example(s) for s in samples]
                    ),
                }
                for name, data in files.items():
                    info = tarfile.TarInfo(base + name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
    return path


# ---------------------------------------------------------------- tests


def test_parser_round_trip():
    sample = {
        "f": np.array([0.5, -1.25, 3.0], dtype=np.float32),
        "i": np.array([0, 7, 300, -2], dtype=np.int64),
    }
    out = parse_example(_example(sample))
    assert np.array_equal(out["f"], sample["f"]) and np.array_equal(out["i"], sample["i"])
    assert len(read_tfrecord(_tfrecord([b"ab", b"", b"xyz"]))) == 3


def test_load_split_reshapes():
    rng = np.random.default_rng(1)
    samples = [clrs_like_sample(rng, 5, "bfs") for _ in range(3)]
    data = _tfrecord([_example(s) for s in samples])
    loaded = load_clrs_split(data, json.loads(_features_json(samples[0])))
    assert len(loaded) == 3 and loaded[0]["input_A"].shape == (5, 5)
    assert loaded[0]["lengths"].shape == ()


@pytest.mark.parametrize("algo", ["bfs", "bellman_ford"])
def test_to_record_drops_self_loops_and_keeps_pos(algo):
    s = clrs_like_sample(np.random.default_rng(2), 10, algo)
    rec = to_record(s, algo, 0, "train")
    src, dst = rec["edge_index"]
    assert (src != dst).all()
    assert rec["edge_index"].shape[1] == 2 * int(np.count_nonzero(np.triu(s["input_A"], 1)))
    assert torch.allclose(rec["pos"], torch.arange(10) / 10)
    assert rec[f"{algo}/T"] == int(s["lengths"])
    assert f"{'bellman_ford' if algo == 'bfs' else 'bfs'}/T" not in rec


def test_mismatch_is_an_error():
    s = clrs_like_sample(np.random.default_rng(3), 10, "bfs", wrong=True)
    with pytest.raises(CLRSMismatch):
        to_record(s, "bfs", 0, "train")


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("clrs")
    tar = write_archive(tmp / "fake.tar.gz")
    manifest = convert(tar, tmp / "data")
    return tmp, manifest


def test_convert_layout_and_dataset(converted):
    tmp, manifest = converted
    assert set(manifest["splits"]) == {"train", "val", "test"}
    assert manifest["splits"]["test"]["count"] == 12 and manifest["splits"]["test"]["n"] == 12
    for algo in ("bfs", "bellman_ford"):
        ds = NARDataset(tmp / "data", "test", algo)
        assert len(ds) == 6  # only this algorithm's records
        g = ds[0]
        assert g.x.shape == (12, 2) and g.x[:, 0].sum() == 1  # source flag + pos
        assert torch.allclose(g.x[:, 1], torch.arange(12) / 12)


def test_train_and_reload_with_pos(converted, tmp_path):
    tmp, _ = converted
    cfg = {
        "algo": "bellman_ford", "data": str(tmp / "data"), "train_split": "train",
        "val_split": "val", "hidden": 16, "aggr": "max", "batch_size": 4, "epochs": 1,
        "lr": 1e-3, "grad_clip": 1.0, "seed": 0, "out": str(tmp_path / "run"),
    }  # fmt: skip
    train(cfg)
    model = load_model(tmp_path / "run" / "best.pt")
    assert model.node_in == 2 and model.node_enc.in_features == 2


def test_mismatch_stops_conversion(tmp_path):
    tar = write_archive(tmp_path / "bad.tar.gz", wrong=("bellman_ford", "val", 2))
    with pytest.raises(CLRSMismatch, match="bellman_ford val sample 2"):
        convert(tar, tmp_path / "data")


@pytest.mark.skipif(not os.environ.get("NAR_CLRS_TAR"), reason="set NAR_CLRS_TAR to the archive")
def test_official_archive(tmp_path):
    """All 2,128 official BFS and Bellman-Ford samples convert, and our algorithms agree."""
    m = convert(os.environ["NAR_CLRS_TAR"], tmp_path)
    assert [m["splits"][s]["count"] for s in ("train", "val", "test")] == [2000, 64, 64]
    assert m["splits"]["test"]["n"] == 64
