import io
import json
import os
import pickle
import sys
import types
import zipfile

import networkx as nx
import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from nar.data import NARDataset
from nar.generate import load_split
from nar.salsa_data import (
    SALSAMismatch,
    convert,
    list_members,
    load_sample,
    split_name,
    to_record,
)
from nar.sample import build_sample


def _salsa_sample(G: nx.Graph, source: int, break_pi: bool = False):
    """A sample laid out as SALSA stores it (``salsaclrs.data.to_sparse_data``)."""
    n = G.number_of_nodes()
    rec = build_sample(G, source, ["bfs"])  # our BFS matches CLRS's (checked in v4 Task 2)
    pi = rec["bfs/output"].numpy().copy()
    if break_pi:
        pi[pi != np.arange(n)] = np.arange(n)[pi != np.arange(n)]  # everyone points at itself
    A = nx.to_numpy_array(G, nodelist=range(n)) + np.eye(n)  # CLRS adj has self-loops
    src, dst = np.nonzero(A)  # row-major, like scipy's coo_matrix
    edge_index = torch.tensor(np.stack([src, dst]), dtype=torch.int64)
    one_hot = (np.arange(n) == pi.reshape(-1, 1)).astype(float)
    mod = types.ModuleType("salsaclrs.data")

    class CLRSData(Data):
        pass

    CLRSData.__module__ = "salsaclrs.data"
    CLRSData.__qualname__ = "CLRSData"
    mod.CLRSData = CLRSData
    sys.modules.setdefault("salsaclrs", types.ModuleType("salsaclrs"))
    sys.modules["salsaclrs.data"] = mod
    d = CLRSData(
        edge_index=edge_index,
        pos=torch.arange(n, dtype=torch.float32) / n,
        s=torch.from_numpy((np.arange(n) == source).astype(np.float32)),
        pi=torch.from_numpy(one_hot[src, dst]),
        length=torch.tensor(rec["bfs/T"]),
    )
    d.hints, d.inputs, d.outputs = ["reach_h", "pi_h"], ["pos", "s"], ["pi"]
    buf = io.BytesIO()
    torch.save(d, buf)
    return buf.getvalue()


def _graphs(seed, n, count, family="er"):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        if family == "ws":
            G = nx.connected_watts_strogatz_graph(n, 4, 0.1, seed=int(rng.integers(1 << 30)))
        else:
            G = nx.erdos_renyi_graph(n, 3 * np.log(n) / n, seed=int(rng.integers(1 << 30)))
            if not nx.is_connected(G):
                continue
        out.append((G, int(rng.integers(n))))
    return out


FOLDERS = {
    ("train", "graphgenerator=er_p_range=['1.73e-01', '5.20e-01']_n=[4, 7, 11, 13, 16]"): (
        "er",
        [4, 7, 11, 13, 16],
        10,
    ),
    ("val", "graphgenerator=er_p_range=['1.73e-01', '5.20e-01']_n=16-nohints"): ("er", [16], 4),
    ("test", "graphgenerator=er_p_range=['5.49e-02', '1.65e-01']_n=80-nohints"): ("er", [80], 3),
    ("test", "graphgenerator=ws_p_range=(0.05, 0.2)_k=[4, 6, 8]_n=800-nohints"): ("ws", [800], 3),
}


@pytest.fixture(scope="module")
def fake_zip(tmp_path_factory):
    path = tmp_path_factory.mktemp("salsa") / "bfs.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for (split, folder), (family, sizes, count) in FOLDERS.items():
            for i in range(count):
                G, source = _graphs(i, sizes[i % len(sizes)], 1, family)[0]
                zf.writestr(f"bfs/{split}/{folder}/processed/data_{i}.pt", _salsa_sample(G, source))
            zf.writestr(f"bfs/{split}/{folder}/processed/pre_filter.pt", b"")
    sys.modules.pop("salsaclrs.data", None)  # reading must not need the salsaclrs package
    sys.modules.pop("salsaclrs", None)
    return path


def test_split_names():
    assert split_name("train", "anything") == "train"
    assert split_name("test", "graphgenerator=delaunay_n=1600-nohints") == "delaunay_1600"
    assert split_name("test", "graphgenerator=ws_p_range=(0.05, 0.2)_k=[4]_n=16") == "ws_16"
    with pytest.raises(ValueError):
        split_name("test", "mystery")


def test_list_members(fake_zip):
    with zipfile.ZipFile(fake_zip) as zf:
        m = list_members(zf)
    assert set(m) == {"train", "val", "er_80", "ws_800"}
    assert [i for i, _ in m["train"]] == list(range(10))


def test_convert(fake_zip, tmp_path):
    out = tmp_path / "salsa"
    manifest = convert(fake_zip, out, max_large=2)
    assert list(manifest["splits"]) == ["train", "val", "er_80", "ws_800"]
    assert manifest["config"]["algorithms"] == ["bfs"]
    s = manifest["splits"]
    assert s["train"]["count"] == 10 and s["train"]["n"] == [4, 16]
    assert s["er_80"]["count"] == 3 and s["er_80"]["n"] == 80
    assert s["ws_800"]["count"] == 2 and s["ws_800"]["of"] == 3  # cut to max_large
    assert json.loads((out / "manifest.json").read_text()) == manifest

    rec = load_split(out, "val")[0]
    assert rec["pos"].shape == (16,) and rec["connected"] and rec["seed"] == -1
    ds = NARDataset(out, "er_80", "bfs", valid_parents="exact")
    g = ds[0]
    assert g.x.shape == (80, 2)  # is-source and pos
    assert len(NARDataset(out, "ws_800", "bfs")) == 2

    all_kept = convert(fake_zip, tmp_path / "all", max_large=0, splits=["ws_800"])
    assert list(all_kept["splits"]) == ["ws_800"] and all_kept["splits"]["ws_800"]["count"] == 3


def test_mismatch_raises():
    G, source = _graphs(0, 16, 1)[0]
    raw = _salsa_sample(G, source, break_pi=True)
    sys.modules.pop("salsaclrs.data", None)
    with pytest.raises(SALSAMismatch):
        to_record(load_sample(raw), "val", 0)


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo should-not-run",))


def test_loading_cannot_run_code():
    buf = io.BytesIO()
    torch.save({"x": _Evil()}, buf)
    with pytest.raises(pickle.UnpicklingError):
        load_sample(buf.getvalue())


def test_end_to_end(fake_zip, tmp_path):
    """Convert, train one tiny run, score it on every test set and draw the report."""
    from nar.salsa_report import report
    from nar.shift import evaluate
    from nar.train import build_config, train

    data, runs = tmp_path / "salsa", tmp_path / "runs"
    convert(fake_zip, data)
    args = ["--algo", "bfs", "--data", str(data), "--epochs", "1", "--hidden", "16"]
    train(build_config(args + ["--out", str(runs / "bfs__salsa__s0"), "--valid-parents", "exact"]))
    (runs / "bfs__salsa__s0" / "done.json").write_text("{}")
    # A Bellman-Ford run in the same folder is skipped: SALSA has no Bellman-Ford data.
    (runs / "bellman_ford__salsa__s0").mkdir()
    (runs / "bellman_ford__salsa__s0" / "done.json").write_text("{}")
    assert evaluate(runs, data, tmp_path / "res", variants=["salsa"]) == 2
    res = json.loads((tmp_path / "res" / "bfs__salsa__s0.json").read_text())
    assert set(res["splits"]) == {"er_80", "ws_800"}
    r = res["splits"]["er_80"]
    assert r["clrs_score"] == pytest.approx(r["parent_acc"])  # exact model: same thing
    text = report(tmp_path / "res", tmp_path / "docs")
    assert "| Erdős–Rényi | 80 |" in text and "| Watts–Strogatz | 800 |" in text
    assert (tmp_path / "docs" / "v4_salsa.png").stat().st_size > 1000
