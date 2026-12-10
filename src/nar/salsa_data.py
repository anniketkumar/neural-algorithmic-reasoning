"""Convert the SALSA-CLRS BFS data into our dataset format.

    python -m nar.salsa_data --out data/salsa                 # downloads bfs.zip
    python -m nar.salsa_data --out data/salsa --zip bfs.zip   # already downloaded

SALSA-CLRS (Minder et al., 2023) is a sparse, larger-scale version of CLRS-30 built on
PyTorch Geometric. For BFS it publishes (as ``bfs.zip`` on Hugging Face, the file its own
``load_dataset`` downloads):

* ``train``: 10,000 connected ER graphs, n in {4, 7, 11, 13, 16}, edge probability drawn
  from (ln n / n, 3 ln n / n): much sparser than CLRS-30's p = 0.25.
* ``val``: 1,000 connected ER graphs at n = 16, same probabilities.
* ``test``: 1,000 graphs in each of 15 sets: ER, Watts-Strogatz (``ws``) and Delaunay
  graphs at n = 16, 80, 160, 800 and 1,600.

Each sample is a pickled PyG ``Data`` object (``salsaclrs.data.CLRSData``). They are read
with ``torch.load(weights_only=True)`` and a short allowlist of PyG classes, so loading a
file can't run code, and the ``salsaclrs`` package (which needs JAX) is not needed.

Like ``nar.clrs_data``, outputs and hints are recomputed with our own BFS and checked
against SALSA's ``pi`` and trace length; a mismatch raises an error. SALSA's graphs carry
a self-loop on every node (CLRS's ``adj``, so that the source can point at itself); those
are dropped because our model adds its own. ``pos`` is kept as the second node input.

Our records keep every step of the BFS trace, which is large for the 800- and 1,600-node
sets (Delaunay graphs need about 40 steps or more). By default those sets keep their
first ``--max-large`` = 200 graphs (still over 160,000 nodes each); ``--max-large 0``
keeps all 1,000. The output has one split per test set, named as SALSA names them
(``er_16``, ..., ``delaunay_1600``), plus ``train`` and ``val``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from nar.sample import build_sample

SALSA_URL = "https://huggingface.co/datasets/SALSA-CLRS/SALSA-CLRS/resolve/main/bfs.zip"
FAMILIES = ("er", "ws", "delaunay")
TEST_SIZES = (16, 80, 160, 800, 1600)
TEST_SETS = tuple(f"{f}_{n}" for f in FAMILIES for n in TEST_SIZES)
LARGE_N = 800  # test sets at least this big are cut to --max-large graphs
_MEMBER = re.compile(r"(?:^|/)bfs/(train|val|test)/([^/]+)/processed/data_(\d+)\.pt$")


class SALSAMismatch(ValueError):
    """Our BFS disagrees with SALSA's output or trace length for a sample."""


# ---------------------------------------------------------------- reading


def _allowed_classes() -> list:
    """Classes a SALSA sample may contain; nothing else can be unpickled."""
    from torch_geometric.data import Data
    from torch_geometric.data import data as pyg_data
    from torch_geometric.data import storage as pyg_storage

    class CLRSData(Data):  # stands in for salsaclrs.data.CLRSData (a plain Data subclass)
        pass

    CLRSData.__module__ = "salsaclrs.data"
    CLRSData.__qualname__ = CLRSData.__name__ = "CLRSData"
    names = ("DataEdgeAttr", "DataTensorAttr")
    extra = [getattr(pyg_data, n) for n in names if hasattr(pyg_data, n)]
    return [CLRSData, Data, pyg_storage.GlobalStorage, *extra]


def load_sample(raw: bytes):
    """One ``data_<i>.pt`` file -> PyG Data, without running any code from the file."""
    with torch.serialization.safe_globals(_allowed_classes()):
        return torch.load(io.BytesIO(raw), weights_only=True)


def split_name(split: str, folder: str) -> str:
    """SALSA's folder name -> our split name: ``train``, ``val`` or e.g. ``ws_800``."""
    if split != "test":
        return split
    family = re.search(r"graphgenerator=([a-z]+)", folder)
    n = re.search(r"_n=(\d+)", folder)
    if not family or not n:
        raise ValueError(f"can't read graph family and n from test folder {folder!r}")
    return f"{family.group(1)}_{n.group(1)}"


def list_members(zf: zipfile.ZipFile) -> dict[str, list[tuple[int, str]]]:
    """{our split name: [(sample index, zip member name), ...] sorted by index}."""
    out: dict[str, list[tuple[int, str]]] = {}
    for name in zf.namelist():
        m = _MEMBER.search(name)
        if m:
            out.setdefault(split_name(m.group(1), m.group(2)), []).append((int(m.group(3)), name))
    for v in out.values():
        v.sort()
    return out


# ---------------------------------------------------------------- conversion


def to_graph(d, family: str) -> tuple[nx.Graph, int, np.ndarray, int]:
    """A SALSA BFS sample -> (graph without self-loops, source, SALSA's parents, T)."""
    ei = d.edge_index.numpy()
    n = int(d.pos.numel())
    loops = ei[0] == ei[1]
    pairs = {(int(u), int(v)) for u, v in ei[:, ~loops].T}
    if any((v, u) not in pairs for u, v in pairs):
        raise ValueError("SALSA graph is not symmetric")
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(((u, v) for u, v in pairs if u < v), w=1.0)
    G.graph["family"] = f"salsa_{family}"
    source = int(torch.argmax(d.s).item())
    # pi is one-hot over edges: edge (i, j) is 1 when node i's parent is j.
    on = d.pi.numpy() > 0.5
    pi = np.full(n, -1, dtype=np.int64)
    pi[ei[0][on]] = ei[1][on]
    if (pi < 0).any() or on.sum() != n:
        raise ValueError("SALSA pi is not one parent per node")
    return G, source, pi, int(torch.as_tensor(d.length).item())


def to_record(d, split: str, index: int) -> dict:
    """One SALSA sample -> one of our records, checked against SALSA's own output."""
    family = split.split("_")[0] if split not in ("train", "val") else "er"
    G, source, pi, T = to_graph(d, family)
    rec = build_sample(G, source, ["bfs"])
    if not np.array_equal(rec["bfs/output"].numpy(), pi) or rec["bfs/T"] != T:
        raise SALSAMismatch(
            f"bfs {split} sample {index}: our output/T differ from SALSA's "
            f"(T {rec['bfs/T']} vs {T})"
        )
    rec["pos"] = d.pos.to(torch.float32).reshape(-1)
    rec["seed"] = -1  # SALSA's own fixed samples, not one of our splits
    rec["index"] = index
    rec["retries"] = 0
    rec["connected"] = bool(nx.is_connected(G))
    return rec


def _order(names) -> list[str]:
    head = [s for s in ("train", "val") if s in names]
    tests = [s for s in TEST_SETS if s in names]
    return head + tests + sorted(set(names) - set(head) - set(tests))


def convert(zip_path: str | Path, out: str | Path, max_large: int = 200, splits=None) -> dict:
    """Write our dataset layout from SALSA's ``bfs.zip``. Returns the manifest."""
    out = Path(out)
    manifest = {
        "config": {"source": SALSA_URL, "algorithms": ["bfs"], "max_large": max_large},
        "splits": {},
    }
    with zipfile.ZipFile(zip_path) as zf:
        members = list_members(zf)
        if not members:
            raise FileNotFoundError(f"no bfs/<split>/*/processed/data_*.pt files in {zip_path}")
        for split in _order(members):
            if splits and split not in splits:
                continue
            items = members[split]
            n_test = int(split.split("_")[1]) if "_" in split else 0
            if max_large and n_test >= LARGE_N:
                items = items[:max_large]
            records = [to_record(load_sample(zf.read(name)), split, i) for i, name in items]
            ns = np.array([r["n"] for r in records])
            Ts = np.array([r["bfs/T"] for r in records])
            info = {
                "count": len(records),
                "n": int(ns[0]) if (ns == ns[0]).all() else [int(ns.min()), int(ns.max())],
                "T": {
                    "bfs": {
                        "min": int(Ts.min()),
                        "mean": round(float(Ts.mean()), 3),
                        "max": int(Ts.max()),
                    }
                },
                "of": len(members[split]),
            }
            (out / split).mkdir(parents=True, exist_ok=True)
            buf = io.BytesIO()
            torch.save(records, buf)
            data = buf.getvalue()
            (out / split / "shard_000.pt").write_bytes(data)
            info["shards"] = [
                {
                    "file": f"{split}/shard_000.pt",
                    "records": len(records),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            ]
            manifest["splits"][split] = info
            print(
                f"{split:>14}: {len(records)} of {info['of']} graphs, n = {info['n']}, "
                f"T mean {info['T']['bfs']['mean']}, all match SALSA"
            )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def download(dest: str | Path) -> Path:
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {SALSA_URL} ...")
        urllib.request.urlretrieve(SALSA_URL, dest)
    return dest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Convert SALSA-CLRS BFS data.")
    ap.add_argument("--out", default="data/salsa")
    ap.add_argument("--zip", help="SALSA's bfs.zip; downloaded to data/ if not given")
    ap.add_argument(
        "--max-large",
        type=int,
        default=200,
        help=f"graphs kept per test set with n >= {LARGE_N} (0 = all 1,000)",
    )
    ap.add_argument("--splits", nargs="*", help="convert only these splits")
    args = ap.parse_args(argv)
    zip_path = args.zip or download(Path("data") / "salsa_bfs.zip")
    convert(zip_path, args.out, args.max_large, args.splits)


if __name__ == "__main__":
    main()
