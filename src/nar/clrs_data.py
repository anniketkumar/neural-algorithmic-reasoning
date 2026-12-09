"""Convert the official CLRS-30 data for BFS and Bellman-Ford into our dataset format.

    python -m nar.clrs_data --out data/clrs                 # downloads the archive (86 MB)
    python -m nar.clrs_data --out data/clrs --tar CLRS30_v1.0.0.tar.gz   # already downloaded

The CLRS-30 benchmark (Velickovic et al., 2022) publishes its fixed train / val / test
samples as ``CLRS30_v1.0.0.tar.gz``. Each algorithm's split is one TFRecord file of
``tf.train.Example`` records. This module reads them with a small built-in parser (no
TensorFlow or JAX needed) and writes ``<out>/{train,val,test}/shard_000.pt`` plus a
``manifest.json``, in the same layout as ``nar.generate``. Each split holds both
algorithms' records (they are different graphs); ``NARDataset`` keeps the ones for the
algorithm it is asked for.

Each CLRS sample becomes one of our records:

* The adjacency matrix ``A`` gives the edges and weights (BFS: all 1). CLRS puts a
  self-loop on about half the nodes; those are dropped, since our model adds its own
  self-loop to every node and neither algorithm uses them.
* ``s`` gives the source and ``pos`` (node index / n) is kept as an extra node input.
* Outputs and hints are recomputed with our own BFS / Bellman-Ford, and checked against
  CLRS's ``pi`` output and trace length. A mismatch raises an error instead of being
  silently converted.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import tarfile
import urllib.request
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from nar.sample import build_sample

CLRS_URL = "https://storage.googleapis.com/dm-clrs/CLRS30_v1.0.0.tar.gz"
ALGOS = ("bfs", "bellman_ford")
SPLITS = ("train", "val", "test")


class CLRSMismatch(ValueError):
    """Our algorithm disagrees with the CLRS output or trace length for a sample."""


# ---------------------------------------------------------------- TFRecord reading


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = result = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7


def _fields(buf: bytes):
    """Yield (field number, wire type, value) for one protobuf message."""
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _varint(buf, i)
        elif wire == 2:
            size, i = _varint(buf, i)
            value, i = buf[i : i + size], i + size
        elif wire == 5:
            value, i = buf[i : i + 4], i + 4
        elif wire == 1:
            value, i = buf[i : i + 8], i + 8
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield field, wire, value


def _signed64(x: int) -> int:
    return x - (1 << 64) if x >= 1 << 63 else x


def _feature(buf: bytes) -> np.ndarray | list[bytes]:
    """Decode one ``tf.train.Feature``: bytes_list (1), float_list (2) or int64_list (3)."""
    for kind, _, inner in _fields(buf):
        values: list = []
        for _, wire, v in _fields(inner):
            if kind == 1:
                values.append(bytes(v))
            elif kind == 2:  # float32, packed (wire 2) or one at a time (wire 5)
                values.extend(struct.unpack(f"<{len(v) // 4}f", v))
            elif kind == 3:  # packed (wire 2) or single (wire 0) varints
                if wire == 2:
                    j = 0
                    while j < len(v):
                        x, j = _varint(v, j)
                        values.append(_signed64(x))
                else:
                    values.append(_signed64(v))
        if kind == 1:
            return values
        return np.array(values, dtype=np.float32 if kind == 2 else np.int64)
    return np.zeros(0, dtype=np.float32)


def parse_example(buf: bytes) -> dict:
    """``tf.train.Example`` bytes -> {feature name: flat array}."""
    out = {}
    for field, _, features in _fields(buf):
        if field != 1:
            continue
        for _, _, entry in _fields(features):  # map<string, Feature> entries
            name = value = None
            for f, _, v in _fields(entry):
                if f == 1:
                    name = bytes(v).decode()
                elif f == 2:
                    value = _feature(v)
            out[name] = value
    return out


def read_tfrecord(data: bytes) -> list[bytes]:
    """Split a TFRecord file into its records (length, crc, data, crc; crcs not checked)."""
    records, i = [], 0
    while i < len(data):
        (length,) = struct.unpack("<Q", data[i : i + 8])
        records.append(data[i + 12 : i + 12 + length])
        i += 12 + length + 4
    return records


def load_clrs_split(data: bytes, features: dict) -> list[dict]:
    """Records of one CLRS split, each reshaped as ``features.json`` describes."""
    shapes = {
        k: [int(d) for d in v["tensor"]["shape"].get("dimensions", [])]
        for k, v in features["featuresDict"]["features"].items()
    }
    samples = []
    for raw in read_tfrecord(data):
        ex = parse_example(raw)
        samples.append({k: np.asarray(v).reshape(shapes[k]) for k, v in ex.items()})
    return samples


# ---------------------------------------------------------------- conversion


def to_graph(sample: dict, algo: str) -> tuple[nx.Graph, int]:
    """The CLRS adjacency matrix as an undirected weighted graph (self-loops dropped)."""
    A = np.asarray(sample["input_A"], dtype=np.float64)
    n = A.shape[0]
    off = A.copy()
    np.fill_diagonal(off, 0.0)
    if not np.allclose(off, off.T):
        raise ValueError("CLRS graph is not symmetric")
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for u, v in zip(*np.nonzero(np.triu(off, 1)), strict=True):
        G.add_edge(int(u), int(v), w=float(off[u, v]))
    G.graph["family"] = "clrs_er"
    source = int(np.argmax(sample["input_s"]))
    return G, source


def to_record(sample: dict, algo: str, index: int, split: str) -> dict:
    """One CLRS sample -> one of our records, checked against CLRS's own output."""
    G, source = to_graph(sample, algo)
    rec = build_sample(G, source, [algo])
    ours, theirs = rec[f"{algo}/output"].numpy(), np.asarray(sample["output_pi"])
    T_clrs = int(np.asarray(sample["lengths"]).item())
    if not np.array_equal(ours, theirs) or rec[f"{algo}/T"] != T_clrs:
        raise CLRSMismatch(
            f"{algo} {split} sample {index}: our output/T differ from CLRS "
            f"(T {rec[f'{algo}/T']} vs {T_clrs})"
        )
    rec["pos"] = torch.from_numpy(np.asarray(sample["input_pos"], dtype=np.float32))
    rec["seed"] = -1  # CLRS's own fixed samples, not one of our splits
    rec["index"] = index
    rec["retries"] = 0
    rec["connected"] = bool(nx.is_connected(G))
    return rec


def _member(tar: tarfile.TarFile, algo: str, split: str, suffix: str) -> bytes:
    prefix = f"clrs_dataset/{algo}_{split}/1.0.0/"
    for m in tar.getmembers():
        if m.isfile() and m.name.startswith(prefix) and m.name.endswith(suffix):
            return tar.extractfile(m).read()
    raise FileNotFoundError(f"no {prefix}*{suffix} in the CLRS archive")


def convert(tar_path: str | Path, out: str | Path, algos=ALGOS, splits=SPLITS) -> dict:
    """Write our dataset layout from the official archive. Returns the manifest."""
    out = Path(out)
    manifest = {
        "config": {"source": CLRS_URL, "algorithms": list(algos)},
        "splits": {},
    }
    with tarfile.open(tar_path, "r:gz") as tar:
        for split in splits:
            records, info = [], {"count": 0, "T": {}, "n": None}
            for algo in algos:
                features = json.loads(_member(tar, algo, split, "features.json"))
                samples = load_clrs_split(
                    _member(tar, algo, split, ".tfrecord-00000-of-00001"), features
                )
                recs = [to_record(s, algo, i, split) for i, s in enumerate(samples)]
                records.extend(recs)
                Ts = np.array([r[f"{algo}/T"] for r in recs])
                info["T"][algo] = {
                    "min": int(Ts.min()),
                    "mean": round(float(Ts.mean()), 3),
                    "max": int(Ts.max()),
                }
                info["n"] = int(recs[0]["n"])
                info["count"] += len(recs)
                print(f"{split:>5} {algo:>12}: {len(recs)} graphs, n = {info['n']}, all match CLRS")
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
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def download(dest: str | Path) -> Path:
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {CLRS_URL} ...")
        urllib.request.urlretrieve(CLRS_URL, dest)
    return dest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Convert CLRS-30 BFS and Bellman-Ford data.")
    ap.add_argument("--out", default="data/clrs")
    ap.add_argument("--tar", help="CLRS30_v1.0.0.tar.gz; downloaded to data/ if not given")
    args = ap.parse_args(argv)
    tar = Path(args.tar) if args.tar else download(Path("data") / "CLRS30_v1.0.0.tar.gz")
    convert(tar, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
