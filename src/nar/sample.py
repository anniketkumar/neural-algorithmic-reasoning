"""Turn one graph + source into a flat record of tensors for every algorithm."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import networkx as nx
import numpy as np
import torch

from nar.algorithms.bellman_ford import bellman_ford_with_hints
from nar.algorithms.bfs import bfs_with_hints
from nar.algorithms.trace import Trace
from nar.graphs import edge_arrays, sample_graph

ALGORITHMS: dict[str, Callable[[nx.Graph, int], Trace]] = {
    "bfs": bfs_with_hints,
    "bellman_ford": bellman_ford_with_hints,
}


def _tensor(a: np.ndarray) -> torch.Tensor:
    if a.dtype == np.float64:
        a = a.astype(np.float32)
    elif a.dtype == np.int8:
        a = a.astype(np.float32)  # 0/1 flags become float targets
    return torch.from_numpy(np.ascontiguousarray(a))


def build_sample(G: nx.Graph, source: int, algorithms: Sequence[str]) -> dict:
    """One dataset record.

    Keys:
        ``n``, ``source`` (int), ``family`` (str),
        ``edge_index`` (2 x 2E long, both directions), ``edge_w`` (2E float32),
        and for each algorithm ``a``: ``a/output`` (n long), ``a/T`` (int),
        ``a/hints/<name>`` (T x n). Distances keep ``inf`` for unreached nodes.
    """
    senders, receivers, w = edge_arrays(G)
    rec: dict = {
        "n": G.number_of_nodes(),
        "source": int(source),
        "family": G.graph.get("family", "unknown"),
        "edge_index": torch.from_numpy(np.stack([senders, receivers])),
        "edge_w": torch.from_numpy(w.astype(np.float32)),
    }
    for name in algorithms:
        tr = ALGORITHMS[name](G, source)
        rec[f"{name}/output"] = torch.from_numpy(tr.output.astype(np.int64))
        rec[f"{name}/T"] = tr.T
        for hint, arr in tr.hints.items():
            rec[f"{name}/hints/{hint}"] = _tensor(arr)
    return rec


def generate_one(
    split_seed: int,
    index: int,
    *,
    family: str,
    n: int | tuple[int, int],
    algorithms: Sequence[str],
    w_range: tuple[float, float] = (0.0, 1.0),
    avg_degree: float | None = None,
    p: float | None = None,
) -> dict:
    """Generate record ``index`` of a split. Depends only on ``(split_seed, index)``,
    so any single record can be regenerated without the rest of the split."""
    rng = np.random.default_rng([split_seed, index])
    if isinstance(n, int):
        size = n
    else:
        lo, hi = n
        size = int(rng.integers(lo, hi + 1))
    G = sample_graph(size, family, rng, p=p, avg_degree=avg_degree, w_range=tuple(w_range))
    source = int(rng.integers(G.number_of_nodes()))
    rec = build_sample(G, source, algorithms)
    rec["seed"] = split_seed
    rec["index"] = index
    rec["retries"] = G.graph["retries"]
    return rec
