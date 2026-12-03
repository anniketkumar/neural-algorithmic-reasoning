"""Breadth-first search with synchronous, per-layer hints."""

from __future__ import annotations

import networkx as nx
import numpy as np

from nar.algorithms.trace import Trace
from nar.graphs import edge_arrays


def bfs_with_hints(G: nx.Graph, source: int) -> Trace:
    """Run BFS from ``source``, one frontier layer per step.

    Each step, every unreached node with at least one reached neighbour becomes reached,
    with its parent set to the lowest-id such neighbour. That is one round of message
    passing, which is the granularity a GNN processor will imitate.

    Hints (each ``(T, n)``):
        ``reached``: 1 if the node has been reached by that step, else 0 (int8).
        ``parent``: current parent pointer; ``v`` itself if none yet (int64).

    Output: the final ``parent`` (BFS-tree parents; the source points to itself).
    ``T`` equals the eccentricity of ``source`` plus 1 on a connected graph.
    """
    n = G.number_of_nodes()
    if not 0 <= source < n:
        raise ValueError(f"source {source} out of range for n={n}")
    senders, receivers, _ = edge_arrays(G)

    reached = np.zeros(n, dtype=bool)
    reached[source] = True
    parent = np.arange(n, dtype=np.int64)
    reached_hist = [reached.astype(np.int8)]
    parent_hist = [parent.copy()]

    while True:
        active = reached[senders] & ~reached[receivers]
        if not active.any():
            break
        best = np.full(n, n, dtype=np.int64)  # n = "no candidate"
        np.minimum.at(best, receivers[active], senders[active])
        newly = best < n
        parent = parent.copy()
        parent[newly] = best[newly]
        reached = reached | newly
        reached_hist.append(reached.astype(np.int8))
        parent_hist.append(parent.copy())

    return Trace(
        output=parent,
        hints={"reached": np.stack(reached_hist), "parent": np.stack(parent_hist)},
    )
