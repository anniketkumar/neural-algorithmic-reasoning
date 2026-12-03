"""Bellman-Ford single-source shortest paths with synchronous, per-round hints."""

from __future__ import annotations

import networkx as nx
import numpy as np

from nar.algorithms.trace import Trace
from nar.graphs import edge_arrays


def bellman_ford_with_hints(G: nx.Graph, source: int, weight: str = "w") -> Trace:
    """Run Bellman-Ford from ``source`` with synchronous (Jacobi-style) relaxation.

    Each round, every node takes ``min(dist[v], min_u dist[u] + w(u, v))`` using the
    *previous* round's distances, so after round t, ``dist[v]`` is the shortest distance
    over paths with at most t edges. That is one round of message passing with min
    aggregation. A node's parent changes only on a strict improvement; among equally
    good candidates in the same round the lowest-id neighbour wins.

    Weights must be non-negative (the generator guarantees this); negative cycles are not
    handled.

    Hints (each ``(T, n)``):
        ``dist``: current distance estimate, ``inf`` if not reached yet (float64).
        ``parent``: current parent pointer; ``v`` itself if none yet (int64).

    Output: the final ``parent`` (shortest-path-tree parents; the source points to itself).
    Runs until no distance changes, so ``T <= n``.
    """
    n = G.number_of_nodes()
    if not 0 <= source < n:
        raise ValueError(f"source {source} out of range for n={n}")
    senders, receivers, w = edge_arrays(G, weight=weight)
    if (w < 0).any():
        raise ValueError("Bellman-Ford here expects non-negative edge weights")

    dist = np.full(n, np.inf)
    dist[source] = 0.0
    parent = np.arange(n, dtype=np.int64)
    dist_hist = [dist.copy()]
    parent_hist = [parent.copy()]

    for _ in range(n):  # converges in at most n - 1 rounds; one extra as a safeguard
        cand = dist[senders] + w
        best = np.full(n, np.inf)
        np.minimum.at(best, receivers, cand)
        improved = best < dist
        if not improved.any():
            break
        # Lowest-id sender among those achieving the best candidate.
        hits = improved[receivers] & (cand == best[receivers])
        arg = np.full(n, n, dtype=np.int64)
        np.minimum.at(arg, receivers[hits], senders[hits])
        dist = np.where(improved, best, dist)
        parent = np.where(improved, arg, parent)
        dist_hist.append(dist.copy())
        parent_hist.append(parent.copy())

    return Trace(
        output=parent,
        hints={"dist": np.stack(dist_hist), "parent": np.stack(parent_hist)},
    )
