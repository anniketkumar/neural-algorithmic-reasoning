"""Random graph sampling for algorithm-execution datasets.

Every sampled graph is undirected and has a float weight ``"w"`` on each edge. Graphs are
connected unless ER sampling is asked for with ``connected=False``.
Node ids are shuffled after generation so a model cannot exploit generator-specific
orderings (for example, row-major ids on a grid).

All randomness comes from an explicit ``numpy.random.Generator``; never the global RNG.
"""

from __future__ import annotations

import math

import networkx as nx
import numpy as np

FAMILIES = ("er", "grid", "tree")


class SamplingError(RuntimeError):
    """Raised when a connected graph could not be sampled within the retry budget."""


def er_edge_prob(n: int, avg_degree: float | None = None) -> float:
    """Edge probability for an Erdos-Renyi graph on ``n`` nodes.

    Default is ``2 ln n / n``, about twice the connectivity threshold, so most samples are
    connected. With ``avg_degree`` given, ``p = avg_degree / (n - 1)`` instead.
    """
    if n <= 1:
        return 0.0
    if avg_degree is not None:
        if avg_degree <= 0:
            raise ValueError(f"avg_degree must be positive, got {avg_degree}")
        return min(1.0, avg_degree / (n - 1))
    return min(1.0, 2.0 * math.log(n) / n)


def _sample_er(n: int, rng: np.random.Generator, p: float, max_tries: int) -> tuple[nx.Graph, int]:
    for retries in range(max_tries):
        G = nx.gnp_random_graph(n, p, seed=int(rng.integers(1 << 31)))
        if nx.is_connected(G):
            return G, retries
    raise SamplingError(
        f"No connected ER graph with n={n}, p={p:.4f} after {max_tries} tries; increase p."
    )


def _sample_grid(n: int) -> nx.Graph:
    k = max(1, round(math.sqrt(n)))
    return nx.convert_node_labels_to_integers(nx.grid_2d_graph(k, k))


def _sample_tree(n: int, rng: np.random.Generator) -> nx.Graph:
    if n == 1:
        G = nx.Graph()
        G.add_node(0)
        return G
    if n == 2:
        return nx.path_graph(2)
    # Uniform over labelled trees via a random Pruefer sequence.
    seq = rng.integers(0, n, size=n - 2).tolist()
    return nx.from_prufer_sequence(seq)


def _relabel(G: nx.Graph, rng: np.random.Generator) -> nx.Graph:
    perm = rng.permutation(G.number_of_nodes())
    mapping = {old: int(perm[i]) for i, old in enumerate(sorted(G.nodes))}
    H = nx.relabel_nodes(G, mapping, copy=True)
    # Rebuild with nodes inserted in id order so iteration order is canonical.
    out = nx.Graph()
    out.add_nodes_from(range(H.number_of_nodes()))
    out.add_edges_from(sorted((min(u, v), max(u, v)) for u, v in H.edges))
    return out


def sample_graph(
    n: int,
    family: str = "er",
    rng: np.random.Generator | None = None,
    *,
    p: float | None = None,
    avg_degree: float | None = None,
    w_range: tuple[float, float] = (0.0, 1.0),
    max_tries: int = 1000,
    connected: bool = True,
) -> nx.Graph:
    """Sample one weighted, undirected graph (connected unless ``connected=False``).

    Args:
        n: requested number of nodes. For ``"grid"`` the actual size is ``k*k`` with
            ``k = round(sqrt(n))``; read ``G.number_of_nodes()`` for the real value.
        family: one of ``"er"``, ``"grid"``, ``"tree"``.
        rng: numpy Generator. Required for reproducibility; a fresh unseeded one is used
            if omitted.
        p: ER edge probability (overrides ``avg_degree`` and the default).
        avg_degree: ER target mean degree, used when ``p`` is None.
        w_range: edge weights are drawn from ``Uniform(low, high)``.
        max_tries: ER resampling budget for getting a connected graph.
        connected: if False, an ER graph is sampled once and kept as it is, so it may
            have several components. Grids and trees are always connected.

    Returns:
        A ``networkx.Graph`` with nodes ``0..n-1``, edge attribute ``"w"`` and graph
        attributes ``family`` and ``retries`` (ER resamples needed; 0 otherwise).
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")
    lo, hi = w_range
    if hi < lo:
        raise ValueError(f"w_range must satisfy low <= high, got {w_range}")
    rng = rng if rng is not None else np.random.default_rng()

    retries = 0
    if family == "er":
        prob = p if p is not None else er_edge_prob(n, avg_degree)
        if connected:
            G, retries = _sample_er(n, rng, prob, max_tries)
        else:
            G = nx.gnp_random_graph(n, prob, seed=int(rng.integers(1 << 31)))
    elif family == "grid":
        G = _sample_grid(n)
    else:
        G = _sample_tree(n, rng)

    G = _relabel(G, rng)
    edges = list(G.edges)
    weights = rng.uniform(lo, hi, size=len(edges))
    for (u, v), w in zip(edges, weights, strict=True):
        G[u][v]["w"] = float(w)

    G.graph["family"] = family
    G.graph["retries"] = retries
    return G


def edge_arrays(G: nx.Graph, weight: str = "w") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Directed edge arrays with both directions of every undirected edge.

    Returns ``(senders, receivers, weights)``, each of length ``2 * E``, sorted by
    ``(sender, receiver)``. Weights default to 1.0 if an edge has no ``weight`` attribute.
    """
    rows = []
    for u, v, w in G.edges(data=weight, default=1.0):
        rows.append((u, v, w))
        rows.append((v, u, w))
    rows.sort()
    if not rows:
        empty_i = np.zeros(0, dtype=np.int64)
        return empty_i, empty_i.copy(), np.zeros(0, dtype=np.float64)
    s, r, w = zip(*rows, strict=True)
    return np.array(s, dtype=np.int64), np.array(r, dtype=np.int64), np.array(w, dtype=np.float64)
