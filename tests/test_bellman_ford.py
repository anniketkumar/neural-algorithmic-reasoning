import math

import networkx as nx
import numpy as np
import pytest

from nar.algorithms.bellman_ford import bellman_ford_with_hints
from nar.algorithms.bfs import bfs_with_hints
from nar.graphs import FAMILIES, sample_graph


def _random_cases(count=500, seed=0, w_range=(0.0, 1.0)):
    rng = np.random.default_rng(seed)
    for i in range(count):
        family = FAMILIES[i % len(FAMILIES)]
        n = int(rng.integers(2, 65))
        G = sample_graph(n, family, rng, w_range=w_range)
        yield G, int(rng.integers(G.number_of_nodes()))


def _hop_limited(G, s, t):
    """Shortest distance using at most t edges, by plain-Python dynamic programming."""
    n = G.number_of_nodes()
    d = [math.inf] * n
    d[s] = 0.0
    for _ in range(t):
        nd = d[:]
        for u, v, w in G.edges(data="w"):
            nd[v] = min(nd[v], d[u] + w)
            nd[u] = min(nd[u], d[v] + w)
        d = nd
    return np.array(d)


def test_matches_networkx():
    for G, s in _random_cases():
        tr = bellman_ford_with_hints(G, s)
        ref = nx.single_source_dijkstra_path_length(G, s, weight="w")
        n = G.number_of_nodes()
        expected = np.array([ref[v] for v in range(n)])
        np.testing.assert_allclose(tr.hints["dist"][-1], expected, rtol=1e-9, atol=1e-12)


def test_parents_form_shortest_path_tree():
    for G, s in _random_cases(count=300, seed=1):
        tr = bellman_ford_with_hints(G, s)
        dist = tr.hints["dist"][-1]
        for v in G.nodes:
            p = int(tr.output[v])
            if v == s:
                assert p == s
                continue
            assert G.has_edge(p, v)
            assert dist[v] == dist[p] + G[p][v]["w"]  # exact: that's how dist[v] was set


def test_each_round_is_hop_limited_shortest_path():
    for G, s in _random_cases(count=100, seed=2):
        tr = bellman_ford_with_hints(G, s)
        for t in range(tr.T):
            np.testing.assert_allclose(tr.hints["dist"][t], _hop_limited(G, s, t), rtol=1e-12)


def test_hint_invariants():
    for G, s in _random_cases(count=200, seed=3):
        tr = bellman_ford_with_hints(G, s)
        dist, parent = tr.hints["dist"], tr.hints["parent"]
        n = G.number_of_nodes()
        assert dist.shape == parent.shape == (tr.T, n)
        assert 1 <= tr.T <= n
        # Step 0: only the source has a finite distance; no parents yet.
        assert dist[0, s] == 0.0 and np.isfinite(dist[0]).sum() == 1
        assert (parent[0] == np.arange(n)).all()
        # Distances never increase, and every recorded step changes something.
        assert (dist[1:] <= dist[:-1]).all()
        for t in range(1, tr.T):
            assert (dist[t] < dist[t - 1]).any()
        # A parent changes only when the distance strictly improves.
        for t in range(1, tr.T):
            changed = parent[t] != parent[t - 1]
            assert (dist[t][changed] < dist[t - 1][changed]).all()
        # Unreached nodes have no parent; everything is reached at the end.
        assert ((parent == np.arange(n)) | np.isfinite(dist)).all()
        assert np.isfinite(dist[-1]).all()
        assert (parent[-1] == tr.output).all()


def test_unit_weights_match_bfs():
    rng = np.random.default_rng(4)
    for i in range(200):
        G = sample_graph(int(rng.integers(2, 65)), FAMILIES[i % 3], rng, w_range=(1.0, 1.0))
        s = int(rng.integers(G.number_of_nodes()))
        bf, bfs = bellman_ford_with_hints(G, s), bfs_with_hints(G, s)
        assert bf.T == bfs.T
        assert (bf.output == bfs.output).all()


def test_takes_longer_path_with_fewer_weight():
    # 0-1 costs 10 directly, or 1+1 via 2: round 1 sets parent 0, round 2 switches to 2.
    G = nx.Graph()
    G.add_edge(0, 1, w=10.0)
    G.add_edge(0, 2, w=1.0)
    G.add_edge(2, 1, w=1.0)
    tr = bellman_ford_with_hints(G, 0)
    assert tr.hints["dist"].tolist() == [[0, math.inf, math.inf], [0, 10, 1], [0, 2, 1]]
    assert tr.hints["parent"].tolist() == [[0, 1, 2], [0, 0, 0], [0, 2, 0]]
    assert tr.output.tolist() == [0, 2, 0]


def test_tie_breaking_lowest_id():
    # 3 is reachable at cost 2 via 1 or via 2 in the same round: pick 1.
    G = nx.Graph()
    for u, v in [(0, 1), (0, 2), (1, 3), (2, 3)]:
        G.add_edge(u, v, w=1.0)
    assert bellman_ford_with_hints(G, 0).output.tolist() == [0, 0, 0, 1]


def test_zero_weights():
    G = nx.path_graph(5)
    nx.set_edge_attributes(G, 0.0, "w")
    tr = bellman_ford_with_hints(G, 2)
    assert (tr.hints["dist"][-1] == 0).all()
    assert tr.output.tolist() == [1, 2, 2, 2, 3]


def test_single_node():
    G = nx.Graph()
    G.add_node(0)
    tr = bellman_ford_with_hints(G, 0)
    assert tr.T == 1 and tr.output.tolist() == [0]


def test_bad_inputs():
    G = nx.path_graph(3)
    nx.set_edge_attributes(G, 1.0, "w")
    with pytest.raises(ValueError):
        bellman_ford_with_hints(G, 5)
    G[0][1]["w"] = -1.0
    with pytest.raises(ValueError):
        bellman_ford_with_hints(G, 0)
