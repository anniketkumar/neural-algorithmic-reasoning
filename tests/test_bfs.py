import networkx as nx
import numpy as np
import pytest

from nar.algorithms.bfs import bfs_with_hints
from nar.graphs import FAMILIES, edge_arrays, sample_graph


def _random_cases(count=500, seed=0):
    rng = np.random.default_rng(seed)
    for i in range(count):
        family = FAMILIES[i % len(FAMILIES)]
        n = int(rng.integers(2, 65))
        G = sample_graph(n, family, rng)
        yield G, int(rng.integers(G.number_of_nodes()))


def _depths_from_parents(parent, source):
    depth = np.full(len(parent), -1)
    for v in range(len(parent)):
        d, u = 0, v
        while u != source:
            u = parent[u]
            d += 1
            assert d <= len(parent), "parent pointers contain a cycle"
        depth[v] = d
    return depth


def test_matches_networkx():
    for G, s in _random_cases():
        tr = bfs_with_hints(G, s)
        ref = nx.single_source_shortest_path_length(G, s)
        n = G.number_of_nodes()
        expected = np.array([ref[v] for v in range(n)])

        # Every node reached, and tree depths equal true BFS distances.
        assert tr.hints["reached"][-1].all()
        assert (_depths_from_parents(tr.output, s) == expected).all()
        # First step at which each node is reached equals its distance.
        assert (tr.hints["reached"].argmax(axis=0) == expected).all()
        # T = eccentricity + 1.
        assert tr.T == expected.max() + 1


def test_parents_are_lowest_id_valid_neighbours():
    for G, s in _random_cases(count=200, seed=1):
        tr = bfs_with_hints(G, s)
        dist = nx.single_source_shortest_path_length(G, s)
        for v in G.nodes:
            if v == s:
                assert tr.output[v] == s
                continue
            candidates = [u for u in G.neighbors(v) if dist[u] == dist[v] - 1]
            assert tr.output[v] == min(candidates)


def test_hint_invariants():
    for G, s in _random_cases(count=200, seed=2):
        tr = bfs_with_hints(G, s)
        reached, parent = tr.hints["reached"], tr.hints["parent"]
        n = G.number_of_nodes()
        assert reached.shape == parent.shape == (tr.T, n)
        # Step 0: only the source, everyone points to themselves.
        assert reached[0].sum() == 1 and reached[0, s] == 1
        assert (parent[0] == np.arange(n)).all()
        # Reached never turns off; a parent never changes once set.
        assert (np.diff(reached.astype(int), axis=0) >= 0).all()
        for t in range(1, tr.T):
            was = reached[t - 1].astype(bool)
            assert (parent[t][was] == parent[t - 1][was]).all()
            # Each step reaches at least one new node.
            assert reached[t].sum() > reached[t - 1].sum()
        # Unreached nodes have no parent yet.
        assert ((parent == np.arange(n)) | (reached == 1)).all()
        # Final hint equals the output.
        assert (parent[-1] == tr.output).all()


def test_single_node():
    G = nx.Graph()
    G.add_node(0)
    tr = bfs_with_hints(G, 0)
    assert tr.T == 1
    assert tr.output.tolist() == [0]


def test_path_graph_is_longest_trace():
    G = nx.path_graph(10)
    tr = bfs_with_hints(G, 0)
    assert tr.T == 10
    assert tr.output.tolist() == [0, 0, 1, 2, 3, 4, 5, 6, 7, 8]


@pytest.mark.parametrize("source,expected_T", [(0, 2), (3, 3)])
def test_star(source, expected_T):
    G = nx.star_graph(5)  # centre is node 0
    assert bfs_with_hints(G, source).T == expected_T


def test_tie_breaking_on_cycle():
    # On a 4-cycle from 0, node 2 is reached via 1 or 3 at the same step: pick 1.
    tr = bfs_with_hints(nx.cycle_graph(4), 0)
    assert tr.output.tolist() == [0, 0, 1, 0]


def test_bad_source():
    with pytest.raises(ValueError):
        bfs_with_hints(nx.path_graph(3), 3)


def test_edge_arrays_both_directions():
    G = nx.Graph()
    G.add_edge(0, 2, w=0.5)
    G.add_edge(1, 2, w=0.25)
    s, r, w = edge_arrays(G)
    assert list(zip(s.tolist(), r.tolist(), w.tolist(), strict=True)) == [
        (0, 2, 0.5),
        (1, 2, 0.25),
        (2, 0, 0.5),
        (2, 1, 0.25),
    ]
