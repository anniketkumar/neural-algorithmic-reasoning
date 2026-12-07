import math

import networkx as nx
import numpy as np
import pytest

from nar.graphs import FAMILIES, SamplingError, er_edge_prob, sample_graph


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("n", [1, 2, 3, 8, 16, 64])
def test_connected_undirected_weighted(family, n):
    rng = np.random.default_rng(0)
    for _ in range(20):
        G = sample_graph(n, family, rng)
        assert not G.is_directed()
        assert nx.is_connected(G)
        assert sorted(G.nodes) == list(range(G.number_of_nodes()))
        assert nx.number_of_selfloops(G) == 0
        for _, _, w in G.edges(data="w"):
            assert 0.0 <= w <= 1.0
        assert G.graph["family"] == family


@pytest.mark.parametrize("n", [1, 2, 3, 8, 16, 64])
def test_sizes(n):
    rng = np.random.default_rng(1)
    assert sample_graph(n, "er", rng).number_of_nodes() == n
    assert sample_graph(n, "tree", rng).number_of_nodes() == n
    k = round(math.sqrt(n))
    assert sample_graph(n, "grid", rng).number_of_nodes() == k * k


def test_tree_has_n_minus_1_edges():
    rng = np.random.default_rng(2)
    for n in [2, 5, 50]:
        G = sample_graph(n, "tree", rng)
        assert G.number_of_edges() == n - 1
        assert nx.is_tree(G)


def test_grid_degrees():
    G = sample_graph(16, "grid", np.random.default_rng(3))
    assert sorted(d for _, d in G.degree) == [2] * 4 + [3] * 8 + [4] * 4


def test_relabelling_shuffles_grid():
    # Without relabelling, node 0 is always a corner. It should not always be one here.
    rng = np.random.default_rng(4)
    degrees_of_0 = {sample_graph(16, "grid", rng).degree[0] for _ in range(30)}
    assert degrees_of_0 != {2}


def test_weight_range():
    G = sample_graph(64, "er", np.random.default_rng(5), w_range=(10.0, 20.0))
    ws = [w for _, _, w in G.edges(data="w")]
    assert min(ws) >= 10.0 and max(ws) <= 20.0


def test_reproducible():
    def edges(seed):
        G = sample_graph(32, "er", np.random.default_rng(seed))
        return sorted(G.edges(data="w"))

    assert edges(7) == edges(7)
    assert edges(7) != edges(8)


def test_avg_degree_controls_density():
    rng = np.random.default_rng(6)
    n = 128
    means = []
    for d in (4.0, 16.0):
        degs = [
            2 * sample_graph(n, "er", rng, avg_degree=d).number_of_edges() / n for _ in range(10)
        ]
        means.append(np.mean(degs))
    assert means[0] == pytest.approx(4.0, rel=0.25)
    assert means[1] == pytest.approx(16.0, rel=0.15)


def test_er_edge_prob():
    assert er_edge_prob(1) == 0.0
    assert er_edge_prob(2) == pytest.approx(math.log(2))
    assert er_edge_prob(101, avg_degree=10) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        er_edge_prob(10, avg_degree=0)


def test_sampling_error_when_too_sparse():
    with pytest.raises(SamplingError):
        sample_graph(50, "er", np.random.default_rng(9), p=0.001, max_tries=5)


@pytest.mark.parametrize(
    "kwargs",
    [dict(n=0), dict(n=5, family="nope"), dict(n=5, w_range=(1.0, 0.0))],
)
def test_bad_args(kwargs):
    with pytest.raises(ValueError):
        sample_graph(rng=np.random.default_rng(0), **kwargs)


def test_disconnected_er_kept_as_sampled():
    rng = np.random.default_rng(0)
    graphs = [sample_graph(64, "er", rng, avg_degree=1.5, connected=False) for _ in range(20)]
    assert all(G.number_of_nodes() == 64 and G.graph["retries"] == 0 for G in graphs)
    assert sum(not nx.is_connected(G) for G in graphs) >= 15


def test_disconnected_flag_ignored_for_grid_and_tree():
    rng = np.random.default_rng(0)
    for family in ("grid", "tree"):
        assert nx.is_connected(sample_graph(16, family, rng, connected=False))
