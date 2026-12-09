import pytest
import torch
from torch_geometric.data import Batch

from nar.data import NARDataset, make_loader, record_to_data
from nar.generate import generate, load_split

CFG = {
    "algorithms": ["bfs", "bellman_ford"],
    "shard_size": 100,
    "splits": {
        "train": {"family": "er", "n": [5, 12], "count": 40, "seed": 11},
        "tree": {"family": "tree", "n": 10, "count": 10, "seed": 12},
    },
}


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    generate(CFG, path)
    return path


@pytest.mark.parametrize("algo", ["bfs", "bellman_ford"])
def test_single_graph_shapes(root, algo):
    rec = load_split(root, "train")[0]
    n, E2, T = rec["n"], rec["edge_index"].shape[1], rec[f"{algo}/T"]
    d = record_to_data(rec, algo, T_pad=T + 3)
    assert d.num_nodes == n
    assert d.x.shape == (n, 1) and d.x.sum() == 1 and d.x[rec["source"], 0] == 1
    assert d.edge_index.shape == (2, E2 + n)
    assert d.edge_attr.shape == (E2 + n, 1)
    assert d.parent_index.shape == (n,)
    assert d.hint_parent_index.shape == (n, T + 3)
    assert d.T.tolist() == [T]
    if algo == "bfs":
        assert d.hint_reached.shape == (n, T + 3)
        assert not hasattr(d, "hint_dist") or d.hint_dist is None
    else:
        assert d.hint_dist.shape == d.hint_dist_mask.shape == (n, T + 3)


def test_self_loops_have_zero_weight(root):
    rec = load_split(root, "train")[0]
    d = record_to_data(rec, "bellman_ford")
    src, dst = d.edge_index
    loops = src == dst
    assert loops.sum() == d.num_nodes
    assert sorted(src[loops].tolist()) == list(range(d.num_nodes))
    assert (d.edge_attr[loops] == 0).all()


@pytest.mark.parametrize("algo", ["bfs", "bellman_ford"])
def test_padding_repeats_last_state(root, algo):
    rec = load_split(root, "train")[3]
    T = rec[f"{algo}/T"]
    d = record_to_data(rec, algo, T_pad=T + 4)
    p = d.hint_parent_index
    assert torch.equal(p[:, :T], rec[f"{algo}/hints/parent"].T)
    for t in range(T, T + 4):
        assert torch.equal(p[:, t], p[:, T - 1])
    assert torch.equal(p[:, -1], d.parent_index)


def test_no_inf_and_mask_matches(root):
    for rec in load_split(root, "train"):
        d = record_to_data(rec, "bellman_ford")
        assert torch.isfinite(d.hint_dist).all()
        raw = rec["bellman_ford/hints/dist"].T
        assert torch.equal(d.hint_dist_mask.bool(), torch.isfinite(raw))
        assert torch.equal(d.hint_dist[d.hint_dist_mask.bool()], raw[torch.isfinite(raw)])


def test_t_pad_too_small_raises(root):
    rec = load_split(root, "train")[0]
    with pytest.raises(ValueError):
        record_to_data(rec, "bfs", T_pad=rec["bfs/T"] - 1)


@pytest.mark.parametrize("algo", ["bfs", "bellman_ford"])
def test_batching_shifts_node_ids(root, algo):
    recs = load_split(root, "train")[:2]
    T_pad = max(r[f"{algo}/T"] for r in recs)
    a, b = (record_to_data(r, algo, T_pad) for r in recs)
    batch = Batch.from_data_list([a, b])
    na = a.num_nodes
    assert batch.num_nodes == na + b.num_nodes
    # Node-first concatenation, ids of graph 2 shifted by graph 1's size.
    assert batch.hint_parent_index.shape == (na + b.num_nodes, T_pad)
    assert torch.equal(batch.parent_index[:na], a.parent_index)
    assert torch.equal(batch.parent_index[na:], b.parent_index + na)
    assert torch.equal(batch.hint_parent_index[na:], b.hint_parent_index + na)
    assert torch.equal(batch.edge_index[:, a.edge_index.shape[1] :], b.edge_index + na)
    assert batch.T.tolist() == [a.T.item(), b.T.item()]
    assert batch.batch.tolist() == [0] * na + [1] * b.num_nodes


@pytest.mark.parametrize("algo", ["bfs", "bellman_ford"])
def test_every_parent_target_is_an_incoming_edge(root, algo):
    # The pointer decoder can only choose among incoming edges (self-loop included),
    # so every target parent, at every step, must be one of them.
    ds = NARDataset(root, "train", algo)
    batch = next(iter(make_loader(ds, batch_size=len(ds))))
    edges = set(zip(batch.edge_index[0].tolist(), batch.edge_index[1].tolist(), strict=True))
    for t in range(ds.T_pad):
        for v, p in enumerate(batch.hint_parent_index[:, t].tolist()):
            assert (p, v) in edges


def test_dataset_pads_to_split_max(root):
    ds = NARDataset(root, "tree", "bellman_ford")
    assert len(ds) == 10
    assert ds.T_pad == max(int(g.T) for g in ds)
    assert all(g.hint_parent_index.shape[1] == ds.T_pad for g in ds)


def test_loader_seeded_shuffle_is_reproducible(root):
    ds = NARDataset(root, "train", "bfs")

    def order(seed):
        return [b.T.tolist() + [b.num_nodes] for b in make_loader(ds, 8, True, seed)]

    assert order(0) == order(0)


def test_bad_algo(root):
    with pytest.raises(ValueError):
        record_to_data(load_split(root, "train")[0], "dijkstra")


def test_bfs_valid_parents_include_v0_choice_and_all_ties(root):
    import networkx as nx

    for rec in load_split(root, "train"):
        d = record_to_data(rec, "bfs")
        src, dst = d.edge_index
        G = nx.Graph(rec["edge_index"].T.tolist())
        dist = nx.single_source_shortest_path_length(G, rec["source"])
        for t in range(d.hint_parent_valid.shape[1]):
            valid = d.hint_parent_valid[:, t]
            for v in range(d.num_nodes):
                chosen = {int(u) for u in src[(dst == v) & valid]}
                assert int(d.hint_parent_index[v, t]) in chosen  # v0's pick is accepted
                if v == rec["source"] or dist[v] > t:
                    assert chosen == {v}
                else:
                    assert chosen == {u for u in G.neighbors(v) if dist[u] == dist[v] - 1}


def test_bellman_ford_valid_parent_is_unique(root):
    for rec in load_split(root, "train"):
        d = record_to_data(rec, "bellman_ford")
        dst = d.edge_index[1]
        for t in range(d.hint_parent_valid.shape[1]):
            counts = torch.bincount(dst[d.hint_parent_valid[:, t]], minlength=d.num_nodes)
            assert (counts == 1).all()


def test_valid_masks_batch_along_edges(root):
    recs = load_split(root, "train")[:2]
    a, b = (record_to_data(r, "bfs", 8) for r in recs)
    batch = Batch.from_data_list([a, b])
    assert batch.hint_parent_valid.shape == (a.edge_index.shape[1] + b.edge_index.shape[1], 8)
    assert torch.equal(batch.parent_valid[a.edge_index.shape[1] :], b.parent_valid)


@pytest.fixture(scope="module")
def split_root(tmp_path_factory):
    path = tmp_path_factory.mktemp("disconnected")
    cfg = {
        "algorithms": ["bfs", "bellman_ford"],
        "shard_size": 100,
        "splits": {
            "s": {
                "family": "er",
                "n": 24,
                "count": 20,
                "seed": 13,
                "avg_degree": 1.2,
                "connected": False,
            },
        },
    }
    generate(cfg, path)
    return path


@pytest.mark.parametrize("algo", ["bfs", "bellman_ford"])
def test_unreached_nodes_point_to_themselves(split_root, algo):
    import networkx as nx

    recs = load_split(split_root, "s")
    assert sum(not r["connected"] for r in recs) >= 15
    for rec in recs:
        d = record_to_data(rec, algo, T_pad=rec[f"{algo}/T"] + 2)
        src, dst = d.edge_index
        G = nx.Graph()
        G.add_nodes_from(range(rec["n"]))
        G.add_edges_from(rec["edge_index"].T.tolist())
        reach = nx.node_connected_component(G, rec["source"])
        for t in range(d.hint_parent_valid.shape[1]):
            valid = d.hint_parent_valid[:, t]
            counts = torch.bincount(dst[valid], minlength=d.num_nodes)
            assert (counts >= 1).all()  # every node has at least one acceptable parent
            for v in set(range(d.num_nodes)) - reach:
                assert {int(u) for u in src[(dst == v) & valid]} == {v}
                assert int(d.hint_parent_index[v, t]) == v


def test_exact_mode_accepts_only_v0_parent(root):
    for rec in load_split(root, "train"):
        ties = record_to_data(rec, "bfs")
        exact = record_to_data(rec, "bfs", valid_parents="exact")
        src, dst = exact.edge_index
        for t in range(exact.hint_parent_valid.shape[1]):
            valid = exact.hint_parent_valid[:, t]
            counts = torch.bincount(dst[valid], minlength=exact.num_nodes)
            assert (counts == 1).all()  # exactly one acceptable parent per node
            assert torch.equal(src[valid][torch.argsort(dst[valid])], exact.hint_parent_index[:, t])
            assert not (valid & ~ties.hint_parent_valid[:, t]).any()  # a subset of "ties"
    # Bellman-Ford is exact either way.
    rec = load_split(root, "train")[0]
    a = record_to_data(rec, "bellman_ford")
    b = record_to_data(rec, "bellman_ford", valid_parents="exact")
    assert torch.equal(a.hint_parent_valid, b.hint_parent_valid)


def test_bad_valid_parents_mode(root):
    with pytest.raises(ValueError):
        record_to_data(load_split(root, "train")[0], "bfs", valid_parents="loose")
