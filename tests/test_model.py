import pytest
import torch

from nar.model import AGGREGATIONS, Processor

H = 16


def _toy(n=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    # A path 0-1-2-3-4 in both directions, plus self-loops.
    und = [(i, i + 1) for i in range(n - 1)]
    edges = und + [(v, u) for u, v in und] + [(i, i) for i in range(n)]
    edge_index = torch.tensor(edges).T
    hid = torch.randn(n, H, generator=g)
    z = torch.randn(n, H, generator=g)
    e = torch.randn(edge_index.shape[1], H, generator=g)
    return hid, z, e, edge_index


@pytest.mark.parametrize("aggr", AGGREGATIONS)
def test_shape_and_finite(aggr):
    torch.manual_seed(0)
    hid, z, e, ei = _toy()
    out = Processor(H, aggr)(hid, z, e, ei)
    assert out.shape == hid.shape
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("aggr", AGGREGATIONS)
def test_edge_order_does_not_matter(aggr):
    # Neighbours have no natural order, so shuffling the edge list must not change anything.
    torch.manual_seed(0)
    proc = Processor(H, aggr)
    hid, z, e, ei = _toy()
    perm = torch.randperm(ei.shape[1], generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(proc(hid, z, e, ei), proc(hid, z, e[perm], ei[:, perm]))


def test_one_step_only_sees_neighbours():
    # After one step, node 0's state may depend on nodes 0 and 1 only, not on node 4.
    torch.manual_seed(0)
    proc = Processor(H, "max")
    hid, z, e, ei = _toy()
    before = proc(hid, z, e, ei)
    hid2 = hid.clone()
    hid2[4] += 10.0
    after = proc(hid2, z, e, ei)
    torch.testing.assert_close(before[:3], after[:3])  # nodes 0-2 are > 1 hop from 4
    assert not torch.allclose(before[3], after[3])  # node 3 is a neighbour of 4


def test_gradients_reach_all_weights():
    torch.manual_seed(0)
    proc = Processor(H, "max")
    hid, z, e, ei = _toy()
    proc(hid, z, e, ei).sum().backward()
    for name, p in proc.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_bad_aggr():
    with pytest.raises(ValueError):
        Processor(H, "median")


# ---- Task 3: decoders and the full model ----

from nar.data import NARDataset, make_loader  # noqa: E402
from nar.generate import generate  # noqa: E402
from nar.model import NARModel, group_argmax, group_log_softmax  # noqa: E402

CFG = {
    "algorithms": ["bfs", "bellman_ford"],
    "shard_size": 100,
    "splits": {"train": {"family": "er", "n": [5, 12], "count": 24, "seed": 21}},
}


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    path = tmp_path_factory.mktemp("model_data")
    generate(CFG, path)
    return path


def test_group_log_softmax_matches_per_group_softmax():
    scores = torch.tensor([1.0, 2.0, 3.0, 0.5, -1.0])
    group = torch.tensor([0, 0, 1, 1, 1])
    out = group_log_softmax(scores, group, 2)
    torch.testing.assert_close(out[:2], torch.log_softmax(scores[:2], 0))
    torch.testing.assert_close(out[2:], torch.log_softmax(scores[2:], 0))


def test_group_log_softmax_is_stable_for_huge_scores():
    out = group_log_softmax(torch.tensor([1000.0, 999.0]), torch.tensor([0, 0]), 1)
    assert torch.isfinite(out).all()


def test_group_argmax_breaks_ties_by_lowest_value():
    scores = torch.tensor([5.0, 5.0, 1.0, 2.0])
    group = torch.tensor([0, 0, 1, 1])
    values = torch.tensor([7, 3, 4, 9])
    assert group_argmax(scores, group, values, 2).tolist() == [3, 9]


@pytest.mark.parametrize("algo", ["bfs", "bellman_ford"])
def test_model_output_shapes(root, algo):
    torch.manual_seed(0)
    ds = NARDataset(root, "train", algo)
    batch = next(iter(make_loader(ds, batch_size=8)))
    model = NARModel(algo, h=H)
    steps = int(batch.T.max()) - 1
    preds = model(batch, steps)
    N, M = batch.num_nodes, batch.edge_index.shape[1]
    assert len(preds) == steps
    key = "reached_logit" if algo == "bfs" else "dist"
    for p in preds:
        assert set(p) == {"parent_log_p", "parent", key}
        assert p["parent_log_p"].shape == (M,)
        assert p["parent"].shape == (N,)
        assert p[key].shape == (N,)


def test_pointer_probabilities_sum_to_one_per_node(root):
    torch.manual_seed(0)
    ds = NARDataset(root, "train", "bellman_ford")
    batch = next(iter(make_loader(ds, batch_size=8)))
    p = NARModel("bellman_ford", h=H)(batch, 2)[-1]
    dst = batch.edge_index[1]
    totals = torch.zeros(batch.num_nodes).index_add_(0, dst, p["parent_log_p"].exp())
    torch.testing.assert_close(totals, torch.ones(batch.num_nodes))


def test_predicted_parent_is_an_incoming_neighbour(root):
    torch.manual_seed(0)
    ds = NARDataset(root, "train", "bfs")
    batch = next(iter(make_loader(ds, batch_size=8)))
    parent = NARModel("bfs", h=H)(batch, 3)[-1]["parent"]
    edges = set(zip(batch.edge_index[0].tolist(), batch.edge_index[1].tolist(), strict=True))
    assert all((int(u), v) in edges for v, u in enumerate(parent))
    # Never points into another graph of the batch.
    assert torch.equal(batch.batch[parent], batch.batch)


def test_model_backward_reaches_every_weight(root):
    torch.manual_seed(0)
    ds = NARDataset(root, "train", "bellman_ford")
    batch = next(iter(make_loader(ds, batch_size=8)))
    model = NARModel("bellman_ford", h=H)
    preds = model(batch, 3)
    loss = sum(-p["parent_log_p"].mean() + p["dist"].pow(2).mean() for p in preds)
    loss.backward()
    for name, prm in model.named_parameters():
        if name == "pointer.score.2.bias":
            # Adding a constant to every score doesn't change a softmax, so this bias
            # correctly gets zero gradient.
            continue
        assert prm.grad is not None and prm.grad.abs().sum() > 0, name


def test_default_size_is_small():
    n_params = sum(p.numel() for p in NARModel("bfs").parameters())
    assert 150_000 < n_params < 300_000


def test_bad_steps_and_algo():
    with pytest.raises(ValueError):
        NARModel("dfs")
    with pytest.raises(ValueError):
        NARModel("bfs", h=H)(None, 0)


def test_first_step_sees_neighbour_inputs():
    # With a zero starting state, one step must already carry the sender's inputs
    # (e.g. "I am the source") to its neighbours; otherwise every hint lags one hop.
    torch.manual_seed(0)
    proc = Processor(H, "max")
    _, z, e, ei = _toy()
    hid0 = torch.zeros_like(z)
    z2 = z.clone()
    z2[0] += 5.0
    torch.testing.assert_close(proc(hid0, z, e, ei)[2:], proc(hid0, z2, e, ei)[2:])
    assert not torch.allclose(proc(hid0, z, e, ei)[1], proc(hid0, z2, e, ei)[1])


def test_gating_off_by_default_and_adds_one_mlp():
    plain, gated = Processor(H, "max"), Processor(H, "max", gating=True)
    assert not plain.gating and not hasattr(plain, "gate")
    extra = sum(p.numel() for p in gated.parameters()) - sum(p.numel() for p in plain.parameters())
    assert extra == sum(p.numel() for p in gated.gate.parameters())
    assert extra == (3 * H * H + H) + (H * H + H)


def test_gate_starts_mostly_closed():
    torch.manual_seed(0)
    proc = Processor(H, "max", gating=True)
    hid, z, e, ei = _toy()
    with torch.no_grad():
        inp_scale = proc(hid, z, e, ei) - hid
        # About 5% of the candidate gets through at the start, so the state barely moves
        # compared with an ungated update.
        plain = Processor(H, "max")
        plain.load_state_dict({k: v for k, v in proc.state_dict().items() if "gate" not in k})
        assert inp_scale.abs().mean() < 0.2 * (plain(hid, z, e, ei) - hid).abs().mean()


def test_closed_gate_keeps_state_and_open_gate_matches_ungated():
    torch.manual_seed(0)
    gated, plain = Processor(H, "max", gating=True), Processor(H, "max")
    plain.load_state_dict({k: v for k, v in gated.state_dict().items() if "gate" not in k})
    hid, z, e, ei = _toy()
    with torch.no_grad():
        gated.gate[-1].bias.fill_(-50.0)  # sigmoid ~ 0: keep the old state
        assert torch.allclose(gated(hid, z, e, ei), hid, atol=1e-5)
        gated.gate[-1].bias.fill_(50.0)  # sigmoid ~ 1: plain update
        assert torch.allclose(gated(hid, z, e, ei), plain(hid, z, e, ei), atol=1e-5)


def test_gated_gradients_reach_all_weights():
    torch.manual_seed(0)
    proc = Processor(H, "max", gating=True)
    hid, z, e, ei = _toy()
    proc(hid, z, e, ei).sum().backward()
    for name, p in proc.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
