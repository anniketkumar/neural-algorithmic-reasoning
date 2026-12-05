import math

import pytest
import torch

from nar.data import NARDataset, make_loader
from nar.generate import generate
from nar.losses import dist_loss, parent_accuracy, pointer_loss, reached_loss, total_loss
from nar.model import NARModel

# Two nodes joined by an edge, plus self-loops. Edges: 0->1, 1->0, 0->0, 1->1.
EI = torch.tensor([[0, 1, 0, 1], [1, 0, 0, 1]])


def _valid(*edges):
    v = torch.zeros(4, dtype=torch.bool)
    v[list(edges)] = True
    return v


def test_pointer_loss_zero_when_certain_and_right():
    # Node 0 is the source (self-loop, edge 2), node 1's parent is 0 (edge 0).
    log_p = torch.tensor([0.0, -50.0, 0.0, -50.0])  # P=1 on 0->1 and 0->0
    assert pointer_loss(log_p, EI, _valid(0, 2)).item() == pytest.approx(0.0)


def test_pointer_loss_uniform_is_log_choices():
    log_p = torch.full((4,), math.log(0.5))  # each node has 2 incoming edges
    assert pointer_loss(log_p, EI, _valid(0, 2)).item() == pytest.approx(math.log(2))


def test_pointer_loss_picks_the_target_edge():
    log_p = torch.tensor([-1.0, -2.0, -3.0, -4.0])
    # Targets: node 0 <- 1 (edge 1->0, log -2), node 1 <- 1 (self-loop 1->1, log -4).
    assert pointer_loss(log_p, EI, _valid(1, 3)).item() == pytest.approx(3.0)


def test_pointer_loss_sums_probability_over_valid_parents():
    # Node 1 accepts both incoming edges (0->1 and 1->1), so it pays nothing.
    log_p = torch.tensor([math.log(0.3), 0.0, -50.0, math.log(0.7)])
    loss = pointer_loss(log_p, EI, _valid(0, 3, 1))
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_reached_loss():
    assert reached_loss(torch.tensor([20.0, -20.0]), torch.tensor([1.0, 0.0])).item() < 1e-6
    assert reached_loss(torch.zeros(2), torch.tensor([1.0, 0.0])).item() == pytest.approx(
        math.log(2)
    )


def test_dist_loss_ignores_masked_nodes():
    pred = torch.tensor([1.0, 2.0, 100.0])
    target = torch.tensor([1.0, 4.0, 0.0])
    mask = torch.tensor([1.0, 1.0, 0.0])
    assert dist_loss(pred, target, mask).item() == pytest.approx(2.0)  # (0 + 4) / 2
    assert dist_loss(pred, target, torch.zeros(3)).item() == 0.0


def test_parent_accuracy_accepts_any_valid_parent():
    # Node 0 predicts 1 (valid via edge 1->0), node 1 predicts 0 (not valid).
    assert parent_accuracy(torch.tensor([1, 0]), EI, _valid(1, 3)) == 0.5
    assert parent_accuracy(torch.tensor([1, 0]), EI, _valid(1, 0)) == 1.0


CFG = {
    "algorithms": ["bfs", "bellman_ford"],
    "shard_size": 100,
    "splits": {"train": {"family": "er", "n": [5, 12], "count": 16, "seed": 31}},
}


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    path = tmp_path_factory.mktemp("loss_data")
    generate(CFG, path)
    return path


def _oracle(batch, algo, steps):
    """Predictions that copy the true hints exactly."""
    src, dst = batch.edge_index
    preds = []
    for t in range(steps):
        k = t + 1
        hit = src == batch.hint_parent_index[dst, k]
        p = {
            "parent_log_p": torch.where(hit, 0.0, -1e9),
            "parent": batch.hint_parent_index[:, k],
        }
        if algo == "bfs":
            p["reached_logit"] = (batch.hint_reached[:, k] * 2 - 1) * 50
        else:
            p["dist"] = batch.hint_dist[:, k]
        preds.append(p)
    return preds


@pytest.mark.parametrize("algo", ["bfs", "bellman_ford"])
def test_oracle_gets_zero_loss(root, algo):
    batch = next(iter(make_loader(NARDataset(root, "train", algo), batch_size=16)))
    steps = int(batch.T.max()) - 1
    loss, parts = total_loss(_oracle(batch, algo, steps), batch, algo)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    assert set(parts) == {"hint_parent", "hint_node", "output", "total"}


@pytest.mark.parametrize("algo", ["bfs", "bellman_ford"])
def test_untrained_model_loss_near_uniform_and_drops(root, algo):
    torch.manual_seed(0)
    batch = next(iter(make_loader(NARDataset(root, "train", algo), batch_size=16)))
    steps = int(batch.T.max()) - 1
    model = NARModel(algo, h=32)
    # Before training the parent loss is close to log(#incoming edges), averaged.
    _, parts = total_loss(model(batch, steps), batch, algo)
    deg = torch.bincount(batch.edge_index[1]).float()
    assert parts["output"] == pytest.approx(deg.log().mean().item(), rel=0.3)
    # A few dozen Adam steps on this one batch must reduce the loss a lot.
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        loss, _ = total_loss(model(batch, steps), batch, algo)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first


@pytest.mark.parametrize("algo", ["bfs", "bellman_ford"])
def test_hints_off_uses_only_the_output_loss(root, algo):
    torch.manual_seed(0)
    batch = next(iter(make_loader(NARDataset(root, "train", algo), batch_size=16)))
    steps = int(batch.T.max()) - 1
    preds = NARModel(algo, h=32)(batch, steps)
    on, parts_on = total_loss(preds, batch, algo, hints=True)
    off, parts_off = total_loss(preds, batch, algo, hints=False)
    assert off.item() == pytest.approx(parts_off["output"])
    assert on.item() > off.item()
    # The hint parts are still logged with hints off, with the same values.
    assert parts_off["hint_parent"] == pytest.approx(parts_on["hint_parent"])

    # Scrambling a middle step's hints changes the loss only when hints are on.
    k = 1
    scrambled = batch.clone()
    scrambled.hint_parent_valid = batch.hint_parent_valid.clone()
    scrambled.hint_parent_valid[:, k] = ~batch.hint_parent_valid[:, k]
    assert total_loss(preds, scrambled, algo, hints=False)[0].item() == pytest.approx(off.item())
    assert total_loss(preds, scrambled, algo, hints=True)[0].item() != pytest.approx(on.item())
