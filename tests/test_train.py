import csv

import pytest
import torch

from nar.data import NARDataset, make_loader
from nar.generate import generate
from nar.losses import parent_accuracy, total_loss
from nar.model import NARModel
from nar.train import build_config, load_model, parent_accuracy_on, set_seed, steps_for, train

CFG = {
    "algorithms": ["bfs", "bellman_ford"],
    "shard_size": 100,
    "splits": {
        "train": {"family": "er", "n": [5, 10], "count": 48, "seed": 41},
        "val": {"family": "er", "n": 10, "count": 16, "seed": 42},
    },
}


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    path = tmp_path_factory.mktemp("train_data")
    generate(CFG, path)
    return path


@pytest.mark.parametrize("algo", ["bfs", "bellman_ford"])
def test_overfit_one_batch(root, algo):
    """The most useful sanity check: the model must be able to memorise 16 graphs."""
    set_seed(0)
    batch = next(iter(make_loader(NARDataset(root, "train", algo), batch_size=16)))
    model = NARModel(algo, h=64)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(300):
        loss, _ = total_loss(model(batch, steps_for(batch)), batch, algo)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(batch, steps_for(batch))[-1]["parent"]
    assert parent_accuracy(pred, batch.edge_index, batch.parent_valid) > 0.97


def test_train_writes_outputs_and_reloads(root, tmp_path):
    cfg = build_config(
        [
            "--algo",
            "bfs",
            "--out",
            str(tmp_path / "run"),
            "--data",
            str(root),
            "--epochs",
            "2",
            "--hidden",
            "32",
            "--batch-size",
            "8",
        ]
    )
    result = train(cfg)
    run = tmp_path / "run"
    assert (run / "config.json").exists() and (run / "best.pt").exists()
    rows = list(csv.DictReader(open(run / "log.csv")))
    assert [r["epoch"] for r in rows] == ["1", "2"]
    model = load_model(run / "best.pt")
    val = make_loader(NARDataset(root, "val", "bfs"), 64)
    assert parent_accuracy_on(model, val, torch.device("cpu")) == pytest.approx(
        result["best_val_parent_acc"]
    )


def test_cli_overrides_config(tmp_path):
    cfg = build_config(
        [
            "--algo",
            "bellman_ford",
            "--out",
            "x",
            "--epochs",
            "3",
            "--max-train-graphs",
            "100",
            "--aggr",
            "sum",
        ]
    )
    assert cfg["epochs"] == 3 and cfg["max_train_graphs"] == 100 and cfg["aggr"] == "sum"
    assert cfg["lr"] == 0.001  # untouched values come from configs/train_v1.yaml
