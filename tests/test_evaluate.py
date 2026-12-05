import json

import pytest
import torch

from nar.data import NARDataset
from nar.evaluate import evaluate_split, main
from nar.generate import generate
from nar.model import NARModel
from nar.train import build_config, train

CFG = {
    "algorithms": ["bfs", "bellman_ford"],
    "shard_size": 100,
    "splits": {
        "train": {"family": "er", "n": [5, 10], "count": 32, "seed": 51},
        "val": {"family": "er", "n": 10, "count": 8, "seed": 52},
        "test_a": {"family": "er", "n": 10, "count": 8, "seed": 53},
        "test_b": {"family": "er", "n": 20, "count": 6, "seed": 54},
    },
}


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    path = tmp_path_factory.mktemp("eval_data")
    generate(CFG, path)
    return path


class Oracle(torch.nn.Module):
    """Returns the true hints as predictions, so every metric should be perfect."""

    def __init__(self, algo):
        super().__init__()
        self.algo = algo

    def forward(self, batch, steps):
        preds = []
        for t in range(steps):
            k = t + 1
            p = {"parent": batch.hint_parent_index[:, k]}
            if self.algo == "bfs":
                p["reached_logit"] = batch.hint_reached[:, k] * 2 - 1
            else:
                p["dist"] = batch.hint_dist[:, k]
            preds.append(p)
        return preds


@pytest.mark.parametrize("algo", ["bfs", "bellman_ford"])
def test_oracle_scores_perfectly(root, algo):
    r = evaluate_split(Oracle(algo), NARDataset(root, "test_b", algo), torch.device("cpu"))
    assert r["graphs"] == 6 and r["nodes"] == 120 and r["n_mean"] == 20
    assert r["parent_acc"] == r["v0_parent_acc"] == r["graph_exact"] == 1.0
    assert all(a == 1.0 for a in r["per_step_parent_acc"])
    if algo == "bfs":
        assert all(a == 1.0 for a in r["per_step_reached_acc"])
    else:
        assert all(e == 0.0 for e in r["per_step_dist_mae"])


def test_untrained_model_scores_in_range(root):
    torch.manual_seed(0)
    r = evaluate_split(NARModel("bfs", h=16), NARDataset(root, "test_a", "bfs"), "cpu")
    assert 0.0 <= r["graph_exact"] <= r["parent_acc"] <= 1.0
    assert r["v0_parent_acc"] <= r["parent_acc"]


def test_cli_run_and_plot(root, tmp_path):
    run = tmp_path / "run"
    train(
        build_config(
            [
                "--algo",
                "bellman_ford",
                "--out",
                str(run),
                "--data",
                str(root),
                "--epochs",
                "1",
                "--hidden",
                "16",
            ]
        )
    )
    out = tmp_path / "res.json"
    main(
        [
            "run",
            "--run",
            str(run),
            "--data",
            str(root),
            "--splits",
            "test_a",
            "test_b",
            "--out",
            str(out),
        ]
    )
    res = json.loads(out.read_text())
    assert res["algo"] == "bellman_ford"
    assert set(res["runs"][str(run)]) == {"test_a", "test_b"}
    png = tmp_path / "plot.png"
    main(["plot", str(out), "--out", str(png)])
    assert png.stat().st_size > 1000
