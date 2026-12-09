import json
import os
import sys
import types
import zipfile

import numpy as np
import pytest
import torch

from nar.data import NARDataset
from nar.evaluate import clrs_pointer_score, evaluate_runs, evaluate_split, main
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
        "test_sparse": {
            "family": "er",
            "n": 20,
            "avg_degree": 1.5,
            "connected": False,
            "count": 6,
            "seed": 55,
        },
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
        T_pad = batch.hint_parent_index.shape[1]
        for t in range(steps):
            k = min(t + 1, T_pad - 1)  # past the end: stay at the final state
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
    assert r["clrs_score"] == 1.0
    assert r["reached_parent_acc"] == 1.0 and r["unreached_parent_acc"] is None
    assert r["unreached_share"] == 0.0
    assert all(a == 1.0 for a in r["per_step_parent_acc"])
    if algo == "bfs":
        assert all(a == 1.0 for a in r["per_step_reached_acc"])
    else:
        assert all(e == 0.0 for e in r["per_step_dist_mae"])


@pytest.mark.parametrize("algo", ["bfs", "bellman_ford"])
def test_extra_steps(root, algo):
    ds = NARDataset(root, "test_b", algo)
    one = evaluate_split(Oracle(algo), ds, "cpu")
    # An algorithm that has finished stays finished: the oracle is still perfect at 3x.
    three = evaluate_split(Oracle(algo), ds, "cpu", step_multiplier=3)
    assert three["parent_acc"] == three["graph_exact"] == 1.0
    assert len(three["per_step_parent_acc"]) > len(one["per_step_parent_acc"])
    # Multiplier 1 is exactly the normal evaluation.
    torch.manual_seed(0)
    model = NARModel(algo, h=16)
    assert evaluate_split(model, ds, "cpu", step_multiplier=1) == evaluate_split(model, ds, "cpu")
    with pytest.raises(ValueError):
        evaluate_split(model, ds, "cpu", step_multiplier=0)


def test_untrained_model_scores_in_range(root):
    torch.manual_seed(0)
    r = evaluate_split(NARModel("bfs", h=16), NARDataset(root, "test_a", "bfs"), "cpu")
    assert 0.0 <= r["graph_exact"] <= r["parent_acc"] <= 1.0
    assert r["v0_parent_acc"] <= r["parent_acc"]
    # Pooled over all nodes, exact parent: the same count as v0_parent_acc, computed
    # separately from per-graph node ids.
    assert r["clrs_score"] == pytest.approx(r["v0_parent_acc"])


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
            "--step-multipliers",
            "1",
            "2",
        ]
    )
    res = json.loads(out.read_text())
    assert res["algo"] == "bellman_ford"
    assert set(res["runs"][str(run)]) == {"test_a", "test_b"}
    r = res["runs"][str(run)]["test_b"]
    assert set(r["by_multiplier"]) == {"1", "2"}
    assert r["by_multiplier"]["1"]["parent_acc"] == r["parent_acc"]
    png = tmp_path / "plot.png"
    main(["plot", str(out), "--out", str(png)])
    assert png.stat().st_size > 1000


@pytest.mark.parametrize("algo", ["bfs", "bellman_ford"])
def test_unreached_nodes_scored_separately(root, algo):
    ds = NARDataset(root, "test_sparse", algo)
    r = evaluate_split(Oracle(algo), ds, torch.device("cpu"))
    assert r["unreached_share"] > 0.2
    assert r["reached_parent_acc"] == r["unreached_parent_acc"] == r["graph_exact"] == 1.0

    class Wrong(Oracle):
        """Oracle, except unreached nodes point at a neighbour instead of themselves."""

        def forward(self, batch, steps):
            preds = super().forward(batch, steps)
            src, dst = batch.edge_index
            other = torch.full((batch.num_nodes,), -1)
            other[dst[src != dst]] = src[src != dst]
            final = batch.hint_parent_index[:, -1].clone()
            moved = (final == torch.arange(batch.num_nodes)) & (other >= 0)
            final[moved] = other[moved]
            preds[-1] = {**preds[-1], "parent": final}
            return preds

    w = evaluate_split(Wrong(algo), ds, torch.device("cpu"))
    assert w["reached_parent_acc"] < 1.0 or w["unreached_parent_acc"] < 1.0
    assert w["unreached_parent_acc"] < 1.0


def test_exact_model_is_scored_with_exact_parents(root, tmp_path):
    runs = {}
    for mode in ("ties", "exact"):
        runs[mode] = str(tmp_path / mode)
        args = ["--algo", "bfs", "--out", runs[mode], "--data", str(root)]
        train(build_config(args + ["--epochs", "1", "--hidden", "16", "--valid-parents", mode]))
    res = evaluate_runs(list(runs.values()), str(root), splits=["test_a"])["runs"]
    exact = res[runs["exact"]]["test_a"]
    # With one acceptable parent per node, "parent_acc" is the CLRS exact-parent metric.
    assert exact["parent_acc"] == pytest.approx(exact["v0_parent_acc"])
    ties = res[runs["ties"]]["test_a"]
    assert ties["parent_acc"] >= ties["v0_parent_acc"]


# Hand-made predictions for two 4-node graphs, as CLRS stores them: [graphs, nodes].
TRUTH = np.array([[0, 0, 1, 1], [2, 2, 2, 1]])
PRED = np.array([[0, 0, 1, 2], [2, 3, 2, 1]])  # 6 of 8 right


def test_clrs_pointer_score_by_hand():
    assert clrs_pointer_score(PRED, TRUTH) == 0.75
    assert clrs_pointer_score(TRUTH, TRUTH) == 1.0
    # Pooled over nodes, not averaged per graph: 3/4 and 1/2 right with 4 and 2 nodes.
    pred = np.array([0, 0, 1, 2, 5, 4])
    truth = np.array([0, 0, 1, 1, 5, 5])
    assert clrs_pointer_score(pred, truth) == pytest.approx(4 / 6)
    with pytest.raises(ValueError):
        clrs_pointer_score(PRED, TRUTH[:1])


def _load_clrs_evaluation(wheel):
    """Import ``clrs/_src/evaluation.py`` from the dm-clrs wheel, unchanged.

    Its imports pull in JAX and TensorFlow, which only the parts we don't call use, so
    small stand-ins for them are enough. The ``clrs`` package's ``__init__`` (models,
    samplers) is skipped too.
    """
    saved = dict(sys.modules)
    jax = types.ModuleType("jax")
    jax.Array = np.ndarray
    jax.tree_util = types.SimpleNamespace(register_pytree_node_class=lambda c: c)
    chex = types.ModuleType("chex")
    chex.Array = np.ndarray
    clrs = types.ModuleType("clrs")
    clrs.__path__ = []
    src = types.ModuleType("clrs._src")
    src.__path__ = []
    tf = types.ModuleType("tensorflow")
    tf.Tensor = np.ndarray
    stubs = {"jax": jax, "jax.numpy": np, "tensorflow": tf}
    sys.modules.update(stubs | {"chex": chex, "clrs": clrs, "clrs._src": src})
    try:
        z = zipfile.ZipFile(wheel)
        mods = {}
        for name in ("specs", "probing", "evaluation"):
            mod = types.ModuleType(f"clrs._src.{name}")
            sys.modules[mod.__name__] = mod
            setattr(src, name, mod)
            exec(compile(z.read(f"clrs/_src/{name}.py"), name, "exec"), mod.__dict__)
            mods[name] = mod
        return mods
    finally:
        sys.modules.clear()
        sys.modules.update(saved)


@pytest.mark.skipif(
    not os.environ.get("NAR_CLRS_WHEEL"), reason="set NAR_CLRS_WHEEL to dm_clrs-2.0.3 .whl"
)
def test_matches_clrs_own_code():
    m = _load_clrs_evaluation(os.environ["NAR_CLRS_WHEEL"])
    specs, probing, evaluation = m["specs"], m["probing"], m["evaluation"]

    def pi(data):
        return probing.DataPoint("pi", specs.Location.NODE, specs.Type.POINTER, data)

    rng = np.random.default_rng(0)
    cases = [(PRED, TRUTH), (TRUTH, TRUTH)]
    for _ in range(20):  # random 32 x 64 test sets, like the CLRS test split
        truth = rng.integers(0, 64, (32, 64))
        pred = np.where(rng.random(truth.shape) < rng.random(), truth, rng.integers(0, 64))
        cases.append((pred, truth))
    for pred, truth in cases:
        theirs = evaluation.evaluate((pi(truth),), {"pi": pi(pred)})
        assert theirs["score"] == theirs["pi"]  # pi is the only output
        assert clrs_pointer_score(pred, truth) == pytest.approx(theirs["score"], abs=1e-12)
