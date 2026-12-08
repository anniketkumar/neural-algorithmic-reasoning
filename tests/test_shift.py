import json

import pytest
import yaml

from nar.compare import evaluate_sweep, load_results
from nar.generate import generate
from nar.shift import dataset_splits, evaluate, group_of, report, table
from nar.sweep import run_sweep

TEST_SETS = ["size_d4.5_n16", "deg_8", "tree_n16"]


def test_group_of():
    assert [group_of(s) for s in ["size_d4.5_n64", "deg_32", "grid_n16", "tree_n256"]] == [
        "A",
        "B",
        "C",
        "C",
    ]
    assert group_of("w_near") == "D" and group_of("test_id") is None


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("shift")
    data = tmp / "data"
    generate(
        {
            "algorithms": ["bfs", "bellman_ford"],
            "shard_size": 100,
            "splits": {
                "train": {"family": "er", "n": [5, 8], "count": 24, "seed": 71},
                "val": {"family": "er", "n": 8, "count": 8, "seed": 72},
                "test_id": {"family": "er", "n": 8, "count": 4, "seed": 73},
                "size_d4.5_n16": {
                    "family": "er",
                    "n": 12,
                    "avg_degree": 2.0,
                    "connected": False,
                    "count": 6,
                    "seed": 74,
                },
                "deg_8": {"family": "er", "n": 12, "avg_degree": 8, "count": 4, "seed": 75},
                "tree_n16": {"family": "tree", "n": 10, "count": 4, "seed": 76},
            },
        },
        data,
    )
    with open("configs/sweep_v2.yaml") as f:
        sweep = {**yaml.safe_load(f), "seeds": [0, 1]}
    runs = tmp / "runs"
    run_sweep(
        sweep,
        runs,
        only=["max", "min", "gated"],
        overrides={"data": str(data), "epochs": 1, "hidden": 16},
    )
    return tmp, data, runs


def test_evaluate_resumes_and_report(setup):
    tmp, data, runs = setup
    assert dataset_splits(data) == ["test_id", *TEST_SETS]
    results = tmp / "v3"
    # 2 algos x 2 variants (gated is not a default variant) x 2 seeds x 3 sets.
    assert evaluate(runs, data, results, splits=TEST_SETS) == 24
    assert evaluate(runs, data, results, splits=TEST_SETS) == 0  # nothing left to score
    rec = json.loads((results / "bellman_ford__min__s1.json").read_text())
    assert list(rec["splits"]) == TEST_SETS
    s = rec["splits"]["size_d4.5_n16"]
    assert s["unreached"] > 0 and s["degree"] < 3 and s["T_max"] >= 1
    assert rec["splits"]["tree_n16"]["unreached"] == 0

    # A split added later is scored on the next call, and only that one.
    assert evaluate(runs, data, results, splits=[*TEST_SETS, "test_id"]) == 8

    v2 = tmp / "v2"
    evaluate_sweep(runs, str(data), v2, multipliers=[1], splits=["test_id"])
    out = tmp / "docs"
    names = {p.name for p in report(results, out, v2_results=v2)}
    assert names == {"v3_size.png", "v3_degree.png", "v3_shape.png", "v3_table.md"}
    assert all((out / n).stat().st_size > 0 for n in names)

    md = table(load_results(results))
    assert "### Bellman-Ford" in md and "`tree_n16`" in md and "max graphs correct" in md
    assert "min unreached nodes correct" in md
