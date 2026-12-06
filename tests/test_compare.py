import json

import pytest
import yaml

from nar.compare import evaluate_sweep, load_results, parse_name, report, table
from nar.generate import generate
from nar.sweep import run_sweep


def test_parse_name():
    assert parse_name("bellman_ford__sum__s1") == ("bellman_ford", "sum", 1)


@pytest.fixture(scope="module")
def sweep_out(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("compare")
    data = tmp / "data"
    generate(
        {
            "algorithms": ["bfs", "bellman_ford"],
            "shard_size": 100,
            "splits": {
                "train": {"family": "er", "n": [5, 8], "count": 24, "seed": 61},
                "val": {"family": "er", "n": 8, "count": 8, "seed": 62},
                "test_id": {"family": "er", "n": 8, "count": 6, "seed": 63},
                "test_n32": {"family": "er", "n": 16, "count": 4, "seed": 64},
                "test_n64": {"family": "er", "n": 24, "count": 4, "seed": 65},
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
        only=["max", "sum", "gated"],
        overrides={"data": str(data), "epochs": 1, "hidden": 16},
    )
    return tmp, data, runs


def test_evaluate_then_report(sweep_out):
    tmp, data, runs = sweep_out
    results = tmp / "results"
    done = evaluate_sweep(runs, str(data), results, multipliers=[1, 2])
    assert len(done) == 12  # 2 algos x 3 variants x 2 seeds
    rec = json.loads((results / "bfs__sum__s1.json").read_text())
    assert (rec["algo"], rec["variant"], rec["seed"]) == ("bfs", "sum", 1)
    assert set(rec["splits"]) == {"test_id", "test_n32", "test_n64"}
    assert set(rec["splits"]["test_n64"]["by_multiplier"]) == {"1", "2"}
    # Second call: everything already has a result, nothing is evaluated again.
    assert evaluate_sweep(runs, str(data), results, multipliers=[1, 2]) == []

    groups = load_results(results)
    assert len(groups[("bellman_ford", "gated")]) == 2
    md = table(groups)
    assert "| Bellman-Ford | sum | 2 |" in md and "n=24" in md

    figs = tmp / "figs"
    written = {p.name for p in report(results, figs)}
    assert {"v2_aggregation.png", "v2_gating.png", "v2_per_step.png"} <= written
    assert {"v2_extra_steps.png", "v2_table.md"} <= written
    assert "v2_hints.png" not in written  # no nohints runs in this sweep
    assert all((figs / n).stat().st_size > 500 for n in written)


def test_report_with_fewer_splits(sweep_out):
    # The notebook's quick check scores only some test sizes; the report must still work.
    tmp, data, runs = sweep_out
    results = tmp / "results_small"
    evaluate_sweep(runs, str(data), results, multipliers=[1, 2], splits=["test_id"])
    written = {p.name for p in report(results, tmp / "figs_small")}
    assert {"v2_per_step.png", "v2_extra_steps.png", "v2_table.md"} <= written


def test_report_needs_results(tmp_path):
    with pytest.raises(FileNotFoundError):
        report(tmp_path, tmp_path / "out")
