import pytest
import yaml

from nar.generate import generate
from nar.sweep import expand, is_done, main, run_sweep


def _sweep():
    with open("configs/sweep_v2.yaml") as f:
        return yaml.safe_load(f)


def test_v2_sweep_has_36_runs_with_one_change_each():
    runs = dict(expand(_sweep()))
    assert len(runs) == 36
    assert len({name for name in runs}) == 36
    base = runs["bellman_ford__max__s1"]
    assert base["aggr"] == "max" and base["hints"] is True and base["gating"] is False
    assert base["lr_schedule"] == "cosine" and base["seed"] == 1
    assert base["algo"] == "bellman_ford"
    assert runs["bfs__sum__s0"]["aggr"] == "sum"
    assert runs["bfs__nohints__s2"]["hints"] is False
    assert runs["bfs__gated__s2"]["gating"] is True
    # Each run differs from the max baseline (same algo and seed) only in what its
    # variant names, so every comparison changes exactly one thing.
    variants = _sweep()["variants"]
    for name, cfg in runs.items():
        algo, variant, seed = name.split("__")
        ref = runs[f"{algo}__max__{seed}"]
        diff = {k for k in cfg if cfg[k] != ref[k]} - {"variant"}
        assert diff == {k for k, v in variants[variant].items() if v != ref[k]}, name
        assert len(diff) <= 1, name


def test_filters_and_overrides():
    runs = expand(_sweep(), only=["sum"], algos=["bfs"], overrides={"epochs": 2})
    assert [name for name, _ in runs] == ["bfs__sum__s0", "bfs__sum__s1", "bfs__sum__s2"]
    assert all(cfg["epochs"] == 2 for _, cfg in runs)


def test_unknown_variant_is_an_error():
    with pytest.raises(ValueError):
        expand(_sweep(), only=["median"])


def test_dry_run_trains_nothing(tmp_path, capsys):
    main(["--out", str(tmp_path), "--dry-run"])
    out = capsys.readouterr().out
    assert "36 runs, 0 already done, 36 to train" in out
    assert not any(tmp_path.iterdir())


def test_tiny_sweep_runs_then_resumes(tmp_path):
    data = tmp_path / "data"
    generate(
        {
            "algorithms": ["bfs", "bellman_ford"],
            "shard_size": 100,
            "splits": {
                "train": {"family": "er", "n": [5, 8], "count": 24, "seed": 51},
                "val": {"family": "er", "n": 8, "count": 8, "seed": 52},
            },
        },
        data,
    )
    sweep = {**_sweep(), "seeds": [0]}
    overrides = {"data": str(data), "epochs": 1, "hidden": 16}
    out = tmp_path / "runs"
    only = ["max", "gated"]
    first = run_sweep(sweep, out, only=only, overrides=overrides)
    assert first == {"total": 4, "done_before": 0, "trained": 4}
    assert all(is_done(out / n) for n in ["bfs__max__s0", "bellman_ford__gated__s0"])

    # A run that died before finishing (no done.json) is trained again; the rest are skipped.
    (out / "bfs__gated__s0" / "done.json").unlink()
    second = run_sweep(sweep, out, only=only, overrides=overrides)
    assert second == {"total": 4, "done_before": 3, "trained": 1}
    third = run_sweep(sweep, out, only=only, overrides=overrides)
    assert third["trained"] == 0


def test_v3_sweep_matches_v2_max_except_data():
    with open("configs/sweep_v3.yaml") as f:
        v3 = dict(expand(yaml.safe_load(f)))
    v2 = dict(expand(_sweep()))
    assert len(v3) == 6
    for name, cfg in v3.items():
        ref = v2[name.replace("max_mixed", "max")]
        diff = {k for k in cfg if cfg[k] != ref[k]} - {"variant"}
        assert diff == {"data"}, name
        assert cfg["data"] == "data/v3_mixed"


def test_v4_sweep_is_v2_max_on_clrs_with_clrs_steps():
    with open("configs/sweep_v4.yaml") as f:
        v4 = dict(expand(yaml.safe_load(f)))
    v2 = dict(expand(_sweep()))
    assert len(v4) == 6
    for name, cfg in v4.items():
        ref = v2[name.replace("std", "max")]
        diff = {k for k in cfg if cfg[k] != ref[k]} - {"variant"}
        assert diff == {"data", "valid_parents", "epochs"}, name
        assert cfg["data"] == "data/clrs" and cfg["valid_parents"] == "exact"
        # CLRS trains for 10,000 steps of 32 graphs; 1,000 graphs give 32 batches/epoch.
        assert cfg["epochs"] * -(-1000 // cfg["batch_size"]) >= 10_000


def test_v4_salsa_sweep_is_bfs_only_on_salsa_data():
    with open("configs/sweep_v4_salsa.yaml") as f:
        runs = dict(expand(yaml.safe_load(f)))
    with open("configs/sweep_v4.yaml") as f:
        std = dict(expand(yaml.safe_load(f)))
    assert sorted(runs) == [f"bfs__salsa__s{i}" for i in range(3)]
    for name, cfg in runs.items():
        ref = std[name.replace("salsa", "std")]
        diff = {k for k in cfg if cfg[k] != ref[k]} - {"variant"}
        assert diff == {"data", "epochs"}, name
        assert cfg["data"] == "data/salsa" and cfg["valid_parents"] == "exact"
