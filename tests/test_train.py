import csv

import pytest
import torch

from nar.data import NARDataset, make_loader
from nar.generate import generate
from nar.losses import parent_accuracy, total_loss
from nar.model import NARModel
from nar.train import (
    build_config,
    load_model,
    make_scheduler,
    parent_accuracy_on,
    parse_bool,
    set_seed,
    steps_for,
    train,
)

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
    # Clipping and a decaying rate, as in real training. Without them a late loss spike
    # occasionally landed on the last step (CPU scatter is not bit-for-bit deterministic).
    steps = 400
    sched = make_scheduler(opt, "cosine", steps)
    for _ in range(steps):
        loss, _ = total_loss(model(batch, steps_for(batch)), batch, algo)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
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


def test_cosine_schedule_decays_to_near_zero():
    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    sched = make_scheduler(opt, "cosine", epochs=20)
    lrs = []
    for _ in range(20):
        lrs.append(opt.param_groups[0]["lr"])  # rate used during this epoch
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(1e-3)
    assert all(a > b for a, b in zip(lrs[:-1], lrs[1:], strict=True))  # decreasing
    assert lrs[-1] < 1e-5


def test_constant_schedule_and_bad_name():
    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    assert make_scheduler(opt, "constant", epochs=20) is None
    with pytest.raises(ValueError):
        make_scheduler(opt, "linear", epochs=20)


def test_train_logs_lr(root, tmp_path):
    args = ["--algo", "bfs", "--out", str(tmp_path / "run"), "--data", str(root)]
    args += ["--epochs", "3", "--hidden", "16", "--lr-schedule", "cosine"]
    cfg = build_config(args)
    assert cfg["lr_schedule"] == "cosine"
    train(cfg)
    lrs = [float(r["lr"]) for r in csv.DictReader(open(tmp_path / "run" / "log.csv"))]
    assert lrs[0] == pytest.approx(1e-3)
    assert lrs[0] > lrs[1] > lrs[2]


def test_parse_bool():
    for v in (True, "true", "on", "Yes", "1"):
        assert parse_bool(v) is True
    for v in (False, "false", "off", "no", "0"):
        assert parse_bool(v) is False
    with pytest.raises(ValueError):
        parse_bool("maybe")


def test_hints_flag(root, tmp_path):
    assert build_config(["--algo", "bfs", "--out", "x"])["hints"] is True
    args = ["--algo", "bfs", "--out", str(tmp_path / "run"), "--data", str(root)]
    cfg = build_config(args + ["--epochs", "1", "--hidden", "16", "--hints", "off"])
    assert cfg["hints"] is False
    train(cfg)
    run = tmp_path / "run"
    assert torch.load(run / "best.pt", weights_only=False)["hints"] is False
    assert load_model(run / "best.pt") is not None


def test_gating_flag_and_checkpoint(root, tmp_path):
    assert build_config(["--algo", "bfs", "--out", "x"])["gating"] is False
    args = ["--algo", "bellman_ford", "--out", str(tmp_path / "run"), "--data", str(root)]
    train(build_config(args + ["--epochs", "1", "--hidden", "16", "--gating", "on"]))
    ckpt_path = tmp_path / "run" / "best.pt"
    assert torch.load(ckpt_path, weights_only=False)["gating"] is True
    assert load_model(ckpt_path).processor.gating

    # A v1 checkpoint has no "gating" entry and must load as ungated.
    ckpt = torch.load(ckpt_path, weights_only=False)
    plain = NARModel("bellman_ford", h=16)
    old = {k: v for k, v in ckpt.items() if k not in ("gating", "hints")}
    old["state_dict"] = plain.state_dict()
    torch.save(old, tmp_path / "v1.pt")
    assert not load_model(tmp_path / "v1.pt").processor.gating


def test_ties_keep_the_later_epoch(root, tmp_path, monkeypatch):
    # Every epoch scores the same, as BFS does once it reaches 100%: the saved model must
    # be the last epoch, not the first.
    monkeypatch.setattr("nar.train.parent_accuracy_on", lambda *a, **k: 1.0)
    args = ["--algo", "bfs", "--out", str(tmp_path / "run"), "--data", str(root)]
    result = train(build_config(args + ["--epochs", "3", "--hidden", "16"]))
    assert result["best_epoch"] == 3
    assert torch.load(tmp_path / "run" / "best.pt", weights_only=False)["epoch"] == 3


def test_valid_parents_flag_and_checkpoint(root, tmp_path):
    assert build_config(["--algo", "bfs", "--out", "x"])["valid_parents"] == "ties"
    args = ["--algo", "bfs", "--out", str(tmp_path / "run"), "--data", str(root)]
    cfg = build_config(args + ["--epochs", "1", "--hidden", "16", "--valid-parents", "exact"])
    train(cfg)
    ckpt_path = tmp_path / "run" / "best.pt"
    assert torch.load(ckpt_path, weights_only=False)["valid_parents"] == "exact"
    assert load_model(ckpt_path).valid_parents == "exact"
    # An older checkpoint without the entry loads as "ties".
    old = torch.load(ckpt_path, weights_only=False)
    del old["valid_parents"]
    torch.save(old, tmp_path / "old.pt")
    assert load_model(tmp_path / "old.pt").valid_parents == "ties"
    with pytest.raises(ValueError):
        train(build_config(args + ["--epochs", "1", "--valid-parents", "loose"]))
