"""Train one model for one algorithm.

    python -m nar.train --config configs/train_v1.yaml --algo bfs --out runs/bfs_s0
    python -m nar.train --config configs/train_v1.yaml --algo bellman_ford --out runs/bf_s0 \\
        --epochs 5 --max-train-graphs 2000          # quick check

Writes to ``--out``: ``config.json`` (every setting used), ``log.csv`` (one row per epoch)
and ``best.pt`` (weights with the best validation parent accuracy, plus what is needed
to rebuild the model).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import Subset

from nar.data import VALID_PARENTS, NARDataset, make_loader
from nar.losses import parent_correct, total_loss
from nar.model import NARModel


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch so a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def steps_for(batch) -> int:
    """Processor steps for a batch: enough for its slowest graph, at least 1."""
    return max(int(batch.T.max()) - 1, 1)


@torch.no_grad()
def parent_accuracy_on(model: NARModel, loader, device: torch.device) -> float:
    """Share of all nodes whose final predicted parent is a valid parent."""
    model.eval()
    correct = total = 0
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch, steps_for(batch))[-1]["parent"]
        correct += parent_correct(pred, batch.edge_index, batch.parent_valid).sum().item()
        total += batch.num_nodes
    return correct / total


LR_SCHEDULES = ("constant", "cosine")


def make_scheduler(opt, schedule: str, epochs: int):
    """Learning-rate schedule, stepped once per epoch. ``None`` means a constant rate.

    ``cosine`` lowers the rate along half a cosine wave, from its starting value in the
    first epoch to near zero in the last. Small late steps stop the loss spikes seen once
    the loss is close to zero.
    """
    if schedule not in LR_SCHEDULES:
        raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}, got {schedule!r}")
    if schedule == "constant":
        return None
    return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)


def parse_bool(value) -> bool:
    """Accept true/false, on/off, yes/no or 1/0 (from YAML or the command line)."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "on", "yes", "1"):
        return True
    if text in ("false", "off", "no", "0"):
        return False
    raise ValueError(f"expected on/off or true/false, got {value!r}")


def train_epoch(model, loader, opt, algo, device, grad_clip, hints=True) -> dict[str, float]:
    model.train()
    sums: dict[str, float] = {}
    for batch in loader:
        batch = batch.to(device)
        loss, parts = total_loss(model(batch, steps_for(batch)), batch, algo, hints)
        opt.zero_grad()
        loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v
    return {k: v / len(loader) for k, v in sums.items()}


def train(cfg: dict) -> dict:
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    cfg["hints"] = hints = parse_bool(cfg.get("hints", True))
    cfg["gating"] = gating = parse_bool(cfg.get("gating", False))
    # BFS ties: "ties" accepts any equally short parent (v1-v3), "exact" only the
    # lowest-id one, as CLRS scores it (v4).
    cfg["valid_parents"] = vp = cfg.get("valid_parents") or "ties"
    if vp not in VALID_PARENTS:
        raise ValueError(f"valid_parents must be one of {VALID_PARENTS}, got {vp!r}")
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    set_seed(cfg["seed"])
    device = pick_device()
    algo = cfg["algo"]

    train_ds = NARDataset(cfg["data"], cfg["train_split"], algo, valid_parents=vp)
    if cfg.get("max_train_graphs"):
        train_ds = Subset(train_ds, range(min(cfg["max_train_graphs"], len(train_ds))))
    val_ds = NARDataset(cfg["data"], cfg["val_split"], algo, valid_parents=vp)
    train_loader = make_loader(train_ds, cfg["batch_size"], shuffle=True, seed=cfg["seed"])
    val_loader = make_loader(val_ds, 256)

    node_in = val_ds.graphs[0].x.shape[1]  # 1, or 2 when the data has CLRS positions
    model = NARModel(algo, cfg["hidden"], cfg["aggr"], gating, node_in).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = make_scheduler(opt, cfg.get("lr_schedule", "constant"), cfg["epochs"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{algo}: {len(train_ds)} train graphs, {n_params:,} parameters, device {device}")

    best, best_epoch = -1.0, 0
    with open(out / "log.csv", "w", newline="") as f:
        writer = None
        for epoch in range(1, cfg["epochs"] + 1):
            t0 = time.perf_counter()
            lr = opt.param_groups[0]["lr"]  # the rate used during this epoch
            parts = train_epoch(model, train_loader, opt, algo, device, cfg["grad_clip"], hints)
            if scheduler is not None:
                scheduler.step()
            val_acc = parent_accuracy_on(model, val_loader, device)
            row = {
                "epoch": epoch,
                **{f"loss_{k}": round(v, 5) for k, v in parts.items()},
                "val_parent_acc": round(val_acc, 5),
                "lr": f"{lr:.3g}",
                "seconds": round(time.perf_counter() - t0, 1),
            }
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            marker = ""
            # ">=": on a tie the later epoch wins. BFS reaches 100% val accuracy in epoch 1,
            # and with ">" every BFS checkpoint would be that barely trained epoch-1 model.
            if val_acc >= best:
                best, best_epoch = val_acc, epoch
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "algo": algo,
                        "hidden": cfg["hidden"],
                        "aggr": cfg["aggr"],
                        "hints": hints,
                        "gating": gating,
                        "node_in": node_in,
                        "valid_parents": vp,
                        "epoch": epoch,
                        "val_parent_acc": val_acc,
                    },
                    out / "best.pt",
                )
                marker = "  (best)"
            print(
                f"epoch {epoch:3d}  loss {parts['total']:.4f}  "
                f"val parent acc {val_acc:.4f}  {row['seconds']}s{marker}"
            )
    return {"best_val_parent_acc": best, "best_epoch": best_epoch}


def load_model(path: str | Path, device: torch.device | None = None) -> NARModel:
    """Rebuild a trained model from ``best.pt``."""
    ckpt = torch.load(path, map_location=device or "cpu", weights_only=False)
    # v1 checkpoints have no "gating" entry: they are ungated.
    gating = ckpt.get("gating", False)
    node_in = ckpt.get("node_in", 1)  # checkpoints before v4 read the source flag only
    model = NARModel(ckpt["algo"], ckpt["hidden"], ckpt["aggr"], gating, node_in)
    model.load_state_dict(ckpt["state_dict"])
    model.valid_parents = ckpt.get("valid_parents", "ties")  # how it is scored
    return model.to(device or "cpu").eval()


def build_config(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Train a NAR model.")
    ap.add_argument("--config", default="configs/train_v1.yaml")
    ap.add_argument("--algo", required=True, choices=["bfs", "bellman_ford"])
    ap.add_argument("--out", required=True)
    for key, typ in [
        ("data", str),
        ("epochs", int),
        ("seed", int),
        ("lr", float),
        ("lr-schedule", str),
        ("hints", parse_bool),
        ("gating", parse_bool),
        ("valid-parents", str),
        ("batch-size", int),
        ("hidden", int),
        ("aggr", str),
        ("max-train-graphs", int),
    ]:
        ap.add_argument(f"--{key}", type=typ)
    args = vars(ap.parse_args(argv))
    with open(args.pop("config")) as f:
        cfg = yaml.safe_load(f)
    for k, v in args.items():
        if v is not None:
            cfg[k] = v
    return cfg


def main(argv: list[str] | None = None) -> None:
    train(build_config(argv))


if __name__ == "__main__":
    main()
