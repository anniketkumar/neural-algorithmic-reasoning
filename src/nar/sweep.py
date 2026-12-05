"""Run a grid of training runs from one YAML file, skipping the ones already finished.

    python -m nar.sweep --config configs/sweep_v2.yaml --out runs/v2 --dry-run
    python -m nar.sweep --config configs/sweep_v2.yaml --out runs/v2
    python -m nar.sweep --config configs/sweep_v2.yaml --out runs/v2 --only sum --algo bfs
    python -m nar.sweep --config configs/sweep_v2.yaml --out runs/quick \\
        --epochs 2 --max-train-graphs 500          # quick crash check

Each run's settings are: the base training config, then the sweep's ``common`` settings,
then the variant's own settings, then any command-line overrides. Runs are named
``<algo>__<variant>__s<seed>`` and each trains into its own folder under ``--out``.

A run counts as finished when its folder has a ``done.json``, written only after training
returns. If a session dies mid-sweep, running the same command again trains only what's
left; a half-finished run starts again from scratch.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from nar.train import train

DONE = "done.json"


def run_name(algo: str, variant: str, seed: int) -> str:
    return f"{algo}__{variant}__s{seed}"


def expand(
    sweep: dict,
    only: list[str] | None = None,
    algos: list[str] | None = None,
    overrides: dict | None = None,
) -> list[tuple[str, dict]]:
    """List every (run name, full training config) in the sweep, in a fixed order."""
    with open(sweep["base"]) as f:
        base = yaml.safe_load(f)
    variants = sweep["variants"]
    unknown = set(only or []) - set(variants)
    if unknown:
        raise ValueError(f"unknown variants {sorted(unknown)}; have {sorted(variants)}")
    runs = []
    for algo in sweep["algorithms"]:
        if algos and algo not in algos:
            continue
        for variant, settings in variants.items():
            if only and variant not in only:
                continue
            for seed in sweep["seeds"]:
                cfg = {**base, **sweep.get("common", {}), **(settings or {})}
                cfg.update(overrides or {})
                cfg.update(algo=algo, seed=seed, variant=variant)
                runs.append((run_name(algo, variant, seed), cfg))
    return runs


def is_done(run_dir: Path) -> bool:
    return (run_dir / DONE).exists()


def run_sweep(
    sweep: dict,
    out: str | Path,
    only: list[str] | None = None,
    algos: list[str] | None = None,
    overrides: dict | None = None,
    dry_run: bool = False,
) -> dict:
    """Train every unfinished run. Returns counts of runs done before, trained and total."""
    out = Path(out)
    runs = expand(sweep, only, algos, overrides)
    todo = [(name, cfg) for name, cfg in runs if not is_done(out / name)]
    print(f"{len(runs)} runs, {len(runs) - len(todo)} already done, {len(todo)} to train")
    if dry_run:
        for name, _ in runs:
            print(f"  {'done' if is_done(out / name) else 'todo'}  {name}")
        return {"total": len(runs), "done_before": len(runs) - len(todo), "trained": 0}
    for i, (name, cfg) in enumerate(todo, 1):
        run_dir = out / name
        print(f"\n[{i}/{len(todo)}] {name}")
        t0 = time.perf_counter()
        result = train({**cfg, "out": str(run_dir)})
        result["minutes"] = round((time.perf_counter() - t0) / 60, 2)
        (run_dir / DONE).write_text(json.dumps(result, indent=2) + "\n")
    return {"total": len(runs), "done_before": len(runs) - len(todo), "trained": len(todo)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run a sweep of training runs.")
    ap.add_argument("--config", default="configs/sweep_v2.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="+", help="variant names to run (default: all)")
    ap.add_argument("--algo", nargs="+", choices=["bfs", "bellman_ford"])
    ap.add_argument("--dry-run", action="store_true", help="list the runs, train nothing")
    ap.add_argument("--data")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-train-graphs", type=int)
    args = ap.parse_args(argv)
    with open(args.config) as f:
        sweep = yaml.safe_load(f)
    overrides = {
        k: v
        for k, v in {
            "data": args.data,
            "epochs": args.epochs,
            "max_train_graphs": args.max_train_graphs,
        }.items()
        if v is not None
    }
    run_sweep(sweep, args.out, args.only, args.algo, overrides, args.dry_run)


if __name__ == "__main__":
    main()
