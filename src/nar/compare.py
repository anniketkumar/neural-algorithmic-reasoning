"""Compare sweep variants: evaluate every finished run, then draw figures and a table.

    python -m nar.compare evaluate --runs runs/v2 --data data/v0 --out results/v2
    python -m nar.compare report --results results/v2 --out docs/v2

``evaluate`` scores each finished run folder (one with ``done.json``) on every test split,
with 1x, 2x and 4x the needed steps, and writes ``<out>/<run name>.json``. Runs that
already have a result file are skipped, so it can be re-run after a disconnect.

``report`` groups the result files by (algorithm, variant), averages over seeds and
writes, into ``--out``:

* ``v2_aggregation.png``: graphs fully correct vs size for max / min / mean / sum.
* ``v2_hints.png``: max with vs without hints.
* ``v2_gating.png``: max ungated vs gated.
* ``v2_per_step.png``: parent accuracy after each step at n = 64, per variant.
* ``v2_extra_steps.png``: graphs fully correct at n = 64 with 1x, 2x, 4x steps.
* ``v2_table.md``: mean and (min-max over seeds) per variant and test size.

Each line in a size plot is the mean over seeds; the shaded band spans min to max. Read a
difference as real only where the bands don't overlap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nar.evaluate import DEFAULT_SPLITS, evaluate_runs
from nar.sweep import DONE

ALGO_NAMES = {"bfs": "BFS", "bellman_ford": "Bellman-Ford"}
METRIC_NAMES = {"parent_acc": "parent accuracy", "graph_exact": "graphs fully correct"}
# Colour follows the variant everywhere, so "sum" is the same colour in every figure.
# Markers differ too, so lines are told apart without relying on colour alone.
STYLE = {
    "max": ("#257de0", "o"),
    "min": ("#f47230", "s"),
    "mean": ("#00b894", "^"),
    "sum": ("#f2a600", "D"),
    "nohints": ("#ee7fac", "v"),
    "gated": ("#6a4ce2", "P"),
}
VARIANT_LABELS = {"max": "max, baseline", "nohints": "max, no hints", "gated": "max, gated"}
PER_STEP_SPLIT = "test_n64"


def parse_name(name: str) -> tuple[str, str, int]:
    """``bellman_ford__sum__s1`` -> (``bellman_ford``, ``sum``, 1)."""
    algo, variant, seed = name.split("__")
    return algo, variant, int(seed.removeprefix("s"))


# ---------------------------------------------------------------- evaluate


def evaluate_sweep(
    runs_dir: str | Path,
    data: str,
    out: str | Path,
    multipliers: list[int] | None = None,
    splits: list[str] | None = None,
) -> list[str]:
    """Evaluate every finished run without a result file yet. Returns the names done."""
    runs_dir, out = Path(runs_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    finished = sorted(p for p in runs_dir.iterdir() if (p / DONE).exists())
    todo = [p for p in finished if not (out / f"{p.name}.json").exists()]
    if splits is None:  # every standard test split this dataset has
        splits = [s for s in DEFAULT_SPLITS if (Path(data) / s).is_dir()]
    print(f"{len(finished)} finished runs, {len(todo)} to evaluate")
    for i, run in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {run.name}")
        res = evaluate_runs([str(run)], data, splits, multipliers or [1, 2, 4])
        algo, variant, seed = parse_name(run.name)
        record = {
            "name": run.name,
            "algo": algo,
            "variant": variant,
            "seed": seed,
            "splits": res["runs"][str(run)],
        }
        (out / f"{run.name}.json").write_text(json.dumps(record, indent=2) + "\n")
    return [p.name for p in todo]


# ---------------------------------------------------------------- report


def load_results(results_dir: str | Path) -> dict[tuple[str, str], list[dict]]:
    """{(algo, variant): [per-seed split dicts]}, seeds in order."""
    groups: dict[tuple[str, str], list[tuple[int, dict]]] = {}
    for f in sorted(Path(results_dir).glob("*.json")):
        rec = json.loads(f.read_text())
        groups.setdefault((rec["algo"], rec["variant"]), []).append((rec["seed"], rec["splits"]))
    return {k: [s for _, s in sorted(v, key=lambda x: x[0])] for k, v in groups.items()}


def _splits(groups) -> list[str]:
    first = next(iter(groups.values()))[0]
    return [s for s in DEFAULT_SPLITS if s in first] or list(first)


def _values(seeds: list[dict], splits: list[str], metric: str) -> np.ndarray:
    return np.array([[run[s][metric] for s in splits] for run in seeds])  # (seeds, splits)


def _focus_split(groups) -> str:
    """The split for the per-step and extra-steps figures: n = 64, else the largest one."""
    splits = _splits(groups)
    return PER_STEP_SPLIT if PER_STEP_SPLIT in splits else splits[-1]


def _algos(groups) -> list[str]:
    return [a for a in ALGO_NAMES if any(k[0] == a for k in groups)]


def _style_axes(ax):
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def size_plot(groups, variants: list[str], path: str | Path, metric: str = "graph_exact"):
    """One panel per algorithm: metric vs test size, one line per variant."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    algos = _algos(groups)
    splits = _splits(groups)
    fig, axes = plt.subplots(1, len(algos), figsize=(5.2 * len(algos), 4), squeeze=False)
    for ax, algo in zip(axes[0], algos, strict=True):
        for v in variants:
            if (algo, v) not in groups:
                continue
            seeds = groups[(algo, v)]
            xs = [seeds[0][s]["n_mean"] for s in splits]
            vals = _values(seeds, splits, metric)
            color, marker = STYLE.get(v, ("#666666", "x"))
            ax.plot(
                xs,
                vals.mean(0),
                marker=marker,
                color=color,
                lw=2,
                ms=6,
                label=f"{VARIANT_LABELS.get(v, v)} ({len(seeds)})",
            )
            if len(seeds) > 1:
                ax.fill_between(xs, vals.min(0), vals.max(0), color=color, alpha=0.15, lw=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 32, 64, 128, 256], ["16", "32", "64", "128", "256"])
        ax.set_xlim(13, 300)
        ax.set_ylim(0, 1.02)
        ax.set_title(ALGO_NAMES[algo])
        ax.set_xlabel("test graph size n (nodes; trained on 8-16)")
        ax.set_ylabel(METRIC_NAMES.get(metric, metric))
        _style_axes(ax)
        ax.legend(frameon=False, loc="lower left", fontsize=8, title="variant (seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def per_step_plot(groups, variants: list[str], path: str | Path, split: str | None = None):
    """Parent accuracy after each processor step on one split, one line per variant."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    algos = _algos(groups)
    split = split or _focus_split(groups)
    fig, axes = plt.subplots(1, len(algos), figsize=(5.2 * len(algos), 4), squeeze=False)
    for ax, algo in zip(axes[0], algos, strict=True):
        for v in variants:
            if (algo, v) not in groups or split not in groups[(algo, v)][0]:
                continue
            curves = [run[split]["per_step_parent_acc"] for run in groups[(algo, v)]]
            length = min(len(c) for c in curves)
            mean = np.mean([c[:length] for c in curves], axis=0)
            color, marker = STYLE.get(v, ("#666666", "x"))
            steps = np.arange(1, length + 1)
            ax.plot(steps, mean, marker=marker, color=color, lw=2, ms=5, label=v)
        ax.set_title(f"{ALGO_NAMES[algo]}, {split.removeprefix('test_')}")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("processor step")
        ax.set_ylabel("parent accuracy at that step")
        _style_axes(ax)
        ax.legend(frameon=False, loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def extra_steps_plot(groups, variants: list[str], path: str | Path, split: str | None = None):
    """Graphs fully correct with 1x / 2x / 4x steps, grouped by variant."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    algos = _algos(groups)
    split = split or _focus_split(groups)
    fig, axes = plt.subplots(1, len(algos), figsize=(5.2 * len(algos), 4), squeeze=False)
    shades = {"1": 1.0, "2": 0.6, "4": 0.3}
    drawn = False
    for ax, algo in zip(axes[0], algos, strict=True):
        present = [v for v in variants if (algo, v) in groups]
        width = 0.8 / len(shades)
        for i, v in enumerate(present):
            runs = groups[(algo, v)]
            by_m = [run[split].get("by_multiplier") for run in runs]
            if not all(by_m):
                continue
            drawn = True
            color, _ = STYLE.get(v, ("#666666", "x"))
            for j, (m, alpha) in enumerate(shades.items()):
                if m not in by_m[0]:
                    continue
                vals = [b[m]["graph_exact"] for b in by_m]
                x = i + (j - 1) * width
                ax.bar(x, np.mean(vals), width * 0.9, color=color, alpha=alpha)
                ax.vlines(x, min(vals), max(vals), color="#333333", lw=1)
        ax.set_xticks(range(len(present)), present)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{ALGO_NAMES[algo]}, {split.removeprefix('test_')}: bars = 1x, 2x, 4x steps")
        ax.set_ylabel("graphs fully correct")
        _style_axes(ax)
    if drawn:
        fig.tight_layout()
        fig.savefig(path, dpi=150)
    plt.close(fig)
    return drawn


def table(groups, metric: str = "graph_exact") -> str:
    """Markdown table: one row per (algorithm, variant), mean (min-max) per test size."""
    splits = _splits(groups)
    sizes = [int(round(next(iter(groups.values()))[0][s]["n_mean"])) for s in splits]
    order = list(STYLE) + sorted({v for _, v in groups} - set(STYLE))
    lines = [
        f"**{METRIC_NAMES.get(metric, metric)}**, mean over seeds (min-max)\n",
        "| algorithm | variant | seeds | " + " | ".join(f"n={n}" for n in sizes) + " |",
        "|---|---|---|" + "---|" * len(sizes),
    ]
    for algo in _algos(groups):
        for v in order:
            if (algo, v) not in groups:
                continue
            vals = _values(groups[(algo, v)], splits, metric) * 100
            cells = [
                f"{m:.1f} ({lo:.1f}-{hi:.1f})"
                for m, lo, hi in zip(vals.mean(0), vals.min(0), vals.max(0), strict=True)
            ]
            row = f"| {ALGO_NAMES[algo]} | {v} | {len(vals)} | " + " | ".join(cells) + " |"
            lines.append(row)
    return "\n".join(lines) + "\n"


def report(results_dir: str | Path, out: str | Path) -> list[Path]:
    """Write every figure and the table. Returns the paths written."""
    groups = load_results(results_dir)
    if not groups:
        raise FileNotFoundError(f"no result files in {results_dir}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, variants in [
        ("aggregation", ["max", "min", "mean", "sum"]),
        ("hints", ["max", "nohints"]),
        ("gating", ["max", "gated"]),
    ]:
        if any(k[1] in variants[1:] for k in groups) or name == "aggregation":
            size_plot(groups, variants, out / f"v2_{name}.png")
            written.append(out / f"v2_{name}.png")
    variants = [v for v in STYLE if any(k[1] == v for k in groups)]
    per_step_plot(groups, variants, out / "v2_per_step.png")
    written.append(out / "v2_per_step.png")
    if extra_steps_plot(groups, variants, out / "v2_extra_steps.png"):
        written.append(out / "v2_extra_steps.png")
    md = table(groups, "graph_exact") + "\n" + table(groups, "parent_acc")
    (out / "v2_table.md").write_text(md)
    written.append(out / "v2_table.md")
    for p in written:
        print(f"wrote {p}")
    return written


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Compare sweep variants.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate", help="score every finished run in a sweep folder")
    e.add_argument("--runs", required=True, help="sweep output folder, e.g. runs/v2")
    e.add_argument("--data", default="data/v0")
    e.add_argument("--out", required=True, help="folder for per-run result files")
    e.add_argument("--step-multipliers", nargs="+", type=int, default=[1, 2, 4])
    e.add_argument("--splits", nargs="*")
    r = sub.add_parser("report", help="figures and table from per-run result files")
    r.add_argument("--results", required=True)
    r.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "evaluate":
        evaluate_sweep(args.runs, args.data, args.out, args.step_multipliers, args.splits)
    else:
        report(args.results, args.out)


if __name__ == "__main__":
    main()
