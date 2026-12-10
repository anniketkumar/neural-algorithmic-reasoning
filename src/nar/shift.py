"""v3: score trained models on distribution-shift test sets, then draw figures and a table.

    python -m nar.shift evaluate --runs runs/v2 --data data/v3 --out results/v3
    python -m nar.shift report --results results/v3 --v2-results results/v2 --out docs/v3

``evaluate`` scores every finished run of the chosen variants (default ``max`` and
``min``) on every split of the v3 dataset and writes ``<out>/<run name>.json``. Each
split is saved as soon as it is scored, and splits already in a result file are skipped,
so a disconnect only loses the split in progress and a second call scores nothing. Every
split also records its data statistics (degree, share of unreachable nodes, mean steps),
so ``report`` needs only the result files.

``report`` writes into ``--out``:

* ``v3_size.png`` (A): graphs fully correct vs n at fixed degree 4.5. With
  ``--v2-results``, v2's size curve (degree growing as 2 ln n) is drawn dashed beside it.
* ``v3_degree.png`` (B): graphs fully correct vs average degree at n = 64.
* ``v3_shape.png`` (C): bars per grid / tree size.
* ``v3_weights.png`` (D): bars per weight range, with v2's ``test_id`` (weights 0-1) as
  the reference bar when ``--v2-results`` is given.
* ``v3_table.md``: per algorithm, one row per test set with its n, degree, unreachable
  share and steps, then graphs fully correct and parent accuracy per variant, and parent
  accuracy on the unreachable nodes alone (they must point at themselves; the v2 models
  never saw such nodes in training, so this column separates that failure from the rest).

Bars and lines are the mean over seeds; whiskers and bands span min to max.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nar.compare import ALGO_NAMES, STYLE, load_results, parse_name
from nar.data import NARDataset
from nar.evaluate import evaluate_split
from nar.generate import load_split
from nar.stats import split_stats
from nar.sweep import DONE
from nar.train import load_model, pick_device

DEFAULT_VARIANTS = ("max", "min")
LONG_T = 20  # splits whose mean steps exceed this are scored in small batches
GROUPS = {
    "A": ("size_", "Size at fixed degree 4.5"),
    "B": ("deg_", "Average degree at n = 64"),
    "C": (("grid_", "tree_"), "Graph shape"),
    "D": ("w_", "Edge weights (ER, n = 16)"),
}
EXTRA_STYLE = {"max_mixed": ("#1b9e9e", "X")}
METRIC_NAMES = {"parent_acc": "parent accuracy", "graph_exact": "graphs fully correct"}


def _style(variant: str) -> tuple[str, str]:
    return STYLE.get(variant) or EXTRA_STYLE.get(variant) or ("#666666", "x")


def group_of(split: str) -> str | None:
    for g, (prefix, _) in GROUPS.items():
        if split.startswith(prefix):
            return g
    return None


# ---------------------------------------------------------------- evaluate


def dataset_splits(data: str | Path) -> list[str]:
    """Test split names (not train or val) in the order the dataset's config lists them."""
    manifest = json.loads((Path(data) / "manifest.json").read_text())
    return [
        s for s in manifest["splits"] if s not in ("train", "val") and (Path(data) / s).is_dir()
    ]


def split_info(data: str | Path, split: str, algo: str) -> dict:
    """Data statistics stored next to each split's scores."""
    s = split_stats(load_split(data, split), [algo])
    return {
        "degree": float(s["mean_degree"].mean()),
        "unreached": float(np.nanmean(s["unreached"])),
        "T_mean": float(s[f"T/{algo}"].mean()),
        "T_max": int(s[f"T/{algo}"].max()),
    }


def evaluate(
    runs_dir: str | Path,
    data: str | Path,
    out: str | Path,
    variants: list[str] | tuple[str, ...] = DEFAULT_VARIANTS,
    splits: list[str] | None = None,
    batch_size: int = 32,
) -> int:
    """Score every finished run of ``variants`` on every split not yet scored.

    Returns the number of (run, split) pairs scored by this call.
    """
    runs_dir, out = Path(runs_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    splits = splits or dataset_splits(data)
    have = json.loads((Path(data) / "manifest.json").read_text())["config"]["algorithms"]
    runs = sorted(
        p
        for p in runs_dir.iterdir()
        if (p / DONE).exists()
        and parse_name(p.name)[1] in variants
        and parse_name(p.name)[0] in have  # e.g. no Bellman-Ford runs on BFS-only data
    )
    device = pick_device()
    datasets: dict[tuple[str, str, str], NARDataset] = {}
    infos: dict[tuple[str, str], dict] = {}
    scored = 0
    print(f"{len(runs)} runs x {len(splits)} splits")
    for i, run in enumerate(runs, 1):
        algo, variant, seed = parse_name(run.name)
        path = out / f"{run.name}.json"
        rec = (
            json.loads(path.read_text())
            if path.exists()
            else {"name": run.name, "algo": algo, "variant": variant, "seed": seed, "splits": {}}
        )
        todo = [s for s in splits if s not in rec["splits"]]
        if not todo:
            continue
        model = load_model(run / "best.pt", device)
        for s in todo:
            mode = getattr(model, "valid_parents", "ties")
            key = (s, algo, mode)
            if key not in datasets:
                datasets[key] = NARDataset(data, s, algo, valid_parents=mode)
            if (s, algo) not in infos:
                infos[(s, algo)] = split_info(data, s, algo)
            info = infos[(s, algo)]
            bs = 8 if info["T_mean"] > LONG_T else batch_size
            r = evaluate_split(model, datasets[key], device, batch_size=bs)
            rec["splits"][s] = {**r, **info}
            path.write_text(json.dumps(rec, indent=2) + "\n")
            scored += 1
            print(
                f"[{i}/{len(runs)}] {run.name:>24} {s:>15}  parent acc {r['parent_acc']:.4f}"
                f"  graph exact {r['graph_exact']:.4f}"
            )
    return scored


# ---------------------------------------------------------------- report


def _variants(groups, algo: str) -> list[str]:
    known = list(STYLE) + list(EXTRA_STYLE)
    present = {v for a, v in groups if a == algo}
    return [v for v in known if v in present] + sorted(present - set(known))


def _algos(groups) -> list[str]:
    return [a for a in ALGO_NAMES if any(k[0] == a for k in groups)]


def _group_splits(groups, group: str) -> list[str]:
    first = next(iter(groups.values()))[0]
    return [s for s in first if group_of(s) == group]


def _vals(seeds: list[dict], splits: list[str], metric: str) -> np.ndarray:
    return np.array([[run[s][metric] for s in splits] for run in seeds])  # (seeds, splits)


def _subplots(n_panels: int):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, n_panels, figsize=(5.4 * n_panels, 4.2), squeeze=False)
    return plt, fig, axes[0]


def _finish(plt, fig, ax_list, path, ylabel, top=1.02):
    for ax in ax_list:
        ax.set_ylim(0, top)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def line_plot(groups, group: str, x_key: str, path, metric="graph_exact", v2=None) -> bool:
    """Metric against ``x_key`` (``n_mean`` or ``degree``) for one group, per algorithm."""
    algos = _algos(groups)
    if not algos or not _group_splits(groups, group):
        return False
    plt, fig, axes = _subplots(len(algos))
    for ax, algo in zip(axes, algos, strict=True):
        for v in _variants(groups, algo):
            seeds = groups[(algo, v)]
            splits = [s for s in _group_splits(groups, group) if s in seeds[0]]
            if not splits:
                continue
            xs = [seeds[0][s][x_key] for s in splits]
            vals = _vals(seeds, splits, metric)
            color, marker = _style(v)
            label = f"{v} ({len(seeds)})"
            ax.plot(xs, vals.mean(0), marker=marker, color=color, lw=2, ms=6, label=label)
            if len(seeds) > 1:
                ax.fill_between(xs, vals.min(0), vals.max(0), color=color, alpha=0.15, lw=0)
            if v2 and (algo, v) in v2:
                old = v2[(algo, v)]
                old_splits = [s for s in old[0] if s.startswith("test_")]
                ox = [old[0][s]["n_mean"] for s in old_splits]
                ax.plot(
                    ox,
                    _vals(old, old_splits, metric).mean(0),
                    ls="--",
                    marker=marker,
                    mfc="none",
                    color=color,
                    lw=1.5,
                    ms=6,
                    label=f"{v}, v2 (degree grows)",
                )
        if x_key == "n_mean":
            ax.set_xscale("log", base=2)
            ax.set_xticks([16, 32, 64, 128, 256], ["16", "32", "64", "128", "256"])
            ax.set_xlabel("test graph size n (trained on 8-16)")
        else:
            ax.set_xscale("log", base=2)
            ticks = sorted({round(x, 1) for x in xs})
            ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
            ax.set_xlabel("average degree (trained at about 4.5)")
        ax.set_title(f"{ALGO_NAMES[algo]}: {GROUPS[group][1]}")
        ax.legend(frameon=False, loc="lower left", fontsize=8, title="variant (seeds)")
    _finish(plt, fig, axes, path, METRIC_NAMES[metric])
    return True


def bar_plot(groups, group: str, path, metric="graph_exact", reference=None) -> bool:
    """Grouped bars: one cluster per test set, one bar per variant.

    ``reference`` maps (algo, variant) to per-seed split dicts whose ``test_id`` is drawn as
    a first "train-like" cluster.
    """
    algos = _algos(groups)
    splits = _group_splits(groups, group)
    if not algos or not splits:
        return False
    plt, fig, axes = _subplots(len(algos))
    for ax, algo in zip(axes, algos, strict=True):
        variants = _variants(groups, algo)
        labels = (["train-like (v2 test_id)"] if reference else []) + splits
        width = 0.8 / max(len(variants), 1)
        for j, v in enumerate(variants):
            seeds = groups[(algo, v)]
            cols = [_vals(seeds, [s], metric)[:, 0] for s in splits]
            if reference:
                ref = reference.get((algo, v))
                cols = [_vals(ref, ["test_id"], metric)[:, 0] if ref else np.array([np.nan])] + cols
            color, _ = _style(v)
            for i, c in enumerate(cols):
                x = i + (j - (len(variants) - 1) / 2) * width
                ax.bar(x, np.mean(c), width * 0.9, color=color, label=v if i == 0 else None)
                ax.vlines(x, np.min(c), np.max(c), color="#333333", lw=1)
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right", fontsize=8)
        ax.set_title(f"{ALGO_NAMES[algo]}: {GROUPS[group][1]}")
        # Above the 100% line, so bars that reach the top never hide the legend.
        ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=len(variants))
    _finish(plt, fig, axes, path, METRIC_NAMES[metric], top=1.15)
    return True


def table(groups) -> str:
    """Markdown: per algorithm, one row per test set with its statistics and scores."""
    lines = []
    for algo in _algos(groups):
        variants = _variants(groups, algo)
        first = groups[(algo, variants[0])][0]
        head = ["group", "test set", "n", "degree", "unreached", "steps T (max)"]
        head += [f"{v} graphs correct" for v in variants]
        head += [f"{v} parent acc" for v in variants]
        head += [f"{v} unreached nodes correct" for v in variants]
        lines += [
            f"### {ALGO_NAMES[algo]}\n",
            "Mean over seeds (min-max), in %.\n",
            "| " + " | ".join(head) + " |",
            "|" + "---|" * len(head),
        ]
        for s, r in first.items():
            cells = [
                group_of(s) or "-",
                f"`{s}`",
                f"{r['n_mean']:.0f}",
                f"{r['degree']:.1f}",
                f"{100 * r['unreached']:.1f}%",
                f"{r['T_mean']:.1f} ({r['T_max']})",
            ]
            for metric in ("graph_exact", "parent_acc", "unreached_parent_acc"):
                for v in variants:
                    seeds = groups[(algo, v)]
                    if s not in seeds[0] or seeds[0][s].get(metric) is None:
                        cells.append("-")
                        continue
                    vals = _vals(seeds, [s], metric)[:, 0] * 100
                    cells.append(f"{vals.mean():.1f} ({vals.min():.1f}-{vals.max():.1f})")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def report(results_dir, out, v2_results=None) -> list[Path]:
    """Write every figure and the table. Returns the paths written."""
    groups = load_results(results_dir)
    if not groups:
        raise FileNotFoundError(f"no result files in {results_dir}")
    v2 = load_results(v2_results) if v2_results else None
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    figures = [
        ("v3_size.png", lambda p: line_plot(groups, "A", "n_mean", p, v2=v2)),
        ("v3_degree.png", lambda p: line_plot(groups, "B", "degree", p)),
        ("v3_shape.png", lambda p: bar_plot(groups, "C", p)),
        ("v3_weights.png", lambda p: bar_plot(groups, "D", p, reference=v2)),
    ]
    for name, draw in figures:
        if draw(out / name):
            written.append(out / name)
    (out / "v3_table.md").write_text(table(groups))
    written.append(out / "v3_table.md")
    for p in written:
        print(f"wrote {p}")
    return written


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="v3 distribution-shift evaluation.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate", help="score finished runs on every v3 test set")
    e.add_argument("--runs", required=True, help="sweep output folder, e.g. runs/v2")
    e.add_argument("--data", default="data/v3")
    e.add_argument("--out", required=True, help="folder for per-run result files")
    e.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS))
    e.add_argument("--splits", nargs="*")
    r = sub.add_parser("report", help="figures and table from per-run result files")
    r.add_argument("--results", required=True)
    r.add_argument("--v2-results", help="v2 result folder, for the size and weight baselines")
    r.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "evaluate":
        evaluate(args.runs, args.data, args.out, args.variants, args.splits)
    else:
        report(args.results, args.out, args.v2_results)


if __name__ == "__main__":
    main()
