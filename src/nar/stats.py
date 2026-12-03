"""Per-split statistics and a summary plot for a generated dataset.

python -m nar.stats data/v0 --out docs/v0_stats.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nar.generate import load_split


def split_stats(records: list[dict], algorithms: list[str]) -> dict[str, np.ndarray]:
    """Arrays over records: ``n``, ``mean_degree`` and ``T/<algorithm>``."""
    out = {
        "n": np.array([r["n"] for r in records]),
        "mean_degree": np.array([r["edge_index"].shape[1] / r["n"] for r in records]),
    }
    for a in algorithms:
        out[f"T/{a}"] = np.array([r[f"{a}/T"] for r in records])
    return out


def dataset_stats(root: str | Path) -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    algos = manifest["config"]["algorithms"]
    stats = {name: split_stats(load_split(root, name), algos) for name in manifest["splits"]}
    return manifest, stats


def plot(stats: dict[str, dict[str, np.ndarray]], path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    splits = list(stats)
    metrics = [k for k in next(iter(stats.values())) if k != "n"]
    titles = {"mean_degree": "Mean degree"}
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.6), sharex=True)
    for ax, m in zip(np.atleast_1d(axes), metrics, strict=True):
        data = [stats[s][m] for s in splits]
        ax.boxplot(data, showfliers=False, widths=0.6)
        means = [d.mean() for d in data]
        ax.plot(range(1, len(splits) + 1), means, "o-", ms=4, lw=1, label="mean")
        title = titles[m] if m in titles else f"Steps T ({m.split('/', 1)[1]})"
        ax.set_title(title)
        ax.set_xticks(range(1, len(splits) + 1), splits, rotation=45, ha="right")
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Summarise a generated dataset.")
    ap.add_argument("root")
    ap.add_argument("--out", help="write the summary plot here (PNG)")
    args = ap.parse_args(argv)
    _, stats = dataset_stats(args.root)
    print(
        f"{'split':>12} {'graphs':>7} {'n':>9} {'degree':>7}  "
        + "  ".join(f"{k:>16}" for k in next(iter(stats.values())) if k.startswith("T/"))
    )
    for name, s in stats.items():
        Ts = "  ".join(f"{s[k].mean():6.2f} (max {s[k].max():2d})" for k in s if k.startswith("T/"))
        print(
            f"{name:>12} {len(s['n']):>7} {s['n'].min():>4}-{s['n'].max():<4}"
            f" {s['mean_degree'].mean():>7.2f}  {Ts}"
        )
    if args.out:
        plot(stats, args.out)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
