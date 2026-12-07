"""Per-split statistics and a summary plot for a generated dataset.

python -m nar.stats data/v0 --out docs/v0_stats.png
python -m nar.stats data/v3 --table docs/v3/v3_data_stats.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nar.generate import load_split


def split_stats(records: list[dict], algorithms: list[str]) -> dict[str, np.ndarray]:
    """Arrays over records: ``n``, ``mean_degree``, ``unreached`` and ``T/<algorithm>``.

    ``unreached`` is the share of nodes the source cannot reach (0 on a connected graph).
    Those nodes are trivially correct when they point at themselves.
    """
    out = {
        "n": np.array([r["n"] for r in records]),
        "mean_degree": np.array([r["edge_index"].shape[1] / r["n"] for r in records]),
        "unreached": np.array([_unreached(r) for r in records]),
    }
    for a in algorithms:
        out[f"T/{a}"] = np.array([r[f"{a}/T"] for r in records])
    return out


def _unreached(rec: dict) -> float:
    if rec.get("connected", True):
        return 0.0
    reached = rec["bfs/hints/reached"][-1] if "bfs/hints/reached" in rec else None
    if reached is None:
        return float("nan")
    return float(1.0 - reached.float().mean())


def markdown_table(stats: dict[str, dict[str, np.ndarray]]) -> str:
    """One row per split: graphs, n, mean degree, unreached share and mean/max steps."""
    algos = [k for k in next(iter(stats.values())) if k.startswith("T/")]
    head = ["split", "graphs", "n", "degree", "unreached"] + [f"T {k[2:]} (max)" for k in algos]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, s in stats.items():
        n_lo, n_hi = int(s["n"].min()), int(s["n"].max())
        n_txt = str(n_lo) if n_lo == n_hi else f"{n_lo}-{n_hi}"
        cells = [
            f"`{name}`",
            str(len(s["n"])),
            n_txt,
            f"{s['mean_degree'].mean():.2f}",
            f"{100 * np.nanmean(s['unreached']):.1f}%",
        ] + [f"{s[k].mean():.1f} ({int(s[k].max())})" for k in algos]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n"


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
    metrics = [k for k in next(iter(stats.values())) if k not in ("n", "unreached")]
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
    ap.add_argument("--table", help="write a Markdown table of the statistics here")
    args = ap.parse_args(argv)
    _, stats = dataset_stats(args.root)
    print(
        f"{'split':>14} {'graphs':>7} {'n':>9} {'degree':>7} {'unreached':>9}  "
        + "  ".join(f"{k:>16}" for k in next(iter(stats.values())) if k.startswith("T/"))
    )
    for name, s in stats.items():
        Ts = "  ".join(f"{s[k].mean():6.2f} (max {s[k].max():2d})" for k in s if k.startswith("T/"))
        print(
            f"{name:>14} {len(s['n']):>7} {s['n'].min():>4}-{s['n'].max():<4}"
            f" {s['mean_degree'].mean():>7.2f} {100 * np.nanmean(s['unreached']):>8.1f}%  {Ts}"
        )
    if args.table:
        Path(args.table).parent.mkdir(parents=True, exist_ok=True)
        Path(args.table).write_text(markdown_table(stats))
        print(f"wrote {args.table}")
    if args.out:
        plot(stats, args.out)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
