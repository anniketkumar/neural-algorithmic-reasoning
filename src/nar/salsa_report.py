"""v4 part B: BFS on the SALSA-CLRS test sets, as a table and a figure.

    python -m nar.shift evaluate --runs runs/v4 --data data/salsa --out results/v4_salsa \\
        --variants salsa std
    python -m nar.salsa_report --results results/v4_salsa --out docs/v4

Writes ``v4_salsa_table.md`` and ``v4_salsa.png`` into ``--out``.

Scores are SALSA's two BFS metrics (``baselines/core/metrics.py`` in their repository):

* **node accuracy**: share of a graph's nodes whose predicted parent is exactly the
  reference parent, averaged over graphs. Every graph in a test set has the same size,
  so this equals our pooled ``clrs_score``.
* **graph accuracy**: share of graphs with every node right; for a model trained with
  ``valid_parents: exact`` this is our ``graph_exact``.

Both are in %, mean ± standard deviation over seeds (``ddof=1``). The figure shows node
accuracy against n per graph family, mean over seeds with a min-max band.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nar.compare import load_results
from nar.salsa_data import FAMILIES, TEST_SIZES

FAMILY_NAMES = {"er": "Erdős–Rényi", "ws": "Watts–Strogatz", "delaunay": "Delaunay"}
VARIANT_LABELS = {
    "salsa": "trained on SALSA (sparse ER, n 4–16)",
    "std": "trained on CLRS-30 (dense ER, n 16)",
}
VARIANT_STYLE = {"salsa": ("#257de0", "o"), "std": ("#f47230", "s")}
METRICS = {"clrs_score": "node acc", "graph_exact": "graph acc"}

# SALSA-CLRS paper (Minder et al. 2023, arXiv:2309.12253v2), Table 1: BFS node accuracy
# in %, mean of 5 seeds, models trained WITHOUT hints on ER graphs up to n = 16.
# Order: n = 16, 80, 160, 800, 1600. Read from the HTML and PDF, which agree; check again
# by eye before quoting (v4 Task 8).
_T1 = {
    "GIN(E)": {
        "er": (100.0, 99.6, 99.3, 98.0, 98.0),
        "ws": (99.9, 92.9, 86.7, 70.4, 75.3),
        "delaunay": (100.0, 94.3, 84.6, 52.7, 45.9),
    },
    "PGN": {
        "er": (100.0, 99.8, 99.5, 99.0, 98.9),
        "ws": (100.0, 95.5, 88.7, 75.9, 80.6),
        "delaunay": (100.0, 98.2, 90.4, 53.6, 40.3),
    },
    "RecGNN": {
        "er": (100.0, 99.8, 99.5, 99.3, 99.2),
        "ws": (100.0, 97.8, 94.2, 82.2, 82.1),
        "delaunay": (100.0, 98.5, 92.0, 67.1, 55.6),
    },
}
PUBLISHED = {
    model: {
        f"{f}_{n}": v for f, vals in fams.items() for n, v in zip(TEST_SIZES, vals, strict=True)
    }
    for model, fams in _T1.items()
}
PUBLISHED_SOURCE = "Minder et al. 2023 (SALSA-CLRS), Table 1"


def _variants(groups) -> list[str]:
    present = [v for a, v in groups if a == "bfs"]
    return [v for v in VARIANT_LABELS if v in present] + sorted(set(present) - set(VARIANT_LABELS))


def _splits(groups) -> list[str]:
    seen = {s for seeds in groups.values() for run in seeds for s in run}
    return [f"{f}_{n}" for f in FAMILIES for n in TEST_SIZES if f"{f}_{n}" in seen]


def stats(seeds: list[dict], split: str, metric: str) -> tuple[float, float] | None:
    """Mean and standard deviation over seeds in %, or None if no seed scored the split."""
    vals = [100 * run[split][metric] for run in seeds if split in run]
    if not vals:
        return None
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def _cell(s) -> str:
    return "–" if s is None else f"{s[0]:.1f} ± {s[1]:.1f}"


def table(groups) -> str:
    variants = _variants(groups)
    splits = _splits(groups)
    head = ["Test set", "n", "steps (mean)"]
    for v in variants:
        head += [f"{v}: {m}" for m in METRICS.values()]
    head += [f"{m}: node acc" for m in PUBLISHED]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for split in splits:
        family, n = split.rsplit("_", 1)
        info = next(run[split] for seeds in groups.values() for run in seeds if split in run)
        row = [FAMILY_NAMES.get(family, family), n, f"{info.get('T_mean', float('nan')):.1f}"]
        for v in variants:
            row += [_cell(stats(groups[("bfs", v)], split, m)) for m in METRICS]
        row += [f"{PUBLISHED[m][split]:.1f}" if split in PUBLISHED[m] else "–" for m in PUBLISHED]
        lines.append("| " + " | ".join(row) + " |")
    seeds = {v: len(groups[("bfs", v)]) for v in variants}
    notes = [
        "",
        "Node acc: % of nodes whose predicted parent is exactly the reference one; graph "
        "acc: % of graphs with every node right. Mean ± standard deviation over seeds "
        "(" + ", ".join(f"{v}: {k}" for v, k in seeds.items()) + ").",
    ]
    notes += [f"- **{v}**: {VARIANT_LABELS.get(v, v)}" for v in variants]
    notes += [
        f"- **{', '.join(PUBLISHED)}**: {PUBLISHED_SOURCE}, mean of 5 seeds. Those models "
        "were trained without hints; ours are trained with them."
    ]
    return "\n".join(lines + notes) + "\n"


def figure(groups, path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    splits = set(_splits(groups))
    fams = [f for f in FAMILIES if any(s.startswith(f + "_") for s in splits)]
    fig, axes = plt.subplots(1, len(fams), figsize=(4.6 * len(fams), 3.8), squeeze=False)
    for ax, fam in zip(axes[0], fams, strict=True):
        sizes = [n for n in TEST_SIZES if f"{fam}_{n}" in splits]
        for v in _variants(groups):
            seeds = groups[("bfs", v)]
            vals = np.array(
                [[100 * run[f"{fam}_{n}"]["clrs_score"] for n in sizes] for run in seeds]
            )
            color, marker = VARIANT_STYLE.get(v, ("#666666", "x"))
            ax.plot(sizes, vals.mean(0), color=color, marker=marker, label=VARIANT_LABELS.get(v, v))
            ax.fill_between(sizes, vals.min(0), vals.max(0), color=color, alpha=0.15, lw=0)
        best = [PUBLISHED["RecGNN"][f"{fam}_{n}"] for n in sizes]
        ax.plot(sizes, best, color="#888888", ls="--", label="RecGNN, SALSA paper")
        ax.set_xscale("log")
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.minorticks_off()
        ax.set_title(FAMILY_NAMES.get(fam, fam))
        ax.set_xlabel("nodes (log scale)")
        ax.set_ylim(top=100.5)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("node accuracy (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(results: str | Path, out: str | Path) -> str:
    groups = {k: v for k, v in load_results(results).items() if k[0] == "bfs"}
    if not groups:
        raise FileNotFoundError(f"no BFS result files in {results}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    text = table(groups)
    (out / "v4_salsa_table.md").write_text(text)
    figure(groups, out / "v4_salsa.png")
    return text


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="SALSA-CLRS BFS table and figure.")
    ap.add_argument("--results", required=True, help="folder of nar.shift result files")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    print(report(args.results, args.out))
    print(f"wrote {args.out}/v4_salsa_table.md and v4_salsa.png")


if __name__ == "__main__":
    main()
