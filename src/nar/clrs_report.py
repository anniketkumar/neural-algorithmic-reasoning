"""Put our CLRS-30 test scores next to the published ones.

    python -m nar.evaluate run --run runs/v4/bfs__std__s* --data data/clrs \\
        --splits val test --out results/v4/bfs.json
    python -m nar.evaluate run --run runs/v4/bellman_ford__std__s* --data data/clrs \\
        --splits val test --out results/v4/bellman_ford.json
    python -m nar.clrs_report results/v4/bfs.json results/v4/bellman_ford.json \\
        --out docs/v4/v4_table.md

The comparison uses CLRS's own score (``clrs_score`` from ``nar.evaluate``: share of all
test nodes whose predicted parent is exactly CLRS's), in %, as mean ± standard deviation
over seeds. A second table adds our own metrics for the same runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ALGOS = ("bfs", "bellman_ford")
ALGO_NAMES = {"bfs": "BFS", "bellman_ford": "Bellman-Ford"}

# Test score (n = 64) in %, mean ± std over seeds, as (BFS, Bellman-Ford).
# NOT YET CHECKED BY EYE against the papers' PDFs: do that before quoting them (v4 Task 8).
CLRS_PAPER = "Veličković et al. 2022, Table 2 (Appendix C)"
IBARZ = "Ibarz et al. 2022, Table 2 (Appendix A)"
PUBLISHED = [
    ("Deep Sets", CLRS_PAPER, (98.63, 0.38), (51.33, 0.85)),
    ("GAT", CLRS_PAPER, (99.04, 0.21), (87.91, 1.19)),
    ("Memnet", CLRS_PAPER, (43.34, 0.04), (40.04, 1.46)),
    ("MPNN", CLRS_PAPER, (99.89, 0.05), (92.01, 0.28)),
    ("PGN", CLRS_PAPER, (99.63, 0.29), (92.99, 0.34)),
    ("Triplet-GMPNN", IBARZ, (99.73, 0.04), (97.39, 0.19)),
]


def seed_stats(result: dict, split: str, metric: str) -> tuple[float, float, int]:
    """Mean and standard deviation (ddof=1, 0 for one seed) over the runs, in %."""
    vals = [100 * r[split][metric] for r in result["runs"].values()]
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return float(np.mean(vals)), std, len(vals)


def fmt(mean: float, std: float) -> str:
    return f"{mean:.2f} ± {std:.2f}"


def load_results(paths: list[str]) -> dict[str, dict]:
    """Read ``nar.evaluate`` result files, one per algorithm."""
    out = {}
    for p in paths:
        res = json.loads(Path(p).read_text())
        if res["algo"] in out:
            raise ValueError(f"two result files for {res['algo']}")
        out[res["algo"]] = res
    return out


def report(results: dict[str, dict]) -> str:
    """Markdown: the comparison table, then our own metrics."""
    seeds = {seed_stats(r, "test", "clrs_score")[2] for r in results.values()}
    ours = []
    for algo in ALGOS:
        if algo in results:
            ours.append(f"**{fmt(*seed_stats(results[algo], 'test', 'clrs_score')[:2])}**")
        else:
            ours.append("not run")
    n_seeds = "/".join(str(s) for s in sorted(seeds))
    n_seeds += " seed" if seeds == {1} else " seeds"
    lines = [
        "| Model | Source | BFS | Bellman-Ford |",
        "|---|---|---|---|",
        f"| **Ours** (MPNN, max, 1,000 training graphs) | this repo, {n_seeds} "
        f"| {ours[0]} | {ours[1]} |",
    ]
    for name, src, bfs, bf in PUBLISHED:
        lines.append(f"| {name} | {src} | {fmt(*bfs)} | {fmt(*bf)} |")
    lines += [
        "",
        "CLRS-30 test set: 32 graphs of 64 nodes. Score: % of all test nodes whose "
        "predicted parent is exactly CLRS's (their `pi` output), mean ± standard "
        "deviation over seeds.",
        "",
        "| Algorithm | Val score (n = 16) | Test score (n = 64) | Test graphs fully right |",
        "|---|---|---|---|",
    ]
    for algo in ALGOS:
        if algo not in results:
            continue
        r = results[algo]
        cells = [
            fmt(*seed_stats(r, "val", "clrs_score")[:2]),
            fmt(*seed_stats(r, "test", "clrs_score")[:2]),
            fmt(*seed_stats(r, "test", "graph_exact")[:2]),
        ]
        lines.append(f"| {ALGO_NAMES[algo]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Compare CLRS-30 scores with published ones.")
    ap.add_argument("results", nargs="+", help="nar.evaluate result files (one per algo)")
    ap.add_argument("--out", required=True, help="markdown file to write")
    args = ap.parse_args(argv)
    text = report(load_results(args.results))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text)
    print(text)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
