"""Score trained models on every test split and plot accuracy against graph size.

    python -m nar.evaluate run --run runs/bfs_s0 runs/bfs_s1 --data data/v0 \\
        --out results/v1_bfs.json
    python -m nar.evaluate plot results/v1_bfs.json results/v1_bellman_ford.json \\
        --out docs/v1_size_generalisation.png

Metrics per split (all computed without any hints given to the model):

* ``parent_acc``: share of nodes whose predicted parent is a valid parent.
* ``v0_parent_acc``: share of nodes whose predicted parent is exactly v0's choice (lower
  for BFS, where ties are common and any tied parent is correct).
* ``graph_exact``: share of graphs where every node's parent is valid.
* ``clrs_score``: CLRS-30's own score for the ``pi`` output (see ``clrs_pointer_score``):
  share of all nodes, pooled over the whole split, whose predicted parent is exactly the
  reference one. Always strict, whatever ``valid_parents`` mode the model was trained in.
* ``reached_parent_acc`` / ``unreached_parent_acc``: parent accuracy on nodes the source
  can reach, and on nodes it can't (on a disconnected graph those must point at
  themselves); ``unreached_share`` is the share of nodes in the second group. On a
  connected dataset ``unreached_parent_acc`` is ``None``.
* ``per_step_parent_acc``: parent accuracy after each processor step, against that
  step's hint; shows where in the execution mistakes start.
* ``per_step_reached_acc`` (BFS) or ``per_step_dist_mae`` (Bellman-Ford).

Extra steps (``--step-multipliers 1 2 4``): a finished algorithm doesn't change if you run
it longer, so a model that really learned it shouldn't either. With multiplier m the model
runs m times as many processor steps as the trace needs, and every step past the end of
the trace is compared with the final state. Results for m > 1 go under ``by_multiplier``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.utils import scatter

from nar.data import NARDataset, make_loader
from nar.losses import parent_correct
from nar.train import load_model, pick_device, steps_for

DEFAULT_SPLITS = ["test_id", "test_n32", "test_n64", "test_n128", "test_n256"]


def clrs_pointer_score(pred, truth) -> float:
    """CLRS-30's score for a node-pointer output, such as ``pi`` in BFS and Bellman-Ford.

    Copied from dm-clrs 2.0.3, ``clrs/_src/evaluation.py``:
    ``_EVAL_FN[Type.POINTER] = lambda pred, truth: np.mean((pred == truth) * 1.0)``.
    ``clrs/examples/run.py`` (``collect_and_eval``) concatenates the predictions for the
    whole split first and calls it once, so every node of every graph counts equally
    (the papers call this "micro-F1"). BFS and Bellman-Ford have one output, ``pi``, so
    this is also their overall ``score``.

    ``pred`` and ``truth`` hold each node's parent as a node index within its own graph.
    """
    pred, truth = np.asarray(pred), np.asarray(truth)
    if pred.shape != truth.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {truth.shape}")
    return float(np.mean((pred == truth) * 1.0))


@torch.no_grad()
def evaluate_split(model, dataset, device, batch_size: int = 32, step_multiplier: int = 1) -> dict:
    """Score ``model`` on ``dataset``, running ``step_multiplier`` times the needed steps."""
    if step_multiplier < 1:
        raise ValueError(f"step_multiplier must be >= 1, got {step_multiplier}")
    model.eval()
    algo = model.algo
    nodes = graphs = 0
    ok = v0_ok = graph_ok = 0
    un_ok = un_nodes = 0
    step_ok: list[float] = []
    step_node: list[float] = []
    step_count: list[float] = []
    sizes = []
    clrs_pred: list[np.ndarray] = []
    clrs_truth: list[np.ndarray] = []
    for batch in make_loader(dataset, batch_size):
        batch = batch.to(device)
        preds = model(batch, step_multiplier * steps_for(batch))
        final = preds[-1]["parent"]
        correct = parent_correct(final, batch.edge_index, batch.parent_valid)
        ok += correct.sum().item()
        v0_ok += (final == batch.parent_index).sum().item()
        offset = batch.ptr[batch.batch]  # node ids within each graph, as CLRS stores them
        clrs_pred.append((final - offset).cpu().numpy())
        clrs_truth.append((batch.parent_index - offset).cpu().numpy())
        per_graph = scatter(correct.float(), batch.batch, dim=0, reduce="min")
        graph_ok += per_graph.sum().item()
        if algo == "bfs":
            unreached = batch.hint_reached[:, -1] == 0
        else:
            unreached = batch.hint_dist_mask[:, -1] == 0
        un_ok += correct[unreached].sum().item()
        un_nodes += unreached.sum().item()
        nodes += batch.num_nodes
        graphs += batch.num_graphs
        sizes.extend(torch.bincount(batch.batch).tolist())

        T_pad = batch.hint_parent_index.shape[1]
        for t, p in enumerate(preds):
            k = min(t + 1, T_pad - 1)
            if len(step_ok) <= t:
                step_ok.append(0.0)
                step_node.append(0.0)
                step_count.append(0.0)
            c = parent_correct(p["parent"], batch.edge_index, batch.hint_parent_valid[:, k])
            step_ok[t] += c.sum().item()
            step_count[t] += batch.num_nodes
            if algo == "bfs":
                hit = (p["reached_logit"] > 0).float() == batch.hint_reached[:, k]
                step_node[t] += hit.sum().item()
            else:
                m = batch.hint_dist_mask[:, k].bool()
                step_node[t] += (p["dist"][m] - batch.hint_dist[m, k]).abs().sum().item()

    result = {
        "graphs": graphs,
        "nodes": nodes,
        "n_mean": float(np.mean(sizes)),
        "parent_acc": ok / nodes,
        "v0_parent_acc": v0_ok / nodes,
        "graph_exact": graph_ok / graphs,
        "clrs_score": clrs_pointer_score(np.concatenate(clrs_pred), np.concatenate(clrs_truth)),
        "reached_parent_acc": (ok - un_ok) / (nodes - un_nodes),
        "unreached_parent_acc": un_ok / un_nodes if un_nodes else None,
        "unreached_share": un_nodes / nodes,
        "per_step_parent_acc": [a / c for a, c in zip(step_ok, step_count, strict=True)],
    }
    key = "per_step_reached_acc" if algo == "bfs" else "per_step_dist_mae"
    # Distance error is averaged over all nodes counted at that step (reached or not).
    result[key] = [a / c for a, c in zip(step_node, step_count, strict=True)]
    return result


SUMMARY_KEYS = ("parent_acc", "v0_parent_acc", "graph_exact", "clrs_score")


def evaluate_runs(
    runs: list[str],
    data: str,
    splits: list[str] | None = None,
    multipliers: list[int] | None = None,
) -> dict:
    """Evaluate each run's ``best.pt`` on each split. All runs must share one algorithm.

    ``multipliers`` (default ``[1]``) also scores each split with that many times the
    needed steps; their summary metrics are stored under ``by_multiplier``.
    """
    multipliers = sorted(set(multipliers or [1]) | {1})
    device = pick_device()
    splits = splits or DEFAULT_SPLITS
    models = {r: load_model(Path(r) / "best.pt", device) for r in runs}
    algos = {m.algo for m in models.values()}
    if len(algos) != 1:
        raise ValueError(f"runs mix algorithms: {sorted(algos)}")
    algo = algos.pop()
    out = {"algo": algo, "data": data, "runs": {}}
    datasets: dict[tuple[str, str], NARDataset] = {}
    for run, model in models.items():
        out["runs"][run] = {}
        mode = getattr(model, "valid_parents", "ties")  # score as the model was trained
        for s in splits:
            if (s, mode) not in datasets:
                datasets[(s, mode)] = NARDataset(data, s, algo, valid_parents=mode)
            ds = datasets[(s, mode)]
            r = evaluate_split(model, ds, device)
            if len(multipliers) > 1:
                r["by_multiplier"] = {"1": {k: r[k] for k in SUMMARY_KEYS}}
                for m in multipliers[1:]:
                    rm = evaluate_split(model, ds, device, step_multiplier=m)
                    r["by_multiplier"][str(m)] = {k: rm[k] for k in SUMMARY_KEYS}
            out["runs"][run][s] = r
            extra = "".join(
                f"  x{m} {v['graph_exact']:.4f}"
                for m, v in r.get("by_multiplier", {}).items()
                if m != "1"
            )
            print(
                f"{run:>24} {s:>10}  n={r['n_mean']:5.0f}  parent acc {r['parent_acc']:.4f}"
                f"  graph exact {r['graph_exact']:.4f}  clrs {r['clrs_score']:.4f}{extra}"
            )
    return out


def plot(result_files: list[str], path: str, metric: str = "parent_acc") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"bfs": "BFS", "bellman_ford": "Bellman-Ford"}
    fig, ax = plt.subplots(figsize=(6, 4))
    for f in result_files:
        res = json.loads(Path(f).read_text())
        runs = list(res["runs"].values())
        splits = list(runs[0])
        xs = [runs[0][s]["n_mean"] for s in splits]
        vals = np.array([[r[s][metric] for s in splits] for r in runs])  # (runs, splits)
        mean = vals.mean(0)
        label = f"{names.get(res['algo'], res['algo'])} ({len(runs)} seed{'s' * (len(runs) > 1)})"
        (line,) = ax.plot(xs, mean, "o-", label=label)
        if len(runs) > 1:
            ax.fill_between(xs, vals.min(0), vals.max(0), color=line.get_color(), alpha=0.15)
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 32, 64, 128, 256], ["16", "32", "64", "128", "256"])
    ax.axvspan(8, 16, color="grey", alpha=0.08)
    ax.text(
        11.3,
        0.5,
        "train sizes (8-16)",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="center",
        rotation=90,
        fontsize=8,
        color="grey",
    )
    ax.set_xlim(8, 300)
    ax.set_xlabel("test graph size n (nodes)")
    ax.set_ylabel(
        {"parent_acc": "parent accuracy", "graph_exact": "graphs fully correct"}.get(metric, metric)
    )
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate NAR models.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="score checkpoints on test splits")
    r.add_argument("--run", nargs="+", required=True, help="run folders holding best.pt")
    r.add_argument("--data", default="data/v0")
    r.add_argument("--splits", nargs="*")
    r.add_argument(
        "--step-multipliers",
        nargs="+",
        type=int,
        default=[1],
        help="also run m times the needed steps, e.g. 1 2 4",
    )
    r.add_argument("--out", required=True)
    p = sub.add_parser("plot", help="accuracy vs graph size from result files")
    p.add_argument("results", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--metric", default="parent_acc")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        res = evaluate_runs(args.run, args.data, args.splits, args.step_multipliers)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
        print(f"wrote {args.out}")
    else:
        plot(args.results, args.out, args.metric)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
