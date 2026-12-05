"""Losses that compare the model's per-step predictions with the v0 hints.

Prediction ``t`` (0-based, made after ``t + 1`` processor steps) is compared with hint
index ``t + 1``; hint index 0 is the starting state, which the model is given rather than
predicts. The output loss compares the last prediction with the final parents.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.utils import scatter


def pointer_loss(
    log_p: torch.Tensor, edge_index: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """Cross-entropy of parent pointers, allowing several correct parents.

    ``log_p`` (M,) holds log P(parent of v = u) for every edge u -> v and ``valid`` (M,)
    marks the edges that count as a correct parent (at least one per node). The loss is
    minus the log of the total probability a node puts on its valid parents, averaged
    over nodes. With exactly one valid edge per node this is ordinary cross-entropy.
    """
    dst = edge_index[1]
    n = int(dst.max()) + 1
    p_valid = scatter(log_p.exp() * valid.float(), dst, dim=0, dim_size=n, reduce="sum")
    return -p_valid.clamp_min(1e-12).log().mean()


def reached_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy for BFS's "is this node reached?" hint."""
    return F.binary_cross_entropy_with_logits(logits, target)


def dist_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error on distances, only where the node is reached (``mask`` = 1)."""
    mask = mask.bool()
    if not mask.any():
        return pred.sum() * 0.0  # keeps the graph connected for backward
    return F.mse_loss(pred[mask], target[mask])


def total_loss(
    preds: list[dict[str, torch.Tensor]], batch, algo: str, hints: bool = True
) -> tuple[torch.Tensor, dict[str, float]]:
    """Mean hint loss over steps + output loss on the final parents.

    With ``hints=False`` only the output loss is backpropagated: the model still runs every
    step, but nothing tells it what the intermediate steps should look like. The hint parts
    are still computed and logged, so you can see whether the steps track the algorithm
    anyway.

    Returns the loss to backpropagate and a dict of its parts (plain floats) for logging.
    """
    T_pad = batch.hint_parent_index.shape[1]
    parts = {"hint_parent": 0.0, "hint_node": 0.0}
    hint = preds[0]["parent_log_p"].new_zeros(())
    for t, p in enumerate(preds):
        k = min(t + 1, T_pad - 1)  # hint index this prediction is compared with
        lp = pointer_loss(p["parent_log_p"], batch.edge_index, batch.hint_parent_valid[:, k])
        if algo == "bfs":
            ln = reached_loss(p["reached_logit"], batch.hint_reached[:, k])
        else:
            ln = dist_loss(p["dist"], batch.hint_dist[:, k], batch.hint_dist_mask[:, k])
        hint = hint + lp + ln
        parts["hint_parent"] += lp.item()
        parts["hint_node"] += ln.item()
    hint = hint / len(preds)
    out = pointer_loss(preds[-1]["parent_log_p"], batch.edge_index, batch.parent_valid)
    parts = {k: v / len(preds) for k, v in parts.items()}
    parts["output"] = out.item()
    loss = hint + out if hints else out
    parts["total"] = loss.item()
    return loss, parts


def parent_correct(
    pred_parent: torch.Tensor, edge_index: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """(N,) bool: is each node's predicted parent one of its valid parents?"""
    src, dst = edge_index
    hit = (src == pred_parent[dst]) & valid
    n = pred_parent.size(0)
    return scatter(hit.float(), dst, dim=0, dim_size=n, reduce="max").bool()


def parent_accuracy(
    pred_parent: torch.Tensor, edge_index: torch.Tensor, valid: torch.Tensor
) -> float:
    """Share of nodes whose predicted parent is a valid parent."""
    return parent_correct(pred_parent, edge_index, valid).float().mean().item()
