"""The neural network that learns to execute an algorithm.

Encode -> process (repeated) -> decode:

* ``NARModel`` encodes the inputs once, then applies the same ``Processor`` step after
  step, and after every step reads predictions out with the decoders.
* ``Processor`` is one message-passing step whose weights are shared across all steps.
* ``PointerDecoder`` predicts each node's parent as a softmax over its incoming edges
  (self-loop included), the "pointer" representation used by the CLRS benchmark.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.utils import scatter

AGGREGATIONS = ("sum", "mean", "max", "min")
GATE_BIAS_INIT = -3.0


def mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    """Two linear layers with a ReLU between: the small learned function used everywhere."""
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Linear(d_hidden, d_out))


class Processor(nn.Module):
    """One step of message passing: message -> aggregate -> update.

    Shapes (N = nodes in the batch, M = edges in the batch including self-loops,
    h = hidden size):

        hid         (N, h)  current hidden state of every node
        z           (N, h)  encoded inputs, fed in again at every step
        e           (M, h)  encoded edge features (the weights)
        edge_index  (2, M)  row 0 = sender u, row 1 = receiver v of each edge u -> v
        returns     (N, h)  the new hidden state

    Args:
        h: hidden size.
        aggr: how a node combines its incoming messages: "max" (the default, aligned
            with Bellman-Ford's min), "min", "sum" or "mean". v2 compares them.
        gating: if True, each node mixes its candidate new state with its old one,
            ``new = g * candidate + (1 - g) * old``, with a learned gate g in (0, 1) per
            node and feature. Most nodes don't change in most steps, and a gate makes
            "keep my state" easy to learn.
    """

    def __init__(self, h: int = 128, aggr: str = "max", gating: bool = False):
        super().__init__()
        if aggr not in AGGREGATIONS:
            raise ValueError(f"aggr must be one of {AGGREGATIONS}, got {aggr!r}")
        self.aggr = aggr
        # Message from u to v sees both ends' states and inputs, plus the edge. The
        # sender's inputs matter: the hidden state starts at zero, so without z[src] the
        # first step could not tell a node that its neighbour is the source, and every
        # prediction would lag the algorithm by one hop.
        self.msg = mlp(5 * h, h, h)
        # New state of v sees: old state, inputs, aggregated messages.
        self.upd = mlp(3 * h, h, h)
        self.gating = gating
        if gating:
            # Same inputs as the update. The last bias starts at -3, so the gate starts
            # about 5% open (sigmoid(-3) = 0.047): at first each node mostly keeps its state.
            self.gate = mlp(3 * h, h, h)
            nn.init.constant_(self.gate[-1].bias, GATE_BIAS_INIT)

    def forward(
        self, hid: torch.Tensor, z: torch.Tensor, e: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        src, dst = edge_index  # (M,), (M,)

        # 1. Message: one vector per edge. hid[src] copies each sender's state onto its
        #    edges ("gather"), exactly like dist[senders] in the v0 Bellman-Ford code.
        m = self.msg(torch.cat([hid[src], z[src], hid[dst], z[dst], e], dim=-1))  # (M, h)

        # 2. Aggregate: combine all messages arriving at each node, elementwise, with an
        #    order-independent reduction ("scatter-reduce", like np.minimum.at in v0).
        #    dim_size makes sure every node gets a row even if it had no messages; with
        #    self-loops every node has at least one.
        agg = scatter(m, dst, dim=0, dim_size=hid.size(0), reduce=self.aggr)  # (N, h)

        # 3. Update: compute each node's new state from what it had and what it heard.
        inp = torch.cat([hid, z, agg], dim=-1)  # (N, 3h)
        candidate = self.upd(inp)  # (N, h)
        if not self.gating:
            return candidate
        # 4. Gate (optional): how much of the candidate to take, per node and feature.
        g = torch.sigmoid(self.gate(inp))  # (N, h), each value in (0, 1)
        return g * candidate + (1 - g) * hid


def group_log_softmax(scores: torch.Tensor, group: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Log-softmax of ``scores`` computed separately within each group.

    ``scores`` (M,) holds one score per edge and ``group`` (M,) the receiving node of each
    edge, so the result is, per edge u -> v, log P(parent of v is u). Subtracting each
    group's max first keeps ``exp`` from overflowing.
    """
    peak = scatter(scores, group, dim=0, dim_size=num_groups, reduce="max")
    shifted = scores - peak[group]
    log_norm = scatter(shifted.exp(), group, dim=0, dim_size=num_groups, reduce="sum").log()
    return shifted - log_norm[group]


def group_argmax(
    scores: torch.Tensor, group: torch.Tensor, values: torch.Tensor, num_groups: int
) -> torch.Tensor:
    """For each group, the ``values`` entry of its highest-scoring member.

    Ties go to the smallest value, matching the lowest-id rule used in the v0 traces.
    Used to turn per-edge pointer scores into a predicted parent per node.
    """
    best = scatter(scores, group, dim=0, dim_size=num_groups, reduce="max")
    is_best = scores == best[group]
    big = torch.iinfo(values.dtype).max
    candidates = torch.where(is_best, values, torch.full_like(values, big))
    return scatter(candidates, group, dim=0, dim_size=num_groups, reduce="min")


class PointerDecoder(nn.Module):
    """Scores every edge u -> v as "u is v's parent", from [hid_v, hid_u, e_uv]."""

    def __init__(self, h: int = 128):
        super().__init__()
        self.score = mlp(3 * h, h, 1)

    def forward(
        self, hid: torch.Tensor, e: torch.Tensor, edge_index: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index
        n = hid.size(0)
        scores = self.score(torch.cat([hid[dst], hid[src], e], dim=-1)).squeeze(-1)  # (M,)
        log_p = group_log_softmax(scores, dst, n)  # (M,) log P(parent of dst = src)
        parent = group_argmax(scores, dst, src, n)  # (N,) predicted parent per node
        return log_p, parent


class NARModel(nn.Module):
    """Encode -> process x steps -> decode, for one algorithm.

    ``forward(batch, steps)`` returns a list with one dict per processor step:

        "parent_log_p"   (M,)  log-probability of each incoming edge being the parent
        "parent"         (N,)  predicted parent (node id, batch-global)
        "reached_logit"  (N,)  BFS only: logit of "node is reached"
        "dist"           (N,)  Bellman-Ford only: predicted distance

    Prediction ``t`` (0-based) is made after ``t + 1`` processor steps, so it is compared
    with hint index ``t + 1``; the last one is the model's output.
    """

    def __init__(
        self, algo: str, h: int = 128, aggr: str = "max", gating: bool = False, node_in: int = 1
    ):
        super().__init__()
        if algo not in ("bfs", "bellman_ford"):
            raise ValueError(f"unknown algo {algo!r}")
        self.algo, self.h, self.node_in = algo, h, node_in
        # Node inputs -> z: the is-source flag (node_in = 1), plus CLRS's position (2).
        self.node_enc = nn.Linear(node_in, h)
        self.edge_enc = nn.Linear(1, h)  # weight -> e
        self.processor = Processor(h, aggr, gating)
        self.pointer = PointerDecoder(h)
        # Node-level head: reached logit for BFS, distance for Bellman-Ford.
        self.node_head = nn.Linear(2 * h, 1)

    def forward(self, batch, steps: int) -> list[dict[str, torch.Tensor]]:
        if steps < 1:
            raise ValueError("steps must be at least 1")
        edge_index = batch.edge_index
        z = self.node_enc(batch.x)  # (N, h), computed once
        e = self.edge_enc(batch.edge_attr)  # (M, h), computed once
        hid = torch.zeros_like(z)  # (N, h), the starting state

        preds = []
        for _ in range(steps):
            hid = self.processor(hid, z, e, edge_index)  # same weights every step
            log_p, parent = self.pointer(hid, e, edge_index)
            node_out = self.node_head(torch.cat([hid, z], dim=-1)).squeeze(-1)  # (N,)
            step = {"parent_log_p": log_p, "parent": parent}
            step["reached_logit" if self.algo == "bfs" else "dist"] = node_out
            preds.append(step)
        return preds
