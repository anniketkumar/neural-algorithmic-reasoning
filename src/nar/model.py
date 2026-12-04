"""The neural network that learns to execute an algorithm.

Encode -> process (repeated) -> decode. This file currently holds the processor: one
message-passing step whose weights are shared across all steps. Encoders, decoders and
the full model follow in task 3.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.utils import scatter

AGGREGATIONS = ("sum", "mean", "max", "min")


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
    """

    def __init__(self, h: int = 128, aggr: str = "max"):
        super().__init__()
        if aggr not in AGGREGATIONS:
            raise ValueError(f"aggr must be one of {AGGREGATIONS}, got {aggr!r}")
        self.aggr = aggr
        # Message from u to v sees: sender state, receiver state, receiver inputs, edge.
        self.msg = mlp(4 * h, h, h)
        # New state of v sees: old state, inputs, aggregated messages.
        self.upd = mlp(3 * h, h, h)

    def forward(
        self, hid: torch.Tensor, z: torch.Tensor, e: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        src, dst = edge_index  # (M,), (M,)

        # 1. Message: one vector per edge. hid[src] copies each sender's state onto its
        #    edges ("gather"), exactly like dist[senders] in the v0 Bellman-Ford code.
        m = self.msg(torch.cat([hid[src], hid[dst], z[dst], e], dim=-1))  # (M, h)

        # 2. Aggregate: combine all messages arriving at each node, elementwise, with an
        #    order-independent reduction ("scatter-reduce", like np.minimum.at in v0).
        #    dim_size makes sure every node gets a row even if it had no messages; with
        #    self-loops every node has at least one.
        agg = scatter(m, dst, dim=0, dim_size=hid.size(0), reduce=self.aggr)  # (N, h)

        # 3. Update: compute each node's new state from what it had and what it heard.
        return self.upd(torch.cat([hid, z, agg], dim=-1))  # (N, h)
