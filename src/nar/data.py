"""Turn v0 records into PyTorch Geometric graphs and batches.

Each record becomes one ``NARData`` object for one algorithm. Conventions:

* Every per-node tensor has the node dimension first, because PyG concatenates graphs
  along dimension 0. v0 stores hints as ``(T, n)``; here they are ``(n, T_pad)``.
* A self-loop is added on every node, so "my parent is myself" is just another incoming
  edge and the parent decoder can be one softmax over incoming edges.
* Attributes holding node ids have ``index`` in their name, so PyG shifts them by the
  node offset when it glues graphs into a batch (as it does for ``edge_index``).
* Hints are padded to ``T_pad`` by repeating the final state. Once an algorithm has
  converged another step changes nothing, so the repeated state is the correct target.
* Bellman-Ford distances that are ``inf`` (not reached yet) become 0 with a mask of 0.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from nar.generate import load_split

ALGOS = ("bfs", "bellman_ford")

# Per-node hint tensors of shape (n, T_pad): concatenate along nodes, not along time.
_NODE_FIRST = {"hint_parent_index", "hint_reached", "hint_dist", "hint_dist_mask"}


class NARData(Data):
    """``Data`` with batching rules for (n, T) hint tensors."""

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key in _NODE_FIRST:
            # PyG's default for any key containing "index" is the last dimension,
            # which would glue graphs along time. Hints are node-first.
            return 0
        return super().__cat_dim__(key, value, *args, **kwargs)


def _pad_steps(hint: torch.Tensor, T_pad: int) -> torch.Tensor:
    """(T, n) -> (n, T_pad), repeating the last state."""
    T = hint.shape[0]
    if T > T_pad:
        raise ValueError(f"trace has T={T} > T_pad={T_pad}")
    if T < T_pad:
        hint = torch.cat([hint, hint[-1:].expand(T_pad - T, -1)], dim=0)
    return hint.T.contiguous()


def record_to_data(rec: dict, algo: str, T_pad: int | None = None) -> NARData:
    """Convert one v0 record into a graph for ``algo`` (``"bfs"`` or ``"bellman_ford"``)."""
    if algo not in ALGOS:
        raise ValueError(f"algo must be one of {ALGOS}, got {algo!r}")
    n = rec["n"]
    T = rec[f"{algo}/T"]
    T_pad = T if T_pad is None else T_pad

    loops = torch.arange(n, dtype=torch.long)
    edge_index = torch.cat([rec["edge_index"], torch.stack([loops, loops])], dim=1)
    edge_attr = torch.cat([rec["edge_w"], torch.zeros(n)]).unsqueeze(-1).float()

    x = torch.zeros(n, 1)
    x[rec["source"], 0] = 1.0

    data = NARData(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        parent_index=rec[f"{algo}/output"].long(),
        hint_parent_index=_pad_steps(rec[f"{algo}/hints/parent"].long(), T_pad),
        T=torch.tensor([T]),
        num_nodes=n,
    )
    if algo == "bfs":
        data.hint_reached = _pad_steps(rec["bfs/hints/reached"].float(), T_pad)
    else:
        dist = rec["bellman_ford/hints/dist"].float()
        finite = torch.isfinite(dist)
        data.hint_dist = _pad_steps(torch.where(finite, dist, torch.zeros_like(dist)), T_pad)
        data.hint_dist_mask = _pad_steps(finite.float(), T_pad)
    return data


class NARDataset(Dataset):
    """All graphs of one split for one algorithm, converted once and kept in memory.

    Every graph is padded to the split's largest ``T`` (or to ``T_pad`` if given), so
    the hint tensors of any batch line up.
    """

    def __init__(self, root: str | Path, split: str, algo: str, T_pad: int | None = None):
        records = load_split(root, split)
        if not records:
            raise FileNotFoundError(f"no shards found for split {split!r} under {root}")
        self.T_pad = T_pad or max(r[f"{algo}/T"] for r in records)
        self.algo = algo
        self.split = split
        self.graphs = [record_to_data(r, algo, self.T_pad) for r in records]

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, i: int) -> NARData:
        return self.graphs[i]


def make_loader(
    dataset: Dataset, batch_size: int = 32, shuffle: bool = False, seed: int | None = None
) -> DataLoader:
    """A PyG ``DataLoader``. Pass ``seed`` for a reproducible shuffle order."""
    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)
