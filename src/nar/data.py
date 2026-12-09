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
* ``hint_parent_valid`` (M, T_pad) marks, per edge u -> v and step, whether "u is v's
  parent" counts as correct. For Bellman-Ford (continuous weights, so shortest paths are
  unique) that is exactly the v0 parent. For BFS about 40% of nodes have several
  equally short parents; v0 picks the lowest id, but node ids are not model inputs, so
  that choice is unlearnable. Any neighbour one layer closer to the source is accepted.
  With ``valid_parents="exact"`` only v0's own parent counts, as in the CLRS benchmark,
  whose data gives each node a position input so the lowest-id rule can be learned.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from nar.generate import load_split

ALGOS = ("bfs", "bellman_ford")
VALID_PARENTS = ("ties", "exact")  # BFS: accept any tied parent, or only v0's own choice

# Per-node hint tensors of shape (n, T_pad): concatenate along nodes, not along time.
_NODE_FIRST = {"hint_parent_index", "hint_reached", "hint_dist", "hint_dist_mask"}
# hint_parent_valid and parent_valid are per edge; PyG already concatenates those on dim 0.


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


def record_to_data(
    rec: dict, algo: str, T_pad: int | None = None, valid_parents: str = "ties"
) -> NARData:
    """Convert one v0 record into a graph for ``algo`` (``"bfs"`` or ``"bellman_ford"``)."""
    if algo not in ALGOS:
        raise ValueError(f"algo must be one of {ALGOS}, got {algo!r}")
    if valid_parents not in VALID_PARENTS:
        raise ValueError(f"valid_parents must be one of {VALID_PARENTS}, got {valid_parents!r}")
    n = rec["n"]
    T = rec[f"{algo}/T"]
    T_pad = T if T_pad is None else T_pad

    loops = torch.arange(n, dtype=torch.long)
    edge_index = torch.cat([rec["edge_index"], torch.stack([loops, loops])], dim=1)
    edge_attr = torch.cat([rec["edge_w"], torch.zeros(n)]).unsqueeze(-1).float()

    # Node inputs: the is-source flag, plus CLRS's position scalar when the record has one.
    x = torch.zeros(n, 1)
    x[rec["source"], 0] = 1.0
    if "pos" in rec:
        x = torch.cat([x, rec["pos"].float().view(n, 1)], dim=1)

    data = NARData(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        parent_index=rec[f"{algo}/output"].long(),
        hint_parent_index=_pad_steps(rec[f"{algo}/hints/parent"].long(), T_pad),
        T=torch.tensor([T]),
        num_nodes=n,
    )
    data.hint_parent_valid = _valid_parents(rec, algo, edge_index, T_pad, valid_parents)
    data.parent_valid = data.hint_parent_valid[:, -1].clone()
    if algo == "bfs":
        data.hint_reached = _pad_steps(rec["bfs/hints/reached"].float(), T_pad)
    else:
        dist = rec["bellman_ford/hints/dist"].float()
        finite = torch.isfinite(dist)
        data.hint_dist = _pad_steps(torch.where(finite, dist, torch.zeros_like(dist)), T_pad)
        data.hint_dist_mask = _pad_steps(finite.float(), T_pad)
    return data


def _valid_parents(
    rec: dict, algo: str, edge_index: torch.Tensor, T_pad: int, mode: str = "ties"
) -> torch.Tensor:
    """(M, T_pad) bool: is edge u -> v an acceptable "parent of v" at step t?"""
    src, dst = edge_index
    parent = _pad_steps(rec[f"{algo}/hints/parent"].long(), T_pad)  # (n, T_pad)
    if algo == "bellman_ford" or mode == "exact":
        return src.unsqueeze(1) == parent[dst]  # exactly the v0 parent
    # BFS: depth[v] = the step at which v is first reached (its BFS distance). A node the
    # source never reaches (another component) gets depth T_pad, i.e. "never": it is
    # "not yet reached" at every step, so its only valid parent is itself.
    reached = rec["bfs/hints/reached"]  # (T, n)
    depth = torch.where(reached.any(dim=0) > 0, reached.argmax(dim=0), T_pad)  # (n,)
    steps = torch.arange(T_pad).unsqueeze(0)  # (1, T_pad)
    is_loop = (src == dst).unsqueeze(1)
    not_yet = depth[dst].unsqueeze(1) > steps  # v not reached by step t
    is_source = (dst == rec["source"]).unsqueeze(1)
    one_closer = (depth[src] == depth[dst] - 1).unsqueeze(1)
    return (is_loop & (not_yet | is_source)) | (~is_loop & ~not_yet & ~is_source & one_closer)


class NARDataset(Dataset):
    """All graphs of one split for one algorithm, converted once and kept in memory.

    Every graph is padded to the split's largest ``T`` (or to ``T_pad`` if given), so
    the hint tensors of any batch line up.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        algo: str,
        T_pad: int | None = None,
        valid_parents: str = "ties",
    ):
        # A split may hold records for several algorithms on different graphs (CLRS data);
        # keep the ones that have this algorithm's trace.
        records = [r for r in load_split(root, split) if f"{algo}/T" in r]
        if not records:
            raise FileNotFoundError(f"no shards found for split {split!r} under {root}")
        self.T_pad = T_pad or max(r[f"{algo}/T"] for r in records)
        self.algo = algo
        self.split = split
        self.valid_parents = valid_parents
        self.graphs = [record_to_data(r, algo, self.T_pad, valid_parents) for r in records]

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
