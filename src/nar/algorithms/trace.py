from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Trace:
    """The execution of one algorithm on one graph.

    Attributes:
        output: final per-node output (for BFS and Bellman-Ford, the parent pointers;
            ``parent[v] == v`` means "no parent").
        hints: name -> array of shape ``(T, n)``; row 0 is the state before any update and
            row ``T - 1`` is the final state.
        T: number of recorded states (steps + 1).
    """

    output: np.ndarray
    hints: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def T(self) -> int:
        return next(iter(self.hints.values())).shape[0]
