# Teaching GNNs to Run Algorithms

Train graph neural networks to execute classic algorithms (BFS, Bellman-Ford) step by step,
test them on graphs far larger and stranger than they trained on, and pin down which design
choices make out-of-distribution generalisation work and which shifts break it.

## Status

| Stage | What | State |
| --- | --- | --- |
| v0 | Data generator for BFS and Bellman-Ford with step-by-step hints | In progress |
| v1 | Encode-process-decode MPNN trained with hints | Planned |
| v2 | Algorithmic alignment experiments (aggregation, hints) | Planned |
| v3 | OOD robustness beyond size (degree, weight scale, graph family) | Planned |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[dev]"
pytest
```
