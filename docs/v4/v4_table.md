| Model | Source | BFS | Bellman-Ford |
|---|---|---|---|
| **Ours** (MPNN, max, 1,000 training graphs) | this repo, 3 seeds | **100.00 ± 0.00** | **94.87 ± 1.16** |
| Deep Sets | Veličković et al. 2022, Table 2 (Appendix C) | 98.63 ± 0.38 | 51.33 ± 0.85 |
| GAT | Veličković et al. 2022, Table 2 (Appendix C) | 99.04 ± 0.21 | 87.91 ± 1.19 |
| Memnet | Veličković et al. 2022, Table 2 (Appendix C) | 43.34 ± 0.04 | 40.04 ± 1.46 |
| MPNN | Veličković et al. 2022, Table 2 (Appendix C) | 99.89 ± 0.05 | 92.01 ± 0.28 |
| PGN | Veličković et al. 2022, Table 2 (Appendix C) | 99.63 ± 0.29 | 92.99 ± 0.34 |
| Triplet-GMPNN | Ibarz et al. 2022, Table 2 (Appendix A) | 99.73 ± 0.04 | 97.39 ± 0.19 |

CLRS-30 test set: 32 graphs of 64 nodes. Score: % of all test nodes whose predicted parent is exactly CLRS's (their `pi` output), mean ± standard deviation over seeds.

| Algorithm | Val score (n = 16) | Test score (n = 64) | Test graphs fully right |
|---|---|---|---|
| BFS | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Bellman-Ford | 100.00 ± 0.00 | 94.87 ± 1.16 | 5.21 ± 6.51 |
