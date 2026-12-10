| Test set | n | steps (mean) | salsa: node acc | salsa: graph acc | std: node acc | std: graph acc | GIN(E): node acc | PGN: node acc | RecGNN: node acc |
|---|---|---|---|---|---|---|---|---|---|
| Erdős–Rényi | 16 | 3.7 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 | 100.0 | 100.0 |
| Erdős–Rényi | 80 | 4.6 | 99.7 ± 0.3 | 81.9 ± 14.4 | 99.8 ± 0.0 | 87.4 ± 3.0 | 99.6 | 99.8 | 99.8 |
| Erdős–Rényi | 160 | 4.5 | 99.2 ± 0.6 | 44.1 ± 32.3 | 99.4 ± 0.2 | 46.4 ± 10.5 | 99.3 | 99.5 | 99.5 |
| Erdős–Rényi | 800 | 5.4 | 98.9 ± 0.6 | 2.0 ± 3.0 | 99.1 ± 0.1 | 0.2 ± 0.3 | 98.0 | 99.0 | 99.3 |
| Erdős–Rényi | 1600 | 5.4 | 98.3 ± 0.9 | 0.0 ± 0.0 | 98.8 ± 0.1 | 0.0 ± 0.0 | 98.0 | 98.9 | 99.2 |
| Watts–Strogatz | 16 | 3.7 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 | 100.0 | 100.0 |
| Watts–Strogatz | 80 | 7.3 | 95.0 ± 1.2 | 3.7 ± 3.2 | 94.1 ± 1.2 | 3.5 ± 3.7 | 92.9 | 95.5 | 97.8 |
| Watts–Strogatz | 160 | 8.0 | 87.9 ± 2.1 | 0.0 ± 0.0 | 86.6 ± 2.0 | 0.0 ± 0.0 | 86.7 | 88.7 | 94.2 |
| Watts–Strogatz | 800 | 12.9 | 80.3 ± 0.6 | 0.0 ± 0.0 | 81.1 ± 0.6 | 0.0 ± 0.0 | 70.4 | 75.9 | 82.2 |
| Watts–Strogatz | 1600 | 9.9 | 79.2 ± 1.6 | 0.0 ± 0.0 | 78.8 ± 0.6 | 0.0 ± 0.0 | 75.3 | 80.6 | 82.1 |
| Delaunay | 16 | 4.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 | 100.0 | 100.0 |
| Delaunay | 80 | 7.7 | 98.5 ± 1.2 | 42.3 ± 22.7 | 98.9 ± 0.3 | 46.6 ± 11.1 | 94.3 | 98.2 | 98.5 |
| Delaunay | 160 | 9.9 | 95.3 ± 4.4 | 3.5 ± 3.1 | 96.3 ± 1.9 | 3.6 ± 6.1 | 84.6 | 90.4 | 92.0 |
| Delaunay | 800 | 17.8 | 80.4 ± 9.8 | 0.0 ± 0.0 | 82.8 ± 9.3 | 0.0 ± 0.0 | 52.7 | 53.6 | 67.1 |
| Delaunay | 1600 | 23.3 | 69.9 ± 13.8 | 0.0 ± 0.0 | 77.6 ± 8.9 | 0.0 ± 0.0 | 45.9 | 40.3 | 55.6 |

Node acc: % of nodes whose predicted parent is exactly the reference one; graph acc: % of graphs with every node right. Mean ± standard deviation over seeds (salsa: 3, std: 3).
- **salsa**: trained on SALSA (sparse ER, n 4–16)
- **std**: trained on CLRS-30 (dense ER, n 16)
- **GIN(E), PGN, RecGNN**: Minder et al. 2023 (SALSA-CLRS), Table 1, mean of 5 seeds. Those models were trained without hints; ours are trained with them.
