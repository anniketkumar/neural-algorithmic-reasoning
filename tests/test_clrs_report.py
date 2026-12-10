import json

import pytest

from nar.clrs_report import PUBLISHED, load_results, main, report, seed_stats


def _result(algo, test_scores, val=1.0):
    runs = {
        f"runs/{algo}__std__s{i}": {
            "val": {"clrs_score": val, "graph_exact": 1.0},
            "test": {"clrs_score": s, "graph_exact": s / 2},
        }
        for i, s in enumerate(test_scores)
    }
    return {"algo": algo, "data": "data/clrs", "runs": runs}


def test_seed_stats():
    mean, std, n = seed_stats(_result("bfs", [0.9, 1.0, 0.95]), "test", "clrs_score")
    assert n == 3
    assert mean == pytest.approx(95.0)
    assert std == pytest.approx(5.0)  # sample standard deviation
    assert seed_stats(_result("bfs", [0.9]), "test", "clrs_score")[1] == 0.0


def test_report_table(tmp_path):
    files = []
    for algo, scores in (("bfs", [1.0, 1.0, 1.0]), ("bellman_ford", [0.9, 0.92, 0.94])):
        files.append(tmp_path / f"{algo}.json")
        files[-1].write_text(json.dumps(_result(algo, scores)))
    text = report(load_results([str(f) for f in files]))
    assert "| **Ours** (MPNN, max, 1,000 training graphs) | this repo, 3 seeds |" in text
    assert "**100.00 ± 0.00** | **92.00 ± 2.00** |" in text
    assert text.count("\n| ") >= 1 + len(PUBLISHED) + 2
    assert "| Bellman-Ford | 100.00 ± 0.00 | 92.00 ± 2.00 | 46.00 ± 1.00 |" in text

    out = tmp_path / "docs" / "t.md"
    main([str(f) for f in files] + ["--out", str(out)])
    assert out.read_text() == text


def test_report_one_algo_and_duplicates(tmp_path):
    f = tmp_path / "bfs.json"
    f.write_text(json.dumps(_result("bfs", [1.0])))
    text = report(load_results([str(f)]))
    assert "1 seed |" in text and "| not run |" in text
    with pytest.raises(ValueError):
        load_results([str(f), str(f)])
