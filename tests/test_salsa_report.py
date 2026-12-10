import json

import pytest

from nar.salsa_data import TEST_SETS
from nar.salsa_report import PUBLISHED, main, report, stats


def _write(folder, variant, seed, score):
    splits = {s: {"clrs_score": score, "graph_exact": score / 2, "T_mean": 3.0} for s in TEST_SETS}
    rec = {"name": f"bfs__{variant}__s{seed}", "algo": "bfs", "variant": variant, "seed": seed}
    (folder / f"bfs__{variant}__s{seed}.json").write_text(json.dumps({**rec, "splits": splits}))


def test_published_rows_cover_every_test_set():
    for model in PUBLISHED.values():
        assert set(model) == set(TEST_SETS)
    assert PUBLISHED["RecGNN"]["delaunay_1600"] == 55.6
    assert PUBLISHED["PGN"]["ws_800"] == 75.9


def test_report(tmp_path):
    res = tmp_path / "res"
    res.mkdir()
    for seed, score in enumerate([0.9, 0.95, 1.0]):
        _write(res, "salsa", seed, score)
    _write(res, "std", 0, 0.5)
    text = report(res, tmp_path / "docs")
    lines = text.splitlines()
    assert lines[0].startswith("| Test set | n | steps (mean) | salsa: node acc | salsa: graph acc")
    assert "| std: node acc | std: graph acc | GIN(E): node acc |" in lines[0]
    row = next(line for line in lines if line.startswith("| Delaunay | 1600 |"))
    assert row == (
        "| Delaunay | 1600 | 3.0 | 95.0 ± 5.0 | 47.5 ± 2.5 | 50.0 ± 0.0 | 25.0 ± 0.0 "
        "| 45.9 | 40.3 | 55.6 |"
    )
    assert sum(line.startswith("| ") for line in lines) == 1 + len(TEST_SETS)
    assert (tmp_path / "docs" / "v4_salsa.png").stat().st_size > 1000
    assert (tmp_path / "docs" / "v4_salsa_table.md").read_text() == text

    main(["--results", str(res), "--out", str(tmp_path / "again")])
    assert (tmp_path / "again" / "v4_salsa_table.md").read_text() == text


def test_stats_and_empty(tmp_path):
    seeds = [{"er_16": {"clrs_score": 1.0}}, {}]
    assert stats(seeds, "er_16", "clrs_score") == (100.0, 0.0)
    assert stats(seeds, "ws_16", "clrs_score") is None
    with pytest.raises(FileNotFoundError):
        report(tmp_path, tmp_path / "docs")
