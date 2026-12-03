from nar.generate import generate
from nar.stats import dataset_stats, plot

CFG = {
    "algorithms": ["bfs", "bellman_ford"],
    "shard_size": 100,
    "splits": {
        "a": {"family": "er", "n": 8, "count": 10, "seed": 1},
        "b": {"family": "grid", "n": 16, "count": 10, "seed": 2},
    },
}


def test_stats_and_plot(tmp_path):
    generate(CFG, tmp_path / "d")
    _, stats = dataset_stats(tmp_path / "d")
    assert set(stats) == {"a", "b"}
    assert (stats["b"]["mean_degree"] == 3.0).all()  # 4x4 grid: 48 directed edges / 16
    assert (stats["a"]["T/bfs"] >= 2).all()
    plot(stats, tmp_path / "s.png")
    assert (tmp_path / "s.png").stat().st_size > 1000
