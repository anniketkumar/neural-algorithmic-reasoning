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


def test_unreached_share_and_markdown_table(tmp_path):
    from nar.stats import markdown_table

    cfg = {
        "algorithms": ["bfs", "bellman_ford"],
        "shard_size": 100,
        "splits": {
            "sparse": {
                "family": "er",
                "n": 32,
                "avg_degree": 1.0,
                "connected": False,
                "count": 10,
                "seed": 3,
            },
            "tree": {"family": "tree", "n": 12, "count": 5, "seed": 4},
        },
    }
    generate(cfg, tmp_path / "d")
    _, stats = dataset_stats(tmp_path / "d")
    assert stats["sparse"]["unreached"].mean() > 0.2
    assert (stats["tree"]["unreached"] == 0).all()
    md = markdown_table(stats)
    assert md.count("\n") == 4 and "`sparse`" in md and "T bellman_ford (max)" in md
