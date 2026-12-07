import hashlib
import json

import pytest
import torch

from nar.generate import generate, load_config, load_split
from nar.sample import generate_one

TINY = {
    "algorithms": ["bfs", "bellman_ford"],
    "shard_size": 7,
    "splits": {
        "train": {"family": "er", "n": [4, 8], "count": 15, "seed": 1},
        "test": {"family": "tree", "n": 12, "count": 5, "seed": 2, "w_range": [1.0, 2.0]},
    },
}


def _hashes(root):
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*.pt"))
    }


def test_generate_writes_shards_and_manifest(tmp_path):
    m = generate(TINY, tmp_path)
    assert [s["records"] for s in m["splits"]["train"]["shards"]] == [7, 7, 1]
    on_disk = json.loads((tmp_path / "manifest.json").read_text())
    assert on_disk["splits"]["test"]["count"] == 5
    for split in on_disk["splits"].values():
        for shard in split["shards"]:
            data = (tmp_path / shard["file"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == shard["sha256"]


def test_byte_identical_rerun(tmp_path):
    generate(TINY, tmp_path / "a")
    generate(TINY, tmp_path / "b")
    assert _hashes(tmp_path / "a") == _hashes(tmp_path / "b")


def test_records_have_expected_fields(tmp_path):
    generate(TINY, tmp_path)
    recs = load_split(tmp_path, "train")
    assert len(recs) == 15
    for r in recs:
        n, E2 = r["n"], r["edge_index"].shape[1]
        assert 4 <= n <= 8
        assert r["edge_index"].dtype == torch.int64 and r["edge_index"].shape == (2, E2)
        assert r["edge_w"].shape == (E2,) and r["edge_w"].dtype == torch.float32
        for a in ("bfs", "bellman_ford"):
            assert r[f"{a}/output"].shape == (n,)
            for name, h in r.items():
                if name.startswith(f"{a}/hints/"):
                    assert h.shape == (r[f"{a}/T"], n)
            assert torch.equal(r[f"{a}/hints/parent"][-1], r[f"{a}/output"])
    test = load_split(tmp_path, "test")
    assert all(r["family"] == "tree" and r["n"] == 12 for r in test)
    assert all(((r["edge_w"] >= 1) & (r["edge_w"] <= 2)).all() for r in test)


def test_single_record_regenerates(tmp_path):
    generate(TINY, tmp_path)
    rec = load_split(tmp_path, "train")[9]
    again = generate_one(1, 9, family="er", n=(4, 8), algorithms=["bfs", "bellman_ford"])
    assert torch.equal(rec["edge_index"], again["edge_index"])
    assert torch.equal(rec["bellman_ford/output"], again["bellman_ford/output"])


def test_scale_and_only(tmp_path):
    m = generate(TINY, tmp_path, only=["test"], scale=0.5)
    assert list(m["splits"]) == ["test"] and m["splits"]["test"]["count"] == 3


def test_v0_config_is_valid():
    cfg = load_config("configs/v0.yaml")
    assert cfg["splits"]["train"]["n"] == [8, 16]


def test_config_rejects_duplicate_seeds(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("splits:\n  a: {n: 4, count: 1, seed: 1}\n  b: {n: 4, count: 1, seed: 1}\n")
    with pytest.raises(ValueError):
        load_config(bad)


def _split(**kw):
    return {"algorithms": ["bfs", "bellman_ford"], "shard_size": 100, "splits": {"s": kw}}


def test_disconnected_split(tmp_path):
    cfg = _split(family="er", n=48, count=20, seed=3, avg_degree=1.5, connected=False)
    m = generate(cfg, tmp_path)
    assert m["splits"]["s"]["disconnected"] >= 15
    recs = load_split(tmp_path, "s")
    assert sum(not r["connected"] for r in recs) == m["splits"]["s"]["disconnected"]
    assert all(r["retries"] == 0 for r in recs)


def test_mixed_family_split_proportions(tmp_path):
    cfg = _split(family=["er", "er", "grid", "tree"], n=16, count=400, seed=4)
    fams = generate(cfg, tmp_path)["splits"]["s"]["families"]
    assert set(fams) == {"er", "grid", "tree"}
    assert 160 <= fams["er"] <= 240
    assert 60 <= fams["grid"] <= 140 and 60 <= fams["tree"] <= 140


def test_avg_degree_range(tmp_path):
    cfg = _split(family="er", n=64, count=60, seed=5, avg_degree=[3, 8], connected=False)
    generate(cfg, tmp_path)
    degs = [r["avg_degree"] for r in load_split(tmp_path, "s")]
    assert min(degs) >= 3 and max(degs) <= 8
    assert max(degs) - min(degs) > 3  # really drawn per graph, not one value


def test_mixed_split_reproducible(tmp_path):
    cfg = _split(family=["er", "tree"], n=[8, 16], count=12, seed=6, avg_degree=[2, 5])
    generate(cfg, tmp_path / "a")
    generate(cfg, tmp_path / "b")
    assert _hashes(tmp_path / "a") == _hashes(tmp_path / "b")
    kw = dict(family=("er", "tree"), n=(8, 16), algorithms=["bfs"], avg_degree=(2.0, 5.0))
    one = generate_one(6, 7, **kw)
    assert torch.equal(one["edge_index"], load_split(tmp_path / "a", "s")[7]["edge_index"])


@pytest.mark.parametrize(
    "split",
    [
        {"family": ["er", "cycle"]},
        {"family": []},
        {"avg_degree": [5, 3]},
        {"avg_degree": [3]},
        {"connected": "no"},
    ],
)
def test_config_rejects_bad_mixed_options(tmp_path, split):
    import yaml

    cfg = _split(n=8, count=1, seed=1, **split)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize("name", ["v3", "v3_mixed"])
def test_v3_configs_are_valid_and_generate(tmp_path, name):
    cfg = load_config(f"configs/{name}.yaml")
    m = generate(cfg, tmp_path, scale=0.005)
    assert set(m["splits"]) == set(cfg["splits"])
    if name == "v3":
        assert len(cfg["splits"]) == 19
    else:
        assert set(m["splits"]["train"]["families"]) == {"er", "grid", "tree"}
