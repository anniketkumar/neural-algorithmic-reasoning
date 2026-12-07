"""Generate dataset splits from a YAML config.

    python -m nar.generate --config configs/v0.yaml --out data/v0
    python -m nar.generate --config configs/v0.yaml --out data/tiny --scale 0.01

Writes ``<out>/<split>/shard_XXX.pt`` (each a list of records from ``nar.sample``) and
``<out>/manifest.json`` with the config, git commit, counts, step statistics and a
SHA-256 per shard. Same config + same code = byte-identical shards.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from nar.graphs import FAMILIES
from nar.sample import ALGORITHMS, generate_one

SPLIT_KEYS = {"family", "n", "count", "seed", "w_range", "avg_degree", "p", "connected"}


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    algos = cfg.get("algorithms", list(ALGORITHMS))
    unknown = set(algos) - set(ALGORITHMS)
    if unknown:
        raise ValueError(f"Unknown algorithms: {sorted(unknown)}")
    seeds = [s["seed"] for s in cfg["splits"].values()]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Every split needs its own seed")
    for name, split in cfg["splits"].items():
        extra = set(split) - SPLIT_KEYS
        if extra:
            raise ValueError(f"Split {name!r} has unknown keys {sorted(extra)}")
        _check_split(name, split)
    cfg["algorithms"] = algos
    cfg.setdefault("shard_size", 5000)
    return cfg


def _check_split(name: str, split: dict) -> None:
    fam = split.get("family", "er")
    fams = [fam] if isinstance(fam, str) else list(fam)
    if not fams or any(f not in FAMILIES for f in fams):
        raise ValueError(f"Split {name!r}: family must be one of {FAMILIES} or a list of them")
    deg = split.get("avg_degree")
    if isinstance(deg, list | tuple) and (len(deg) != 2 or not 0 < deg[0] <= deg[1]):
        raise ValueError(f"Split {name!r}: avg_degree range must be [low, high], 0 < low <= high")
    if not isinstance(split.get("connected", True), bool):
        raise ValueError(f"Split {name!r}: connected must be true or false")


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _save_bytes(records: list[dict]) -> bytes:
    buf = io.BytesIO()
    torch.save(records, buf)
    return buf.getvalue()


def generate_split(
    name: str, split: dict, algorithms: list[str], out: Path, shard_size: int, scale: float = 1.0
) -> dict:
    count = max(1, math.ceil(split["count"] * scale))
    n = split["n"] if isinstance(split["n"], int) else tuple(split["n"])
    fam = split.get("family", "er")
    deg = split.get("avg_degree")
    kwargs = dict(
        family=fam if isinstance(fam, str) else tuple(fam),
        n=n,
        algorithms=algorithms,
        w_range=tuple(split.get("w_range", (0.0, 1.0))),
        avg_degree=deg if deg is None or isinstance(deg, int | float) else tuple(deg),
        p=split.get("p"),
        connected=split.get("connected", True),
    )
    split_dir = out / name
    split_dir.mkdir(parents=True, exist_ok=True)

    shards, buf = [], []
    T = {a: [] for a in algorithms}
    sizes, retries, disconnected = [], 0, 0
    families: dict[str, int] = {}
    for i in range(count):
        rec = generate_one(split["seed"], i, **kwargs)
        buf.append(rec)
        sizes.append(rec["n"])
        retries += rec["retries"]
        disconnected += not rec["connected"]
        families[rec["family"]] = families.get(rec["family"], 0) + 1
        for a in algorithms:
            T[a].append(rec[f"{a}/T"])
        if len(buf) == shard_size or i == count - 1:
            data = _save_bytes(buf)
            path = split_dir / f"shard_{len(shards):03d}.pt"
            path.write_bytes(data)
            shards.append(
                {
                    "file": f"{name}/{path.name}",
                    "records": len(buf),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
            buf = []

    def summary(xs):
        xs = np.asarray(xs)
        return {"min": int(xs.min()), "mean": round(float(xs.mean()), 3), "max": int(xs.max())}

    return {
        "count": count,
        "n": summary(sizes),
        "T": {a: summary(v) for a, v in T.items()},
        "er_retries": retries,
        "families": dict(sorted(families.items())),
        "disconnected": disconnected,
        "shards": shards,
    }


def generate(cfg: dict, out: str | Path, only: list[str] | None = None, scale: float = 1.0) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config": cfg,
        "git_commit": _git_commit(),
        "scale": scale,
        "splits": {},
    }
    for name, split in cfg["splits"].items():
        if only and name not in only:
            continue
        t0 = time.perf_counter()
        manifest["splits"][name] = generate_split(
            name, split, cfg["algorithms"], out, cfg["shard_size"], scale
        )
        dt = time.perf_counter() - t0
        info = manifest["splits"][name]
        print(
            f"{name:>12}: {info['count']:>6} graphs, n {info['n']['min']}-{info['n']['max']},"
            f" {dt:.1f}s"
        )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_split(root: str | Path, split: str) -> list[dict]:
    """Load every record of ``split`` from a generated dataset directory."""
    root = Path(root)
    records = []
    for path in sorted((root / split).glob("shard_*.pt")):
        records.extend(torch.load(path, weights_only=False))
    return records


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", help="generate only these splits")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every split's count")
    args = ap.parse_args(argv)
    generate(load_config(args.config), args.out, args.only, args.scale)


if __name__ == "__main__":
    main()
