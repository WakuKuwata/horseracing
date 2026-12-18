"""219 第 2 段 b の G1(annual15): 年次版の関数を提供年 2026 で回し、本番が読む 2026 年版とバイトを比べる。

seed 1〜3 は walk-forward の fits/2026/expanding、seed 4〜15 は annual15 の fits と比べる。特徴の仕様(cat maps)も比べる。

  live/.venv/bin/python -m scripts.rollover219.annual.g1_annual15 --out <空の場所> [--seeds 1-15]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FILES = ("model.txt", "predictions.parquet")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def registered(seed):
    if seed <= 3:
        return (
            ROOT / f"artifacts/sk-10am-walk-forward-20261123/fits/2026/expanding/{seed}"
        )
    return ROOT / f"artifacts/sk-10am-annual15-20261124/fits/{seed:02d}"


def one(seed, out):
    from horseracing_training.annual219 import annual15

    target = Path(out) / f"seed={seed}"
    target.mkdir(parents=True)
    started = time.monotonic()
    _, spec = annual15.fit(
        seed=seed, serving_year=2026, data_through="2025-12-31", output=target
    )
    saved = json.loads(
        (ROOT / "artifacts/sk-10am-annual15-20261124/feature-spec.json").read_bytes()
    )
    saved = {k: saved[k] for k in spec}
    return {
        "seed": seed,
        "seconds": round(time.monotonic() - started, 1),
        "feature_spec": spec == saved,
        **{n: sha(target / n) == sha(registered(seed) / n) for n in FILES},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seeds", default="1-15")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    lo, _, hi = a.seeds.partition("-")
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = {
            pool.submit(one, s, a.out): s for s in range(int(lo), int(hi or lo) + 1)
        }
        for f in as_completed(futures):
            try:
                rows.append(f.result())
            except Exception as error:
                rows.append(
                    {"seed": futures[f], "error": f"{type(error).__name__}: {error}"}
                )
            print(json.dumps(rows[-1]), flush=True)
    rows.sort(key=lambda r: r["seed"])
    ok = all(
        "error" not in r and r["feature_spec"] and all(r[n] for n in FILES)
        for r in rows
    )
    (a.out / "summary.json").write_text(
        json.dumps(
            {"stage": "annual15", "jobs": len(rows), "all_identical": ok, "rows": rows},
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )
    print(json.dumps({"jobs": len(rows), "all_identical": ok}))


if __name__ == "__main__":
    main()
