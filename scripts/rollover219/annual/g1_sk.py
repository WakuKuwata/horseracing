"""219 第 2 段 b の G1(S+K): 年次版の関数を提供年 2026 で回し、本番が読む 2026 年版とバイトを比べる。

live/.venv/bin/python -m scripts.rollover219.annual.g1_sk --out <空の場所> [--seeds 1-15]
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


def one(seed, out):
    from horseracing_training.annual219 import sk
    from scripts.jrdb_loop_probe197 import fit as F

    target = Path(out) / f"seed={seed}"
    target.mkdir(parents=True)
    started = time.monotonic()
    sk.fit(
        F.load(sk.ARM),
        seed=seed,
        serving_year=2026,
        data_through="2025-12-31",
        output=target,
    )
    old = ROOT / f"artifacts/jrdb-loop-probe197/fits/S+K/year=2026/seed={seed}"
    return {
        "seed": seed,
        "seconds": round(time.monotonic() - started, 1),
        **{n: sha(target / n) == sha(old / n) for n in FILES},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seeds", default="1-15")
    p.add_argument("--workers", type=int, default=3)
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
    ok = all("error" not in r and all(r[n] for n in FILES) for r in rows)
    (a.out / "summary.json").write_text(
        json.dumps(
            {"stage": "S+K", "jobs": len(rows), "all_identical": ok, "rows": rows},
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )
    print(json.dumps({"jobs": len(rows), "all_identical": ok}))


if __name__ == "__main__":
    main()
