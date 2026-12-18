"""219 第 2 段 b の G1(C112・P128・CLR): 年次版の関数を提供年 2026 で回し、本番の 2026 年版とバイトを比べる。

  training/.venv/bin/python -m scripts.rollover219.annual.g1_probes --out <空の場所> [--arms C112,P128,CLR] [--seeds 1-15]

本番の成果物は読むだけ。書くのは --out の下だけ。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REGS = {
    "C112": ROOT / "artifacts/jrdb-feature-probe182/training/registration.json",
    "P128": ROOT / "artifacts/jrdb-feature-probe185/training/registration.json",
    "CLR": ROOT / "artifacts/jrdb-race-probe190/training/registration.json",
}
FILES = ("model.txt", "predictions.parquet", "feature_spec.json")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def one(arm, seed, out):
    from horseracing_training.annual219 import probes

    R = probes.module(arm)
    reg = R.validate_registration(REGS[arm])
    done = json.loads(
        (
            Path(reg["artifact_root"]) / f"completed/{arm}/year=2026/seed={seed}.json"
        ).read_bytes()
    )
    old = Path(reg["artifact_root"]) / done["output"]
    target = Path(out) / arm / f"seed={seed}"
    target.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    probes.fit(
        reg,
        arm=arm,
        seed=seed,
        serving_year=2026,
        data_through="2025-12-31",
        output=target,
    )
    return {
        "arm": arm,
        "seed": seed,
        "seconds": round(time.monotonic() - started, 1),
        **{name: sha(target / name) == sha(old / name) for name in FILES},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--arms", default="C112,P128,CLR")
    p.add_argument("--seeds", default="1-15")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    lo, _, hi = a.seeds.partition("-")
    tasks = [
        (arm, s) for arm in a.arms.split(",") for s in range(int(lo), int(hi or lo) + 1)
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(one, arm, s, a.out): (arm, s) for arm, s in tasks}
        for f in as_completed(futures):
            try:
                rows.append(f.result())
            except Exception as error:  # 拒否も結果として残す
                arm, s = futures[f]
                rows.append(
                    {"arm": arm, "seed": s, "error": f"{type(error).__name__}: {error}"}
                )
            print(json.dumps(rows[-1]), flush=True)
    rows.sort(key=lambda r: (r["arm"], r["seed"]))
    ok = all("error" not in r and all(r[n] for n in FILES) for r in rows)
    (a.out / "summary.json").write_text(
        json.dumps(
            {"stage": "probes", "jobs": len(rows), "all_identical": ok, "rows": rows},
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )
    print(json.dumps({"jobs": len(rows), "all_identical": ok}))


if __name__ == "__main__":
    main()
