"""219 第 2 段 b の G1(180 の基礎): 年次版の関数を提供年 2026 で回し、本番の 2026 年版とバイトを比べる。

  training/.venv/bin/python -m scripts.rollover219.annual.g1_base180 --out <空の場所> [--workers 3] [--limit N]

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
REG = ROOT / "artifacts/source-exclusive180/registration.json"
FILES = ("model.txt", "predictions.parquet", "feature_spec.json")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def one(job, out):
    import pandas as pd

    from horseracing_training.annual219 import base180
    from horseracing_training.source_exclusive180 import runner

    reg = json.loads(REG.read_bytes())
    key = runner.job_id(job)
    done = json.loads(
        (Path(reg["artifact_root"]) / f"completed/{key}.json").read_bytes()
    )
    registered = {Path(name).name: digest for name, digest in done["files"].items()}
    target = Path(out) / key
    target.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    frame = pd.read_parquet(reg["rows_path"])
    base180.fit(
        frame,
        head=job["head"],
        seed=job["seed"],
        serving_year=2026,
        data_through="2025-12-31",
        output=target,
        rows_file_sha=reg["rows_file_sha"],
    )
    same = {name: sha(target / name) == registered[name] for name in FILES}
    return {"job": key, "seconds": round(time.monotonic() - started, 1), **same}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    reg = json.loads(REG.read_bytes())
    jobs = [j for j in reg["jobs"] if j["year"] == 2026]
    jobs = jobs[: a.limit] if a.limit else jobs
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(one, j, a.out) for j in jobs]):
            rows.append(f.result())
            print(json.dumps(rows[-1]), flush=True)
    rows.sort(key=lambda r: r["job"])
    ok = all(all(r[n] for n in FILES) for r in rows)
    summary = {"stage": "base180", "jobs": len(rows), "all_identical": ok, "rows": rows}
    (a.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n"
    )
    print(json.dumps({"jobs": len(rows), "all_identical": ok}))


if __name__ == "__main__":
    main()
