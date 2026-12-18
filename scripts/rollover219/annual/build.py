"""219 第 2 段 b: 提供年の版(既定 2027)を 6 段・111 本まとめて作る。G2 は 2 回作って compare で比べる。

  live/.venv/bin/python -m scripts.rollover219.annual.build --out <空の絶対パス> [--year 2027] [--through 2026-11-08] [--workers 3]
  live/.venv/bin/python -m scripts.rollover219.annual.build compare <1 回目> <2 回目>

本番の成果物は読むだけ。書くのは --out の下だけ。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE_REG = ROOT / "artifacts/source-exclusive180/registration.json"
VOLATILE = {"elapsed_seconds"}


def jobs():
    from horseracing_training.annual219 import base180
    from horseracing_training.source_exclusive180 import runner

    out = [("base180", f"{h}/seed={s}", {"head": h, "seed": s})
           for h in runner.HEADS for s in range(1, base180.seeds(h) + 1)]
    out += [("probes", f"{a}/seed={s}", {"arm": a, "seed": s}) for a in ("C112", "P128", "CLR") for s in range(1, 16)]
    out += [("sk", f"S+K/seed={s}", {"seed": s}) for s in range(1, 16)]
    out += [("annual15", f"annual15/seed={s}", {"seed": s}) for s in range(1, 16)]
    return out


def one(stage, key, args, out, year, through):
    target = Path(out) / key
    target.mkdir(parents=True)
    started = time.monotonic()
    if stage == "base180":
        import pandas as pd

        from horseracing_training.annual219 import base180

        reg = json.loads(BASE_REG.read_bytes())
        base180.fit(pd.read_parquet(reg["rows_path"]), **args, serving_year=year, data_through=through,
                    output=target, rows_file_sha=reg["rows_file_sha"])
    elif stage == "probes":
        from horseracing_training.annual219 import probes
        from scripts.rollover219.annual.g1_probes import REGS

        R = probes.module(args["arm"])
        probes.fit(R.validate_registration(REGS[args["arm"]]), **args, serving_year=year, data_through=through,
                   output=target)
    elif stage == "sk":
        from horseracing_training.annual219 import sk
        from scripts.jrdb_loop_probe197 import fit as F

        sk.fit(F.load(sk.ARM), **args, serving_year=year, data_through=through, output=target)
    else:
        from horseracing_training.annual219 import annual15

        annual15.fit(**args, serving_year=year, data_through=through, output=target)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(target.iterdir())}
    return {"key": key, "stage": stage, "seconds": round(time.monotonic() - started, 1), "files": files}


def stable(path):
    """annual.json は所要時間を除いて比べる。ほかのファイルはバイトで比べる。"""
    if path.name == "annual.json":
        data = json.loads(path.read_bytes())
        return json.dumps({k: v for k, v in data.items() if k not in VOLATILE}, sort_keys=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(a, b):
    a, b = Path(a), Path(b)
    names = sorted({p.relative_to(a) for p in a.rglob("*") if p.is_file() and p.name != "summary.json"}
                   | {p.relative_to(b) for p in b.rglob("*") if p.is_file() and p.name != "summary.json"})
    differ = [str(n) for n in names if not ((a / n).exists() and (b / n).exists() and stable(a / n) == stable(b / n))]
    result = {"files": len(names), "identical": not differ, "differ": differ}
    print(json.dumps(result, ensure_ascii=False))
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["compare"]:
        result = compare(argv[1], argv[2])
        (Path(argv[2]) / "compare.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
        return
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--year", type=int, default=2027)
    p.add_argument("--through", default="2026-11-08")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--only")
    a = p.parse_args(argv)
    if not a.out.is_absolute():
        raise SystemExit("--out must be absolute")
    a.out.mkdir(parents=True, exist_ok=False)
    todo = [j for j in jobs() if not a.only or j[0] in a.only.split(",")]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(one, s, k, x, a.out, a.year, a.through): k for s, k, x in todo}
        for f in as_completed(futures):
            try:
                rows.append(f.result())
            except Exception as error:  # 拒否も結果として残す
                rows.append({"key": futures[f], "error": f"{type(error).__name__}: {error}"})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    rows.sort(key=lambda r: r["key"])
    summary = {"serving_year": a.year, "data_through": a.through, "jobs": len(rows),
               "errors": sum("error" in r for r in rows), "rows": rows}
    (a.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"jobs": len(rows), "errors": summary["errors"]}))


if __name__ == "__main__":
    main()
