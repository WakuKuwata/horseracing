"""219 第 2 段 b: 年次の契約 v2 = 年次版の一覧(annual-<year>.json)を作る・確かめる。

一覧に書くもの
- 段・seed ごとの全ファイルの sha と、annual.json の中の年次の項目(提供年・データの終端・学習の最後の日・行数)
- 作り直さないものの参照: 今の有効化文書の 204 の長期・校正・時間別の混合・B50・品質ファイル(D9-a で判定を引き継ぐ)の sha
- 手順の適合の証拠(G1・G2・S+K の辞書の確認)と、作ったコードの sha
- G3 の結果(12-27 以降に足す。足すまでは status = PENDING_G3)

  live/.venv/bin/python -m scripts.rollover219.annual.manifest build <run> --year 2027 --evidence <名前=パス> ...
  live/.venv/bin/python -m scripts.rollover219.annual.manifest check <run>/annual-2027.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ACTIVATION = ROOT / "config/source-exclusive-model180.json"
SCHEMA = "annual219-manifest-v1"
REUSED_KEYS = (
    "registration_sha",
    "quality_file_sha",
    "jrdb_b50_adoption",
    "jrdb_sk_market_adoption",
    "jrdb_sk_market_calibration",
    "sk_time_blend_policy",
)
CODE = (
    "training/src/horseracing_training/annual219/__init__.py",
    "training/src/horseracing_training/annual219/base180.py",
    "training/src/horseracing_training/annual219/probes.py",
    "training/src/horseracing_training/annual219/sk.py",
    "training/src/horseracing_training/annual219/annual15.py",
    "scripts/rollover219/annual/build.py",
    "scripts/rollover219/annual/sk_maps.py",
    "training/src/horseracing_training/source_exclusive180/runner.py",
    "training/src/horseracing_training/jrdb_feature_cycle179/model.py",
    "scripts/jrdb_feature_probe182/runner.py",
    "scripts/jrdb_feature_probe185/runner.py",
    "scripts/jrdb_race_probe190/runner.py",
    "scripts/jrdb_race_probe190/objective.py",
    "scripts/jrdb_loop_probe197/fit.py",
    "scripts/jrdb_loop_probe197/common.py",
    "artifacts/sk-10am-annual15-20261124/experiment.py",
)
#: 段・seed の数(本番の 2026 年版と同じ)
EXPECTED = {
    "win77": 15,
    "win100": 15,
    "top2": 3,
    "top3": 3,
    "C112": 15,
    "P128": 15,
    "CLR": 15,
    "S+K": 15,
    "annual15": 15,
}
YEAR_FIELDS = (
    "serving_year",
    "model_vintage",
    "data_through",
    "training_last_race_date",
)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def rel(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def entries(run, year):
    run = Path(run)
    out = {}
    for group, count in EXPECTED.items():
        seeds = []
        for seed in range(1, count + 1):
            folder = run / group / f"seed={seed}"
            files = {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file()}
            record = json.loads((folder / "annual.json").read_bytes())
            if record["serving_year"] != year or record.get("seed") != seed:
                raise SystemExit(f"{folder}: serving_year/seed differs")
            if "predictions.parquet" in files and year >= 2027:
                raise SystemExit(
                    f"{folder}: a {year} version cannot have target predictions"
                )
            seeds.append(
                {
                    "seed": seed,
                    "folder": rel(folder),
                    "files": files,
                    **{k: record[k] for k in YEAR_FIELDS},
                    "training_rows": record.get(
                        "training_rows", record.get("train_rows")
                    ),
                }
            )
        out[group] = seeds
    maps = run / "S+K" / "category-maps.json"
    return out, {"path": rel(maps), "file_sha": sha(maps)}


def build(run, *, year, evidence, activation_path=ACTIVATION):
    activation = json.loads(Path(activation_path).read_bytes())
    groups, sk_maps = entries(run, year)
    throughs = {s["data_through"] for g in groups.values() for s in g}
    if len(throughs) != 1:
        raise SystemExit(f"data_through differs across models: {throughs}")
    doc = {
        "schema_version": SCHEMA,
        "serving_year": year,
        "model_vintage": year,
        "data_through": throughs.pop(),
        "models": groups,
        "sk_category_maps": sk_maps,
        "reused_from_activation": {
            "activation_file": rel(activation_path),
            "activation_file_sha": sha(activation_path),
            "values_sha": {k: digest(activation.get(k)) for k in REUSED_KEYS},
            "quality_file_sha": activation["quality_file_sha"],
        },
        "quality_claimed_for_serving_year": False,
        "quality_basis": "D9-a: the 2026 quality file's head verdicts are inherited (same procedure); no 2027 scoring",
        "evidence": {
            name: {"path": rel(path), "file_sha": sha(path)}
            for name, path in sorted(evidence.items())
        },
        "code": {p: sha(ROOT / p) for p in CODE},
        "g3": None,
        "status": "PENDING_G3",
    }
    doc["annual_sha"] = digest(doc)
    out = Path(run) / f"annual-{year}.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    return out, doc


def check(path, *, require_files=True):
    """一覧の封印・各ファイルの sha・証拠・コードを確かめる。違えば止める。"""
    doc = json.loads(Path(path).read_bytes())
    problems = []
    if doc.get("schema_version") != SCHEMA or doc.get("annual_sha") != digest(
        {k: v for k, v in doc.items() if k != "annual_sha"}
    ):
        problems.append("ANNUAL_MANIFEST_SEAL")
    if {g: len(s) for g, s in doc.get("models", {}).items()} != EXPECTED:
        problems.append("ANNUAL_MODEL_SET")
    if require_files:
        for group, seeds in doc.get("models", {}).items():
            for s in seeds:
                for name, digest_ in s["files"].items():
                    p = ROOT / s["folder"] / name
                    if not p.is_file() or p.is_symlink() or sha(p) != digest_:
                        problems.append(
                            f"ANNUAL_FILE_CHANGED:{group}/seed={s['seed']}/{name}"
                        )
        for ref in [doc["sk_category_maps"], *doc["evidence"].values()]:
            p = ROOT / ref["path"]
            if not p.is_file() or sha(p) != ref["file_sha"]:
                problems.append(f"ANNUAL_REF_CHANGED:{ref['path']}")
        for p, d in doc["code"].items():
            if sha(ROOT / p) != d:
                problems.append(f"ANNUAL_CODE_CHANGED:{p}")
    return doc, problems


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("run", type=Path)
    b.add_argument("--year", type=int, default=2027)
    b.add_argument("--evidence", action="append", default=[])
    c = sub.add_parser("check")
    c.add_argument("path", type=Path)
    a = p.parse_args()
    if a.cmd == "build":
        evidence = dict(item.split("=", 1) for item in a.evidence)
        out, doc = build(a.run, year=a.year, evidence=evidence)
        print(
            json.dumps(
                {
                    "out": str(out),
                    "annual_sha": doc["annual_sha"],
                    "status": doc["status"],
                }
            )
        )
    else:
        doc, problems = check(a.path)
        print(
            json.dumps(
                {
                    "annual_sha": doc.get("annual_sha"),
                    "status": doc.get("status"),
                    "problems": problems,
                }
            )
        )
        raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
