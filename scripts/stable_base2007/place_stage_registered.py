"""開発(place_stage)で 1 つに決めた専用の段を、登録版(平地 v33)+ v34 の段に足して、2024〜26 年で 1 回だけ採点する。

- 比べる相手:登録版の時系列外の予測(market_progress)に v34 の段を足した値(= second_stage_registered の cand)。
- 候補:1 着はそのまま。2 着以内・3 着以内を、開発で決めた形と重みの専用の段の値に替える(place_stage.move)。
- 判定:2 着以内・3 着以内の 95% 区間の上端がどちらも 0 未満で、芝・ダートのどちらにも下端が 0 を超える指標がなければ ADDS。
  2024〜26 年は、勝ち馬の段の形も登録版の補正も選ぶのに使った期間なので、確認ではない。

    live/.venv/bin/python -m scripts.stable_base2007.place_stage_registered freeze --protocol docs/validation-ledger/place-stage-registered-2024-2026.json
    live/.venv/bin/python -m scripts.stable_base2007.place_stage_registered fit --protocol ... --half 2024-01 --shape long
    live/.venv/bin/python -m scripts.stable_base2007.place_stage_registered score --protocol ... --output artifacts/stable-base2007/place-stage/registered-2024-2026-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import place_stage as P
from . import second_stage_registered as R
from .build import require

ROOT = vl.ROOT
SCHEMA = "stable-base2007-place-stage-registered-protocol-v1"
DEVELOP = "artifacts/stable-base2007/place-stage/develop-v1/report.json"
V34_ROWS = "artifacts/stable-base2007/second-stage/registered-2024-2026-v1/flat.parquet"
ID = "place-stage-on-registered-v34-2024-2026"
CODE = ("scripts/stable_base2007/place_stage_registered.py", "scripts/stable_base2007/place_stage.py", *R.CODE)


def freeze(path, today=None):
    path = Path(path)
    require(not path.exists(), "PLACE_REGISTERED_PROTOCOL_EXISTS")
    chosen = json.loads((ROOT / DEVELOP).read_text())
    require(chosen == seal({k: v for k, v in chosen.items() if k != "report_sha"}, "report_sha")
            and chosen["gate"]["passed"] is True, "PLACE_REGISTERED_DEVELOPMENT")
    shape = chosen["final"]["shape"]
    protocol = seal({
        "schema": SCHEMA, "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "decision",
        "question": "do stages fitted on top2/top3 improve the place heads of the registered chain + v34's winner stage",
        "shape": shape, "spec": P.SHAPES[shape], "mix": chosen["final"]["mix"], "develop": chosen["report_sha"],
        "tape": R.tape()[1], "v34_rows": file_sha(ROOT / V34_ROWS), "halves": list(R.TARGETS),
        "primary": "top2 and top3 BCE, candidate vs registered + winner stage, turf and dirt pooled, 2024-01..2026-11-01",
        "interval": "95%, days resampled within each half (turf_analogue.difference)",
        "verdict": "ADDS if both pooled upper bounds < 0 and no metric on turf or dirt has a lower bound > 0; else NOT_ADDED",
        "supporting": ["turf", "dirt", "each half", "versus the registered chain without any stage", "top-ranked horses' hit rates"],
        "prior_use": "2024-2026 was used to choose the winner stage and every registered correction; never for the place stages",
        "sources": {f: file_sha(ROOT / f) for f in P._files()}, "comparisons": 1,
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol["protocol_sha"]


def check(path):
    protocol = json.loads(Path(path).read_text())
    require(protocol["schema"] == SCHEMA and protocol["frozen"] is True
            and seal({k: v for k, v in protocol.items() if k != "protocol_sha"}, "protocol_sha") == protocol,
            "PLACE_REGISTERED_NOT_FROZEN")
    changed = [p for part in ("code", "sources") for p, sha in protocol[part].items() if file_sha(ROOT / p) != sha]
    require(not changed, f"PLACE_REGISTERED_INPUT_CHANGED: {changed}")
    require(protocol["spec"] == P.SHAPES[protocol["shape"]] and protocol["comparisons"] == 1, "PLACE_REGISTERED_FORM")
    return protocol


def fit(path, half, shape, threads):
    protocol = check(path)
    require(half in protocol["halves"] and shape in ("win", protocol["shape"]), "PLACE_REGISTERED_FIT")
    P.PERIODS[half] = (half,)
    return P.fit(half, shape, threads=threads)


def verdict(pooled, surfaces):
    places = R.METRICS[1:]
    improves = all(pooled[m]["ci95"][1] < 0 for m in places)
    harm = any(s[m]["ci95"][0] > 0 for s in surfaces.values() for m in R.METRICS)
    return "ADDS" if improves and not harm else "NOT_ADDED"


def hits(table, values):
    """How often the race's highest-ranked horses by each place head finish there (display order only)."""
    t = table[["race_id", "top2", "top3"]].copy()
    out = {}
    for i, label in enumerate(("top2", "top3"), 1):
        rank = pd.Series(values[:, i], index=t.index).groupby(t.race_id).rank(method="first", ascending=False)
        out[label] = {"first": float(t.loc[rank.eq(1), label].mean()), "first_three": float(t.loc[rank.le(3), label].mean())}
    return out


def score(path, output, *, ledger=vl.LEDGER, today=None):
    protocol = check(path)
    table, shas = R.tape()
    require(shas == protocol["tape"] and file_sha(ROOT / V34_ROWS) == protocol["v34_rows"], "PLACE_REGISTERED_TAPE_CHANGED")
    output = Path(output).resolve()
    require(not output.exists(), "PLACE_REGISTERED_OUTPUT_EXISTS")
    flat = table.loc[table.track.ne("obstacle")].reset_index(drop=True)
    add = P.attach(flat, protocol["shape"], R.TARGETS)
    vl.register({
        "id": ID, "recorded": (today or dt.date.today()).isoformat(), "family": "stable-flat", "surfaces": ["turf", "dirt"],
        "role": "decision", "question": protocol["question"], "periods": [{"from": "2024-01-01", "until": "2026-11-02"}],
        "comparisons": 1, "protocol": protocol["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": str(output.relative_to(ROOT) if output.is_relative_to(ROOT) else output), "approximate": False,
        "note": "seen period; registered before any score was computed",
    }, ledger)
    now, cand, counts = P.move(flat, "new_", add, protocol["mix"])
    before = pd.read_parquet(ROOT / V34_ROWS)
    require((R._key(before).to_numpy() == R._key(flat).to_numpy()).all()
            and np.abs(before[[f"cand_{h}" for h in R.HEADS]].to_numpy(float) - now).max() < 1e-9, "PLACE_REGISTERED_V34_DIFFERS")
    require(np.array_equal(now[:, 0], cand[:, 0]), "PLACE_REGISTERED_WIN_MOVED")
    pooled, pair = P.compare(flat, now, cand)
    part = lambda m: P.compare(flat.loc[m].reset_index(drop=True), now[m], cand[m])[0]  # noqa: E731
    surfaces = {t: part(flat.track.eq(t).to_numpy()) for t in ("turf", "dirt")}
    registered = flat[[f"new_{h}" for h in R.HEADS]].to_numpy(float)
    report = seal({
        "schema": "stable-base2007-place-stage-registered-report-v1", "protocol_sha": protocol["protocol_sha"],
        "verdict": verdict(pooled, surfaces), "primary": pooled, **surfaces, "apply": counts, "races": int(flat.race_id.nunique()),
        "supporting": {"by_half": {h: part(flat.half.eq(h).to_numpy()) for h in R.TARGETS},
                       "versus_registered_without_a_stage": P.compare(flat, registered, cand)[0],
                       "hits": {"registered": hits(flat, registered), "v34": hits(flat, now), "candidate": hits(flat, cand)}},
    }, "report_sha")
    store = ArtifactStore(output)
    store.write_parquet("flat.parquet", pair.assign(**{f"score_{k}": v for k, v in add.items()}))
    store.write_json("report.json", report)
    adds = report["verdict"] == "ADDS"
    vl.close(ID, "IMPROVES" if adds else "NOT_CONFIRMED", {m: [v["delta"], *v["ci95"]] for m, v in pooled.items() if m in R.METRICS[1:]},
             "the place stages add to v34; design their release" if adds else "the place stages are closed", ledger)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze").add_argument("--protocol", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--half", required=True)
    f.add_argument("--shape", required=True)
    f.add_argument("--threads", type=int, default=4)
    s = sub.add_parser("score")
    s.add_argument("--output", required=True)
    for q in (f, s):
        q.add_argument("--protocol", required=True)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(freeze(a.protocol))
    elif a.command == "fit":
        print(a.half, a.shape, fit(a.protocol, a.half, a.shape, a.threads))
    else:
        r = score(a.protocol, a.output)
        extra = r["supporting"]
        print(json.dumps({"verdict": r["verdict"], "primary": P.brief(r["primary"]), "turf": P.brief(r["turf"]), "dirt": P.brief(r["dirt"]),
                          "by_half": {h: P.brief(v) for h, v in extra["by_half"].items()},
                          "vs_v33": P.brief(extra["versus_registered_without_a_stage"]), "hits": extra["hits"], "apply": r["apply"]},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
