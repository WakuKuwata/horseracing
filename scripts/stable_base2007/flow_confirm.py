"""過去走のレースの流れ 18 列(flow_measure)を、開発で測った形のまま固定して 2 つの期間で 1 回だけ採点する(2026-12-22)。

候補:v36 の形の段(1 着の段 100 本+着内の段 200 本)の入力に 18 列を足して学び直す。段の重み・文章の点数の足し方は v36 のまま。
相手:v36 の形。芝だけ・列の一部だけなどの選び直しはしない。

2 つの期間:
1. old = 2012〜2018 年。土台(S+K)の予測の上。段は採点する半期より前だけで学ぶ。
2. recent = 2026-01〜2026-11-01。登録版(v33)の上。

判定:次をすべて満たせば IMPROVES、そうでなければ NOT_CONFIRMED。
- old で 2 着以内・3 着以内の差の 95% 上端がどちらも 0 未満(開発で確かだった 2 つ)、1 着の点推定が 0 未満。
- recent で 3 つの点推定がすべて 0 未満。
- どちらの期間でも、下端が 0 を超える指標がない。
文章の点数の確認は old の 1 着にも「上端が 0 未満」を求めた。今回は段を学び直すので 1 着の差の揺れが大きく(開発の 2.2 万レースで
幅 ±0.001・効果 −0.0006)、old では見分けられないことが前もってわかっているため、1 着は点推定だけを条件にする。

注意:どちらの期間も前の候補で使っている。同じ 18 列は別の系統(オッズ入りの単勝の補正・第 14 回)で 2010〜26 年を採点し、
1 着の当たりやすさを良くしている。列の定義はそのときのまま。

    live/.venv/bin/python -m scripts.stable_base2007.flow_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.flow_confirm fit --halves 2012-01 2012-07
    live/.venv/bin/python -m scripts.stable_base2007.flow_confirm score --output artifacts/stable-base2007/flow/confirm-v1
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

from . import flow_measure as F
from . import place_stage as P
from . import second_stage_registered as R
from . import skb_confirm as C
from . import skb_measure as M
from .build import require

ROOT = vl.ROOT
HOME = F.HOME / "confirm"
PROTOCOL = ROOT / "docs/validation-ledger/flow-confirm-2012-2018-2026.json"
ID = "flow-on-v36-form-2012-2018-and-2026"
OLD, RECENT = C.OLD, C.RECENT
CODE = (*F.CODE, "scripts/stable_base2007/flow_confirm.py")


def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not HOME.exists(), "FLOW_CONFIRM_EXISTS")
    files = [F.SOURCE / "runs.parquet", C.HOME / "text.parquet",
             *(C.HOME / "old/scores" / s / f"{h}.parquet" for s in ("win", M.SHAPE) for h in OLD),
             *(P.HOME / "scores" / s / f"{h}.parquet" for s in ("win", M.SHAPE) for h in RECENT)]
    body = seal({
        "schema": "stable-base2007-flow-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(),
        "role": "confirmation", "question": "do the race-flow columns of past runs (SRB) improve the v36 form",
        "columns": F.COLUMNS, "mix": M.MIX, "weights": R.WEIGHTS, "text_weight": C.WEIGHT, "old": list(OLD), "recent": list(RECENT),
        "form_and_rule": __doc__.split("\n\n    live/")[0], "develop": F.protocol()["protocol_sha"],
        "tape": R.tape()[1], "comparisons": 1, "files": {str(f.relative_to(ROOT)): file_sha(f) for f in files},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation",
        "question": body["question"], "periods": [{"from": "2012-01-01", "until": "2019-01-01"}, {"from": "2026-01-01", "until": "2026-11-02"}],
        "comparisons": 1, "protocol": body["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": "artifacts/stable-base2007/flow/confirm-v1", "approximate": False,
        "note": "both periods were used by earlier candidates, and the same columns were scored on 2010-2026 in another model (roi-loop round 14)",
    })
    return body["protocol_sha"]


def verdict(old, recent):
    harmless = all(v["ci95"][0] <= 0 for part in (old, recent) for v in part.values())
    good = all(v["delta"] < 0 for part in (old, recent) for v in part.values())
    return "IMPROVES" if harmless and good and all(old[m]["ci95"][1] < 0 for m in ("top2_bce", "top3_bce")) else "NOT_CONFIRMED"


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "FLOW_CONFIRM_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    registered, shas = R.tape()
    require(shas == p["tape"], "FLOW_CONFIRM_TAPE")
    f = pd.read_parquet(C.HOME / "text.parquet")
    f.index = R._key(f)
    out = {}
    for name, rows, prefix, halves, home in (
            ("old", data.loc[data.half.isin(OLD)], "", OLD, C.HOME / "old"),
            ("recent", registered.loc[registered.track.ne("obstacle") & registered.half.isin(RECENT)], "new_", RECENT, P.HOME)):
        rows = rows.reset_index(drop=True)
        text = f.reindex(R._key(rows)).reset_index(drop=True)[list(C.LABELS)]
        v = F.values(rows, prefix, halves, {"base": home, "flow": HOME / "flow"}, text)
        r, cand = F.compared(rows, v, ("base", "flow"))["flow"], v["flow"]
        out[name] = {"all": r["versus_base"], "races": int(rows.race_id.nunique()), **{k: r[k] for k in ("turf", "dirt", "by_half")},
                     "order_crossings": int(np.sum((cand[:, 0] > cand[:, 1] + 1e-9) | (cand[:, 1] > cand[:, 2] + 1e-9)))}
    result = verdict(out["old"]["all"], out["recent"]["all"])
    report = seal({"schema": "stable-base2007-flow-confirm-report-v1", "protocol_sha": p["protocol_sha"], "verdict": result, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    label = vl.close(ID, result, {f"{n}:{m}": [v["delta"], *v["ci95"]] for n in out for m, v in out[n]["all"].items()},
                     "goes on to a production design" if result == "IMPROVES" else "closed")
    return report, label


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    f = sub.add_parser("fit")
    f.add_argument("--halves", required=True, nargs="+", choices=(*OLD, *RECENT))
    f.add_argument("--threads", type=int, default=5)
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(freeze())
    elif a.command == "fit":
        F.protocol(PROTOCOL)
        F.fit("flow", a.halves, threads=a.threads, home=HOME)
    else:
        r, label = score(a.output)
        print(r["verdict"], label)
        for n in ("old", "recent"):
            print(n, r[n]["races"], "crossings", r[n]["order_crossings"], *(f"\n  {k} {P.brief(r[n][k])}" for k in ("all", "turf", "dirt")))
            print(*(f"  {h} {P.brief(v)}" for h, v in r[n]["by_half"].items()), sep="\n")


if __name__ == "__main__":
    main()
