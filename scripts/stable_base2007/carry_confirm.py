"""過去の食い違いの持ち越し(carry_measure の direct)を、1 つの形に固定して 2 つの期間で 1 回だけ採点する(2026-12-23)。

候補:v36 の形の値に、market_carry の 4 列の重みつきの和を直接足す(1 着は対数・2 着以内と 3 着以内はロジット)。
重みは 2019-01〜2025-12 の v36 の形の値の上で決めた 1 組だけを、どちらの期間にもそのまま使う(手順のファイルに数字で固定)。
4 列の作り方・足し方は開発のまま。相手:v36 の形。

2 つの期間:
1. old = 2012〜2018 年。土台(S+K)の予測の上。
2. recent = 2026-01〜2026-11-01。登録版(v33)の上。

判定(文章の点数の確認 skb_confirm と同じ・馬体重や流れの確認より厳しい):次をすべて満たせば IMPROVES、そうでなければ NOT_CONFIRMED。
- old で 3 つの指標の 95% 上端がすべて 0 未満。
- recent で 3 つの点推定がすべて 0 未満で、下端が 0 を超える指標がない。

注意:
- どちらの期間も前の候補で使っている。old は、重みを決めた期間(2019〜25 年)より前なので、当時に使えた重みではない。
- 食い違いは 2011-01 からしかないので、2012 年は過去の走りの一部しか見えない。
- 過去のオッズは使うが、当日のオッズは使わない。朝の予測に使える。

    live/.venv/bin/python -m scripts.stable_base2007.carry_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.carry_confirm score --output artifacts/stable-base2007/market-carry/confirm-v1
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

from . import carry_measure as CM
from . import flow_measure as F
from . import market_carry as C
from . import market_gap as G
from . import place_stage as P
from . import second_stage_registered as R
from . import skb_confirm as T
from . import skb_measure as M
from . import weight_measure as WM
from .build import require

ROOT = vl.ROOT
PROTOCOL = ROOT / "docs/validation-ledger/market-carry-confirm-2012-2018-2026.json"
ID = "market-carry-direct-on-v36-form-2012-2018-and-2026"
ARM, OLD, RECENT = "carry", T.OLD, T.RECENT
CODE = (*CM.CODE, "scripts/stable_base2007/carry_confirm.py")


def fixed():
    """One set of weights from the v36 form's own values on all of 2019-2025."""
    data, _ = P.frame()
    learn = data.half.isin(CM.ALL).to_numpy()
    rows, x = data.loc[learn].reset_index(drop=True), CM.extra(data, "direct").fillna(0).to_numpy(float)[learn]
    base = F.values(rows, "", CM.ALL, {"base": M.home("base")}, WM.text(rows))["base"]
    return {"win": CM.win_weights(x, base[:, 0], rows.win.to_numpy(float), rows.race_id.to_numpy()).tolist(),
            "place": CM.place_weights(x, base[:, 2], rows.top3.to_numpy(float)).tolist()}


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "CARRY_CONFIRM_EXISTS")
    develop = json.loads((CM.HOME / "measure-v1/report.json").read_text())
    require(develop["chosen"] == "direct" and develop["protocol_sha"] == F.protocol(CM.PROTOCOL)["protocol_sha"], "CARRY_CONFIRM_DEVELOPMENT")
    files = [G.PANEL, T.HOME / "text.parquet", *(T.HOME / "old/scores" / s / f"{h}.parquet" for s in ("win", M.SHAPE) for h in OLD),
             *(P.HOME / "scores" / s / f"{h}.parquet" for s in ("win", M.SHAPE) for h in RECENT)]
    body = seal({
        "schema": "stable-base2007-market-carry-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(),
        "role": "confirmation", "question": "does carrying the past market-minus-prediction gap forward, added directly, improve the v36 form",
        "columns": C.COLUMNS, "carry_weights": fixed(), "old": list(OLD), "recent": list(RECENT), "form_and_rule": __doc__.split("\n\n    live/")[0],
        "develop": develop["report_sha"], "tape": R.tape()[1], "comparisons": 1, "files": {str(f.relative_to(ROOT)): file_sha(f) for f in files},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation",
        "question": body["question"], "periods": [{"from": "2012-01-01", "until": "2019-01-01"}, {"from": "2026-01-01", "until": "2026-11-02"}],
        "comparisons": 1, "protocol": body["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": "artifacts/stable-base2007/market-carry/confirm-v1", "approximate": False,
        "note": "both periods were used by earlier candidates; the form and the weights come from 2019-2025 only",
    })
    return body["protocol_sha"], body["carry_weights"]


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "CARRY_CONFIRM_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    registered, shas = R.tape()
    require(shas == p["tape"], "CARRY_CONFIRM_TAPE")
    x, key = CM.extra(data, "direct").fillna(0).to_numpy(float), pd.Index(R._key(data))
    f = pd.read_parquet(T.HOME / "text.parquet")
    f.index = R._key(f)
    w = (np.array(p["carry_weights"]["win"]), np.array(p["carry_weights"]["place"]))
    out = {}
    for name, rows, prefix, halves, home in (
            ("old", data.loc[data.half.isin(OLD)], "", OLD, T.HOME / "old"),
            ("recent", registered.loc[registered.track.ne("obstacle") & registered.half.isin(RECENT)], "new_", RECENT, P.HOME)):
        rows = rows.reset_index(drop=True)
        v = F.values(rows, prefix, halves, {"base": home}, f.reindex(R._key(rows)).reset_index(drop=True)[list(T.LABELS)])
        at = key.get_indexer(R._key(rows))
        require((at >= 0).all(), "CARRY_CONFIRM_ROWS")
        v[ARM] = q = CM.add(rows, v["base"], x[at], dict.fromkeys(halves, w))
        r = F.compared(rows, v, ("base", ARM))[ARM]
        out[name] = {"all": r["versus_base"], "races": int(rows.race_id.nunique()), **{k: r[k] for k in ("turf", "dirt", "by_half")},
                     "order_crossings": {a: int(np.sum((z[:, 0] > z[:, 1] + 1e-9) | (z[:, 1] > z[:, 2] + 1e-9))) for a, z in (("base", v["base"]), (ARM, q))}}
    result = T.verdict(out["old"]["all"], out["recent"]["all"])
    report = seal({"schema": "stable-base2007-market-carry-confirm-report-v1", "protocol_sha": p["protocol_sha"], "verdict": result, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    label = vl.close(ID, result, {f"{n}:{m}": [v["delta"], *v["ci95"]] for n in out for m, v in out[n]["all"].items()},
                     "goes on to a production design" if result == "IMPROVES" else "closed")
    return report, label


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(*freeze())
        return
    r, label = score(a.output)
    print(r["verdict"], label)
    for n in ("old", "recent"):
        print(n, r[n]["races"], "crossings", r[n]["order_crossings"], *(f"\n  {k} {P.brief(r[n][k])}" for k in ("all", "turf", "dirt")))
        print(*(f"  {h} {P.brief(v)}" for h, v in r[n]["by_half"].items()), sep="\n")


if __name__ == "__main__":
    main()
