"""過去走 8 走の読み方(run_pool)のうち開発で選ばれた形を 1 つに固定して、2 つの期間で 1 回だけ採点する(2026-12-23)。

候補:v36 の形の値に、market_carry の 4 列と run_pool の点数を直接足す(1 着は対数・2 着以内と 3 着以内はロジット)。
係数は 2019-01〜2025-12 の v36 の形の値の上で学んだ 1 組だけを、どちらの期間にもそのまま使う(手順のファイルに数字で固定)。
相手:v38 の形(4 列だけ・本番の v38 と同じ重み。これも 2019〜25 年で決めた 1 組)。

2 つの期間:old = 2012〜2018 年・土台(S+K)の予測の上。recent = 2026-01〜2026-11-01・登録版(v33)の上。

判定(持ち越しの確認 carry_confirm・split_confirm と同じ):次をすべて満たせば IMPROVES、そうでなければ NOT_CONFIRMED。
- old で 3 つの指標の 95% 上端がすべて 0 未満。
- recent で 3 つの点推定がすべて 0 未満で、下端が 0 を超える指標がない。

注意:
- どちらの期間も前の候補で使っている。old は、係数を決めた期間(2019〜25 年)より前なので、当時に使えた係数ではない。
- 過去走は 2007-01 から、食い違いと着順の残差は 2011-01 からしかないので、2012 年はその 2 つが浅い。
- 値の目盛り(平均と散らばり)は 2007〜2026 年の全部の過去走から決めた 1 組。

    live/.venv/bin/python -m scripts.stable_base2007.pool_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.pool_confirm score --output artifacts/stable-base2007/run-pool/confirm-v1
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

from . import carry_confirm as K38
from . import carry_measure as CM
from . import flow_measure as F
from . import place_stage as P
from . import pool_measure as PM
from . import run_pool as RP
from . import second_stage_registered as R
from . import skb_confirm as T
from . import skb_measure as M
from . import weight_measure as WM
from .build import require

ROOT = vl.ROOT
PROTOCOL = ROOT / "docs/validation-ledger/run-pool-confirm-2012-2018-2026.json"
ID = "run-pool-over-v38-form-2012-2018-and-2026"
OLD, RECENT = T.OLD, T.RECENT
CODE = (*PM.CODE, "scripts/stable_base2007/carry_confirm.py", "scripts/stable_base2007/pool_confirm.py")


def fixed(arm):
    data, _ = P.frame()
    t, x = PM.material(data, arm)
    known = data.half.isin(CM.ALL).to_numpy()
    rows = data.loc[known].reset_index(drop=True)
    form = F.values(rows, "", CM.ALL, {"base": M.home("base")}, WM.text(rows))["base"]
    win, place = PM.learn(rows, form, tuple(a[known] for a in t), x[known], conditional=arm != "plain")
    return {"win": win.tolist(), "place": place.tolist()}


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "POOL_CONFIRM_EXISTS")
    develop = json.loads((RP.HOME / "measure-v1/report.json").read_text())
    require(develop["chosen"] in PM.CANDIDATES and develop["protocol_sha"] == F.protocol(PM.PROTOCOL)["protocol_sha"], "POOL_CONFIRM_DEVELOPMENT")
    before, own = F.protocol(K38.PROTOCOL), F.protocol(PM.PROTOCOL)
    body = seal({
        "schema": "stable-base2007-run-pool-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "confirmation",
        "question": "does reading eight past runs with learned weights improve the v38 form", "arm": develop["chosen"],
        "coefficients": fixed(develop["chosen"]), "v38_weights": before["carry_weights"], "old": list(OLD), "recent": list(RECENT),
        "form_and_rule": __doc__.split("\n\n    live/")[0], "develop": develop["report_sha"], "tape": R.tape()[1], "comparisons": 1,
        "files": {**before["files"], **{k: v for k, v in own["files"].items() if "run-pool" in k}}, "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation",
        "question": body["question"], "periods": [{"from": "2012-01-01", "until": "2019-01-01"}, {"from": "2026-01-01", "until": "2026-11-02"}],
        "comparisons": 1, "protocol": body["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": "artifacts/stable-base2007/run-pool/confirm-v1", "approximate": False,
        "note": "both periods were used by earlier candidates; the form and the coefficients come from 2019-2025 only"})
    return body["protocol_sha"], body["arm"]


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "POOL_CONFIRM_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    registered, shas = R.tape()
    require(shas == p["tape"], "POOL_CONFIRM_TAPE")
    (t, x), key = PM.material(data, p["arm"]), pd.Index(R._key(data))
    f = pd.read_parquet(T.HOME / "text.parquet")
    f.index = R._key(f)
    own, v38 = (p["coefficients"]["win"], p["coefficients"]["place"]), (np.array(p["v38_weights"]["win"]), np.array(p["v38_weights"]["place"]))
    out = {}
    for name, rows, prefix, halves, home in (
            ("old", data.loc[data.half.isin(OLD)], "", OLD, T.HOME / "old"),
            ("recent", registered.loc[registered.track.ne("obstacle") & registered.half.isin(RECENT)], "new_", RECENT, P.HOME)):
        rows = rows.reset_index(drop=True)
        v36 = F.values(rows, prefix, halves, {"base": home}, f.reindex(R._key(rows)).reset_index(drop=True)[list(T.LABELS)])["base"]
        at = key.get_indexer(R._key(rows))
        require((at >= 0).all(), "POOL_CONFIRM_ROWS")
        v = {"base": CM.add(rows, v36, x[at], dict.fromkeys(halves, v38)),
             "pool": PM.add(rows, v36, tuple(z[at] for z in t), x[at], dict.fromkeys(halves, own))}
        r = F.compared(rows, v, ("base", "pool"))["pool"]
        out[name] = {"all": r["versus_base"], "races": int(rows.race_id.nunique()), **{k: r[k] for k in ("turf", "dirt", "by_half")}}
    result = T.verdict(out["old"]["all"], out["recent"]["all"])
    report = seal({"schema": "stable-base2007-run-pool-confirm-report-v1", "protocol_sha": p["protocol_sha"], "arm": p["arm"], "verdict": result, **out}, "report_sha")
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
    print(r["verdict"], label, r["arm"])
    for n in ("old", "recent"):
        print(n, r[n]["races"], *(f"\n  {k} {P.brief(r[n][k])}" for k in ("all", "turf", "dirt")))
        print(*(f"  {h} {P.brief(v)}" for h, v in r[n]["by_half"].items()), sep="\n")


if __name__ == "__main__":
    main()
