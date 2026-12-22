"""馬体重の列(weight_measure の today・12 列)を、開発で測った形のまま固定して 2 つの期間で 1 回だけ採点する(2026-12-22)。

候補:v36 の形の段(1 着の段 100 本+着内の段 200 本)の入力に、前走までの体重 6 列と当日の体重 6 列を足して学び直す。
段の重み・文章の点数の足し方は v36 のまま。相手:v36 の形。
前走までの体重だけの形(past)は開発の条件に届かなかったので、ここでは採点しない。

2 つの期間:
1. old = 2012〜2018 年。土台(S+K)の予測の上。段は採点する半期より前だけで学ぶ。
2. recent = 2026-01〜2026-11-01。登録版(v33)の上。

判定(流れの確認 flow_confirm と同じ):次をすべて満たせば IMPROVES、そうでなければ NOT_CONFIRMED。
- old で 2 着以内・3 着以内の差の 95% 上端がどちらも 0 未満、1 着の点推定が 0 未満。
- recent で 3 つの点推定がすべて 0 未満。
- どちらの期間でも、下端が 0 を超える指標がない。

注意:
- どちらの期間も前の候補で使っている。体重は別の系統(オッズ入りの補正・091)でも使われている。
- 当日の体重は発走の約 60〜70 分前に公表される。合格しても、使えるのはその時点より後の予測だけで、朝の予測は変わらない。

    live/.venv/bin/python -m scripts.stable_base2007.weight_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.weight_confirm fit --halves 2012-01 2012-07
    live/.venv/bin/python -m scripts.stable_base2007.weight_confirm score --output artifacts/stable-base2007/body-weight/confirm-v1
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

from . import body_weight as W
from . import flow_confirm as FC
from . import flow_measure as F
from . import place_stage as P
from . import second_stage_registered as R
from . import skb_confirm as C
from . import skb_measure as M
from . import weight_measure as WM
from .build import require

ROOT = vl.ROOT
HOME = W.HOME / "confirm"
PROTOCOL = ROOT / "docs/validation-ledger/body-weight-confirm-2012-2018-2026.json"
ID = "body-weight-today-on-v36-form-2012-2018-and-2026"
ARM, OLD, RECENT = "today", C.OLD, C.RECENT
CODE = (*WM.CODE, "scripts/stable_base2007/flow_confirm.py", "scripts/stable_base2007/weight_confirm.py")


def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not HOME.exists(), "WEIGHT_CONFIRM_EXISTS")
    files = [W.HOME / "runs.parquet", C.HOME / "text.parquet",
             *(C.HOME / "old/scores" / s / f"{h}.parquet" for s in ("win", M.SHAPE) for h in OLD),
             *(P.HOME / "scores" / s / f"{h}.parquet" for s in ("win", M.SHAPE) for h in RECENT)]
    body = seal({
        "schema": "stable-base2007-body-weight-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(),
        "role": "confirmation", "question": "do past and same-day body-weight columns improve the v36 form",
        "columns": W.COLUMNS[ARM], "mix": M.MIX, "weights": R.WEIGHTS, "text_weight": C.WEIGHT, "old": list(OLD), "recent": list(RECENT),
        "form_and_rule": __doc__.split("\n\n    live/")[0], "develop": F.protocol(WM.PROTOCOL)["protocol_sha"],
        "tape": R.tape()[1], "comparisons": 1, "files": {str(f.relative_to(ROOT)): file_sha(f) for f in files},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation",
        "question": body["question"], "periods": [{"from": "2012-01-01", "until": "2019-01-01"}, {"from": "2026-01-01", "until": "2026-11-02"}],
        "comparisons": 1, "protocol": body["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": "artifacts/stable-base2007/body-weight/confirm-v1", "approximate": False,
        "note": "both periods were used by earlier candidates; usable only after the weights are announced (about 60-70 minutes before the start)",
    })
    return body["protocol_sha"]


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "WEIGHT_CONFIRM_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    registered, shas = R.tape()
    require(shas == p["tape"], "WEIGHT_CONFIRM_TAPE")
    f = pd.read_parquet(C.HOME / "text.parquet")
    f.index = R._key(f)
    out = {}
    for name, rows, prefix, halves, home in (
            ("old", data.loc[data.half.isin(OLD)], "", OLD, C.HOME / "old"),
            ("recent", registered.loc[registered.track.ne("obstacle") & registered.half.isin(RECENT)], "new_", RECENT, P.HOME)):
        rows = rows.reset_index(drop=True)
        text = f.reindex(R._key(rows)).reset_index(drop=True)[list(C.LABELS)]
        v = F.values(rows, prefix, halves, {"base": home, ARM: HOME / ARM}, text)
        r, cand = F.compared(rows, v, ("base", ARM))[ARM], v[ARM]
        out[name] = {"all": r["versus_base"], "races": int(rows.race_id.nunique()), **{k: r[k] for k in ("turf", "dirt", "by_half")},
                     "order_crossings": int(np.sum((cand[:, 0] > cand[:, 1] + 1e-9) | (cand[:, 1] > cand[:, 2] + 1e-9)))}
    result = FC.verdict(out["old"]["all"], out["recent"]["all"])
    report = seal({"schema": "stable-base2007-body-weight-confirm-report-v1", "protocol_sha": p["protocol_sha"], "verdict": result, **out}, "report_sha")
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
        WM.fit(ARM, a.halves, threads=a.threads, home=HOME)
    else:
        r, label = score(a.output)
        print(r["verdict"], label)
        for n in ("old", "recent"):
            print(n, r[n]["races"], "crossings", r[n]["order_crossings"], *(f"\n  {k} {P.brief(r[n][k])}" for k in ("all", "turf", "dirt")))
            print(*(f"  {h} {P.brief(v)}" for h, v in r[n]["by_half"].items()), sep="\n")


if __name__ == "__main__":
    main()
