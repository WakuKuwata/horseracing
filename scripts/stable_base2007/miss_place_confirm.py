"""市場が外している分を学んだ補正の値 f を、v50 の形の 1 着・2 着以内・3 着以内に足すと良くなるか(2026-12-24・確認・1 回だけ)。

候補は開発(miss_place_measure)で選んだ one:v50 の形 = 目盛り + 能力の点数 + people に、f を 1 列足す。
係数は 2022〜25 年の v44 の形で 1 組だけ決め、どちらの期間にもそのまま使う。

- 相手:v50 の形。期間内に走った馬が 1 頭もいないレースは今の値(v42 / v44 の形)のまま。
- 案  :v50 の形 + f。走った馬がいないレースは、今の値 + 目盛り + f。確率の順序が崩れるレースは相手の値のまま。

2 つの期間(ability_people_confirm と同じ):old = 2012〜2018 年・今の値は v42 の形。recent = 2026-01〜2026-11-01・登録版(v33)の上・今の値は v44 の形。

1 着の条件(W):old で 1 着の差の 95% 上端が 0 未満。old と recent の全体・芝・ダートのどれでも 95% 下端が 0 を超えない。old の 7 年のうち 5 年以上で 0 未満。recent の点推定が 0 未満。
着内の条件(Q):old で 2 着以内・3 着以内の差の 95% 上端がどちらも 0 未満。old と recent の全体・芝・ダートのどれでも 2 つの指標の 95% 下端が 0 を超えない。
old の 7 年のうち 5 年以上で 3 着以内が 0 未満。recent の 3 着以内の点推定が 0 未満。

W と Q の両方を満たせば IMPROVES、そうでなければ NOT_CONFIRMED(W だけを満たしたときは、記録に winner_only = true と書く。1 着は market_miss_confirm で確認済みの結論を変えない)。

注意:2 つの期間は、どちらも前の候補の確認に使った(札は SEEN+MARGINAL)。1 着に f を足す形は、v42 / v44 の上でこの同じ 2 つの期間を 1 度見ている。
着内に足した数字は、この 2 つの期間ではまだ見ていない。f の形は 2010〜18 年の結果を見て選ばれている。

    live/.venv/bin/python -m scripts.stable_base2007.miss_place_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.miss_place_confirm score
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

from . import ability_measure as M
from . import ability_more as AM
from . import ability_people_confirm as PC
from . import entry_measure as E
from . import flow_measure as F
from . import market_miss_confirm as MM
from . import miss_place_measure as X
from . import place_stage as P
from . import run_split as S
from . import second_stage_registered as R
from . import sire_measure as Q
from . import winner_confirm as W
from .build import require

ROOT = vl.ROOT
PROTOCOL = ROOT / "docs/validation-ledger/miss-place-confirm-2012-2018-2026.json"
ID = "market-miss-score-on-three-heads-2012-2018-and-2026"
OUTPUT = "artifacts/stable-base2007/miss-place/confirm-v1"
CODE = (*X.CODE, "scripts/stable_base2007/miss_place_confirm.py")
FORMS = ("base", "one", "one_alone")
HEADS = ("win", "top2", "top3")


def designs(q):
    x, f = PC.columns(q), MM.miss(q)
    require(np.isfinite(f).all(), "MISS_PLACE_ROWS")
    return {"base": x, "one": np.column_stack([x, f]), "one_alone": f[:, None]}


def weights():
    """{form: (win, place)} from v44's form of 2022-2025."""
    data, _ = P.frame()
    q = data.loc[data.half.isin(M.HALVES)].reset_index(drop=True)
    form = S.values(q, "", M.HALVES, {"base": S.keyed([pd.read_parquet(E.scored(h)) for h in M.HALVES])})[0]["base"]
    return {k: [z.tolist() for z in M.learned(q, form, x)] for k, x in designs(q).items()}


def values(q, under, s, on, x, w):
    """({"now", "base", "one"}, counts)."""
    w, now = {k: [np.asarray(z) for z in v] for k, v in w.items()}, X.direct(q, under, s)
    v = {k: X.added(q, under, s, now, x[k], w[k]) for k in FORMS}
    base = Q.shown(q, now, np.where((v["base"][1] | ~on)[:, None], now, v["base"][0]))[0]
    new, back = np.where(on[:, None], v["one"][0], v["one_alone"][0]), np.where(on, v["one"][1], v["one_alone"][1])
    out, crossed = Q.shown(q, base, np.where(back[:, None], base, new))
    return {"now": now, "base": base, "one": out}, {"crossed": crossed, "gave_the_form_back": int(q.race_id[back].nunique()), "without_a_run": int(q.race_id[~on].nunique())}


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "MISS_PLACE_CONFIRM_EXISTS")
    before, develop = F.protocol(PC.PROTOCOL), F.protocol(X.PROTOCOL)
    result = json.loads((ROOT / X.OUTPUT / "report.json").read_text())
    require((result["verdict"], result["chosen"], result["protocol_sha"]) == ("CONTINUE_ALL", "one", develop["protocol_sha"]), "MISS_PLACE_DEVELOPMENT")
    w = weights()
    require(np.allclose(np.r_[tuple(w["base"])], np.r_[tuple(before["weights"]["people"])], atol=1e-9), "MISS_PLACE_BASE_WEIGHTS")
    p = seal({
        "schema": "stable-base2007-miss-place-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "confirmation",
        "question": "does the score of what the market misses improve the three probabilities of v50's form", "weights": w, "old": list(W.OLD), "recent": list(W.RECENT),
        "form_and_rule": __doc__.split("\n\n    live/")[0], "tape": R.tape()[1], "comparisons": 1,
        "files": {**before["files"], **develop["files"]}, "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": p["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation", "question": p["question"],
        "periods": [{"from": "2012-01-01", "until": "2019-01-01"}, {"from": "2026-01-01", "until": "2026-11-02"}], "comparisons": 1, "protocol": p["protocol_sha"],
        "frozen_before_scoring": True, "result": None, "decision": None, "source": OUTPUT, "approximate": False,
        "note": "both periods were used by earlier candidates, and by this score on the winner; its use on the place is new here"})
    return p["protocol_sha"], w


def verdict(old, years, recent):
    """(label, winner conditions met, place conditions met)."""
    low, high = lambda v, m: v[m]["ci95"][0], lambda m: old["versus_base"][m]["ci95"][1]  # noqa: E731

    def met(metrics, main):
        return (all(high(m) < 0 for m in metrics) and not any(low(o[k], m) > 0 for o in (old, recent) for k in ("versus_base", "turf", "dirt") for m in metrics)
                and sum(v[main]["delta"] < 0 for v in years.values()) >= 5 and recent["versus_base"][main]["delta"] < 0)

    win, place = met(("winner_nll",), "winner_nll"), met(("top2_bce", "top3_bce"), "top3_bce")
    return ("IMPROVES" if win and place else "NOT_CONFIRMED"), win, place


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists() and R.tape()[1] == p["tape"], "MISS_PLACE_CONFIRM_OUTPUT")
    runs, out, kept, races, keep = AM.runs(), {}, {}, {}, []
    for period, rows in (("old", W.old_rows), ("recent", W.recent_rows)):
        q, under, s, _ = rows()
        v, kept[period] = values(q, under, s, PC.seen(q, runs), designs(q), p["weights"])
        out[period], races[period] = F.compared(q, v, ("base", "one"))["one"], int(q.race_id.nunique())
        out[period] |= {"versus_v44_or_v42": P.compare(q, v["now"], v["one"])[0], "v50_versus_v44_or_v42": P.compare(q, v["now"], v["base"])[0]}
        keep.append(q[["race_date", *PC.KEY, "track", *HEADS]].assign(period=period, **{f"{a}_{h}": z[:, i] for a, z in v.items() for i, h in enumerate(HEADS)}))
        if period == "old":
            year = q.half.str[:4].to_numpy()
            years = {y: P.compare(q.loc[year == y].reset_index(drop=True), v["base"][year == y], v["one"][year == y])[0] for y in sorted(set(year))}
    result, win, place = verdict(out["old"], years, out["recent"])
    report = seal({"schema": "stable-base2007-miss-place-confirm-report-v1", "protocol_sha": p["protocol_sha"], "verdict": result, "winner_only": win and not place, "place_met": place,
                   "weights": p["weights"], "races": races, "races_kept": kept, "old_by_year": years, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    pd.concat(keep, ignore_index=True).to_parquet(output / "values.parquet", index=False)
    label = vl.close(ID, result, {f"{k}:{m}": [v["versus_base"][m]["delta"], *v["versus_base"][m]["ci95"]] for k, v in out.items() for m in R.METRICS},
                     "goes on to a production design" if result == "IMPROVES" else "closed")
    return report, label


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    sub.add_parser("score").add_argument("--output", default=OUTPUT)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(*freeze())
        return
    r, label = score(a.output)
    print(r["verdict"], label, "winner_only", r["winner_only"], r["races"], r["races_kept"])
    for k in ("old", "recent"):
        print(k, *(f"\n   {n} {P.brief(v)}" for n, v in r[k].items() if n != "by_half"))
    print(*(f"{y} {P.brief(v)}" for y, v in r["old_by_year"].items()), sep="\n")


if __name__ == "__main__":
    main()
