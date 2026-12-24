"""全部の馬の過去走を一度に解いた「能力の点数」を v44 の形に足すと良くなるか(2026-12-24・確認・1 回だけ)。

候補は開発(ability_measure)で選んだ plain。点数の作り方と設定は開発のまま(`ability.py`・設定は 2009〜11 年の着差だけで選んだ)。
足し方:1 着の点数に (a−1)·log(今の 1 着) + b·点数、着内の点数に (c−1)·logit(今の 3 着以内) + d·点数。
a・b・c・d は 2022〜25 年の v44 の形で 1 組だけ決め、どちらの期間にもそのまま使う。
確率の順序が崩れるレースと、1 着が元の形へ戻ってしまうレースは、相手の値のままにする。

2 つの期間(相手の作り方は winner_confirm と同じ):
- old = 2012〜2018 年・相手は v42 の形(2019〜25 年で学んだ 1 組)。
- recent = 2026-01〜2026-11-01・登録版(v33)の上・相手は v44 の形。

次をすべて満たせば IMPROVES、そうでなければ NOT_CONFIRMED:
1. old で、1 着・2 着以内・3 着以内の差の 95% 上端がどれも 0 未満。
2. old で、芝・ダートのどちらでも 3 つの指標の 95% 下端が 0 を超えず、1 着は 7 年のうち 5 年以上で点推定が 0 未満。
3. recent で、1 着と 3 着以内の差の点推定が 0 未満。全体・芝・ダートのどれでも 3 つの指標の 95% 下端が 0 を超えない。
4. old で、点数を使わず目盛りだけを直した形(a と c だけを 2022〜25 年で決める)との 1 着の差の 95% 上端が 0 未満。
5. old で、補正の値 f を足した形(準備済みの v46 と同じ重み)どうしで比べても、1 着の差の 95% 上端が 0 未満。

参考に、対象の時点で過去走のない馬だけの 3 着以内の差も出す(開発でわずかに悪かった群・合否には使わない)。

注意:2 つの期間は、どちらも前の候補の確認に使った。old は、相手の係数と a〜d を学んだ期間より前。

    live/.venv/bin/python -m scripts.stable_base2007.ability_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.ability_confirm score --output artifacts/stable-base2007/ability/confirm-v1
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

from . import ability as A
from . import ability_measure as M
from . import entry_measure as E
from . import flow_measure as F
from . import market_miss_confirm as MM
from . import place_stage as P
from . import run_split as S
from . import second_stage_registered as R
from . import sire_measure as Q
from . import skb_after
from . import winner_confirm as W
from .build import require

ROOT = vl.ROOT
TABLE = A.HOME / "plain.parquet"
PROTOCOL = ROOT / "docs/validation-ledger/ability-confirm-2012-2018-2026.json"
ID = "ability-solved-over-all-runs-2012-2018-and-2026"
CODE = (*M.CODE, "scripts/stable_base2007/ability_confirm.py")


def weights():
    """{"ability": (win, place), "scale": (win, place)} from v44's form of 2022-2025."""
    data, _ = P.frame()
    q = data.loc[data.half.isin(M.HALVES)].reset_index(drop=True)
    base = S.values(q, "", M.HALVES, {"base": S.keyed([pd.read_parquet(E.scored(h)) for h in M.HALVES])})[0]["base"]
    x = M.column(q, pd.read_parquet(TABLE))
    return {k: [z.tolist() for z in M.learned(q, base, v)] for k, v in (("ability", x), ("scale", None))}


def moved(q, form, s, x, w):
    """(present value, value with the weights `w`, races left as the present value)."""
    direct = lambda z: skb_after.direct(q, form, pd.DataFrame(z, columns=["win", "top3"]), 1.0)  # noqa: E731
    race, base = q.race_id.to_numpy(), direct(s)
    new = direct(s + M.added(q, base, x, [np.asarray(z) for z in w]))
    # a winner that passes the form's top 2 makes direct() give the form back for the whole race; the base must come back instead
    back = pd.Series(new[:, 0] == form[:, 0]).groupby(race).transform("all").to_numpy()
    out, crossed = Q.shown(q, base, np.where(back[:, None], base, new))
    return base, out, {"crossed": crossed, "gave_the_form_back": int(pd.unique(race[back]).size)}


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "ABILITY_CONFIRM_EXISTS")
    before, develop, w = F.protocol(MM.PROTOCOL), F.protocol(M.PROTOCOL), weights()
    require(json.loads((A.HOME / "measure-v1/report.json").read_text())["chosen"] == "plain", "ABILITY_NOT_CHOSEN")
    p = seal({
        "schema": "stable-base2007-ability-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "confirmation",
        "question": "does an ability solved over every horse's past runs at once improve the three probabilities of the deep reading", "weights": w,
        "miss_weights": before["weights"]["mix"], "setting": develop["setting"], "old": list(W.OLD), "recent": list(W.RECENT), "form_and_rule": __doc__.split("\n\n    live/")[0],
        "tape": R.tape()[1], "comparisons": 1, "files": {**before["files"], **develop["files"]}, "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": p["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation", "question": p["question"],
        "periods": [{"from": "2012-01-01", "until": "2019-01-01"}, {"from": "2026-01-01", "until": "2026-11-02"}], "comparisons": 1, "protocol": p["protocol_sha"],
        "frozen_before_scoring": True, "result": None, "decision": None, "source": "artifacts/stable-base2007/ability/confirm-v1", "approximate": False,
        "note": "both periods were used by earlier candidates; the form and its four weights come from 2022-2025, the ability's settings from the gaps of 2009-2011"})
    return p["protocol_sha"], w


def verdict(old, years, recent, scaled, miss):
    low, high = lambda v, m: v[m]["ci95"][0], lambda v, m: v[m]["ci95"][1]  # noqa: E731
    parts, w = ("versus_base", "turf", "dirt"), "winner_nll"
    good = (all(high(old["versus_base"], m) < 0 for m in R.METRICS) and not any(low(o[k], m) > 0 for o in (old, recent) for k in parts for m in R.METRICS)
            and sum(v[w]["delta"] < 0 for v in years.values()) >= 5 and all(recent["versus_base"][m]["delta"] < 0 for m in (w, "top3_bce"))
            and high(scaled, w) < 0 and high(miss, w) < 0)
    return "IMPROVES" if good else "NOT_CONFIRMED"


def newcomers(q, base, new, runs):
    """Mean difference of the top-3 loss of the horses without a run before the day's limit (diagnosis only)."""
    first = runs.loc[runs.gap.notna()].groupby("horse_id").day.min()
    fresh = ~(q.horse_id.astype(str).map(first).to_numpy(float) <= A.days(q.race_date) - A.LAG)
    y = q.top3.to_numpy(float)
    loss = lambda p: -(y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1)))  # noqa: E731
    return {"horses": int(fresh.sum()), "top3_bce": float((loss(new[:, 2]) - loss(base[:, 2]))[fresh].mean())}


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists() and R.tape()[1] == p["tape"], "ABILITY_CONFIRM_OUTPUT")
    table, runs, out, kept, races, fresh = pd.read_parquet(TABLE), A.runs(since="1999-01-01"), {}, {}, {}, {}
    for period, rows in (("old", W.old_rows), ("recent", W.recent_rows)):
        q, form, s, _ = rows()
        x = M.column(q, table)
        base, new, kept[period] = moved(q, form, s, x, p["weights"]["ability"])
        out[period], races[period] = F.compared(q, {"base": base, "ability": new}, ("base", "ability"))["ability"], int(q.race_id.nunique())
        fresh[period] = newcomers(q, base, new, runs)
        f = MM.miss(q)
        over = P.compare(q, MM.moved(q, base, f, p["miss_weights"])[0], MM.moved(q, new, f, p["miss_weights"])[0])[0]
        plain = P.compare(q, moved(q, form, s, None, p["weights"]["scale"])[1], new)[0]
        out[period] |= {"over_the_miss_score": over, "versus_scale_only": plain}
        if period == "old":
            year = q.half.str[:4].to_numpy()
            years = {y: P.compare(q.loc[year == y].reset_index(drop=True), base[year == y], new[year == y])[0] for y in sorted(set(year))}
    result = verdict(out["old"], years, out["recent"], out["old"]["versus_scale_only"], out["old"]["over_the_miss_score"])
    report = seal({"schema": "stable-base2007-ability-confirm-report-v1", "protocol_sha": p["protocol_sha"], "verdict": result, "weights": p["weights"], "races": races,
                   "races_kept_as_base": kept, "old_by_year": years, "horses_without_a_run": fresh, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    label = vl.close(ID, result, {f"{k}:{m}": [v["versus_base"][m]["delta"], *v["versus_base"][m]["ci95"]] for k, v in out.items() for m in R.METRICS},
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
    print(r["verdict"], label, r["races"], r["races_kept_as_base"], r["horses_without_a_run"])
    for k in ("old", "recent"):
        print(k, *(f"\n   {n} {P.brief(v)}" for n, v in r[k].items() if n != "by_half"))
    print(*(f"{y} {P.brief(v)}" for y, v in r["old_by_year"].items()), sep="\n")


if __name__ == "__main__":
    main()
