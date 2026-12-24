"""騎手と調教師を切り離して解いた着差(people)を、v48 の形に足すと良くなるか(2026-12-24・確認・1 回だけ・**例外**)。

例外の中身:people は開発(ability_more_measure)で、固定した 5 条件のうち 1 つ(案 4 つ分に広げた 1 着の区間の上端 +0.00003)を外し、判定は不合格だった。
利用者の決定(2026-12-24「例外として確認に進める」)で、この 1 案だけを確かめる。その分、下の条件 1 では 1 着の区間を開発と同じ幅(1.2743 倍)に広げて見る。

- 相手:v48 の形 = 今の値 + 目盛り + 能力の点数(重みは ability_confirm のまま)。
- 案  :今の値 + 目盛り + 能力の点数 + people。重みは 2022〜25 年の v44 の形で 1 組だけ決め、どちらの期間にもそのまま使う。
- どちらも、期間内に走った馬が 1 頭もいないレースは今の値のまま(v48 の本番の扱い)。確率の順序が崩れるレースも今の値のまま。

2 つの期間(ability_confirm と同じ):old = 2012〜2018 年・今の値は v42 の形。recent = 2026-01〜2026-11-01・登録版の上・今の値は v44 の形。

次をすべて満たせば IMPROVES、そうでなければ NOT_CONFIRMED:
1. old で、3 つの指標の差の 95% 上端がどれも 0 未満。1 着は 1.2743 倍に広げた上端も 0 未満。
2. old で、芝・ダートのどちらでも 3 つの指標の 95% 下端が 0 を超えず、1 着は 7 年のうち 5 年以上で点推定が 0 未満。
3. recent で、1 着と 3 着以内の差の点推定が 0 未満。全体・芝・ダートのどれでも 3 つの指標の 95% 下端が 0 を超えない。
4. old で、補正の値 f を足した形(準備済みの v46 と同じ重み)どうしで比べても、1 着の差の 95% 上端が 0 未満。

注意:2 つの期間は、どちらも前の候補の確認に使った(札は SEEN+MARGINAL)。

    live/.venv/bin/python -m scripts.stable_base2007.ability_people_confirm build --from 2011-12-01 --until 2014-07-01
    live/.venv/bin/python -m scripts.stable_base2007.ability_people_confirm join
    live/.venv/bin/python -m scripts.stable_base2007.ability_people_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.ability_people_confirm score --output artifacts/stable-base2007/ability-more/people-confirm-v1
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

from . import ability_confirm as AC
from . import ability_measure as M
from . import ability_more as AM
from . import ability_more_measure as MO
from . import entry_measure as E
from . import flow_measure as F
from . import market_miss_confirm as MM
from . import place_stage as P
from . import run_split as S
from . import second_stage_registered as R
from . import winner_confirm as W
from .build import require

ROOT = vl.ROOT
TABLE, PLAIN = MO.HOME / "people-2012.parquet", AC.TABLE
PROTOCOL = ROOT / "docs/validation-ledger/ability-people-confirm-2012-2018-2026.json"
ID = "ability-with-jockey-and-trainer-solved-apart-2012-2018-and-2026"
CODE = (*MO.CODE, "scripts/stable_base2007/ability_people_confirm.py")
KEY = ["race_id", "horse_id"]


def build(first, until):
    """The same score as ability_more's `people`, for the days in [first, until)."""
    r, setting = AM.runs(), json.loads((MO.HOME / "people.json").read_text())["chosen"]
    s = AM.scores(r, "people", setting, r.day[r.race_date.ge(first) & r.race_date.lt(until)])
    k = np.isfinite(s)
    r.loc[k, ["race_date", *KEY]].assign(ability=s[k]).to_parquet(MO.HOME / f"people-part-{first}.parquet", index=False)
    return int(k.sum())


def join():
    parts = pd.concat([pd.read_parquet(f) for f in sorted(MO.HOME.glob("people-part-*.parquet"))], ignore_index=True)
    require(not TABLE.exists() and not parts.duplicated(KEY).any(), "PEOPLE_PARTS")
    both = parts.merge(pd.read_parquet(MO.HOME / "people.parquet"), on=KEY)
    gap = float((both.ability_x - both.ability_y).abs().max())
    require(len(both) > 200_000 and gap < 1e-3, f"PEOPLE_PARTS_DIFFER {gap}")
    parts.to_parquet(TABLE, index=False)
    return len(parts), gap


def weights():
    """(win, place) of scale, present ability and people from v44's form of 2022-2025."""
    data, _ = P.frame()
    q = data.loc[data.half.isin(M.HALVES)].reset_index(drop=True)
    base = S.values(q, "", M.HALVES, {"base": S.keyed([pd.read_parquet(E.scored(h)) for h in M.HALVES])})[0]["base"]
    return [z.tolist() for z in M.learned(q, base, columns(q))]


def columns(q):
    return np.column_stack([M.column(q, pd.read_parquet(f)) for f in (PLAIN, TABLE)])


def seen(q, runs):
    """Whether any horse of the row's race has a run in the days that are read."""
    day = pd.Series(M.A.days(q.race_date))
    r = runs.loc[runs.gap.notna(), ["horse_id", "day"]].assign(last=lambda t: t.day).sort_values("day")
    d = pd.DataFrame({"horse_id": q.horse_id.astype(str), "until": day - M.A.LAG, "at": range(len(q))}).sort_values("until")
    last = pd.merge_asof(d, r, left_on="until", right_on="day", by="horse_id").set_index("at")["last"].sort_index().to_numpy()
    return pd.Series(last > day.to_numpy() - M.A.LAG - M.A.SPAN).groupby(q.race_id.to_numpy()).transform("any").to_numpy()


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "PEOPLE_CONFIRM_EXISTS")
    before, develop = F.protocol(AC.PROTOCOL), F.protocol(MO.PROTOCOL)
    result = json.loads((MO.HOME / "measure-v1/report.json").read_text())
    require(result["verdict"] == "CLOSED" and result["protocol_sha"] == develop["protocol_sha"], "PEOPLE_DEVELOPMENT")
    p = seal({
        "schema": "stable-base2007-ability-people-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "confirmation",
        "question": "does the ability with the jockey and the trainer solved apart improve the three probabilities over v48's form",
        "exception": "the candidate missed one of the five conditions of its development by 0.00003; confirmed on the user's decision of 2026-12-24",
        "weights": {"people": weights(), "base": before["weights"]["ability"]}, "miss_weights": before["miss_weights"], "interval_wider": MO.WIDER,
        "setting": develop["settings"]["people"], "old": list(W.OLD), "recent": list(W.RECENT), "form_and_rule": __doc__.split("\n\n    live/")[0],
        "tape": R.tape()[1], "comparisons": 1, "files": {**before["files"], **develop["files"], str(TABLE.relative_to(ROOT)): file_sha(TABLE)},
        "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": p["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation", "question": p["question"],
        "periods": [{"from": "2012-01-01", "until": "2019-01-01"}, {"from": "2026-01-01", "until": "2026-11-02"}], "comparisons": 1, "protocol": p["protocol_sha"],
        "frozen_before_scoring": True, "result": None, "decision": None, "source": "artifacts/stable-base2007/ability-more/people-confirm-v1", "approximate": False,
        "note": "EXCEPTION: it missed one development condition by 0.00003 and is confirmed on the user's decision; both periods were used by earlier candidates"})
    return p["protocol_sha"], p["weights"]["people"]


def verdict(old, years, recent, miss):
    low, high = lambda v, m: v[m]["ci95"][0], lambda v, m: v[m]["ci95"][1]  # noqa: E731
    parts, w = ("versus_base", "turf", "dirt"), "winner_nll"
    d = old["versus_base"][w]["delta"]
    good = (all(high(old["versus_base"], m) < 0 for m in R.METRICS) and d + (high(old["versus_base"], w) - d) * MO.WIDER < 0
            and not any(low(o[k], m) > 0 for o in (old, recent) for k in parts for m in R.METRICS)
            and sum(v[w]["delta"] < 0 for v in years.values()) >= 5 and all(recent["versus_base"][m]["delta"] < 0 for m in (w, "top3_bce")) and high(miss, w) < 0)
    return "IMPROVES" if good else "NOT_CONFIRMED"


def forms(q, form, s, w, runs):
    """(v44's or v42's value, v48's form, with people, counts)."""
    x, on = columns(q), seen(q, runs)
    now, base, kept = AC.moved(q, form, s, x[:, 0], w["base"])
    _, new, more = AC.moved(q, form, s, x, w["people"])
    held = {"without_a_run": int(q.race_id[~on].nunique()), "base": kept, "people": more}
    return now, np.where(on[:, None], base, now), np.where(on[:, None], new, now), held


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists() and R.tape()[1] == p["tape"], "PEOPLE_CONFIRM_OUTPUT")
    runs, out, kept, races = AM.runs(), {}, {}, {}
    for period, rows in (("old", W.old_rows), ("recent", W.recent_rows)):
        q, form, s, _ = rows()
        now, base, new, kept[period] = forms(q, form, s, p["weights"], runs)
        out[period], races[period] = F.compared(q, {"base": base, "people": new}, ("base", "people"))["people"], int(q.race_id.nunique())
        f = MM.miss(q)
        over = P.compare(q, MM.moved(q, base, f, p["miss_weights"])[0], MM.moved(q, new, f, p["miss_weights"])[0])[0]
        out[period] |= {"over_the_miss_score": over, "versus_v44_or_v42": P.compare(q, now, new)[0], "v48_versus_v44_or_v42": P.compare(q, now, base)[0]}
        if period == "old":
            year = q.half.str[:4].to_numpy()
            years = {y: P.compare(q.loc[year == y].reset_index(drop=True), base[year == y], new[year == y])[0] for y in sorted(set(year))}
    result = verdict(out["old"], years, out["recent"], out["old"]["over_the_miss_score"])
    report = seal({"schema": "stable-base2007-ability-people-confirm-report-v1", "protocol_sha": p["protocol_sha"], "verdict": result, "exception": p["exception"],
                   "weights": p["weights"], "races": races, "races_kept": kept, "old_by_year": years, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    label = vl.close(ID, result, {f"{k}:{m}": [v["versus_base"][m]["delta"], *v["versus_base"][m]["ci95"]] for k, v in out.items() for m in R.METRICS},
                     "goes on to a production design" if result == "IMPROVES" else "closed")
    return report, label


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--from", dest="first", required=True)
    b.add_argument("--until", required=True)
    sub.add_parser("join")
    sub.add_parser("freeze")
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "build":
        print(a.first, build(a.first, a.until))
    elif a.command == "join":
        print(*join())
    elif a.command == "freeze":
        print(*freeze())
    else:
        r, label = score(a.output)
        print(r["verdict"], label, r["races"], r["races_kept"])
        for k in ("old", "recent"):
            print(k, *(f"\n   {n} {P.brief(v)}" for n, v in r[k].items() if n != "by_half"))
        print(*(f"{y} {P.brief(v)}" for y, v in r["old_by_year"].items()), sep="\n")


if __name__ == "__main__":
    main()
