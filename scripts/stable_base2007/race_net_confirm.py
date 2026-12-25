"""小さなニューラルネット(race_net)の点数を v54 の形に足すと良くなるか(2026-12-24・確認・1 回だけ)。当日のオッズは読まない。

候補は開発(race_net_measure)の net:v54 の形 = 目盛り + 能力の点数 + people + 旧 6 モデル平均 に、ネットの点数(種 3 本の平均)を 1 列足す。
係数は 2022〜25 年の v44 の形で 1 組だけ決め、どちらの期間にもそのまま使う。ネットは年ごとに、その年より前(2007 年から)だけで学ぶ。

- 相手:v54 の形(old_mix_confirm の mix)。副の相手:v54 の形 + 補正の値 f(同じく f_mix)。
- 走った馬が 1 頭もいないレース、旧モデルの予測がそろわないレース、確率の順序が崩れるレースは、相手の値のまま。

2 つの期間:
- old = 2012〜2018 年・v42 の形の上。
- recent = 2026-01〜2026-08-23・登録版(v33)の上・v44 の形(旧モデルの予測がある日まで)。

IMPROVES の条件(全部):
1. old で、3 つの指標とも差の 95% 上端が 0 未満。
2. old と recent の全体・芝・ダートのどれでも、3 つの指標の 95% 下端が 0 を超えない。
3. old の 7 年のうち 5 年以上で、1 着も 3 着以内も 0 未満。
4. recent の 1 着と 3 着以内の 95% 上端が 0 未満。
5. f の上でも、old の 1 着と 3 着以内の 95% 上端が 0 未満、recent の 1 着と 3 着以内の点推定が 0 未満。
そうでなければ NOT_CONFIRMED。

注意:2 つの期間は、どちらも前の候補の確認に使った(札は SEEN+MARGINAL)。この 2 つの期間でのネットの成績は、固定の前には見ていない。

    live/.venv/bin/python -m scripts.stable_base2007.race_net_confirm build
    live/.venv/bin/python -m scripts.stable_base2007.race_net_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.race_net_confirm score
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
from . import miss_place_measure as MP
from . import old_mix_confirm as OC
from . import old_mix_measure as X
from . import place_stage as P
from . import race_net as N
from . import race_net_measure as NM
from . import run_split as S
from . import second_stage_registered as R
from . import sire_measure as Q
from .build import require

ROOT, HEADS = vl.ROOT, OC.HEADS
YEARS, END = OC.YEARS, OC.END
TABLES = {"old": N.HOME / "net-2012-2018.parquet", "recent": N.HOME / "net-2026.parquet"}
PROTOCOL = ROOT / "docs/validation-ledger/race-net-confirm-2012-2018-2026.json"
ID = "race-net-on-v54-form-2012-2018-and-2026"
OUTPUT = "artifacts/stable-base2007/race-net/confirm-v1"
CODE = tuple(dict.fromkeys((*NM.CODE, *OC.CODE, "scripts/stable_base2007/race_net_confirm.py")))
OVER = {"net": "mix", "f_net": "f_mix"}  # form: the form under it


# ---------------------------------------------------------------- the column of both periods
def build():
    require(not any(t.exists() for t in TABLES.values()), "NET_CONFIRM_EXISTS")
    out = {}
    for k, years in (("old", YEARS), ("recent", (2026,))):
        used, t = NM.together(years)
        t.to_parquet(TABLES[k], index=False)
        TABLES[k].with_suffix(".json").write_text(json.dumps(used | {"rows": len(t)}, indent=1))
        out[k] = [len(t), int(t.race_id.nunique())]
    return out


# ---------------------------------------------------------------- the forms
def designs(q, mix_table, net_table):
    below, known = OC.designs(q, mix_table)
    net = NM.column(q, net_table)
    return below | {a: np.column_stack([below[b], net]) for a, b in OVER.items()}, known


def weights():
    data, _ = P.frame()
    q = data.loc[data.half.isin(M.HALVES)].reset_index(drop=True)
    form = S.values(q, "", M.HALVES, {"base": S.keyed([pd.read_parquet(E.scored(h)) for h in M.HALVES])})[0]["base"]
    x, known = designs(q, pd.read_parquet(X.TABLE), pd.read_parquet(NM.TABLE))
    return {a: [z.tolist() for z in M.learned(q[known].reset_index(drop=True), form[known], x[a][known])] for a in OVER}


def values(q, under, s, on, mix_table, net_table, below, mix_weights, w):
    """({"now", "base", "one", "mix", "f_mix", "net", "f_net"}, counts); all but the last two as in old_mix_confirm."""
    x, known = designs(q, mix_table, net_table)
    v, kept = OC.values(q, under, s, on, mix_table, below, mix_weights)
    for a, b in OVER.items():
        new, back = MP.added(q, under, s, v["now"], x[a], [np.asarray(z) for z in w[a]])
        v[a], crossed = Q.shown(q, v[b], np.where((back | ~on | ~known)[:, None], v[b], new))
        kept[a] = {"crossed": crossed, "gave_the_form_back": int(q.race_id[back].nunique())}
    return v, kept


# ---------------------------------------------------------------- the rule
def verdict(old, years, recent, old_f, recent_f):
    two, high = ("winner_nll", "top3_bce"), lambda v, m: v[m]["ci95"][1]
    met = {
        "old_all_three": all(high(old["versus_base"], m) < 0 for m in R.METRICS),
        "no_harm": not any(v[k][m]["ci95"][0] > 0 for v in (old, recent) for k in ("versus_base", "turf", "dirt") for m in R.METRICS),
        "five_of_seven": all(sum(v[m]["delta"] < 0 for v in years.values()) >= 5 for m in two),
        "recent": all(high(recent["versus_base"], m) < 0 for m in two),
        "over_f": all(high(old_f, m) < 0 and recent_f[m]["delta"] < 0 for m in two),
    }
    return ("IMPROVES" if all(met.values()) else "NOT_CONFIRMED"), met


def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not (ROOT / OUTPUT).exists(), "NET_CONFIRM_FROZEN")
    develop, below = F.protocol(NM.PROTOCOL), F.protocol(OC.PROTOCOL)
    result = json.loads((ROOT / NM.OUTPUT / "report.json").read_text())
    require((result["verdict"], result["protocol_sha"]) == ("CONTINUE", develop["protocol_sha"]), "NET_DEVELOPMENT")
    p = seal({
        "schema": "stable-base2007-race-net-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "confirmation",
        "question": "does the small neural net improve the three probabilities of v54's form", "weights": weights(), "weights_mix": below["weights"], "weights_below": below["weights_below"],
        "old": [YEARS[0], YEARS[-1]], "recent": ["2026-01-01", END], "form_and_rule": __doc__.split("\n\n    live/")[0], "tape": R.tape()[1], "comparisons": 1,
        "shape": N.SHAPE, "learn": N.LEARN, "seeds": N.SEEDS, "columns": {k: json.loads(t.with_suffix(".json").read_text()) for k, t in TABLES.items()},
        "files": {**below["files"], **develop["files"], **{str(f.relative_to(ROOT)): file_sha(f) for f in TABLES.values()}}, "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": p["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation", "question": p["question"],
        "periods": [{"from": "2012-01-01", "until": "2019-01-01"}, {"from": "2026-01-01", "until": "2026-08-24"}], "comparisons": 1, "protocol": p["protocol_sha"],
        "frozen_before_scoring": True, "result": None, "decision": None, "source": OUTPUT, "approximate": False,
        "note": "both periods were used by earlier candidates; the net had not been scored on either before the freeze"})
    return p["protocol_sha"], p["weights"]


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists() and R.tape()[1] == p["tape"], "NET_CONFIRM_OUTPUT")
    runs, out, over_f, kept, races, keep, years = AM.runs(), {}, {}, {}, {}, [], {}
    for name in ("old", "recent"):
        q, under, s = OC.period(name)
        v, kept[name] = values(q, under, s, PC.seen(q, runs), pd.read_parquet(OC.TABLES[name]), pd.read_parquet(TABLES[name]), p["weights_below"], p["weights_mix"], p["weights"])
        races[name], whole = int(q.race_id.nunique()), lambda a, b: P.compare(q, v[a], v[b])[0]  # noqa: B023
        out[name] = F.compared(q, {"base": v["mix"], "net": v["net"]}, ("base", "net"))["net"] | {
            "versus_v44_or_v42": whole("now", "net"), "versus_v50": whole("base", "net"), "with_f_versus_v44_or_v42": whole("now", "f_net")}
        over_f[name] = whole("f_mix", "f_net")
        keep.append(q[["race_date", *PC.KEY, "track", *HEADS]].assign(period=name, **{f"{a}_{h}": z[:, i] for a, z in v.items() for i, h in enumerate(HEADS)}))
        if name == "old":
            year = q.half.str[:4].to_numpy()
            years = {y: P.compare(q.loc[year == y].reset_index(drop=True), v["mix"][year == y], v["net"][year == y])[0] for y in sorted(set(year))}
    result, met = verdict(out["old"], years, out["recent"], over_f["old"], over_f["recent"])
    report = seal({"schema": "stable-base2007-race-net-confirm-report-v1", "protocol_sha": p["protocol_sha"], "verdict": result, "met": met, "weights": p["weights"],
                   "weights_mix": p["weights_mix"], "weights_below": p["weights_below"], "races": races, "races_kept": kept, "old_by_year": years, "over_f": over_f, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    pd.concat(keep, ignore_index=True).to_parquet(output / "values.parquet", index=False)
    label = vl.close(ID, result, {f"{k}:{m}": [v["versus_base"][m]["delta"], *v["versus_base"][m]["ci95"]] for k, v in out.items() for m in R.METRICS},
                     "goes on to a production design" if result == "IMPROVES" else "closed")
    return report, label


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    sub.add_parser("freeze")
    sub.add_parser("score").add_argument("--output", default=OUTPUT)
    a = p.parse_args(argv)
    if a.command != "score":
        print(build() if a.command == "build" else freeze())
        return
    r, label = score(a.output)
    print(r["verdict"], label, r["met"], r["races"], r["races_kept"])
    for k in ("old", "recent"):
        print(k, *(f"\n   {n} {P.brief(v)}" for n, v in r[k].items() if n != "by_half"), "\n   over f", P.brief(r["over_f"][k]))
    print(*(f"{y} {P.brief(v)}" for y, v in r["old_by_year"].items()), sep="\n")


if __name__ == "__main__":
    main()
