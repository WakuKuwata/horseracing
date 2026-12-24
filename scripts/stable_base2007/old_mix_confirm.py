"""作りの違う、オッズを使わない予測(旧 6 モデル平均)を v50 の形に混ぜると良くなるか(2026-12-24・確認・1 回だけ)。

候補は開発(old_mix_measure)で選んだ one:v50 の形 = 目盛り + 能力の点数 + people に、旧モデルの 1 着確率の平均の log を 1 列足す。
係数は 2022〜25 年の v44 の形で 1 組だけ決め、どちらの期間にもそのまま使う。

- 相手:v50 の形(miss_place_confirm の base)。副の相手:v50 の形 + 補正の値 f(同じく one)。
- 案:それぞれに旧モデルの列を足した形。走った馬が 1 頭もいないレース、旧モデルの予測がそろわないレース、確率の順序が崩れるレースは、相手の値のまま。

2 つの期間:
- old = 2012〜2018 年・v42 の形の上。旧モデルは年ごとにそれより前だけで学び直した(old_mix_fit)。馬場と天候は、その場のその日の最初のレースの値(朝に分かるものに近い)。
- recent = 2026-01〜2026-08-23・登録版(v33)の上・v44 の形。旧モデルは研究 130 の保存済みの予測(2025 年までで学習・結果の表の馬場と天候)。8-24 以降は予測がないので見ない。

IMPROVES の条件(全部):
1. old で、3 つの指標とも差の 95% 上端が 0 未満。
2. old と recent の全体・芝・ダートのどれでも、3 つの指標の 95% 下端が 0 を超えない。
3. old の 7 年のうち 5 年以上で、1 着も 3 着以内も 0 未満。
4. recent の 1 着と 3 着以内の点推定が 0 未満。
5. f の上でも、old の 1 着と 3 着以内の 95% 上端が 0 未満、recent の 1 着と 3 着以内の点推定が 0 未満。
そうでなければ NOT_CONFIRMED。

注意:2 つの期間は、どちらも前の候補の確認に使った(札は SEEN+MARGINAL)。旧モデルの作り(列と設定)は 2008〜2026 年の成績を見て決められていて、2026 年は旧モデルの検証でも見た。
v50 の形にこの列を足した数字は、この 2 つの期間ではまだ見ていない。

    live/.venv/bin/python -m scripts.stable_base2007.old_mix_confirm build
    live/.venv/bin/python -m scripts.stable_base2007.old_mix_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.old_mix_confirm score
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pickle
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
from . import miss_place_confirm as MC
from . import miss_place_measure as MP
from . import old_mix_measure as X
from . import place_stage as P
from . import run_split as S
from . import second_stage_registered as R
from . import sire_measure as Q
from . import winner_confirm as W
from .build import require

ROOT = vl.ROOT
FITS = X.HOME / "fits"
YEARS, END = tuple(range(2012, 2019)), "2026-08-23"
TABLES = {"old": X.HOME / "mix-2012-2018.parquet", "recent": X.HOME / "mix-2026.parquet"}
PROTOCOL = ROOT / "docs/validation-ledger/old-mix-confirm-2012-2018-2026.json"
ID = "old-six-model-mean-on-v50-form-2012-2018-and-2026"
OUTPUT = "artifacts/stable-base2007/old-mix/confirm-v1"
CODE = tuple(dict.fromkeys((*X.CODE, *MC.CODE, "scripts/stable_base2007/old_mix_fit.py", "scripts/stable_base2007/old_mix_confirm.py")))
OVER = {"mix": "base", "f_mix": "one"}  # form: the form under it
HEADS = MC.HEADS


# ---------------------------------------------------------------- the column of both periods
def refitted(year, code):
    members = []
    for m in X.MEMBERS:
        c = pickle.loads((FITS / f"{m}-{year}.pkl").read_bytes())
        require((c["member"], c["year"], c["code_sha"]) == (m, year, code) and c["learned_through"] < f"{year}-01-01", "MIX_FIT")
        members.append({r: {h: (w,) for h, w in v.items()} for r, v in c["predictions"]["morning"].items()})
    return X.mean_of(members)


def build():
    require(not any(t.exists() for t in TABLES.values()), "MIX_CONFIRM_EXISTS")
    code, same = file_sha(ROOT / "scripts/stable_base2007/old_mix_fit.py"), json.loads((FITS / "same.json").read_text())
    require(same["largest_difference"] == 0 and same["year"] == 2020 and same["code_sha"] == code, "MIX_FIT_NOT_THE_SAME")
    old = pd.concat([refitted(y, code) for y in YEARS], ignore_index=True)
    members = []
    for m in X.MEMBERS:
        f = X.CACHE / "cache" / f"{m}-2026.pkl"
        require(file_sha(f) == json.loads((X.CACHE / "receipts" / f"{m}-2026.json").read_text())["cache_sha256"], "MIX_CACHE")
        c = pickle.loads(f.read_bytes())
        require(c["oof_info"]["oof_pred_through"] < "2026-01-01", "MIX_LEARNED_LATER")
        members.append(c["predictions"]["preweight"])
    out = {"old": old, "recent": X.mean_of(members)}
    for k, t in out.items():
        t.to_parquet(TABLES[k], index=False)
    return {k: [len(t), int(t.race_id.nunique())] for k, t in out.items()}


# ---------------------------------------------------------------- the forms
def designs(q, table):
    """({form: columns}, whether the old models know the whole race)."""
    mix, known = X.column(q, table)
    below = MC.designs(q)
    return below | {"mix": np.column_stack([below["base"], mix]), "f_mix": np.column_stack([below["one"], mix])}, known


def weights():
    data, _ = P.frame()
    q = data.loc[data.half.isin(M.HALVES)].reset_index(drop=True)
    form = S.values(q, "", M.HALVES, {"base": S.keyed([pd.read_parquet(E.scored(h)) for h in M.HALVES])})[0]["base"]
    x, known = designs(q, pd.read_parquet(X.TABLE))
    return {a: [z.tolist() for z in M.learned(q[known].reset_index(drop=True), form[known], x[a][known])] for a in OVER}


def values(q, under, s, on, table, below, w):
    """({"now", "base", "one", "mix", "f_mix"}, counts); base and one are the forms of miss_place_confirm."""
    x, known = designs(q, table)
    v, _ = MC.values(q, under, s, on, x, below)
    kept = {"without_a_run": int(q.race_id[~on].nunique()), "mix_unknown": int(q.race_id[~known].nunique())}
    for a, b in OVER.items():
        new, back = MP.added(q, under, s, v["now"], x[a], [np.asarray(z) for z in w[a]])
        v[a], crossed = Q.shown(q, v[b], np.where((back | ~on | ~known)[:, None], v[b], new))
        kept[a] = {"crossed": crossed, "gave_the_form_back": int(q.race_id[back].nunique())}
    return v, kept


def period(name):
    q, under, s, _ = {"old": W.old_rows, "recent": W.recent_rows}[name]()
    use = np.ones(len(q), bool) if name == "old" else q.race_date.astype(str).str[:10].le(END).to_numpy()
    return q[use].reset_index(drop=True), under[use], s[use]


# ---------------------------------------------------------------- the rule
def verdict(old, years, recent, old_f, recent_f):
    two, high = ("winner_nll", "top3_bce"), lambda v, m: v[m]["ci95"][1]
    met = {
        "old_all_three": all(high(old["versus_base"], m) < 0 for m in R.METRICS),
        "no_harm": not any(v[k][m]["ci95"][0] > 0 for v in (old, recent) for k in ("versus_base", "turf", "dirt") for m in R.METRICS),
        "five_of_seven": all(sum(v[m]["delta"] < 0 for v in years.values()) >= 5 for m in two),
        "recent": all(recent["versus_base"][m]["delta"] < 0 for m in two),
        "over_f": all(high(old_f, m) < 0 and recent_f[m]["delta"] < 0 for m in two),
    }
    return ("IMPROVES" if all(met.values()) else "NOT_CONFIRMED"), met


def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not (ROOT / OUTPUT).exists(), "MIX_CONFIRM_FROZEN")
    develop, below = F.protocol(X.PROTOCOL), F.protocol(MC.PROTOCOL)
    result = json.loads((ROOT / X.OUTPUT / "report.json").read_text())
    require((result["verdict"], result["chosen"], result["protocol_sha"]) == ("CONTINUE", "one", develop["protocol_sha"]), "MIX_DEVELOPMENT")
    p = seal({
        "schema": "stable-base2007-old-mix-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "confirmation",
        "question": "does the mean of the six old models improve the three probabilities of v50's form", "weights": weights(), "weights_below": below["weights"],
        "old": [YEARS[0], YEARS[-1]], "recent": ["2026-01-01", END], "form_and_rule": __doc__.split("\n\n    live/")[0], "tape": R.tape()[1], "comparisons": 1,
        "same_as_research_130": json.loads((FITS / "same.json").read_text()),
        "files": {**below["files"], **develop["files"], **{str(f.relative_to(ROOT)): file_sha(f) for f in TABLES.values()}}, "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": p["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation", "question": p["question"],
        "periods": [{"from": "2012-01-01", "until": "2019-01-01"}, {"from": "2026-01-01", "until": "2026-08-24"}], "comparisons": 1, "protocol": p["protocol_sha"],
        "frozen_before_scoring": True, "result": None, "decision": None, "source": OUTPUT, "approximate": False,
        "note": "both periods were used by earlier candidates; the recipe of the old models was chosen on 2008-2026. The column on v50's form is new here"})
    return p["protocol_sha"], p["weights"]


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists() and R.tape()[1] == p["tape"], "MIX_CONFIRM_OUTPUT")
    runs, out, over_f, kept, races, keep, years = AM.runs(), {}, {}, {}, {}, [], {}
    for name in ("old", "recent"):
        q, under, s = period(name)
        v, kept[name] = values(q, under, s, PC.seen(q, runs), pd.read_parquet(TABLES[name]), p["weights_below"], p["weights"])
        races[name], whole = int(q.race_id.nunique()), lambda a, b: P.compare(q, v[a], v[b])[0]  # noqa: B023
        out[name] = F.compared(q, {"base": v["base"], "mix": v["mix"]}, ("base", "mix"))["mix"] | {"versus_v44_or_v42": whole("now", "mix"), "with_f_versus_v44_or_v42": whole("now", "f_mix")}
        over_f[name] = whole("one", "f_mix")
        keep.append(q[["race_date", *PC.KEY, "track", *HEADS]].assign(period=name, **{f"{a}_{h}": z[:, i] for a, z in v.items() for i, h in enumerate(HEADS)}))
        if name == "old":
            year = q.half.str[:4].to_numpy()
            years = {y: P.compare(q.loc[year == y].reset_index(drop=True), v["base"][year == y], v["mix"][year == y])[0] for y in sorted(set(year))}
    result, met = verdict(out["old"], years, out["recent"], over_f["old"], over_f["recent"])
    report = seal({"schema": "stable-base2007-old-mix-confirm-report-v1", "protocol_sha": p["protocol_sha"], "verdict": result, "met": met, "weights": p["weights"], "weights_below": p["weights_below"],
                   "races": races, "races_kept": kept, "old_by_year": years, "over_f": over_f, **out}, "report_sha")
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
