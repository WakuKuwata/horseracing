"""「全部の馬の過去走を一度に解く」やり方を、上がり・前半・騎手と調教師にも使うと、v48 の形より良くなるか(2026-12-24・開発)。

点数の作り方は ability_more.py(設定は 2009〜2011 年の各物差し自身だけで選んだ)。どの列もレースの中の平均を引く。
足し方は ability_measure と同じで、列が増えるだけ。係数はどの形も、採点する半期より前の 2021-01 以降の半期だけで、v44 の形の上に全部まとめて決め直す。

- base(相手):目盛り + 能力の点数 = v48 の形。
- late(案):base + 上がり
- front(案):base + 前半の位置 + 前半の速さ
- people(案):base + 騎手と調教師を切り離して解いた着差の合計
- all(案):base + 上の 4 列すべて
- late_own・front_own(対照):上がり・前半を、相手を見ずレース平均との差だけで解いた列に替えた形。all の対照 all_own は、3 列を *_own に替えた all

確率の順序が崩れるレースは、v44 の形の値のままにする(base も同じ)。採点は 2022-01〜2025-12。

合格の条件(案が 4 つなので、1 着の区間は 98.75% 相当に広げて見る。95% の幅の 1.2743 倍):
1. 1 着の差の、広げた上端が 0 未満。2 着以内・3 着以内の差の点推定が 0 以下。
2. 全体・芝・ダートのどれでも、3 つの指標の 95% 下端が 0 を超えない。
3. 1 着の差が、4 年のうち 3 年以上で 0 未満。
4. 登録版(v33)の上の 2024〜25 年でも、1 着の差が 0 未満。
5. late・front・all は、相手を見ない対照との 1 着の差の点推定も 0 未満。
合格した中で 1 着の差が一番小さい案を選ぶ。合格がなければ採らない。
参考に、着内だけが良い案も数字を残す(この手順では選ばない)。

注意:同じ 2022〜25 年は、能力の点数を選ぶのにも使った。ここは開発で、通っても別の期間での確かめが要る。

    live/.venv/bin/python -m scripts.stable_base2007.ability_more_measure freeze
    live/.venv/bin/python -m scripts.stable_base2007.ability_more_measure score --output artifacts/stable-base2007/ability-more/measure-v1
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
from . import entry_measure as E
from . import flow_measure as F
from . import place_stage as P
from . import run_split as S
from . import second_stage_registered as R
from . import skb_measure as SK
from . import weight_measure as WM
from .build import require

ROOT = vl.ROOT
HOME, PLAIN = AM.HOME, M.HOME / "plain.parquet"
PROTOCOL = ROOT / "docs/validation-ledger/ability-more-develop-2022-2025.json"
ID = "ability-solved-on-late-speed-early-position-and-people-2022-2025"
HALVES, LATE, WARM, WIDER = M.HALVES, M.LATE, M.WARM, 1.2743
FORMS = {
    "base": (), "late": ("late",), "front": ("early", "ten"), "people": ("people",), "all": ("late", "early", "ten", "people"),
    "late_own": ("late_own",), "front_own": ("early_own", "ten_own"), "all_own": ("late_own", "early_own", "ten_own", "people"),
}
CANDIDATES = ("late", "front", "people", "all")
CONTROL = {"late": "late_own", "front": "front_own", "all": "all_own"}
CODE = (*AC.CODE, "scripts/stable_base2007/ability_more.py", "scripts/stable_base2007/ability_more_measure.py")


def columns(rows, tables, names):
    """One centred column per name, the present ability first."""
    return np.column_stack([M.column(rows, tables[k]) for k in ("plain", *names)])


def shown(d, prefix, halves, old, tables, weights):
    """({"v44" and every form: n x 3}, {form: races left at v44's form}); each half with its own weights."""
    s0, h = old.reindex(R._key(d)).to_numpy(float), d.half.to_numpy(str)
    under = F.values(d, prefix, halves, {"base": SK.home("base")}, WM.text(d))["base"]
    v, kept = {a: np.full((len(d), 3), np.nan) for a in ("v44", *FORMS)}, {a: {"crossed": 0, "gave_the_form_back": 0} for a in FORMS}
    for a, names in FORMS.items():
        x = columns(d, tables, names)
        for k in halves:
            i = h == k
            v["v44"][i], v[a][i], n = AC.moved(d[i].reset_index(drop=True), under[i], s0[i], x[i], weights[a][k])
            kept[a] = {c: kept[a][c] + n[c] for c in n}
    require(all(np.isfinite(z).all() for z in v.values()), "MORE_VALUES")
    return v, kept


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "MORE_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-ability-more-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "selection",
        "question": "does solving late speed, early position and people over every run at once add to v48's form", "forms": {k: list(v) for k, v in FORMS.items()},
        "candidates": list(CANDIDATES), "controls": CONTROL, "settings": {a: json.loads((HOME / f"{a}.json").read_text()) for a in AM.MEASURES},
        "interval_wider": WIDER, "halves": list(HALVES), "form_and_rule": __doc__.split("\n\n    live/")[0],
        "files": {str(f.relative_to(ROOT)): file_sha(f) for f in (
            PLAIN, AM.RUNS, *(HOME / f"{a}.json" for a in AM.MEASURES), *(HOME / f"{a}.parquet" for a in AM.ARMS), AM.A.RP.FORM, AM.A.RP.CARD,
            *(E.scored(h) for h in (*WARM, *HALVES)))},
        "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection", "question": body["question"],
        "periods": [{"from": "2021-01-01", "until": "2026-01-01"}], "comparisons": len(CANDIDATES), "protocol": body["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": "artifacts/stable-base2007/ability-more/measure-v1", "approximate": False,
        "note": "seen period; development only. The ability below these forms was chosen on the same years"})
    return body["protocol_sha"]


def passes(own, late, years, control):
    v, w = own["versus_base"], lambda z: z["winner_nll"]
    delta, (low, high) = w(v)["delta"], w(v)["ci95"]
    require(low <= delta <= high, "MORE_INTERVAL")
    return bool(delta + (high - delta) * WIDER < 0 and all(v[m]["delta"] <= 0 for m in R.METRICS)
                and not any(own[k][m]["ci95"][0] > 0 for k in ("versus_base", "turf", "dirt") for m in R.METRICS)
                and sum(w(z)["delta"] < 0 for z in years.values()) >= 3 and w(late["versus_base"])["delta"] < 0
                and (control is None or w(control)["delta"] < 0))


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "MORE_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    q = data.loc[data.half.isin((*WARM, *HALVES))].reset_index(drop=True)
    old = S.keyed([pd.read_parquet(E.scored(h)) for h in (*WARM, *HALVES)])
    form = S.values(q, "", (*WARM, *HALVES), {"base": old})[0]["base"]
    tables = {"plain": pd.read_parquet(PLAIN), **{a: pd.read_parquet(HOME / f"{a}.parquet") for a in AM.ARMS}}
    half = q.half.to_numpy(str)
    weights = {}
    for a, names in FORMS.items():
        x = columns(q, tables, names)
        weights[a] = {h: M.learned(q[half < h].reset_index(drop=True), form[half < h], x[half < h]) for h in HALVES}
    r = R.tape()[0]
    r = r.loc[r.track.ne("obstacle") & r.half.isin(LATE)].reset_index(drop=True)
    out, kept, years, versus = {}, {}, {}, {}
    for name, d, prefix, halves in (("foundation_2022_2025", data.loc[data.half.isin(HALVES)].reset_index(drop=True), "", HALVES), ("registered_2024_2025", r, "new_", LATE)):
        v, kept[name] = shown(d, prefix, halves, old, tables, weights)
        out[name] = F.compared(d, v, ("base", *(a for a in FORMS if a != "base")))
        if not years:
            year = d.half.str[:4].to_numpy()
            years = {a: {y: P.compare(d.loc[year == y].reset_index(drop=True), v["base"][year == y], v[a][year == y])[0] for y in sorted(set(year))} for a in CANDIDATES}
            versus = {a: P.compare(d, v[c], v[a])[0] for a, c in CONTROL.items()}
            over_v44 = {a: P.compare(d, v["v44"], v[a])[0] for a in ("base", *CANDIDATES)}
    own, late = out["foundation_2022_2025"], out["registered_2024_2025"]
    good = [a for a in CANDIDATES if passes(own[a], late[a], years[a], versus.get(a))]
    chosen = min(good, key=lambda a: own[a]["versus_base"]["winner_nll"]["delta"]) if good else None
    report = seal({"schema": "stable-base2007-ability-more-measure-v1", "protocol_sha": p["protocol_sha"], "passed": good, "chosen": chosen, "verdict": "CONTINUE" if good else "CLOSED",
                   "races": int(data.race_id[data.half.isin(HALVES)].nunique()), "races_kept": kept, "by_year": years, "versus_controls": versus, "versus_v44": over_v44,
                   "weights": {a: {h: [np.round(z, 5).tolist() for z in w] for h, w in v.items()} for a, v in weights.items()}, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.close(ID, "OTHER", {f"{a}:{m}": [v["delta"], *v["ci95"]] for a in CANDIDATES for m, v in own[a]["versus_base"].items()},
             f"goes on: {chosen}" if chosen else "closed in development")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(freeze())
        return
    r = score(a.output)
    print(r["verdict"], r["chosen"], r["passed"], r["races"], r["races_kept"])
    for name in ("foundation_2022_2025", "registered_2024_2025"):
        for arm, v in r[name].items():
            print(name, arm, *(f"\n   {k} {P.brief(z)}" for k, z in v.items() if k != "by_half"))
    for arm in FORMS:
        print(arm, r["weights"][arm][HALVES[-1]])
    for arm in CANDIDATES:
        print(arm, *(f"\n  {y} {P.brief(v)}" for y, v in r["by_year"][arm].items()))
    print(*(f"versus control {a} {P.brief(v)}" for a, v in r["versus_controls"].items()), *(f"versus v44 {a} {P.brief(v)}" for a, v in r["versus_v44"].items()), sep="\n")


if __name__ == "__main__":
    main()
