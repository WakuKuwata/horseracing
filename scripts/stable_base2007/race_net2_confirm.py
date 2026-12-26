"""2 本目のネット(race_net2)の点数を v56 の形に足すと良くなるか(2026-12-25・確認・1 回だけ)。当日のオッズは読まない。

候補は開発(race_net2_measure)の net2:v56 の形 = v54 の列 + 1 本目のネット に、2 本目のネットの点数(種 3 本の平均)を 1 列足す。
係数は 2022〜25 年の v44 の形で 1 組だけ決め、どちらの期間にもそのまま使う。ネットは年ごとに、その年より前(2007 年から)だけで学ぶ。

- 相手:v56 の形(race_net_confirm の net)。副の相手:v56 の形 + 補正の値 f(同じく f_net)。
- 1 本目を 2 本目で置き換えた形(swap)は、報告だけで合否には使わない。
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

注意:2 つの期間は、どちらも前の候補の確認に使った(札は SEEN+MARGINAL)。この 2 つの期間での 2 本目の成績は、固定の前には見ていない。

    live/.venv/bin/python -m scripts.stable_base2007.race_net2_confirm build
    live/.venv/bin/python -m scripts.stable_base2007.race_net2_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.race_net2_confirm score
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

from . import race_net2 as N2
from . import race_net2_measure as W
from . import race_net_confirm as C
from .build import require

ROOT, HEADS = vl.ROOT, C.HEADS
E, F, M, MP, OC, P, Q, R, S = C.E, C.F, C.M, C.MP, C.OC, C.P, C.Q, C.R, C.S
TABLES = {"old": N2.HOME / "net2-2012-2018.parquet", "recent": N2.HOME / "net2-2026.parquet"}
PROTOCOL = ROOT / "docs/validation-ledger/race-net2-confirm-2012-2018-2026.json"
ID = "race-net2-on-v56-form-2012-2018-and-2026"
OUTPUT = "artifacts/stable-base2007/race-net2/confirm-v1"
CODE = tuple(dict.fromkeys((*W.CODE, *C.CODE, "scripts/stable_base2007/race_net2_confirm.py")))
OVER, SWAP = W.OVER, W.SWAP


def build():
    require(not any(t.exists() for t in TABLES.values()), "NET2_CONFIRM_EXISTS")
    out = {}
    for k, years in (("old", C.YEARS), ("recent", (2026,))):
        used, t = W.together(years)
        t.to_parquet(TABLES[k], index=False)
        TABLES[k].with_suffix(".json").write_text(json.dumps(used | {"rows": len(t)}, indent=1))
        out[k] = [len(t), int(t.race_id.nunique())]
    return out


def designs(q, mix_table, net_table, net2_table):
    """({form: columns}, races the old models know): v56's columns with the second net beside the first, and in its place."""
    x, known = C.designs(q, mix_table, net_table)
    y, _ = C.designs(q, mix_table, net2_table)
    net2 = C.NM.column(q, net2_table)
    return {a: np.column_stack([x[b], net2]) for a, b in OVER.items()} | {a: y[b] for a, b in SWAP.items()}, known


def weights():
    data, _ = P.frame()
    q = data.loc[data.half.isin(M.HALVES)].reset_index(drop=True)
    form = S.values(q, "", M.HALVES, {"base": S.keyed([pd.read_parquet(E.scored(h)) for h in M.HALVES])})[0]["base"]
    x, known = designs(q, *(pd.read_parquet(z) for z in (C.X.TABLE, C.NM.TABLE, W.TABLE)))
    return {a: [z.tolist() for z in M.learned(q[known].reset_index(drop=True), form[known], z_[known])] for a, z_ in x.items()}


def values(q, under, s, on, tables, p):
    """(race_net_confirm's forms and "net2", "f_net2", "swap", "f_swap"; counts)."""
    mix_table, net_table, net2_table = tables
    v, kept = C.values(q, under, s, on, mix_table, net_table, p["weights_below"], p["weights_mix"], p["weights_net"])
    x, known = designs(q, mix_table, net_table, net2_table)
    for a, b in (OVER | SWAP).items():
        new, back = MP.added(q, under, s, v["now"], x[a], [np.asarray(z) for z in p["weights"][a]])
        v[a], crossed = Q.shown(q, v[b], np.where((back | ~on | ~known)[:, None], v[b], new))
        kept[a] = {"crossed": crossed, "gave_the_form_back": int(q.race_id[back].nunique())}
    return v, kept


def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not (ROOT / OUTPUT).exists(), "NET2_CONFIRM_FROZEN")
    develop, below = F.protocol(W.PROTOCOL), F.protocol(C.PROTOCOL)
    result = json.loads((ROOT / W.OUTPUT / "report.json").read_text())
    require((result["verdict"], result["protocol_sha"]) == ("CONTINUE", develop["protocol_sha"]), "NET2_DEVELOPMENT")
    p = seal({
        "schema": "stable-base2007-race-net2-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "confirmation",
        "question": "does the second neural net improve the three probabilities of v56's form", "weights": weights(), "weights_net": below["weights"],
        "weights_mix": below["weights_mix"], "weights_below": below["weights_below"], "told_only": list(SWAP),
        "old": [C.YEARS[0], C.YEARS[-1]], "recent": ["2026-01-01", C.END], "form_and_rule": __doc__.split("\n\n    live/")[0], "tape": R.tape()[1], "comparisons": 1,
        "form": W.FORM, "seeds": W.SEEDS, "columns": {k: json.loads(t.with_suffix(".json").read_text()) for k, t in TABLES.items()},
        "files": {**below["files"], **develop["files"], **{str(f.relative_to(ROOT)): file_sha(f) for f in TABLES.values()}}, "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": p["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation", "question": p["question"],
        "periods": [{"from": "2012-01-01", "until": "2019-01-01"}, {"from": "2026-01-01", "until": "2026-08-24"}], "comparisons": 1, "protocol": p["protocol_sha"],
        "frozen_before_scoring": True, "result": None, "decision": None, "source": OUTPUT, "approximate": False,
        "note": "both periods were used by earlier candidates; the second net had not been scored on either before the freeze"})
    return p["protocol_sha"], p["weights"]


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists() and R.tape()[1] == p["tape"], "NET2_CONFIRM_OUTPUT")
    runs, out, over_f, kept, races, keep, years = C.AM.runs(), {}, {}, {}, {}, [], {}
    for name in ("old", "recent"):
        q, under, s = OC.period(name)
        v, kept[name] = values(q, under, s, C.PC.seen(q, runs), [pd.read_parquet(z.TABLES[name]) for z in (OC, C)] + [pd.read_parquet(TABLES[name])], p)
        races[name], whole = int(q.race_id.nunique()), lambda a, b: P.compare(q, v[a], v[b])[0]  # noqa: B023
        out[name] = F.compared(q, {"base": v["net"], "net2": v["net2"]}, ("base", "net2"))["net2"] | {
            "versus_v54": whole("mix", "net2"), "versus_v44_or_v42": whole("now", "net2"), "swap": whole("net", "swap")}
        over_f[name] = whole("f_net", "f_net2")
        keep.append(q[["race_date", *C.PC.KEY, "track", *HEADS]].assign(period=name, **{f"{a}_{h}": z[:, i] for a, z in v.items() for i, h in enumerate(HEADS)}))
        if name == "old":
            year = q.half.str[:4].to_numpy()
            years = {y: P.compare(q.loc[year == y].reset_index(drop=True), v["net"][year == y], v["net2"][year == y])[0] for y in sorted(set(year))}
    result, met = C.verdict(out["old"], years, out["recent"], over_f["old"], over_f["recent"])
    report = seal({"schema": "stable-base2007-race-net2-confirm-report-v1", "protocol_sha": p["protocol_sha"], "verdict": result, "met": met, "weights": p["weights"],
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
