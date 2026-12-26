"""2 本目のネット(race_net2)の点数を v56 の形に足す測定(2026-12-25・開発・2022〜25 年)。当日のオッズは読まない。

v56 のネットは、過去走の「相手の強さ」を直接は読まず、今日の相手とは全体の平均との関係でしか比べない。race_net2 はその両方を変えられる。
形は 2019〜21 年だけで選んだ(FORM):過去走ごとに、相手の能力の平均・上位 3 頭の平均・その時の自分の能力(対象日の 7 日前までで解き直す)と、今の能力を読ませる。
1 頭ずつの比較・着差・市場を副の問いにする学び方・12 走・問いを増やす形は、足しても良くならなかったので入れない。列 = 種 3 本の点数の平均(レースの平均との差)。年ごとに、その年より前(2007 年から)だけで学ぶ。

- 相手:v56 の形 = v54 の列 + 1 本目のネット。副の相手:それに補正の値 f を足した形。
- 案は net2 の 1 つだけ:それぞれの形に 2 本目のネットの列を足し、重みは半期ごとに、それより前(2021 年から)で決め直す。
- 1 本目を 2 本目で置き換えた形(swap)と f を足した形の swap は、報告だけで合否には使わない。
- 走った馬が 1 頭もいないレース、旧モデルの予測がそろわないレース、確率の順序が崩れるレースは、相手の値のまま。

合格の条件(全部):
A1. 何度も見た期間なので、区間を 1.4975 倍に広げても 1 着と 3 着以内の上端が 0 未満。2 着以内の点推定も 0 未満。
A2. 全体・芝・ダートの 3 指標とも、95% 下端が 0 を超えない。
A3. 4 年のうち 3 年以上で、1 着も 3 着以内も 0 未満。
A4. 登録版(v33)の上の 2024〜25 年でも、1 着と 3 着以内の点推定が 0 未満。
A5. f の上でも、1 着と 3 着以内の 95% 上端が 0 未満、2 着以内の点推定が 0 未満。
1 つでも外せば終わり。形・長さ・種の数を変えてのやり直しはしない。

    live/.venv/bin/python -m scripts.stable_base2007.race_net2_measure fit --year Y --seed S   # 決めた形(FORM)で 1 本
    live/.venv/bin/python -m scripts.stable_base2007.race_net2_measure build     # 種の平均を 1 つの表に
    live/.venv/bin/python -m scripts.stable_base2007.race_net2_measure freeze --tried N   # N = 2019〜21 年で試した形の数
    live/.venv/bin/python -m scripts.stable_base2007.race_net2_measure score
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
from . import race_net_measure as V
from .build import require

ROOT, KEY = vl.ROOT, V.KEY
F, M, MP, P, Q, R, X = V.F, V.M, V.MP, V.P, V.Q, V.R, V.X
FORM = {"level": 1, "ability": 1}  # chosen on 2019-2021, written here before any fit of 2022-2025
SEEDS, FOLDER = 3, "fits"
TABLE = N2.HOME / "net2-2021-2025.parquet"
PROTOCOL = ROOT / "docs/validation-ledger/race-net2-develop-2022-2025.json"
ID = "race-net2-on-v56-form-2022-2025"
OUTPUT = "artifacts/stable-base2007/race-net2/measure-v1"
HALVES, LATE, WARM = V.HALVES, V.LATE, V.WARM
OVER = {"net2": "net", "f_net2": "f_net"}  # form: the form under it
SWAP = {"swap": "net", "f_swap": "f_net"}  # the second net in place of the first; told only
CODE = (*V.CODE, "scripts/stable_base2007/tape.py", "scripts/stable_base2007/race_net2.py", "scripts/stable_base2007/race_net2_measure.py")
FOUNDATION, REGISTERED = V.FOUNDATION, V.REGISTERED


def together(years, home=N2.HOME):
    """({files}, the mean score of the seeds) of every runner of the years, each learned from the years before."""
    out, used = [], {}
    shape, learn = {**N2.SHAPE, **{k: v for k, v in FORM.items() if k in N2.SHAPE}}, {**N2.LEARN, **{k: v for k, v in FORM.items() if k in N2.LEARN}}
    code = {file_sha(z.__file__) for z in (N2, N2.t_, N2.N)}
    require(bool(FORM) and set(FORM) <= {*N2.SHAPE, *N2.LEARN}, "NET2_FORM")
    for y in years:
        seeds = []
        for s in range(1, SEEDS + 1):
            path = home / FOLDER / "final" / f"{y}-{s}"
            told = json.loads(path.with_suffix(".json").read_text())
            require((told["year"], told["seed"]) == (y, s) and told["learned_through"] < f"{y}-01-01" and set(told["code_sha"].values()) == code
                    and told["shape"] == shape and told["learn"] == learn, "NET2_FIT")
            seeds.append(pd.read_parquet(path.with_suffix(".parquet")))
            used[path.name] = file_sha(path.with_suffix(".parquet"))
        require(all((z[KEY] == seeds[0][KEY]).all().all() for z in seeds), "NET2_ROWS")
        out.append(seeds[0][KEY].assign(score=np.mean([z.score for z in seeds], axis=0)))
    return {"fits": used, "material_sha": file_sha(home / "material.json")}, pd.concat(out, ignore_index=True)


def build():
    require(not TABLE.exists(), "NET2_TABLE_EXISTS")
    used, out = together(range(2021, 2026))
    out.to_parquet(TABLE, index=False)
    TABLE.with_suffix(".json").write_text(json.dumps(used | {"rows": len(out)}, indent=1))
    return len(out)


def designs(q, mix, none, now, net, net2):
    """{form: columns}: v56's columns with the second net beside the first, and with it in the first one's place."""
    x = V.designs(q, mix, none, now, net)
    y = V.designs(q, mix, none, now, net2)
    return {a: np.column_stack([x[b], net2]) for a, b in OVER.items()} | {a: y[b] for a, b in SWAP.items()}


def by_half(d, prefix, halves, old, runs, mix_table, net_table, net2_table, weights):
    s, h = old.reindex(R._key(d)).to_numpy(float), d.half.to_numpy(str)
    under = F.values(d, prefix, halves, {"base": V.SK.home("base")}, V.WM.text(d))["base"]
    v, kept = V.by_half(d, prefix, halves, old, runs, mix_table, net_table, weights)
    (mix, known), on = X.column(d, mix_table), V.PC.seen(d, runs)
    x = designs(d, mix, X.without_a_run(d, runs), v["v44"], V.column(d, net_table), V.column(d, net2_table))
    for a, b in (OVER | SWAP).items():
        v[a], crossed, back = v[b].copy(), 0, 0
        for k in halves:
            i = h == k
            q = d[i].reset_index(drop=True)
            new, gave = MP.added(q, under[i], s[i], v["v44"][i], x[a][i], weights["net2"][a][k])
            v[a][i], n = Q.shown(q, v[b][i], np.where((gave | ~on[i] | ~known[i])[:, None], v[b][i], new))
            crossed, back = crossed + n, back + int(pd.unique(q.race_id.to_numpy()[gave]).size)
        kept[a] = {"crossed": crossed, "gave_the_form_back": back}
    require(all(np.isfinite(z).all() for z in v.values()), "NET2_VALUES")
    return v, kept


def freeze(tried, path=PROTOCOL, today=None):
    require(not path.exists() and not (ROOT / OUTPUT).exists(), "NET2_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-race-net2-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "selection",
        "question": "does a second neural net (its form chosen on 2019-2021) add to v56's form without odds of the day", "candidates": ["net2"],
        "references": ["v56's form", "v56's form + f"], "told_only": list(SWAP), "interval_wider": V.WIDER, "halves": list(HALVES),
        "form_and_rule": __doc__.split("\n\n    live/")[0], "tape": R.tape()[1], "form": FORM, "forms_tried_on_2019_2021": tried, "seeds": SEEDS,
        "column": json.loads(TABLE.with_suffix(".json").read_text()),
        "files": {**F.protocol(V.PROTOCOL)["files"], str(TABLE.relative_to(ROOT)): file_sha(TABLE)}, "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection", "question": body["question"],
        "periods": [{"from": "2021-01-01", "until": "2026-01-01"}], "comparisons": 1, "protocol": body["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": OUTPUT, "approximate": False,
        "note": f"seen period; development only. The form was chosen on 2019-2021 among {tried}; 2022-2025 was not looked at with this net before"})
    return body["protocol_sha"]


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists() and R.tape()[1] == p["tape"], "NET2_OUTPUT")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    q = data.loc[data.half.isin((*WARM, *HALVES))].reset_index(drop=True)
    old, runs, half = V.S.keyed([pd.read_parquet(V.E.scored(h)) for h in (*WARM, *HALVES)]), V.AM.runs(), q.half.to_numpy(str)
    mix_table, net_table, net2_table = (pd.read_parquet(z) for z in (X.TABLE, V.TABLE, TABLE))
    form = V.S.values(q, "", (*WARM, *HALVES), {"base": old})[0]["base"]
    mix, known = X.column(q, mix_table)
    none = X.without_a_run(q, runs)

    def fit(x, use):
        return {h: M.learned(q[use & (half < h)].reset_index(drop=True), form[use & (half < h)], x[use & (half < h)]) for h in HALVES}

    everywhere, net, net2 = np.ones(len(q), bool), V.column(q, net_table), V.column(q, net2_table)
    x, x2 = V.designs(q, mix, none, form, net), designs(q, mix, none, form, net, net2)
    weights = {"v54": {"below": {a: fit(z, everywhere) for a, z in MP.designs(q).items()}, "mix": {a: fit(z, known) for a, z in X.designs(q, mix, none, form).items()}},
               "net": {a: fit(x[a], known) for a in V.OVER}, "net2": {a: fit(z, known) for a, z in x2.items()}}
    r = R.tape()[0]
    r = r.loc[r.track.ne("obstacle") & r.half.isin(LATE)].reset_index(drop=True)
    out, kept = {}, {}
    for name, d, prefix, halves in ((FOUNDATION, data.loc[data.half.isin(HALVES)].reset_index(drop=True), "", HALVES), (REGISTERED, r, "new_", LATE)):
        v, kept[name] = by_half(d, prefix, halves, old, runs, mix_table, net_table, net2_table, weights)
        whole = lambda a, b, m=None: P.compare(d if m is None else d.loc[m].reset_index(drop=True), *(v[k] if m is None else v[k][m] for k in (a, b)))[0]  # noqa: B023, E731
        out[name] = F.compared(d, {"base": v["net"], "net2": v["net2"]}, ("base", "net2"))["net2"]
        out[name + "_over_f"] = whole("f_net", "f_net2")
        if name == FOUNDATION:
            year = d.half.str[:4].to_numpy()
            years = {a: {y: whole(OVER[a], a, year == y) for y in sorted(set(year))} for a in OVER}
            told = {f"{b}->{a}": whole(b, a) for b, a in (("net", "swap"), ("f_net", "f_swap"), ("mix", "net"), ("mix", "swap"), ("mix", "net2"))}
            keep = d[["race_date", *KEY, "track", "half", "win", "top2", "top3"]].assign(**{f"{a}_{t}": z[:, i] for a, z in v.items() for i, t in enumerate(("win", "top2", "top3"))})
    rule = V.passes(out[FOUNDATION], out[REGISTERED], years["net2"], out[FOUNDATION + "_over_f"])
    report = seal({"schema": "stable-base2007-race-net2-measure-v1", "protocol_sha": p["protocol_sha"], "verdict": "CONTINUE" if all(rule.values()) else "CLOSED", "rule": rule,
                   "races": int(q.race_id[q.half.isin(HALVES)].nunique()), "races_kept": kept, "by_year": years, "told_only": told,
                   "weights": {a: {h: [np.round(z, 5).tolist() for z in w] for h, w in t.items()} for a, t in weights["net2"].items()}, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    keep.to_parquet(output / "values.parquet", index=False)
    vl.close(ID, "OTHER", {f"net2:{m}": [z["delta"], *z["ci95"]] for m, z in out[FOUNDATION]["versus_base"].items()}, "goes on: net2" if report["verdict"] == "CONTINUE" else "closed in development")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    one = sub.add_parser("fit")
    one.add_argument("--year", type=int, required=True)
    one.add_argument("--seed", type=int, required=True)
    sub.add_parser("build")
    sub.add_parser("freeze").add_argument("--tried", type=int, required=True)
    sub.add_parser("score").add_argument("--output", default=OUTPUT)
    a = p.parse_args(argv)
    if a.command == "fit":
        require(bool(FORM), "NET2_FORM")
        print(json.dumps(N2.fit("final", a.year, a.seed, FORM, folder=FOLDER)), flush=True)
        return
    if a.command != "score":
        print(build() if a.command == "build" else freeze(a.tried))
        return
    r = score(a.output)
    print(r["verdict"], r["rule"], r["races"], r["races_kept"])
    for name in (FOUNDATION, REGISTERED):
        print(name, *(f"\n   {k} {P.brief(z)}" for k, z in r[name].items() if k != "by_half"), "\n   over f", P.brief(r[name + "_over_f"]))
    for a_, years in r["by_year"].items():
        print(a_, *(f"\n  {y} {P.brief(v)}" for y, v in years.items()), "\n  weights", r["weights"][a_][HALVES[-1]])
    print(*(f"{k} {P.brief(v)}" for k, v in r["told_only"].items()), sep="\n")


if __name__ == "__main__":
    main()
