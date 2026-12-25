"""小さなニューラルネット(race_net)の点数を v54 の形に足す測定(2026-12-24・開発・2022〜25 年)。当日のオッズは読まない。

今の予測は全部、木のモデルを土台にしている。race_net は同じ材料を、学び方の違うネットで読む:レースの相手全体と、過去 8 走の 1 走ずつ。
列 = 種 3 本の点数の平均(レースの平均との差)。年ごとに、その年より前(2007 年から)だけで学ぶ。

- 相手:v54 の形 = 目盛り + 能力の点数 + people + 旧 6 モデル平均。副の相手:それに補正の値 f を足した形。
- 案は net の 1 つだけ:それぞれの形にネットの列を 1 本足し、重みは半期ごとに、それより前(2021 年から)で決め直す。
- 走った馬が 1 頭もいないレース、旧モデルの予測がそろわないレース、確率の順序が崩れるレースは、相手の値のまま。

合格の条件(全部):
A1. 登録前の下見(ネットの形を 2021 年で 10 通り、過去走を読まない弱いネットを 2022〜25 年で 1 回)の分を見込み、区間を 1.4975 倍に広げても 1 着と 3 着以内の上端が 0 未満。2 着以内の点推定も 0 未満。
A2. 全体・芝・ダートの 3 指標とも、95% 下端が 0 を超えない。
A3. 4 年のうち 3 年以上で、1 着も 3 着以内も 0 未満。
A4. 登録版(v33)の上の 2024〜25 年でも、1 着と 3 着以内の点推定が 0 未満。
A5. f の上でも、1 着と 3 着以内の 95% 上端が 0 未満、2 着以内の点推定が 0 未満。
1 つでも外せば終わり。形・長さ・種の数を変えてのやり直しはしない。

注意:2022〜25 年は何度も見た期間で、これは開発の点数。合格したら 2012〜18 年と 2026 年で 1 回だけ確かめる。

    live/.venv/bin/python -m scripts.stable_base2007.race_net_measure build     # 種の平均を 1 つの表に
    live/.venv/bin/python -m scripts.stable_base2007.race_net_measure freeze
    live/.venv/bin/python -m scripts.stable_base2007.race_net_measure score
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

from . import ability_people_confirm as PC
from . import flow_measure as F
from . import old_mix_measure as X
from . import place_stage as P
from . import race_net as N
from . import second_stage_registered as R
from .build import require

ROOT, KEY = vl.ROOT, X.KEY
M, MP, Q, S, E, AM, WM, SK, MM = X.M, X.MP, X.Q, X.S, X.E, X.AM, X.WM, X.SK, X.MM
TABLE = N.HOME / "net-2021-2025.parquet"
PROTOCOL = ROOT / "docs/validation-ledger/race-net-develop-2022-2025.json"
ID = "race-net-on-v54-form-2022-2025"
OUTPUT = "artifacts/stable-base2007/race-net/measure-v1"
HALVES, LATE, WARM, WIDER = X.HALVES, X.LATE, X.WARM, 1.4975
OVER = {"net": "mix", "f_net": "f_mix"}  # form: the form under it
UNDER = {"mix": "one", "f_mix": "f_one"}  # as old_mix_measure names them
CODE = (*X.CODE, "scripts/stable_base2007/race_net.py", "scripts/stable_base2007/race_net_measure.py")
FOUNDATION, REGISTERED = X.FOUNDATION, X.REGISTERED


# ---------------------------------------------------------------- the column
def together(years, home=N.HOME):
    """({files}, the mean score of the seeds) of every runner of the years, each learned from the years before."""
    out, used = [], {}
    note = json.loads((home / "material.json").read_text())
    for y in years:
        seeds = []
        for s in range(1, N.SEEDS + 1):
            path = home / "fits" / f"{y}-{s}"
            told = json.loads(path.with_suffix(".json").read_text())
            require((told["year"], told["seed"]) == (y, s) and told["learned_through"] < f"{y}-01-01" and told["code_sha"] == file_sha(N.__file__)
                    and told["material_sha"] == file_sha(home / "material.json") and told["shape"] == N.SHAPE and told["learn"] == N.LEARN, "NET_FIT")
            seeds.append(pd.read_parquet(path.with_suffix(".parquet")))
            used[path.name] = file_sha(path.with_suffix(".parquet"))
        require(all((z[KEY] == seeds[0][KEY]).all().all() for z in seeds), "NET_ROWS")
        out.append(seeds[0][KEY].assign(score=np.mean([z.score for z in seeds], axis=0)))
    return {"fits": used, "material": note["files"]}, pd.concat(out, ignore_index=True)


def build():
    require(not TABLE.exists(), "NET_TABLE_EXISTS")
    used, out = together(range(2021, 2026))
    out.to_parquet(TABLE, index=False)
    TABLE.with_suffix(".json").write_text(json.dumps(used | {"rows": len(out)}, indent=1))
    return len(out)


def column(q, table):
    """The score as its distance from the mean of the race; every horse must have one."""
    v = q[KEY].astype(str).merge(table, on=KEY, how="left", validate="one_to_one").score
    require(v.notna().all(), "NET_MISSING")
    return (v - v.groupby(q.race_id.to_numpy()).transform("mean")).to_numpy(float)


# ---------------------------------------------------------------- the forms
def designs(q, mix, none, now, net):
    """{form: columns}: v54's columns (without and with f), and the net beside them."""
    x = X.designs(q, mix, none, now)
    under = {a: x[b] for a, b in UNDER.items()}
    return under | {a: np.column_stack([under[b], net]) for a, b in OVER.items()}


def by_half(d, prefix, halves, old, runs, mix_table, net_table, weights):
    s, h = old.reindex(R._key(d)).to_numpy(float), d.half.to_numpy(str)
    under = F.values(d, prefix, halves, {"base": SK.home("base")}, WM.text(d))["base"]
    v, _ = X.by_half(d, prefix, halves, old, runs, mix_table, weights["v54"])
    v = {"v44": v["v44"], "v50": v["base"], **{a: v[b] for a, b in UNDER.items()}}
    (mix, known), on = X.column(d, mix_table), PC.seen(d, runs)
    x, kept = designs(d, mix, X.without_a_run(d, runs), v["v44"], column(d, net_table)), {"without_a_run": int(d.race_id[~on].nunique()), "mix_unknown": int(d.race_id[~known].nunique())}
    for a, b in OVER.items():
        v[a], crossed, back = v[b].copy(), 0, 0
        for k in halves:
            i = h == k
            q = d[i].reset_index(drop=True)
            new, gave = MP.added(q, under[i], s[i], v["v44"][i], x[a][i], weights["net"][a][k])
            v[a][i], n = Q.shown(q, v[b][i], np.where((gave | ~on[i] | ~known[i])[:, None], v[b][i], new))
            crossed, back = crossed + n, back + int(pd.unique(q.race_id.to_numpy()[gave]).size)
        kept[a] = {"crossed": crossed, "gave_the_form_back": back}
    require(all(np.isfinite(z).all() for z in v.values()), "NET_VALUES")
    return v, kept


# ---------------------------------------------------------------- the rule
def passes(own, late, years, over_f):
    v, two = own["versus_base"], ("winner_nll", "top3_bce")
    wide = lambda z: z["delta"] + (z["ci95"][1] - z["delta"]) * WIDER  # noqa: E731
    return {
        "A1": all(wide(v[m]) < 0 for m in two) and v["top2_bce"]["delta"] < 0,
        "A2": not any(own[k][m]["ci95"][0] > 0 for k in ("versus_base", "turf", "dirt") for m in R.METRICS),
        "A3": all(sum(z[m]["delta"] < 0 for z in years.values()) >= 3 for m in two),
        "A4": all(late["versus_base"][m]["delta"] < 0 for m in two),
        "A5": all(over_f[m]["ci95"][1] < 0 for m in two) and over_f["top2_bce"]["delta"] < 0,
    }


def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not (ROOT / OUTPUT).exists(), "NET_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-race-net-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "selection",
        "question": "does a small neural net over the race and the past runs (no odds) add to v54's form", "candidates": ["net"], "references": ["v54's form", "v54's form + f"],
        "interval_wider": WIDER, "halves": list(HALVES), "form_and_rule": __doc__.split("\n\n    live/")[0], "tape": R.tape()[1],
        "shape": N.SHAPE, "learn": N.LEARN, "seeds": N.SEEDS, "column": json.loads(TABLE.with_suffix(".json").read_text()),
        "files": {**F.protocol(X.PROTOCOL)["files"], str(TABLE.relative_to(ROOT)): file_sha(TABLE)}, "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection", "question": body["question"],
        "periods": [{"from": "2021-01-01", "until": "2026-01-01"}], "comparisons": 11, "protocol": body["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": OUTPUT, "approximate": False,
        "note": "seen period; development only. The shape of the net was chosen on 2021 among about 10; a weaker net without the past runs was looked at once on 2022-2025"})
    return body["protocol_sha"]


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists() and R.tape()[1] == p["tape"], "NET_OUTPUT")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    q = data.loc[data.half.isin((*WARM, *HALVES))].reset_index(drop=True)
    old, runs, half = S.keyed([pd.read_parquet(E.scored(h)) for h in (*WARM, *HALVES)]), AM.runs(), q.half.to_numpy(str)
    mix_table, net_table = pd.read_parquet(X.TABLE), pd.read_parquet(TABLE)
    form = S.values(q, "", (*WARM, *HALVES), {"base": old})[0]["base"]
    mix, known = X.column(q, mix_table)
    none = X.without_a_run(q, runs)

    def fit(x, use):
        return {h: M.learned(q[use & (half < h)].reset_index(drop=True), form[use & (half < h)], x[use & (half < h)]) for h in HALVES}

    everywhere = np.ones(len(q), bool)
    x = designs(q, mix, none, form, column(q, net_table))
    weights = {"v54": {"below": {a: fit(z, everywhere) for a, z in MP.designs(q).items()}, "mix": {a: fit(z, known) for a, z in X.designs(q, mix, none, form).items()}},
               "net": {a: fit(x[a], known) for a in OVER}}
    r = R.tape()[0]
    r = r.loc[r.track.ne("obstacle") & r.half.isin(LATE)].reset_index(drop=True)
    out, kept = {}, {}
    for name, d, prefix, halves in ((FOUNDATION, data.loc[data.half.isin(HALVES)].reset_index(drop=True), "", HALVES), (REGISTERED, r, "new_", LATE)):
        v, kept[name] = by_half(d, prefix, halves, old, runs, mix_table, net_table, weights)
        whole = lambda a, b, m=None: P.compare(d if m is None else d.loc[m].reset_index(drop=True), *(v[k] if m is None else v[k][m] for k in (a, b)))[0]  # noqa: B023, E731
        out[name] = F.compared(d, {"base": v["mix"], "net": v["net"]}, ("base", "net"))["net"]
        out[name + "_over_f"] = whole("f_mix", "f_net")
        if name == FOUNDATION:
            year, none_here = d.half.str[:4].to_numpy(), X.without_a_run(d, runs)
            years = {a: {y: whole(OVER[a], a, year == y) for y in sorted(set(year))} for a in OVER}
            from_below = {f"{b}->{a}": whole(b, a) for b in ("v44", "v50") for a in ("mix", *OVER)}
            loss = lambda z, y: -(y * np.log(z) + (1 - y) * np.log1p(-z))  # noqa: E731
            horses = {k: {w: float((loss(v["net"][m, i], d[w].to_numpy(float)[m]) - loss(v["mix"][m, i], d[w].to_numpy(float)[m])).mean()) for w, i in (("win", 0), ("top3", 2))}
                      for k, m in (("without_a_run", none_here), ("with_a_run", ~none_here))}
            keep = d[["race_date", *KEY, "track", "half", "win", "top2", "top3"]].assign(**{f"{a}_{t}": z[:, i] for a, z in v.items() for i, t in enumerate(("win", "top2", "top3"))})
    rule = passes(out[FOUNDATION], out[REGISTERED], years["net"], out[FOUNDATION + "_over_f"])
    report = seal({"schema": "stable-base2007-race-net-measure-v1", "protocol_sha": p["protocol_sha"], "verdict": "CONTINUE" if all(rule.values()) else "CLOSED", "rule": rule,
                   "races": int(q.race_id[q.half.isin(HALVES)].nunique()), "races_kept": kept, "by_year": years, "from_below": from_below, "by_horse": horses,
                   "weights": {a: {h: [np.round(z, 5).tolist() for z in w] for h, w in t.items()} for a, t in weights["net"].items()}, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    keep.to_parquet(output / "values.parquet", index=False)
    vl.close(ID, "OTHER", {f"net:{m}": [z["delta"], *z["ci95"]] for m, z in out[FOUNDATION]["versus_base"].items()}, "goes on: net" if report["verdict"] == "CONTINUE" else "closed in development")
    return report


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
    r = score(a.output)
    print(r["verdict"], r["rule"], r["races"], r["races_kept"], r["by_horse"])
    for name in (FOUNDATION, REGISTERED):
        print(name, *(f"\n   {k} {P.brief(z)}" for k, z in r[name].items() if k != "by_half"), "\n   over f", P.brief(r[name + "_over_f"]))
    for a_, years in r["by_year"].items():
        print(a_, *(f"\n  {y} {P.brief(v)}" for y, v in years.items()), "\n  weights", r["weights"][a_][HALVES[-1]])
    print(*(f"{k} {P.brief(v)}" for k, v in r["from_below"].items()), sep="\n")


if __name__ == "__main__":
    main()
