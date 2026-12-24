"""作りの違う、オッズを使わない予測(旧 6 モデル平均 = mix-129 の作り)を v50 の形に混ぜると良くなるか(2026-12-24・開発)。

混ぜる列は、旧モデル 6 本の 1 着確率(馬体重なし)の単純平均の log。6 本は年ごとに、その年より前だけで学んだもの(研究 130 の保存済みの予測)。
旧モデルは DB の別の表と別の特徴(本賞金・種牡馬・過去の人気・スピード指数など)で学んでいて、当日のオッズは読まない。

足し方は ability_more_measure の people と同じで、列が増えるだけ。係数はどの形も、採点する半期より前の 2021-01 以降の半期だけで、v44 の形の上に全部まとめて決め直す。
着内の分は 2 着以内と 3 着以内の両方を動かす。

- base(相手):v50 の形(miss_place_measure の base)。
- one(案):base + 旧モデルの列。
- split(案):one に、期間内に走りのない馬だけの 2 列(旧モデルの列・今の 1 着の log)を足す。下見で、走りのない馬だけ悪くなったため。
- f_base・f_one・f_split:同じことを、補正の値 f も足した形(miss_place_measure の one)の上で行う。

走った馬が 1 頭もいないレース、旧モデルの予測がそろわないレース、確率の順序が崩れるレースは、相手の値のまま。採点は 2022-01〜2025-12。

合格の条件(下見で 13 通り見た後なので、案 2 つと合わせて 15 通りぶん広げる。95% の幅の 1.4975 倍):
A1. 1 着と 3 着以内の差の広げた上端がどちらも 0 未満、2 着以内の差の点推定が 0 未満。
A2. 全体・芝・ダートのどれでも、3 つの指標の 95% 下端が 0 を超えない。
A3. 1 着も 3 着以内も、4 年のうち 3 年以上で 0 未満。
A4. 登録版(v33)の上の 2024〜25 年でも、1 着と 3 着以内の差が 0 未満。
A5. f の上でも、1 着と 3 着以内の 95% 上端が 0 未満、2 着以内の点推定が 0 未満。
A6. 旧モデルは確定後の馬場と天候を読む。朝にも同じことが分かる「その場のその日の芝/ダートが最初から最後まで良」のレースだけでも、1 着と 3 着以内の 95% 上端が 0 未満。
両方が合格したら one を選ぶ。split が one と直接比べて 3 着以内の差の 95% 上端 0 未満のときだけ split。合格がなければ採らない。

注意:2022〜25 年は何度も見た年で、この列も登録の前に下見した(one は −0.0024、f の上で −0.0037、良だけで −0.0029)。split は見ていない。通っても別の期間での確かめが 1 回要る。

    live/.venv/bin/python -m scripts.stable_base2007.old_mix_measure build
    live/.venv/bin/python -m scripts.stable_base2007.old_mix_measure freeze
    live/.venv/bin/python -m scripts.stable_base2007.old_mix_measure score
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
from . import market_miss_confirm as MM
from . import miss_place_measure as MP
from . import place_stage as P
from . import run_split as S
from . import second_stage_registered as R
from . import sire_measure as Q
from . import skb_measure as SK
from . import weight_measure as WM
from .build import require

ROOT = vl.ROOT
CACHE = ROOT / "artifacts/130-mixture-preweight-walkforward"
GOING = ROOT / "artifacts/134-mixture-next-gains/race_attrs.parquet"
HOME = ROOT / "artifacts/stable-base2007/old-mix"
TABLE = HOME / "mix.parquet"
PROTOCOL = ROOT / "docs/validation-ledger/old-mix-develop-2022-2025.json"
ID = "old-six-model-mean-on-v50-form-2022-2025"
OUTPUT = "artifacts/stable-base2007/old-mix/measure-v1"
MEMBERS = tuple(f"{a}-{s}" for a in ("joint", "anchor") for s in (42, 43, 44))
KEY = ["race_id", "horse_id"]
HALVES, LATE, WARM, WIDER = M.HALVES, M.LATE, M.WARM, 1.4975
CANDIDATES = ("one", "split")
UNDER = {"": "base", "f_": "f_base"}
FORMS = tuple(f"{u}{a}" for u in UNDER for a in CANDIDATES)
CODE = (*MP.CODE, "scripts/stable_base2007/old_mix_measure.py")
FOUNDATION, REGISTERED = MP.FOUNDATION, MP.REGISTERED


# ---------------------------------------------------------------- the column
def mean_of(members):
    """One row per horse of one year: the mean of the members' chances to win; the ids without the old source's mark.

    A race that lists one horse twice (once with the mark, once without) is left out, so it stays at the form under it."""
    first = members[0]
    require(all(m.keys() == first.keys() for m in members), "MIX_RACES")
    rows = [(race, horse.removeprefix("nk:"), float(np.mean([m[race][horse][0] for m in members]))) for race, horses in first.items() for horse in horses]
    out = pd.DataFrame(rows, columns=[*KEY, "win"])
    twice = out.race_id.isin(out.race_id[out.duplicated(KEY)])
    require(out.race_id[twice].nunique() <= 1 and out.win.between(0, 1, inclusive="neither").all(), "MIX_ROWS")
    return out.loc[~twice].reset_index(drop=True)


def build(years=range(2021, 2026)):
    require(not TABLE.exists(), "MIX_EXISTS")
    out, used = [], {}
    for y in years:
        members = []
        for m in MEMBERS:
            f, note = CACHE / "cache" / f"{m}-{y}.pkl", json.loads((CACHE / "receipts" / f"{m}-{y}.json").read_text())
            used[f.name] = file_sha(f)
            require(used[f.name] == note["cache_sha256"] and note["smoke"] is False, "MIX_CACHE")
            c = pickle.loads(f.read_bytes())
            require((c["member"], c["year"]) == (m, y) and c["oof_info"]["oof_pred_through"] < f"{y}-01-01", "MIX_LEARNED_LATER")
            members.append(c["predictions"]["preweight"])
        out.append(mean_of(members))
    HOME.mkdir(parents=True, exist_ok=True)
    out = pd.concat(out, ignore_index=True)
    out.to_parquet(TABLE, index=False)
    (HOME / "mix.json").write_text(json.dumps({"files": used, "rows": len(out), "races": int(out.race_id.nunique())}, indent=1))
    return len(out)


def column(q, table):
    """(log chance minus the mean of the race, whether every horse of the race is known)."""
    x = q[KEY].astype(str).merge(table, on=KEY, how="left", validate="one_to_one").win
    race = q.race_id.to_numpy()
    known = x.notna().groupby(race).transform("all").to_numpy()
    x = np.log(x)
    return np.where(known, x - x.groupby(race).transform("mean"), 0.0), known


# ---------------------------------------------------------------- the forms
def without_a_run(q, runs):
    """Whether the horse has no run in the days that are read."""
    return ~PC.seen(q.assign(race_id=np.arange(len(q))), runs)


def designs(q, mix, none, now):
    """{form: columns}; `none` marks the horses without a run."""
    base = np.column_stack([M.column(q, pd.read_parquet(t)) for t in MP.TABLES])
    f, out = MM.miss(q), {}
    alone = np.column_stack([none * mix, none * np.log(now[:, 0])])
    for u, under in (("", base), ("f_", np.column_stack([base, f]))):
        out[f"{u}one"] = np.column_stack([under, mix])
        out[f"{u}split"] = np.column_stack([under, mix, alone])
    return out


def by_half(d, prefix, halves, old, runs, table, weights):
    """({form: n x 3}, {form: races left as the one under it})."""
    s, h = old.reindex(R._key(d)).to_numpy(float), d.half.to_numpy(str)
    under = F.values(d, prefix, halves, {"base": SK.home("base")}, WM.text(d))["base"]
    v, _ = MP.by_half(d, prefix, halves, old, runs, weights["below"])
    v = {"v44": v["v44"], "base": v["base"], "f_base": v["one"]}
    (mix, known), on = column(d, table), PC.seen(d, runs)
    x = designs(d, mix, without_a_run(d, runs), v["v44"])
    kept = {"without_a_run": int(d.race_id[~on].nunique()), "mix_unknown": int(d.race_id[~known].nunique())}
    for u, base in UNDER.items():
        for a in (f"{u}{c}" for c in CANDIDATES):
            v[a], crossed, back = v[base].copy(), 0, 0
            for k in halves:
                i = h == k
                q = d[i].reset_index(drop=True)
                new, gave = MP.added(q, under[i], s[i], v["v44"][i], x[a][i], weights["mix"][a][k])
                v[a][i], n = Q.shown(q, v[base][i], np.where((gave | ~on[i] | ~known[i])[:, None], v[base][i], new))
                crossed, back = crossed + n, back + int(pd.unique(q.race_id.to_numpy()[gave]).size)
            kept[a] = {"crossed": crossed, "gave_the_form_back": back}
    require(all(np.isfinite(z).all() for z in v.values()), "MIX_VALUES")
    return v, kept


def dry_all_day(d):
    """Races on ground that was good from the first race to the last one there that day (the same for turf and dirt apart)."""
    a = pd.read_parquet(GOING, columns=["race_id", "going"]).astype({"race_id": str})
    one = d.drop_duplicates("race_id")[["race_id", "race_date", "track"]].astype({"race_id": str}).merge(a, on="race_id", how="left", validate="one_to_one")
    require(one.going.notna().mean() > .99, "MIX_GOING")
    dry = one.going.eq("良").groupby([one.race_date.astype(str), one.race_id.str[4:6], one.track]).transform("all")
    return d.race_id.astype(str).map(dict(zip(one.race_id, dry, strict=True))).to_numpy(bool)


# ---------------------------------------------------------------- the rule
def passes(own, late, years, over_f, dry):
    v, two = own["versus_base"], ("winner_nll", "top3_bce")
    wide = lambda z: z["delta"] + (z["ci95"][1] - z["delta"]) * WIDER  # noqa: E731
    return {
        "A1": all(wide(v[m]) < 0 for m in two) and v["top2_bce"]["delta"] < 0,
        "A2": not any(own[k][m]["ci95"][0] > 0 for k in ("versus_base", "turf", "dirt") for m in R.METRICS),
        "A3": all(sum(z[m]["delta"] < 0 for z in years.values()) >= 3 for m in two),
        "A4": all(late["versus_base"][m]["delta"] < 0 for m in two),
        "A5": all(over_f[m]["ci95"][1] < 0 for m in two) and over_f["top2_bce"]["delta"] < 0,
        "A6": all(dry[m]["ci95"][1] < 0 for m in two),
    }


def choose(good, split_versus_one):
    if len(good) == 2:
        return "split" if split_versus_one["top3_bce"]["ci95"][1] < 0 else "one"
    return good[0] if good else None


def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not (ROOT / OUTPUT).exists(), "MIX_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-old-mix-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "selection",
        "question": "does the mean of the six old models (no odds, no body weight) add to v50's form", "candidates": list(CANDIDATES), "references": ["v50's form", "v50's form + f"],
        "interval_wider": WIDER, "halves": list(HALVES), "form_and_rule": __doc__.split("\n\n    live/")[0], "tape": R.tape()[1],
        "column": json.loads((HOME / "mix.json").read_text()),
        "files": {str(f.relative_to(ROOT)): file_sha(f) for f in (TABLE, GOING, *MP.TABLES, AM.RUNS, MM.MISS, *(E.scored(h) for h in (*WARM, *HALVES)))},
        "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection", "question": body["question"],
        "periods": [{"from": "2021-01-01", "until": "2026-01-01"}], "comparisons": 15, "protocol": body["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": OUTPUT, "approximate": False,
        "note": "seen period; development only. The form `one` was looked at on these years before the rule was frozen, as the best of about 13 looks"})
    return body["protocol_sha"]


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists() and R.tape()[1] == p["tape"], "MIX_OUTPUT")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    q = data.loc[data.half.isin((*WARM, *HALVES))].reset_index(drop=True)
    old, runs, half, table = S.keyed([pd.read_parquet(E.scored(h)) for h in (*WARM, *HALVES)]), AM.runs(), q.half.to_numpy(str), pd.read_parquet(TABLE)
    form = S.values(q, "", (*WARM, *HALVES), {"base": old})[0]["base"]
    mix, known = column(q, table)

    def fit(x, use):
        return {h: M.learned(q[use & (half < h)].reset_index(drop=True), form[use & (half < h)], x[use & (half < h)]) for h in HALVES}

    everywhere = np.ones(len(q), bool)
    weights = {"below": {a: fit(x, everywhere) for a, x in MP.designs(q).items()},
               "mix": {a: fit(x, known) for a, x in designs(q, mix, without_a_run(q, runs), form).items()}}
    r = R.tape()[0]
    r = r.loc[r.track.ne("obstacle") & r.half.isin(LATE)].reset_index(drop=True)
    out, kept = {}, {}
    for name, d, prefix, halves in ((FOUNDATION, data.loc[data.half.isin(HALVES)].reset_index(drop=True), "", HALVES), (REGISTERED, r, "new_", LATE)):
        v, kept[name] = by_half(d, prefix, halves, old, runs, table, weights)
        out[name] = F.compared(d, {k: v[k] for k in ("base", *CANDIDATES)}, ("base", *CANDIDATES))
        some = lambda m, a, b: P.compare(d.loc[m].reset_index(drop=True), v[a][m], v[b][m])[0]  # noqa: B023, E731
        whole = np.ones(len(d), bool)
        out[name + "_over_f"] = {a: some(whole, "f_base", f"f_{a}") for a in CANDIDATES}
        if name == FOUNDATION:
            year, dry, none = d.half.str[:4].to_numpy(), dry_all_day(d), without_a_run(d, runs)
            years = {a: {y: some(year == y, UNDER["f_" if a.startswith("f_") else ""], a) for y in sorted(set(year))} for a in FORMS}
            ground = {a: {"dry_all_day": some(dry, "base", a), "other": some(~dry, "base", a)} for a in CANDIDATES}
            direct, v44 = some(whole, "one", "split"), {a: some(whole, "v44", a) for a in ("base", "f_base", *FORMS)}
            loss = lambda z, y: -(y * np.log(z) + (1 - y) * np.log1p(-z))  # noqa: E731
            horses = {a: {k: {w: float((loss(v[a][m, i], d[w].to_numpy(float)[m]) - loss(v["base"][m, i], d[w].to_numpy(float)[m])).mean()) for w, i in (("win", 0), ("top3", 2))}
                          for k, m in (("without_a_run", none), ("with_a_run", ~none))} for a in CANDIDATES}
            keep = d[["race_date", *KEY, "track", "half", "win", "top2", "top3"]].assign(**{f"{a}_{t}": z[:, i] for a, z in v.items() for i, t in enumerate(("win", "top2", "top3"))})
    rule = {a: passes(out[FOUNDATION][a], out[REGISTERED][a], years[a], out[FOUNDATION + "_over_f"][a], ground[a]["dry_all_day"]) for a in CANDIDATES}
    good = [a for a in CANDIDATES if all(rule[a].values())]
    chosen = choose(good, direct)
    report = seal({"schema": "stable-base2007-old-mix-measure-v1", "protocol_sha": p["protocol_sha"], "verdict": "CONTINUE" if chosen else "CLOSED", "chosen": chosen, "rule": rule,
                   "races": int(q.race_id[q.half.isin(HALVES)].nunique()), "races_kept": kept, "by_year": years, "ground": ground, "split_versus_one": direct, "versus_v44": v44,
                   "by_horse": horses, "weights": {a: {h: [np.round(z, 5).tolist() for z in w] for h, w in t.items()} for a, t in weights["mix"].items()}, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    keep.to_parquet(output / "values.parquet", index=False)
    vl.close(ID, "OTHER", {f"{a}:{m}": [z["delta"], *z["ci95"]] for a in CANDIDATES for m, z in out[FOUNDATION][a]["versus_base"].items()},
             f"goes on: {chosen}" if chosen else "closed in development")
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
    print(r["verdict"], r["chosen"], r["rule"], r["races"], r["races_kept"])
    for name in (FOUNDATION, REGISTERED):
        for arm, v in r[name].items():
            print(name, arm, *(f"\n   {k} {P.brief(z)}" for k, z in v.items() if k != "by_half"), "\n   over f", P.brief(r[name + "_over_f"][arm]) if arm in CANDIDATES else "")
    for arm in FORMS:
        print(arm, *(f"\n  {y} {P.brief(v)}" for y, v in r["by_year"][arm].items()), "\n  weights", r["weights"][arm][HALVES[-1]])
    for arm in CANDIDATES:
        print(arm, r["by_horse"][arm], *(f"\n  {k} {P.brief(v)}" for k, v in r["ground"][arm].items()))
    print("split versus one", P.brief(r["split_versus_one"]), *(f"\nversus v44 {a} {P.brief(v)}" for a, v in r["versus_v44"].items()))


if __name__ == "__main__":
    main()
