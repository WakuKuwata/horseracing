"""父の産駒の「市場の見込みとの差」を、新馬戦(出走馬が全頭、過去の平地の走なし)だけに当てると良くなるか(2026-12-23・確認)。

案は開発(sire_measure)の sire のまま変えない:7 列 + 父の 10 列の小さな木。学習は全部のレース、当てるのは新馬戦だけ。
範囲を新馬戦に絞ったのは 2022〜25 年の内訳を見た後なので、その年は使わない。採点は 2015-01〜2021-12 の新馬戦。

- base(相手):過去走の読み取りを足す前の形(v36 の形・run_years の form)。v44 の読み取りはこの期間に無い。初出走の馬には読む過去走がない。
- control:血統の列を入れない同じ段。採らない。
- 各半期の木は、2012 年からその半期の前までで学ぶ。本数は直前の 2 半期。重みは 1。
- 確率の順序が崩れるレースは base の値のままにする(本番の扱い)。

第 1 段(着内だけ。1 着は base のまま)。全部を満たせば IMPROVES:
1. 3 着以内の差の 95% 上端が、base との差でも、control との差でも 0 未満。
2. 2 着以内の差(base と)の点推定が 0 以下。全体・芝・ダートのどれでも、2 着以内・3 着以内の 95% 下端が 0 を超えない。
3. 誰も見ていない 2015〜18 年だけでも、3 着以内の差(base と)の点推定が 0 未満。
4. 2026 年の新馬戦(登録版・v44 の形の上・2012〜25 年で学んだ木)でも、3 着以内の差の点推定が 0 未満。
第 2 段(第 1 段が通ったときだけ見る。1 着も動かす)。全部を満たせば 1 着も当てる:
5. 1 着の差の 95% 上端が、base との差でも、control との差でも 0 未満。芝・ダートのどちらでも 95% 下端が 0 を超えない。
6. 2026 年の 1 着の差の点推定が 0 以下。
第 1 段が落ちれば採らない。

注意:2019〜21 年は 12-20 の初出走の調べで、父の初出走の成績を一度見ている。期間そのものは他の候補の確認にも使っている。

    live/.venv/bin/python -m scripts.stable_base2007.sire_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.sire_confirm fit --arm sire --halves 2015-01 ...
    live/.venv/bin/python -m scripts.stable_base2007.sire_confirm learn
    live/.venv/bin/python -m scripts.stable_base2007.sire_confirm score --output artifacts/stable-base2007/sire/confirm-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import deep_confirm as DC
from . import deep_measure as DM
from . import entry_measure as E
from . import flow_measure as F
from . import place_stage as P
from . import pool_measure as PM
from . import run_years as Y
from . import second_stage_registered as R
from . import sire_measure as Q
from . import skb_after
from . import years_confirm as YC
from .build import require

ROOT = vl.ROOT
PROTOCOL = ROOT / "docs/validation-ledger/sire-newcomer-confirm-2015-2021.json"
FOLDER, FIXED = Q.HOME / "newcomer", Q.HOME / "newcomer/fixed"
ID = "sire-record-newcomer-races-2015-2021-and-2026"
HALVES = tuple(f"{y}-{m}" for y in range(2015, 2022) for m in ("01", "07"))
ARMS, PLACE = ("control", "sire"), ("top2_bce", "top3_bce")
CODE = (*Q.CODE, "scripts/stable_base2007/deep_confirm.py", "scripts/stable_base2007/years_confirm.py", "scripts/stable_base2007/sire_confirm.py")


def material():
    names = json.loads((Q.HOME / "names.json").read_text())
    return pd.read_parquet(Y.HOME / "rows.parquet"), np.load(Y.HOME / "form.npy"), names, np.load(Q.HOME / "x.npy", mmap_mode="r")


def newcomer(rows, own_runs):
    """True for every horse of a race in which nobody has run on the flat before."""
    return pd.Series(np.asarray(own_runs) == 0).groupby(rows.race_id.to_numpy()).transform("all").to_numpy()


def fit(arm, halves, threads=4):
    rows, form, names, x = material()
    x, folder = x[:, Q.used(names, arm)], FOLDER / arm
    folder.mkdir(parents=True, exist_ok=True)
    for half in halves:
        require(not (folder / f"{half}.parquet").exists(), "SIRE_CONFIRM_FIT_EXISTS")
        a, b = E.before(rows, half)
        train = rows.iloc[:a].reset_index(drop=True)
        late = train.half.isin(sorted(train.half.unique())[-2:]).to_numpy()
        models, rounds = E.learned(x[:a], train, form[:a], np.zeros((a, 2)), late, np.zeros((int(late.sum()), 2)), threads)
        out = rows.iloc[a:b][["race_id", "horse_id", "horse_number"]].astype(str)
        out.assign(**{k: m.predict(x[a:b], raw_score=True, num_threads=threads) if m else 0.0 for k, m in models.items()}).to_parquet(folder / f"{half}.parquet", index=False)
        (folder / f"{half}.json").write_text(json.dumps(rounds))
        print(dt.datetime.now().strftime("%H:%M:%S"), arm, half, rounds, flush=True)


def learn(threads=4):
    """The sire trees learned on all of 2012-2025 over v44's form, for 2026."""
    require(not FIXED.exists(), "SIRE_FIXED_EXISTS")
    rows, form, extra, t, _ = Y.material()
    names, x = json.loads((Q.HOME / "names.json").read_text()), np.load(Q.HOME / "x.npy")
    w = json.loads((YC.FIXED / "fixed.json").read_text())["coefficients"]
    start = np.concatenate([np.column_stack([PM.score_of(np.asarray(w[k]), tuple(np.asarray(z[i:i + Y.CHUNK]) for z in t), np.asarray(extra[i:i + Y.CHUNK]))
                                             for k in DM.KINDS]) for i in range(0, len(rows), Y.CHUNK)])
    late = rows.half.isin(YC.LATE).to_numpy()
    s = pd.concat([pd.read_parquet(E.scored(h)) for h in YC.LATE], ignore_index=True)
    s = s.set_index(R._key(s)).reindex(R._key(rows.loc[late]))[list(DM.KINDS)].to_numpy(float)
    require(np.isfinite(s).all(), "SIRE_CONFIRM_LATE_ROWS")
    models, rounds = E.learned(x[:, Q.used(names, "sire")], rows, np.asarray(form), start, late, s, threads)
    require(all(models.values()), "SIRE_CONFIRM_NO_TREES")
    FIXED.mkdir(parents=True)
    for k, m in models.items():
        m.save_model(FIXED / f"{k}.txt")
    (FIXED / "fixed.json").write_text(json.dumps({"rounds": rounds}))
    return rounds


def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not FOLDER.exists(), "SIRE_CONFIRM_EXISTS")
    develop, before = json.loads((Q.HOME / "measure-v1/report.json").read_text()), F.protocol(YC.PROTOCOL)
    p = seal({
        "schema": "stable-base2007-sire-newcomer-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "confirmation",
        "question": "does the record of the sire's other foals against the market's expectation improve races in which every horse is making its first start",
        "halves": list(HALVES), "recent": list(YC.RECENT), "form_and_rule": __doc__.split("\n\n    live/")[0], "develop": develop["report_sha"], "tape": R.tape()[1],
        "comparisons": 1, "files": {**before["files"], **{str(f.relative_to(ROOT)): file_sha(f) for f in (
            Q.HOME / "x.npy", Q.HOME / "names.json", Q.COLUMNS, E.COLUMNS, E.RACES, Y.HOME / "rows.parquet", Y.HOME / "form.npy")}},
        "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": p["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation", "question": p["question"],
        "periods": [{"from": "2015-01-01", "until": "2022-01-01"}, {"from": "2026-01-01", "until": "2026-11-02"}], "comparisons": 1, "protocol": p["protocol_sha"],
        "frozen_before_scoring": True, "result": None, "decision": None, "source": "artifacts/stable-base2007/sire/confirm-v1", "approximate": False,
        "note": "narrowed to first-start races after the 2022-2025 breakdown; the years served other candidates, and 2019-2021 first starts were looked at on 2026-12-20"})
    return p["protocol_sha"]


def moved(q, base, both):
    """{form: (values, races kept as base)}: `place` leaves the winner alone, `all` moves the three."""
    return {"place": Q.shown(q, base, np.column_stack([base[:, 0], both[:, 1:]])), "all": Q.shown(q, base, both)}


def verdict(place, every, control, old, recent):
    """(verdict, whether the winner moves too). `place`/`every`: against the base; `control`: {form: against the control}; `recent`: {form: 2026}."""
    high, low, point = (lambda v, m: v[m]["ci95"][1]), (lambda v, m: v[m]["ci95"][0]), (lambda v, m: v[m]["delta"])
    v = place["versus_base"]
    good = (high(v, "top3_bce") < 0 and high(control["place"], "top3_bce") < 0 and point(v, "top2_bce") <= 0
            and not any(low(place[k], m) > 0 for k in ("versus_base", "turf", "dirt") for m in PLACE)
            and point(old, "top3_bce") < 0 and point(recent["place"], "top3_bce") < 0)
    winner = (good and high(every["versus_base"], "winner_nll") < 0 and high(control["all"], "winner_nll") < 0
              and not any(low(every[k], "winner_nll") > 0 for k in ("turf", "dirt")) and point(recent["all"], "winner_nll") <= 0)
    return ("IMPROVES" if good else "NOT_CONFIRMED"), bool(winner)


def _direct(q, form, s):
    return skb_after.direct(q, form, pd.DataFrame(s, columns=["win", "top3"]), 1.0)


def recent(threads=4):
    """(newcomer rows of 2026, {base, sire}) over v44's form."""
    rows, v36, x, t, new = YC.material()
    s = DC.scored(json.loads((YC.FIXED / "fixed.json").read_text()), YC.FIXED, x, t, new)
    races = pd.read_parquet(E.RACES, columns=["race_id", "distance", "track_code"]).drop_duplicates("race_id")
    made, own = E.columns(rows, v36, pd.read_parquet(E.COLUMNS), races)
    names, own = Q.columns(rows, Q.context_of(made, own), pd.read_parquet(Q.COLUMNS))
    require(names == json.loads((Q.HOME / "names.json").read_text()), "SIRE_CONFIRM_COLUMNS")
    more = np.column_stack([lgb.Booster(model_file=str(FIXED / f"{k}.txt")).predict(own[:, Q.used(names, "sire")], raw_score=True, num_threads=threads) for k in DM.KINDS])
    m = newcomer(rows, own[:, names.index("own_runs")])
    return rows.loc[m].reset_index(drop=True), {"base": _direct(rows, v36, s)[m], "sire": _direct(rows, v36, s + more)[m]}


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists() and R.tape()[1] == p["tape"], "SIRE_CONFIRM_OUTPUT")
    rows, form, names, x = material()
    m = rows.half.isin(HALVES).to_numpy() & newcomer(rows, x[:, names.index("own_runs")])
    data, _ = P.frame()
    data = data.set_index(R._key(data)).loc[R._key(rows.loc[m])].reset_index(drop=True)
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    base, v = form[m], {}
    for a in ARMS:
        s = pd.concat([pd.read_parquet(FOLDER / a / f"{h}.parquet") for h in HALVES], ignore_index=True)
        s = s.set_index(R._key(s)).reindex(R._key(data))[list(DM.KINDS)].to_numpy(float)
        require(np.isfinite(s).all(), "SIRE_CONFIRM_ROWS")
        v[a] = moved(data, base, _direct(data, base, s))
    part = lambda a, b, k: P.compare(data.loc[k].reset_index(drop=True), a[k], b[k])[0]  # noqa: E731
    every, old = np.ones(len(data), bool), data.half.lt("2019").to_numpy()
    out = {f: {"versus_base": part(base, v["sire"][f][0], every), **{t: part(base, v["sire"][f][0], data.track.eq(t).to_numpy()) for t in ("turf", "dirt")},
               "versus_control": part(v["control"][f][0], v["sire"][f][0], every), "control_versus_base": part(base, v["control"][f][0], every),
               "2015_2018": part(base, v["sire"][f][0], old), "2019_2021": part(base, v["sire"][f][0], ~old),
               "by_year": {y: part(base, v["sire"][f][0], data.half.str[:4].eq(y).to_numpy()) for y in sorted(data.half.str[:4].unique())}} for f in ("place", "all")}
    now, n = recent()
    late = {f: z for f, z in moved(now, n["base"], n["sire"]).items()}
    late_out = {f: P.compare(now, n["base"], z[0])[0] for f, z in late.items()}
    result, winner = verdict(out["place"], out["all"], {f: out[f]["versus_control"] for f in out}, out["place"]["2015_2018"], late_out)
    report = seal({"schema": "stable-base2007-sire-newcomer-confirm-report-v1", "protocol_sha": p["protocol_sha"], "verdict": result, "winner_too": winner,
                   "races": int(data.race_id.nunique()), "races_2026": int(now.race_id.nunique()), "races_kept_as_base": {**{f: v["sire"][f][1] for f in out}, **{f"2026:{f}": z[1] for f, z in late.items()}},
                   "rounds": {a: {h: json.loads((FOLDER / a / f"{h}.json").read_text()) for h in HALVES} for a in ARMS}, "forms": out, "recent": late_out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    shown = out["all" if winner else "place"]["versus_base"]
    label = vl.close(ID, result, {k: [z["delta"], *z["ci95"]] for k, z in shown.items() if winner or k in PLACE},
                     ("goes on to a production design: " + ("three heads" if winner else "place heads only")) if result == "IMPROVES" else "closed")
    return report, label


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    sub.add_parser("learn")
    f = sub.add_parser("fit")
    f.add_argument("--arm", required=True, choices=ARMS)
    f.add_argument("--halves", required=True, nargs="+", choices=HALVES)
    sub.add_parser("score").add_argument("--output", required=True)
    a, threads = p.parse_args(argv), int(os.environ.get("OMP_NUM_THREADS", 4))
    if a.command == "freeze":
        print(freeze())
        return
    F.protocol(PROTOCOL)
    if a.command == "learn":
        print(learn(threads))
    elif a.command == "fit":
        fit(a.arm, a.halves, threads)
    else:
        r, label = score(a.output)
        print(r["verdict"], label, "winner too:", r["winner_too"], r["races"], r["races_2026"], r["races_kept_as_base"])
        for form, v in r["forms"].items():
            print(form, *(f"\n   {k} {P.brief(z)}" for k, z in v.items() if k != "by_year"), *(f"\n   {y} {P.brief(z)}" for y, z in v["by_year"].items()))
            print("   2026", P.brief(r["recent"][form]))
        print(r["rounds"])


if __name__ == "__main__":
    main()
