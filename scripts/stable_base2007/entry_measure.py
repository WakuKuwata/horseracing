"""出走条件 24 列と「市場の見込みとの差の実績」21 列を、v44 の形の上に足すと良くなるか(2026-12-23・開発)。

列は回収率ループの第 18 回(scripts/roi_loop/info_screen/cond.py)と同じ。どちらも前日までに決まり、当日のオッズは使わない。
過去の確定オッズは、7 日以上前の走の見込みとしてだけ使う。2007〜10 年に後付けの値があった厩舎ランクは外す。

- base(相手):v44 の形(run_years の long_more の点数)。
- control:base に、新しい列を入れない小さな木を足す(どの案も持つ 6 列だけ:芝ダート・距離・競馬場・頭数・今の形の 1 着と 3 着以内の確率)。採らない。段を足したこと自体の効き目を測る対照。
- entry / record / both:6 列に、出走条件 / 実績 / 両方を足した木を足す。

木は 2012 年から、採点する半期の前までの 1 頭 1 行で学ぶ。出発点は、その半期の v44 の形の足し算の点数。
木の本数は、直前の 2 つの半期で、その時点より前だけで学んだ v44 の形の点数の上に足して決める(2021 年は v42 の形の点数)。重みは 1 で固定。
採点は 2022-01〜2025-12。

合格の条件(案が 3 つなので、1 着の区間は 98.3% 相当に広げて見る。95% の幅の 1.2214 倍):
1. 1 着の差の、広げた上端が 0 未満。2 着以内・3 着以内の差の点推定が 0 以下。
2. 全体・芝・ダートのどれでも、3 つの指標の 95% 下端が 0 を超えない。
3. 1 着の差が、4 年のうち 3 年以上で 0 未満。2024 年と 2025 年はどちらも 0 未満。
4. 登録版(v33)の上の 2024〜25 年でも、1 着の差が 0 未満。
5. control との 1 着の差の 95% 上端が 0 未満。
合格した中で 1 着の差が一番小さい案を選ぶ。合格がなければ採らない。

注意:採点する年も学ぶ年も、前に何度も見た年。同じ列は別のモデルで 2010〜26 年の採点に使われた。ここは開発だけで、採否は 2026 年で別に確かめる。

    live/.venv/bin/python -m scripts.stable_base2007.entry_measure arrays
    live/.venv/bin/python -m scripts.stable_base2007.entry_measure starts
    live/.venv/bin/python -m scripts.stable_base2007.entry_measure freeze
    live/.venv/bin/python -m scripts.stable_base2007.entry_measure fit --arm both --halves 2022-01 ...
    live/.venv/bin/python -m scripts.stable_base2007.entry_measure score --output artifacts/stable-base2007/entry/measure-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import deep_measure as DM
from . import flow_measure as F
from . import place_stage as P
from . import pool_measure as PM
from . import run_deep as D
from . import run_years as Y
from . import second_stage_registered as R
from . import skb_after
from . import skb_measure as M
from . import weight_measure as WM
from .build import require

ROOT = vl.ROOT
HOME = ROOT / "artifacts/stable-base2007/entry"
COLUMNS = ROOT / "artifacts/roi_loop/info_screen/r18/features.parquet"
RACES = ROOT / "artifacts/roi_loop/timed/root/artifacts/roi_loop/limited/table-2026/horses.parquet"
PROTOCOL = ROOT / "docs/validation-ledger/entry-develop-2022-2025.json"
ID = "entry-and-market-record-over-v44-form-2022-2025"
HALVES, LATE, WIDER = Y.HALVES, Y.LATE, Y.WIDER
CONTEXT = ("track", "distance", "venue", "runners", "form_win", "form_top3")
HINDSIGHT = ("a_stable_rank",)
ARMS = {"control": (), "entry": ("a_",), "record": ("b_",), "both": ("a_", "b_")}
CANDIDATES = ("entry", "record", "both")
MOST = 400
CODE = (*Y.CODE, "scripts/stable_base2007/entry_measure.py", "scripts/roi_loop/info_screen/cond.py")


# ---------------------------------------------------------------- the material
def columns(rows, form, table, races):
    """(names, float32 matrix) of `rows`: CONTEXT, then the entry and record columns; every row must be in both tables."""
    key = ["race_id", "horse_id"]
    names = [n for n in table.columns if n[:2] in ("a_", "b_") and n not in HINDSIGHT]
    text = lambda d: d.assign(**{k: d[k].astype(str) for k in d.columns.intersection(key)})  # noqa: E731
    q = text(rows[key]).merge(text(table[[*key, *names]]), on=key, how="left", validate="one_to_one", indicator="found")
    q = q.merge(text(races), on="race_id", how="left", validate="many_to_one")
    require(len(q) == len(rows) and (q.found == "both").mean() > 0.999 and q.track_code.isin([1, 2]).all() and q.distance.notna().all(), "ENTRY_ROWS")
    context = np.column_stack([q.track_code, q.distance, q.race_id.str[4:6].astype(int), q.groupby("race_id").horse_id.transform("size"),
                               P._logit(np.clip(form[:, [0, 2]], 1e-9, 1 - 1e-9))])
    return [*CONTEXT, *names], np.column_stack([context, q[names].to_numpy(float)]).astype("float32")


def arrays(home=HOME):
    require(not home.exists(), "ENTRY_EXISTS")
    rows = pd.read_parquet(Y.HOME / "rows.parquet")
    races = pd.read_parquet(RACES, columns=["race_id", "distance", "track_code"]).drop_duplicates("race_id")
    names, x = columns(rows, np.load(Y.HOME / "form.npy"), pd.read_parquet(COLUMNS), races)
    home.mkdir(parents=True)
    np.save(home / "x.npy", x)
    (home / "names.json").write_text(json.dumps(names))
    return {"rows": len(x), "columns": len(names), "filled": {n: round(float(v), 3) for n, v in zip(names, np.isfinite(x).mean(0), strict=True) if v < 0.9}}


def before(rows, half):
    """How many of the first rows are before `half`, and with it."""
    return np.searchsorted(rows.half.to_numpy(str), [half, half + "~"])


def starts(home=HOME):
    """The additive score of v44's form for every row up to each scored half, from that half's own coefficients."""
    rows, _, extra, t, _ = Y.material()
    (home / "starts").mkdir()
    for half in HALVES:
        b = before(rows, half)[1]
        w = json.loads((Y.HOME / "develop/long_more" / f"{half}.json").read_text())["coefficients"]
        parts = [[PM.score_of(np.asarray(w[k]), tuple(np.asarray(z[i:i + Y.CHUNK]) for z in t), np.asarray(extra[i:i + Y.CHUNK])) for k in DM.KINDS]
                 for i in range(0, b, Y.CHUNK)]
        s = np.concatenate([np.column_stack(p) for p in parts])[:b]
        np.save(home / "starts" / f"{half}.npy", s)
        print(dt.datetime.now().strftime("%H:%M:%S"), half, s.shape, flush=True)


def scored(half):
    """v44's form as it stood for `half`, learned before it (v42's form for 2021)."""
    folder = Y.HOME / "develop/long_more" if half in HALVES else D.HOME / "develop/both"
    return folder / f"{half}.parquet"


# ---------------------------------------------------------------- the fit
def learned(x, rows, form, start, late, late_score, threads):
    """({kind: booster or None}, {kind: rounds}) from `rows` (all before the scored half); `late` marks the last two halves."""
    def of(m, kind, offset):
        loss, size, curve = Y.losses(rows.loc[m].reset_index(drop=True), form[m], np.ones(int(m.sum())))[kind]
        n = int(m.sum())
        return x[m], D.Tree(np.arange(n), np.ones(n), n), DM.from_(loss, offset), curve, size

    models, rounds, every = {}, {}, np.ones(len(rows), bool)
    for i, kind in enumerate(DM.KINDS):
        seen = Y.watched(of(~late, kind, start[~late, i]), of(late, kind, late_score[:, i])[:3], MOST, threads)
        rounds[kind] = int(np.argmin(seen))
        models[kind] = D.boost(*of(every, kind, start[:, i]), rounds[kind], threads=threads)[0] if rounds[kind] else None
    return models, rounds


def fit(arm, halves, home=HOME, threads=4):
    rows, form = pd.read_parquet(Y.HOME / "rows.parquet"), np.load(Y.HOME / "form.npy")
    names = json.loads((home / "names.json").read_text())
    use = [i for i, n in enumerate(names) if n in CONTEXT or n[:2] in ARMS[arm]]
    x = np.load(home / "x.npy", mmap_mode="r")[:, use]
    folder = home / "develop" / arm
    folder.mkdir(parents=True, exist_ok=True)
    for half in halves:
        require(not (folder / f"{half}.parquet").exists(), "ENTRY_FIT_EXISTS")
        a, b = before(rows, half)
        train, start = rows.iloc[:a].reset_index(drop=True), np.load(home / "starts" / f"{half}.npy")
        last = sorted(train.half.unique())[-2:]
        late = train.half.isin(last).to_numpy()
        s = pd.concat([pd.read_parquet(scored(h)) for h in last], ignore_index=True)
        s = s.set_index(R._key(s)).reindex(R._key(train.loc[late]))[list(DM.KINDS)].to_numpy(float)
        require(np.isfinite(s).all(), "ENTRY_LATE_ROWS")
        models, rounds = learned(x[:a], train, form[:a], start[:a], late, s, threads)
        out = rows.iloc[a:b][["race_id", "horse_id", "horse_number"]].astype(str)
        out = out.assign(**{k: m.predict(x[a:b], raw_score=True, num_threads=threads) if m else 0.0 for k, m in models.items()})
        gain = {k: dict(sorted(zip([names[i] for i in use], m.feature_importance("gain").round().tolist(), strict=True), key=lambda v: -v[1])) if m else {}
                for k, m in models.items()}
        (folder / f"{half}.json").write_text(json.dumps({"rounds": rounds, "gain": gain}))
        out.to_parquet(folder / f"{half}.parquet", index=False)
        print(dt.datetime.now().strftime("%H:%M:%S"), arm, half, rounds, flush=True)


# ---------------------------------------------------------------- the protocol and the scores
def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not (HOME / "develop").exists(), "ENTRY_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-entry-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "selection",
        "question": "do the entry conditions and the record against the market's expectation add to v44's form",
        "arms": {"candidates": list(CANDIDATES), "control": "control", "reference": "v44's form"}, "columns": json.loads((HOME / "names.json").read_text()),
        "left_out": list(HINDSIGHT), "trees": D.TREE, "rounds_at_most": MOST, "patience": Y.PATIENCE, "interval_wider": WIDER, "halves": list(HALVES),
        "form_and_rule": __doc__.split("\n\n    live/")[0],
        "files": {str(f.relative_to(ROOT)): file_sha(f) for f in (
            HOME / "x.npy", HOME / "names.json", Y.HOME / "rows.parquet", Y.HOME / "form.npy", *(HOME / "starts" / f"{h}.npy" for h in HALVES),
            *(scored(h) for h in ("2021-01", "2021-07", *HALVES)))},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection", "question": body["question"],
        "periods": [{"from": "2012-01-01", "until": "2026-01-01"}], "comparisons": len(CANDIDATES), "protocol": body["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": "artifacts/stable-base2007/entry/measure-v1", "approximate": False,
        "note": "seen period; development only. The same columns were scored on 2010-2026 in another model (roi-loop round 18)"})
    return body["protocol_sha"]


def passes(own, late, years, control):
    v = own["versus_base"]
    delta, (low, high) = v["winner_nll"]["delta"], v["winner_nll"]["ci95"]
    require(low <= delta <= high, "ENTRY_INTERVAL")
    down = {y: z["winner_nll"]["delta"] < 0 for y, z in years.items()}
    return bool(delta + (high - delta) * WIDER < 0 and all(v[m]["delta"] <= 0 for m in R.METRICS)
                and not any(own[k][m]["ci95"][0] > 0 for k in ("versus_base", "turf", "dirt") for m in R.METRICS)
                and sum(down.values()) >= 3 and down["2024"] and down["2025"]
                and late["versus_base"]["winner_nll"]["delta"] < 0 and control["winner_nll"]["ci95"][1] < 0)


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "ENTRY_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    read = lambda files: (lambda s: s.set_index(R._key(s))[list(DM.KINDS)])(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True))  # noqa: E731
    base = read([scored(h) for h in HALVES])
    scores = {"base": base, **{a: base + read([HOME / "develop" / a / f"{h}.parquet" for h in HALVES]).reindex(base.index) for a in ARMS}}
    require(all(s.index.is_unique and s.notna().all().all() for s in scores.values()), "ENTRY_KEYS")
    registered = R.tape()[0]
    registered = registered.loc[registered.track.ne("obstacle") & registered.half.isin(LATE)].reset_index(drop=True)
    out, years, control = {}, {}, {}
    for name, q, prefix, halves in (("foundation_2022_2025", data.loc[data.half.isin(HALVES)].reset_index(drop=True), "", HALVES),
                                    ("registered_2024_2025", registered, "new_", LATE)):
        v36, v = F.values(q, prefix, halves, {"base": M.home("base")}, WM.text(q))["base"], {}
        for a, s in scores.items():
            s = s.reindex(R._key(q))
            require(s.win.notna().all(), "ENTRY_ROWS")
            v[a] = skb_after.direct(q, v36, pd.DataFrame({"win": s.win.to_numpy(), "top3": s.place.to_numpy()}), 1.0)
        out[name] = F.compared(q, v, ("base", *ARMS))
        if not years:
            year = q.half.str[:4].to_numpy()
            years = {a: {y: P.compare(q.loc[year == y].reset_index(drop=True), v["base"][year == y], v[a][year == y])[0] for y in sorted(set(year))} for a in ARMS}
            control = {a: P.compare(q, v["control"], v[a])[0] for a in CANDIDATES}
    own, late = out["foundation_2022_2025"], out["registered_2024_2025"]
    good = [a for a in CANDIDATES if passes(own[a], late[a], years[a], control[a])]
    chosen = min(good, key=lambda a: own[a]["versus_base"]["winner_nll"]["delta"]) if good else None
    fits = {a: {h: json.loads((HOME / "develop" / a / f"{h}.json").read_text()) for h in HALVES} for a in ARMS}
    report = seal({"schema": "stable-base2007-entry-measure-v1", "protocol_sha": p["protocol_sha"], "passed": good, "chosen": chosen,
                   "races": int(data.race_id[data.half.isin(HALVES)].nunique()), "verdict": "CONTINUE" if good else "CLOSED", "by_year": years,
                   "versus_control": control, "fits": fits, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.close(ID, "OTHER", {f"{a}:{m}": [v["delta"], *v["ci95"]] for a in CANDIDATES for m, v in own[a]["versus_base"].items()},
             f"goes on: {chosen}" if chosen else "closed in development")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("arrays", "starts", "freeze"):
        sub.add_parser(name)
    f = sub.add_parser("fit")
    f.add_argument("--arm", required=True, choices=ARMS)
    f.add_argument("--halves", required=True, nargs="+", choices=HALVES)
    f.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", 4)))
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command in ("arrays", "starts", "freeze"):
        print({"arrays": arrays, "starts": starts, "freeze": freeze}[a.command]())
    elif a.command == "fit":
        F.protocol(PROTOCOL)
        fit(a.arm, a.halves, threads=a.threads)
    else:
        r = score(a.output)
        print(r["verdict"], r["chosen"], r["passed"], r["races"])
        for name in ("foundation_2022_2025", "registered_2024_2025"):
            for arm, v in r[name].items():
                print(name, arm, *(f"\n   {k} {P.brief(z)}" for k, z in v.items() if k != "by_half"))
        for arm in ARMS:
            print(arm, {h: v["rounds"] for h, v in r["fits"][arm].items()}, *(f"\n  {y} {P.brief(v)}" for y, v in r["by_year"][arm].items()))
        for arm, v in r["versus_control"].items():
            print(arm, "versus control", P.brief(v))


if __name__ == "__main__":
    main()
