"""過去走を読む足し算の係数を、芝とダートで分けて学ぶと良くなるか(2026-12-23・開発)。

v44 の形(run_years の long_more)は、過去走の重みの付け方(θ・κ)と値の係数(β)・持ち越しの 4 列の係数を、芝・ダート共通の 1 組で学ぶ。
今回が芝かダートかを知っているのは後ろの木だけ。入力・式・縮め方・学ぶ年(2012 年〜採点する半期の前)は変えず、係数だけを分ける。

- common(相手):v44 の形。run_years の long_more をそのまま使う。
- split(案):芝のレースとダートのレースで、係数を別々に学ぶ。木は 1 つのまま、分けた点数の上で学び直す(400 本まで)。
- random(対照):レースを番号の sha で 2 組に分けて、同じように別々に学ぶ。採らない。

確率の順序が崩れるレースは common の値のままにする。採点は 2022-01〜2025-12(8 半期・それぞれより前だけで学ぶ)。

第 1 段(木を足す前の、足し算の点数だけどうし)。次のどちらかなら、木を学ばずに終える(不合格):
- split と common の 1 着の差の点推定が −0.0005 より大きい。
- split と random の 1 着の差の点推定が 0 以上。
第 2 段(木まで入れた形)。全部を満たせば合格:
1. 1 着の差の 95% 上端が 0 未満。2 着以内・3 着以内の差の点推定が 0 以下。
2. 全体・芝・ダートのどれでも、3 つの指標の 95% 下端が 0 を超えない。
3. 1 着の差が、4 年のうち 3 年以上で 0 未満。
4. 登録版(v33)の上の 2024〜25 年でも、1 着の差が 0 未満。
5. random との 1 着の差の 95% 上端が 0 未満。

注意:何度も見た年。芝とダートで分ける考えは、同じ年を含む測定の内訳(計画書 §32)から出た。

    live/.venv/bin/python -m scripts.stable_base2007.run_split freeze
    live/.venv/bin/python -m scripts.stable_base2007.run_split additive --arm split --halves 2022-01 ...
    live/.venv/bin/python -m scripts.stable_base2007.run_split first --output artifacts/stable-base2007/run-split/first-v1
    live/.venv/bin/python -m scripts.stable_base2007.run_split trees --arm split --halves 2022-01 ...     # 第 1 段が通ったときだけ
    live/.venv/bin/python -m scripts.stable_base2007.run_split score --output artifacts/stable-base2007/run-split/measure-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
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
from . import sire_measure as Q
from . import skb_after
from . import skb_measure as M
from . import weight_measure as WM
from .build import require

ROOT = vl.ROOT
HOME = ROOT / "artifacts/stable-base2007/run-split"
COMMON = Y.HOME / "develop/long_more"
PROTOCOL = ROOT / "docs/validation-ledger/run-split-develop-2022-2025.json"
ID = "run-reading-coefficients-by-surface-2022-2025"
HALVES, LATE, FITS = Y.HALVES, Y.LATE, ("split", "random")
ENOUGH = -0.0005
CODE = (*Q.CODE, "scripts/stable_base2007/run_split.py")


def groups(rows, arm, track):
    """0 or 1 of every horse; the same for the whole race. `track`: 1 turf, 2 dirt, in the order of `rows`."""
    if arm == "split":
        require(np.isin(track, (1, 2)).all(), "SPLIT_TRACK")
        g = np.asarray(track).astype(int) - 1
    else:
        code, races = pd.factorize(rows.race_id.astype(str))
        g = np.array([hashlib.sha256(r.encode()).digest()[0] & 1 for r in races])[code]
    require((pd.Series(g).groupby(rows.race_id.to_numpy()).nunique() == 1).all(), "SPLIT_RACE")
    return g


def in_blocks(w, t, x):
    return np.concatenate([PM.score_of(w, tuple(np.asarray(z[i:i + Y.CHUNK]) for z in t), np.asarray(x[i:i + Y.CHUNK])) for i in range(0, len(x), Y.CHUNK)])


def by_group(coefficients, g, t, x, of):
    """`of(w, t, x)` of every row with the coefficients of its own group."""
    out = None
    for k in (0, 1):
        m = g == k
        v = of(np.asarray(coefficients[k]), tuple(z[m] for z in t), x[m])
        out = np.empty((len(g), *v.shape[1:])) if out is None else out
        out[m] = v
    return out


def track_of():
    return np.load(Q.HOME / "x.npy", mmap_mode="r")[:, 0]


def additive(arm, halves, threads=4):
    rows, form, x, t, _ = Y.material()
    g, folder = groups(rows, arm, track_of()), HOME / "additive" / arm
    folder.mkdir(parents=True, exist_ok=True)
    for half in halves:
        require(not (folder / f"{half}.json").exists(), "SPLIT_FIT_EXISTS")
        a, b = np.searchsorted(rows.half.to_numpy(str), [half, half + "~"])
        w = {k: [] for k in DM.KINDS}
        for i in (0, 1):
            m = np.flatnonzero(g[:a] == i)
            own, ex, train = tuple(z[m] for z in t), x[m], rows.iloc[m].reset_index(drop=True)
            loss = Y.losses(train, form[m], np.ones(len(m)))
            for k in DM.KINDS:
                w[k].append(Y.pooled_fit(own, ex, *loss[k][:2], threads=threads))
            del own
        own, ex = tuple(np.asarray(z[a:b]) for z in t), np.asarray(x[a:b])
        rows.iloc[a:b][["race_id", "horse_id", "horse_number"]].astype(str).assign(
            **{k: by_group(w[k], g[a:b], own, ex, PM.score_of) for k in DM.KINDS}).to_parquet(folder / f"{half}.parquet", index=False)
        (folder / f"{half}.json").write_text(json.dumps({k: [z.tolist() for z in v] for k, v in w.items()}))
        print(dt.datetime.now().strftime("%H:%M:%S"), arm, half, flush=True)


def common(half):
    """The additive scores alone of v44's form for `half`."""
    rows, _, x, t, _ = Y.material()
    a, b = np.searchsorted(rows.half.to_numpy(str), [half, half + "~"])
    w = json.loads((COMMON / f"{half}.json").read_text())["coefficients"]
    return rows.iloc[a:b][["race_id", "horse_id", "horse_number"]].astype(str).assign(
        **{k: in_blocks(np.asarray(w[k]), tuple(z[a:b] for z in t), x[a:b]) for k in DM.KINDS})


def trees(arm, halves, threads=4):
    require(json.loads((HOME / "first-v1/report.json").read_text())["goes_on"], "SPLIT_FIRST_STEP")
    rows, form, x, t, today = Y.material()
    g, folder = groups(rows, arm, track_of()), HOME / "develop" / arm
    folder.mkdir(parents=True, exist_ok=True)
    for half in halves:
        require(not (folder / f"{half}.parquet").exists(), "SPLIT_FIT_EXISTS")
        a, b = np.searchsorted(rows.half.to_numpy(str), [half, half + "~"])
        q, w = rows.iloc[:b].reset_index(drop=True), json.loads((HOME / "additive" / arm / f"{half}.json").read_text())
        tb, xb = tuple(np.asarray(z[:b]) for z in t), np.asarray(x[:b])
        start = {k: by_group(w[k], g[:b], tb, xb, in_blocks) for k in DM.KINDS}
        row, run, pairs = D.pairs(tb, today[:b], tb[3] > 0)
        share = {k: by_group(w[k], g[:b], tb, xb, lambda v, z, e: D.shares(v[e.shape[1]:], z))[row, run] for k in DM.KINDS}
        del tb
        made, rounds = Y.grown(half, q, np.asarray(form[:b]), np.ones(b), start, share, pairs, row, threads, (Y.MORE,))
        q.iloc[a:][["race_id", "horse_id", "horse_number"]].astype(str).assign(**{k: start[k][a:] + made[Y.MORE][k] for k in DM.KINDS}).to_parquet(
            folder / f"{half}.parquet", index=False)
        (folder / f"{half}.json").write_text(json.dumps(rounds[Y.MORE]))
        print(dt.datetime.now().strftime("%H:%M:%S"), arm, half, rounds[Y.MORE], flush=True)


def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not HOME.exists(), "SPLIT_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-run-split-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "selection",
        "question": "does learning the additive reading of past runs separately on turf and dirt improve v44's form",
        "arms": {"candidates": ["split"], "control": "random", "reference": "common"}, "enough_in_the_first_step": ENOUGH, "rounds_at_most": Y.MORE,
        "halves": list(HALVES), "form_and_rule": __doc__.split("\n\n    live/")[0],
        "files": {str(f.relative_to(ROOT)): file_sha(f) for f in (
            *(Y.HOME / f"{k}.npy" for k in Y.PARTS), Y.HOME / "rows.parquet", Q.HOME / "x.npy", *(COMMON / f"{h}.{e}" for h in HALVES for e in ("json", "parquet")))},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection", "question": body["question"],
        "periods": [{"from": "2012-01-01", "until": "2026-01-01"}], "comparisons": 1, "protocol": body["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": "artifacts/stable-base2007/run-split", "approximate": False,
        "note": "seen period; development only, in two steps (additive scores first)"})
    return body["protocol_sha"]


def passes(own, late, years, control):
    v = own["versus_base"]
    return bool(v["winner_nll"]["ci95"][1] < 0 and all(v[m]["delta"] <= 0 for m in R.METRICS)
                and not any(own[k][m]["ci95"][0] > 0 for k in ("versus_base", "turf", "dirt") for m in R.METRICS)
                and sum(z["winner_nll"]["delta"] < 0 for z in years.values()) >= 3
                and late["versus_base"]["winner_nll"]["delta"] < 0 and control["winner_nll"]["ci95"][1] < 0)


def goes_on(own, control):
    return bool(own["versus_base"]["winner_nll"]["delta"] <= ENOUGH and control["winner_nll"]["delta"] < 0)


def values(q, prefix, halves, scores):
    """({arm: n x 3}, {arm: races left as the reference})."""
    v36, v, kept = F.values(q, prefix, halves, {"base": M.home("base")}, WM.text(q))["base"], {}, {}
    for a, s in scores.items():
        s = s.reindex(R._key(q))
        require(np.isfinite(s.to_numpy(float)).all(), "SPLIT_ROWS")
        v[a] = skb_after.direct(q, v36, pd.DataFrame({"win": s.win.to_numpy(), "top3": s.place.to_numpy()}), 1.0)
        if a != "base":
            v[a], kept[a] = Q.shown(q, v["base"], v[a])
    return v, kept


def keyed(tables):
    s = pd.concat(tables, ignore_index=True)
    s.index = R._key(s)
    require(s.index.is_unique, "SPLIT_KEYS")
    return s[list(DM.KINDS)]


def report_of(scores, output, step):
    """The comparisons of either step."""
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "SPLIT_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    data = data.loc[data.half.isin(HALVES)].reset_index(drop=True)
    v, kept = values(data, "", HALVES, scores)
    own, year = F.compared(data, v, ("base", *FITS)), data.half.str[:4].to_numpy()
    body = {"schema": f"stable-base2007-run-split-{step}-v1", "protocol_sha": p["protocol_sha"], "races": int(data.race_id.nunique()), "races_kept_as_base": kept,
            "foundation_2022_2025": own, "split_versus_random": P.compare(data, v["random"], v["split"])[0],
            "by_year": {y: P.compare(data.loc[year == y].reset_index(drop=True), v["base"][year == y], v["split"][year == y])[0] for y in sorted(set(year))}}
    if step == "first":
        body["goes_on"] = goes_on(own["split"], body["split_versus_random"])
        done, verdict = not body["goes_on"], "closed in development: the additive step"
    else:
        r = R.tape()[0]
        r = r.loc[r.track.ne("obstacle") & r.half.isin(LATE)].reset_index(drop=True)
        body["registered_2024_2025"] = F.compared(r, values(r, "new_", LATE, scores)[0], ("base", *FITS))
        body["passed"] = passes(own["split"], body["registered_2024_2025"]["split"], body["by_year"], body["split_versus_random"])
        done, verdict = True, "goes on: split" if body["passed"] else "closed in development"
        body["rounds"] = {a: {h: json.loads((HOME / "develop" / a / f"{h}.json").read_text()) for h in HALVES} for a in FITS}
    report = seal(body, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    if done:
        vl.close(ID, "OTHER", {f"split:{m}": [z["delta"], *z["ci95"]] for m, z in own["split"]["versus_base"].items()}, verdict)
    return report


def first(output):
    return report_of({"base": keyed([common(h) for h in HALVES]), **{a: keyed([pd.read_parquet(HOME / "additive" / a / f"{h}.parquet") for h in HALVES]) for a in FITS}}, output, "first")


def score(output):
    return report_of({"base": keyed([pd.read_parquet(COMMON / f"{h}.parquet") for h in HALVES]),
                      **{a: keyed([pd.read_parquet(HOME / "develop" / a / f"{h}.parquet") for h in HALVES]) for a in FITS}}, output, "measure")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    for name in ("additive", "trees"):
        f = sub.add_parser(name)
        f.add_argument("--arm", required=True, choices=FITS)
        f.add_argument("--halves", required=True, nargs="+", choices=HALVES)
    for name in ("first", "score"):
        sub.add_parser(name).add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(freeze())
        return
    F.protocol(PROTOCOL)
    if a.command in ("additive", "trees"):
        {"additive": additive, "trees": trees}[a.command](a.arm, a.halves, int(os.environ.get("OMP_NUM_THREADS", 4)))
        return
    r = {"first": first, "score": score}[a.command](a.output)
    print("goes on" if r.get("goes_on") else "PASSED" if r.get("passed") else "CLOSED", r["races"], r["races_kept_as_base"], r.get("rounds", ""))
    for name in ("foundation_2022_2025", "registered_2024_2025"):
        for arm, v in r.get(name, {}).items():
            print(name, arm, *(f"\n   {k} {P.brief(z)}" for k, z in v.items() if k != "by_half"))
    print("split versus random", P.brief(r["split_versus_random"]), *(f"\n  {y} {P.brief(v)}" for y, v in r["by_year"].items()))


if __name__ == "__main__":
    main()
