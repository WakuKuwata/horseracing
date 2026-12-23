"""新しい情報のない小さな段を、1 着だけに当てると良くなるか(2026-12-23・確認)。

候補:父の産駒の測定(sire_measure)で比べる相手に置いた control の段。入力は 7 列だけ(芝ダート・距離・競馬場・頭数・v36 の形の 1 着と 3 着以内の確率・
その馬の過去の平地の走数)。木の作り方・重み 1 は変えない。**1 着だけに当て、2 着以内・3 着以内は動かさない。**
1 着の確率が 2 着以内の確率を超える馬がいるレースは、相手の値のままにする(本番の扱い)。

2 つの期間:
- old = 2012〜2018 年・土台の予測の上。相手は v42 の形(係数と木は 2019〜25 年で学んだ 1 組。v44 はこの期間を学習に使っているので使えない)。段も 2019〜25 年だけで学ぶ。
- recent = 2026-01〜2026-11-01・登録版(v33)の上。相手は v44 の形。段は 2012〜25 年で学ぶ。
木の本数はどちらも 2025 年で決める。

次をすべて満たせば IMPROVES、そうでなければ NOT_CONFIRMED:
1. old で 1 着の差の 95% 上端が 0 未満。
2. old で、芝・ダートのどちらでも 95% 下端が 0 を超えず、7 年のうち 5 年以上で点推定が 0 未満。
3. recent で 1 着の差の点推定が 0 未満。

注意:
- この段は、2022〜25 年の測定で相手として置いたものが 2 回とも良かったのを見て候補にした。
- どちらの期間も前の候補の確認で使っている。old は学んだ期間より前なので、当時に使えた係数ではない。
- recent は約 2,700 レースで、−0.002 ほどの差は区間だけでは見分けられない(2022〜25 年の幅から見て、95% の幅は ±0.003 ほど)。だから recent は向きだけを見る。

    live/.venv/bin/python -m scripts.stable_base2007.winner_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.winner_confirm learn --period old
    live/.venv/bin/python -m scripts.stable_base2007.winner_confirm learn --period recent
    live/.venv/bin/python -m scripts.stable_base2007.winner_confirm score --output artifacts/stable-base2007/winner-stage/confirm-v1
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
from . import run_deep as D
from . import run_years as Y
from . import second_stage_registered as R
from . import sire_measure as Q
from . import skb_after
from . import years_confirm as YC
from .build import require

ROOT = vl.ROOT
HOME = ROOT / "artifacts/stable-base2007/winner-stage"
PROTOCOL = ROOT / "docs/validation-ledger/winner-stage-confirm-2012-2018-2026.json"
ID = "winner-only-stage-without-new-information-2012-2018-and-2026"
OLD, RECENT, LATE = DC.OLD, YC.RECENT, YC.LATE
# period: (the frozen reading under the stage, the first half the stage learns from, where that reading's scores of 2025 as of each half are)
PERIODS = {"old": (DC.FIXED, "2019-01", lambda h: D.HOME / "develop/both" / f"{h}.parquet"), "recent": (YC.FIXED, "2012-01", E.scored)}
CODE = (*Q.CODE, "scripts/stable_base2007/deep_confirm.py", "scripts/stable_base2007/years_confirm.py", "scripts/stable_base2007/winner_confirm.py")


def additive(home, extra, t):
    """n x 2: the additive part of the reading frozen in `home`, in blocks."""
    w = json.loads((home / "fixed.json").read_text())["coefficients"]
    return np.concatenate([np.column_stack([PM.score_of(np.asarray(w[k]), tuple(np.asarray(z[i:i + Y.CHUNK]) for z in t), np.asarray(extra[i:i + Y.CHUNK]))
                                            for k in DM.KINDS]) for i in range(0, len(extra), Y.CHUNK)])


def context():
    names = json.loads((Q.HOME / "names.json").read_text())
    return np.load(Q.HOME / "x.npy", mmap_mode="r")[:, Q.used(names, "control")]


def learn(period, threads=4):
    home, first, scored = PERIODS[period]
    require(not (HOME / f"{period}.txt").exists(), "WINNER_STAGE_EXISTS")
    rows, form, extra, t, _ = Y.material()
    a = int(np.searchsorted(rows.half.to_numpy(str), first))
    train, late = rows.iloc[a:].reset_index(drop=True), rows.half.iloc[a:].isin(LATE).to_numpy()
    s = pd.concat([pd.read_parquet(scored(h)) for h in LATE], ignore_index=True)
    s = s.set_index(R._key(s)).reindex(R._key(train.loc[late]))[list(DM.KINDS)].to_numpy(float)
    require(np.isfinite(s).all(), "WINNER_STAGE_LATE_ROWS")
    models, rounds = E.learned(context()[a:], train, np.asarray(form[a:]), additive(home, extra[a:], tuple(z[a:] for z in t)), late, s, threads)
    require(models["win"] is not None, "WINNER_STAGE_NO_TREES")
    HOME.mkdir(parents=True, exist_ok=True)
    models["win"].save_model(HOME / f"{period}.txt")
    (HOME / f"{period}.json").write_text(json.dumps({"rounds": rounds["win"], "rows": len(train), "from": first}))
    return rounds["win"], len(train)


def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not HOME.exists(), "WINNER_STAGE_PROTOCOL_EXISTS")
    before, deep = F.protocol(YC.PROTOCOL), F.protocol(DC.PROTOCOL)
    p = seal({
        "schema": "stable-base2007-winner-stage-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "confirmation",
        "question": "does a small stage without new information improve the winner probabilities of the deep reading", "old": list(OLD), "recent": list(RECENT),
        "form_and_rule": __doc__.split("\n\n    live/")[0], "tape": R.tape()[1], "comparisons": 1,
        "files": {**deep["files"], **before["files"], **{str(f.relative_to(ROOT)): file_sha(f) for f in (
            Q.HOME / "x.npy", Q.HOME / "names.json", E.COLUMNS, E.RACES, Y.HOME / "rows.parquet", Y.HOME / "form.npy", *(PERIODS["old"][2](h) for h in LATE), *(E.scored(h) for h in LATE))}},
        "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": p["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation", "question": p["question"],
        "periods": [{"from": "2012-01-01", "until": "2019-01-01"}, {"from": "2026-01-01", "until": "2026-11-02"}], "comparisons": 1, "protocol": p["protocol_sha"],
        "frozen_before_scoring": True, "result": None, "decision": None, "source": "artifacts/stable-base2007/winner-stage/confirm-v1", "approximate": False,
        "note": "proposed after the control stage of two development measurements improved the winner; both periods were used by earlier candidates"})
    return p["protocol_sha"]


def winner_only(q, form, s, add):
    """(base, moved, races left as the base): `add` is added to the winner score alone."""
    direct = lambda z: skb_after.direct(q, form, pd.DataFrame(z, columns=["win", "top3"]), 1.0)  # noqa: E731
    race, base = q.race_id.to_numpy(), direct(s)
    win = direct(s + np.column_stack([add, np.zeros(len(add))]))[:, 0]
    # a winner that passes the form's top 2 makes direct() give the form back for the whole race; here it is the base that must come back
    back = pd.Series(win == form[:, 0]).groupby(race).transform("all").to_numpy()
    out, _ = Q.shown(q, base, np.column_stack([np.where(back, base[:, 0], win), base[:, 1:]]))
    return base, out, int(pd.Series(out[:, 0] == base[:, 0]).groupby(race).all().sum())


def verdict(old, years, recent):
    w = lambda v: v["winner_nll"]  # noqa: E731
    good = (w(old["versus_base"])["ci95"][1] < 0 and not any(w(old[k])["ci95"][0] > 0 for k in ("turf", "dirt"))
            and sum(w(v)["delta"] < 0 for v in years.values()) >= 5 and w(recent["versus_base"])["delta"] < 0)
    return "IMPROVES" if good else "NOT_CONFIRMED"


def old_rows():
    """(rows with labels, v36 form, v42's scores, the seven columns) of 2012-2018."""
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    (t, x), key, known = PM.material(data, "pool"), pd.Index(R._key(data)), data.half.isin(OLD).to_numpy()
    with np.load(D.HOME / "contents.npz") as z:
        new = tuple(z[k][known] for k in ("value", "known", "today"))
    q = data.loc[known].reset_index(drop=True)
    kept = pd.read_parquet(Y.HOME / "rows.parquet")
    at = pd.Index(R._key(kept)).get_indexer(R._key(q))
    require(key.is_unique and (at >= 0).all(), "WINNER_STAGE_ROWS")
    t, x = tuple(a[known] for a in t), x[known]
    s = DC.scored(json.loads((DC.FIXED / "fixed.json").read_text()), DC.FIXED, x, t, new)
    return q, np.load(Y.HOME / "form.npy")[at], s, np.asarray(context()[at])


def recent_rows():
    """The same of 2026, with v44's scores."""
    q, form, x, t, new = YC.material()
    s = DC.scored(json.loads((YC.FIXED / "fixed.json").read_text()), YC.FIXED, x, t, new)
    races = pd.read_parquet(E.RACES, columns=["race_id", "distance", "track_code"]).drop_duplicates("race_id")
    return q, form, s, Q.context_of(*E.columns(q, form, pd.read_parquet(E.COLUMNS), races))


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists() and R.tape()[1] == p["tape"], "WINNER_STAGE_OUTPUT")
    out, kept, races = {}, {}, {}
    for period, rows in (("old", old_rows), ("recent", recent_rows)):
        q, form, s, x = rows()
        base, moved, kept[period] = winner_only(q, form, s, lgb.Booster(model_file=str(HOME / f"{period}.txt")).predict(x, raw_score=True))
        out[period], races[period] = F.compared(q, {"base": base, "stage": moved}, ("base", "stage"))["stage"], int(q.race_id.nunique())
        if period == "old":
            year = q.half.str[:4].to_numpy()
            years = {y: P.compare(q.loc[year == y].reset_index(drop=True), base[year == y], moved[year == y])[0] for y in sorted(set(year))}
    result = verdict(out["old"], years, out["recent"])
    report = seal({"schema": "stable-base2007-winner-stage-confirm-report-v1", "protocol_sha": p["protocol_sha"], "verdict": result, "races": races, "races_kept_as_base": kept,
                   "stage": {k: json.loads((HOME / f"{k}.json").read_text()) for k in PERIODS}, "old_by_year": years, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    label = vl.close(ID, result, {f"{k}:winner_nll": [v["versus_base"]["winner_nll"]["delta"], *v["versus_base"]["winner_nll"]["ci95"]] for k, v in out.items()},
                     "goes on to a production design" if result == "IMPROVES" else "closed")
    return report, label


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    sub.add_parser("learn").add_argument("--period", required=True, choices=PERIODS)
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(freeze())
        return
    F.protocol(PROTOCOL)
    if a.command == "learn":
        print(a.period, *learn(a.period, int(os.environ.get("OMP_NUM_THREADS", 4))))
    else:
        r, label = score(a.output)
        print(r["verdict"], label, r["races"], r["races_kept_as_base"], r["stage"])
        for k in PERIODS:
            print(k, *(f"\n   {n} {v['winner_nll']['delta']:+.5f} {v['winner_nll']['ci95']}" for n, v in r[k].items() if n != "by_half"))
        print({y: round(v["winner_nll"]["delta"], 5) for y, v in r["old_by_year"].items()})


if __name__ == "__main__":
    main()
