"""旧 6 モデル平均の部品(研究 130 と同じ作り)を、2012〜18 年ぶん学び直す(2026-12-24・確認の材料)。DB にもオッズにも触らない。

学び方は研究 130 の fit_member と同じ(年ごとにそれより前だけ・馬体重は予測のとき全部隠す)。違いは 2 つだけ。
- 予測を 2 通り出す。final = 研究 130 と同じ(結果の表の馬場と天候)。morning = その場のその日の最初のレースの馬場(芝・ダート別)と天候に替えたもの。
  馬場が替わったら、前走との馬場の差(going_change)も同じだけずらす。
- 使わない先の年の行と、使わない列を外した小さな材料(`cut`)から学ぶ(学ぶ行と列は変わらない)。
写しが正しいことは、保存済みの 2020 年と final が完全に一致することで確かめる(`same`)。

    training/.venv/bin/python scripts/stable_base2007/old_mix_fit.py cut --last 2018
    OMP_NUM_THREADS=1 training/.venv/bin/python scripts/stable_base2007/old_mix_fit.py fit --member joint-42 --years 2012 2013 --last 2018
    training/.venv/bin/python scripts/stable_base2007/old_mix_fit.py same --member joint-42 --year 2020
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "artifacts/stable-base2007/old-mix/fits"
CACHE = ROOT / "artifacts/130-mixture-preweight-walkforward/cache"
ORDER = {"良": 0.0, "稍": 1.0, "稍重": 1.0, "重": 2.0, "不": 3.0, "不良": 3.0}


def morning(rows):
    """The rows with the going and the weather of the first race there that day; the change of going moves with it."""
    race = rows.drop_duplicates("race_id")[["race_id", "race_date", "venue_code", "track_type", "race_number", "going", "weather"]].sort_values("race_number", kind="stable")
    text = lambda c: race[c].astype(object)  # noqa: E731
    day = [race.race_date, text("venue_code")]
    first = pd.DataFrame({"going": text("going").groupby([*day, text("track_type")]).transform("first").to_numpy(),
                          "weather": text("weather").groupby(day).transform("first").to_numpy()}, index=race.race_id.to_numpy())
    at, out = rows.race_id.to_numpy(), rows.copy()
    going = first.going.reindex(at).to_numpy()
    out["going_change"] = rows.going_change + pd.Series(going).map(ORDER).to_numpy(float) - rows.going.astype(object).map(ORDER).to_numpy(float)
    for c, v in (("going", going), ("weather", first.weather.reindex(at).to_numpy())):
        out[c] = pd.Categorical(v, dtype=rows[c].dtype)
    return out


def file(member, year):
    return HOME / f"{member}-{year}.pkl"


def material(last):
    return HOME / f"material-{last}.pkl"


def research_code():
    sys.path.insert(0, str(ROOT / "scripts"))
    import candidate_mixture_build as build
    import joint_residual_stack as research

    return build, research


def cut(last):
    """The snapshot of the research without the years after `last` and without the columns that no member reads."""
    build, research = research_code()
    matrix, races = research.s.reuse.load(research.s.p.WORK / "snapshot.pkl")
    read = set().union(*(build.expected_columns(m) for m in build.MEMBERS))
    frame, day = matrix.frame, pd.to_datetime(matrix.frame.race_date)
    drop = [c for c in frame.columns if c in matrix.feature_cols and c not in read]
    frame = frame.loc[day.dt.year <= last, [c for c in frame.columns if c not in drop]].reset_index(drop=True)
    small = dataclasses.replace(matrix, frame=frame, feature_cols=[c for c in matrix.feature_cols if c not in drop], categorical_cols=[c for c in matrix.categorical_cols if c not in drop])
    HOME.mkdir(parents=True, exist_ok=True)
    material(last).write_bytes(pickle.dumps((small, [r for r in races if r.context.race_date.year <= last]), protocol=5))
    return {"rows": len(frame), "columns": frame.shape[1], "dropped": drop}


def fit(member_id, years, last):
    build, _ = research_code()
    from horseracing_eval.splits import expanding_folds
    from horseracing_features.weight_mask import MaskSpec
    from horseracing_training.calib_split import OofCalibratedPredictor

    matrix, races = pickle.loads(material(last).read_bytes())
    folds = {f.valid_year: f for f in expanding_folds(races, min(years), valid_from=dt.date(min(years), 1, 1))}
    member, hide = build.member_for(member_id), MaskSpec(rate=1.0, seed=20260810)
    HOME.mkdir(parents=True, exist_ok=True)
    for year in years:
        if file(member_id, year).exists():
            continue
        began, fold = time.monotonic(), folds[year]
        train = list(fold.train)
        if max(r.context.race_date.year for r in train) != year - 1 or {r.context.race_date.year for r in fold.valid} != {year}:
            raise SystemExit("OLD_MIX_FOLD")
        p = OofCalibratedPredictor(None, build.make_recipe(member), shared_data=matrix, n_oof_blocks=8, method="isotonic", require_sufficient=True)
        with build.frozen_outcomes(train):
            p.fit([r.context for r in train], num_threads=1)
        if p._base.feature_cols_ != build.expected_columns(member):
            raise SystemExit("OLD_MIX_COLUMNS")
        p.set_predict_weight_mask(hide)
        data, out = p._base._data, {}
        rows = data.frame.loc[pd.to_datetime(data.frame.race_date).dt.year == year].reset_index(drop=True)
        for name, frame in (("final", rows), ("morning", morning(rows))):
            p._base._data = dataclasses.replace(data, frame=frame)
            out[name] = {r.context.race_id: {h: float(v.win) for h, v in p.predict_race(r.context).items()} for r in fold.valid}
        if not all(np.isclose(sum(v.values()), 1, atol=1e-8) for z in out.values() for v in z.values()):
            raise SystemExit("OLD_MIX_SUM")
        body = {"member": member_id, "year": year, "predictions": out, "learned_through": str(max(r.context.race_date for r in train)), "races_learned": len(train),
                "code_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "seconds": round(time.monotonic() - began)}
        part = file(member_id, year).with_suffix(".part")
        part.write_bytes(pickle.dumps(body, protocol=5))
        part.rename(file(member_id, year))
        print(member_id, year, len(train), len(fold.valid), body["seconds"], "s", flush=True)
        del p


def same(member, year):
    """The largest difference from the saved predictions of research 130 (0 = the copy learns the same thing)."""
    new, old = pickle.loads(file(member, year).read_bytes())["predictions"]["final"], pickle.loads((CACHE / f"{member}-{year}.pkl").read_bytes())["predictions"]["preweight"]
    if new.keys() != old.keys() or any(new[r].keys() != old[r].keys() for r in new):
        raise SystemExit("OLD_MIX_RACES")
    return {"member": member, "year": year, "races": len(new), "largest_difference": max(abs(new[r][h] - old[r][h][0]) for r in new for h in new[r])}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--member", required=True)
    f.add_argument("--years", type=int, nargs="+", required=True)
    f.add_argument("--last", type=int, required=True)
    sub.add_parser("cut").add_argument("--last", type=int, required=True)
    s = sub.add_parser("same")
    s.add_argument("--member", required=True)
    s.add_argument("--year", type=int, required=True)
    a = p.parse_args(argv)
    if a.command == "fit":
        fit(a.member, sorted(a.years), a.last)
    elif a.command == "cut":
        print(json.dumps(cut(a.last)))
    else:
        print(json.dumps(same(a.member, a.year)))


if __name__ == "__main__":
    main()
