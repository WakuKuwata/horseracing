"""197 follow-up checks after the Codex review of the adoption concerns (no fitting).

    live/.venv/bin/python -m scripts.jrdb_loop_probe197.followup_checks

1. real judgement-time odds: the 389 races (2026-08-15..10-04) whose judged price was stored
   (artifacts/pl-top3-judged-replay-20261102/judged.parquet) — S+K vs control re-predicted at that price;
2. the 10:00 odds swap restricted to races posted at 10:05 or later (the 10:00 value is then pre-race);
3. the 2026 result without the races whose S inputs came from the formal SED of 2026-05-02, which the
   server shows as (re)published 16 days after the race.
"""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from scripts.jrdb_feature_probe185 import evaluate as E185

from . import common as C
from . import evaluate as E
from . import odds_timing as T
from .fit import load

JUDGED = C.ROOT / "artifacts/pl-top3-judged-replay-20261102/judged.parquet"


def _summary(cand, ctrl, bootstrap=True):
    r = E185.compare(cand, ctrl, bootstrap=bootstrap)
    return {
        "races": r["candidate"]["n_races"], "days": r["candidate"]["n_days"],
        "candidate_nll": r["candidate"]["winner_nll"], "control_nll": r["control"]["winner_nll"],
        "delta_nll": r["delta_nll"], "ci99": [r["ci_low"], r["ci_high"]],
        "ece": [r["candidate"]["ece"], r["control"]["ece"]],
        "top1": [E185.top1(cand)["correct"], E185.top1(ctrl)["correct"]],
    }


def post_times(years):
    rows = []
    for day, path in C.raw_days("SED", dt.date(min(years), 1, 1), C.WINDOW[1] - dt.timedelta(days=7)):
        for data in C.records("SED", path):
            rid, _ = C.race_and_horse(data, day)
            if rid is not None:
                rows.append((rid, C.number(data, 371, 4)))
    return pd.DataFrame(rows, columns=["race_id", "post_hhmm"]).drop_duplicates("race_id").set_index("race_id").post_hhmm


def judged_odds(frame, models):
    j = pd.read_parquet(JUDGED, columns=["race_id", "horse_number", "O_J", "hours"])
    target = frame.loc[frame.race_id.isin(j.race_id.unique())].merge(j, on=["race_id", "horse_number"], how="left", validate="one_to_one")
    same = target.groupby("race_id").O_J.transform(lambda s: bool(s.notna().all() and (s >= 1).all()))
    sizes = j.groupby("race_id").size()
    same &= target.race_id.map(sizes).eq(target.field_size)  # the stored judged field is exactly the started field
    use = target.loc[same]
    out = {"stored_races": int(j.race_id.nunique()), "usable_races": int(use.race_id.nunique()),
           "median_hours_to_post": float(use.groupby("race_id").hours.first().median()),
           "median_abs_log_ratio_vs_final": float(np.abs(np.log(use.O_J / use.odds)).median())}
    out["final_odds"] = _summary(*T.blends(use, models, 15))
    swapped = T.swap(use, use.O_J)
    cand, ctrl = T.blends(swapped, models, 15)
    out["judged_odds"] = _summary(cand, ctrl)
    for label, mask in (("within_1h", use.hours.le(1)), ("more_than_1h", use.hours.gt(1))):
        ids = set(use.loc[mask, "race_id"])
        out[label] = _summary(cand[cand.race_id.isin(ids)], ctrl[ctrl.race_id.isin(ids)], bootstrap=False)
    return out


def odds10_after_ten(frame, years, seeds, models_by_year, price, post):
    cands, ctrls, base_c, base_k = [], [], [], []
    year_of = pd.to_datetime(frame.race_date).dt.year
    for year in years:
        target = frame.loc[year_of.eq(year)].merge(price, on=C.KEYS, how="left", validate="one_to_one")
        ok = target.groupby("race_id").odds10.transform(lambda s: bool(s.notna().all() and (s >= 1).all()))
        ok &= target.race_id.map(post).ge(1005)
        use = target.loc[ok]
        c, k = T.blends(T.swap(use, use.odds10), models_by_year[year], seeds)
        cands.append(c), ctrls.append(k)
        c, k = T.blends(use, models_by_year[year], seeds)
        base_c.append(c), base_k.append(k)
    return {"odds10": _summary(pd.concat(cands), pd.concat(ctrls)), "final_odds": _summary(pd.concat(base_c), pd.concat(base_k))}


def without_late_sed(base_rows):
    """2026 from the saved predictions, dropping races with a horse whose S inputs used the 2026-05-02 SED too early."""
    ran = set(base_rows.loc[base_rows.race_date.eq("2026-05-02"), "horse_id"])
    window = base_rows.race_date.between("2026-05-09", "2026-05-17")
    affected = set(base_rows.loc[window & base_rows.horse_id.isin(ran), "race_id"])
    cand, ctrl, _ = E.year_frames("S+K", 2026, 15)
    keep = ~cand.race_id.isin(affected)
    return {"affected_races": len(affected), "all": _summary(cand, ctrl), "without_affected": _summary(cand[keep], ctrl[keep.to_numpy()])}


def main():
    frame = load("S+K")
    report = {}
    report["late_sed_2026_05_02"] = without_late_sed(frame[["race_id", "horse_id", "race_date"]])
    models = {2026: T.predictors(frame, 2026, 15)}
    report["judged_odds_2026"] = judged_odds(frame, models[2026])
    post = post_times([2024, 2025, 2026])
    price = T.odds10([2024, 2025, 2026])
    report["odds10_post_1005_final_2026"] = odds10_after_ten(frame, [2026], 15, models, price, post)
    models = {y: T.predictors(frame, y, 3) for y in (2024, 2025)}
    report["odds10_post_1005_confirm"] = odds10_after_ten(frame, [2024, 2025], 3, models, price, post)
    (C.ART / "evaluation/followup-checks.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
