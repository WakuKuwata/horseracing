"""197 S: past-run JRDB evaluations from the formal SED (lag 7 days, same selection as P16)."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from . import common as C

# name -> (1-based position, bytes) in the SED record (public spec 第4版a)
NUMERIC = {
    "idm": (183, 3),
    "soten": (186, 3),
    "pace_adj": (192, 3),
    "deokure": (195, 3),
    "ichidori": (198, 3),
    "furi": (201, 3),
    "race_adj": (213, 3),
    "ten_index": (224, 5),
    "agari_index": (229, 5),
    "pace_index": (234, 5),
    "first3f_lead_diff": (317, 3),
    "last3f_lead_diff": (320, 3),
}
SINGLE = {"course_tori": (216, 1), "josho": (217, 1), "corner4_course": (370, 1)}
PACE = {"H": 1.0, "M": 0.0, "S": -1.0}
METRICS = tuple(NUMERIC)
PREFIX = "jrdb197_s_"
FEATURES = tuple(
    [f"{PREFIX}prev_{m}" for m in METRICS]
    + [f"{PREFIX}mean3_{m}" for m in METRICS]
    + [
        f"{PREFIX}max5_idm",
        f"{PREFIX}prev_course_tori",
        f"{PREFIX}prev_corner4_course",
        f"{PREFIX}prev_josho",
        f"{PREFIX}prev_race_pace",
        f"{PREFIX}prev_uma_minus_race_pace",
    ]
)


def read_sed():
    rows = []
    # a source race is only ever used for targets >= 7 days later, so later originals are never read
    for day, path in C.raw_days("SED", end=C.WINDOW[1] - dt.timedelta(days=C.LAG_DAYS)):
        for data in C.records("SED", path):
            rid, hid = C.race_and_horse(data, day)
            if rid is None:
                continue
            row = {"race_id": rid, "horse_id": hid}
            for name, (pos, size) in {**NUMERIC, **SINGLE}.items():
                row[name] = C.number(data, pos, size)
            row["race_pace"] = PACE.get(C.text(data, 222, 1), np.nan)
            row["uma_pace"] = PACE.get(C.text(data, 223, 1), np.nan)
            rows.append(row)
    sed = pd.DataFrame(rows)
    C.require(not sed.duplicated(C.KEYS).any(), "SED_KEYS_AMBIGUOUS")
    return sed


def build(base, sed):
    """Only source races that are base rows (flat, started) and at least 7 days old."""
    facts = base[C.KEYS + ["race_date"]].merge(sed, on=C.KEYS, how="left", validate="one_to_one", indicator=True)
    C.require(facts[C.KEYS].equals(base[C.KEYS].reset_index(drop=True)), "S_JOIN_CHANGED_BASE")
    facts["source_exists"] = facts.pop("_merge").eq("both")
    facts.loc[~facts.josho.between(1, 4), "josho"] = np.nan  # 5 = "?"; anything else is not a spec code
    facts.loc[~facts.course_tori.between(1, 5), "course_tori"] = np.nan
    facts.loc[~facts.corner4_course.between(1, 5), "corner4_course"] = np.nan
    facts["uma_minus_race_pace"] = facts.uma_pace - facts.race_pace
    facts["_day"] = C.days(facts.race_date)
    last = ["course_tori", "corner4_course", "josho", "race_pace", "uma_minus_race_pace"]
    values = np.full((len(base), len(FEATURES)), np.nan)
    n = len(METRICS)
    sources = facts.loc[facts.source_exists].sort_values(["horse_id", "_day", "race_id"])
    groups = {hid: part for hid, part in sources.groupby("horse_id", sort=False)}
    target = facts[["horse_id", "_day"]].assign(_row=np.arange(len(facts)))
    for hid, part in target.groupby("horse_id", sort=False):
        history = groups.get(hid)
        if history is None:
            continue
        dates = history._day.to_numpy()
        cutoff = part._day.to_numpy() - np.timedelta64(C.LAG_DAYS, "D")
        prior = np.searchsorted(dates, cutoff, side="right") - 1
        found = prior >= 0
        if not found.any():
            continue
        loc, off = part._row.to_numpy()[found], prior[found]
        matrix = history[list(METRICS)].to_numpy(float)
        frame = pd.DataFrame(matrix)
        values[loc, :n] = matrix[off]
        values[loc, n : 2 * n] = frame.rolling(3, min_periods=1).mean().to_numpy(float)[off]
        values[loc, 2 * n] = frame[0].rolling(5, min_periods=1).max().to_numpy(float)[off]
        values[loc, 2 * n + 1 :] = history[last].to_numpy(float)[off]
        C.require(((part._day.to_numpy()[found] - dates[off]).astype(int) >= C.LAG_DAYS).all(), "S_FUTURE_SOURCE")
    out = base[C.KEYS].reset_index(drop=True).copy()
    out[list(FEATURES)] = values
    return out, {
        "rows": len(out),
        "source_rows": int(facts.source_exists.sum()),
        "coverage": {name: float(out[name].notna().mean()) for name in FEATURES},
    }


def main():
    base = C.load_base(C.KEYS + ["race_date"])
    out, audit = build(base, read_sed())
    (C.ART / "features").mkdir(parents=True, exist_ok=True)
    out.to_parquet(C.ART / "features/S.parquet", index=False)
    (C.ART / "features/S.audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1))
    print(json.dumps({"rows": audit["rows"], "source_rows": audit["source_rows"], "features": len(FEATURES)}))


if __name__ == "__main__":
    main()
