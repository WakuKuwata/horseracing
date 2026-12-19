"""障害の安定予測に足す S+K の材料を、障害の出走馬について作る(2026-12-18)。

平地の 197 の S・K は平地の表(CLR 192 の rows)だけが対象で、障害の出走馬は 1 頭も入っていない。
同じ作り方(scripts/jrdb_loop_probe197/features_k.py・features_s.py の build)を、障害の行に当てる。

- K(当日朝の KYI の指数):保存済みの KYI の全行(features/kyi_raw.parquet)から。同じレースのオッズを使う列は作らない。
- S(過去走の JRDB 評価値・SED を 7 日遅れで):過去走の元は「平地の走り(197 の元の表)+障害で発走した走り」。
  平地の S は平地の走りだけを元にしているが、障害の馬は平地の過去走も多いので両方を使う。
  JRDB は障害のレースの IDM・各指数を空欄にするので、prev_* は「値がある直近の走り」の値にする(_build_known)。

    live/.venv/bin/python -m scripts.stable_obstacle2007.materials
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from scripts.jrdb_loop_probe197 import common as C
from scripts.jrdb_loop_probe197 import features_k, features_s
from scripts.jrdb_morning184.common import file_sha

ROOT = C.ROOT
DATASET = ROOT / "artifacts/jrdb-morning-dataset/stable-obstacle-dataset-20261202-v1"
KYI_RAW = C.ART / "features/kyi_raw.parquet"
OUT = ROOT / "artifacts/stable-obstacle2007/materials"
STARTED = ("finished", "stopped", "disqualified")
SAME_RACE_ODDS = ("jrdb197_k_log_odds_over_kijun",)


def _labels():
    labels = pd.read_parquet(DATASET / "labels.parquet", columns=["race_date", *C.KEYS, "result_status",
                                                                   "training_eligible"])
    C.require(not labels.duplicated(C.KEYS).any(), "OBSTACLE_LABEL_KEYS")
    return labels.astype({k: "string" for k in C.KEYS})


def k_table(labels, kyi):
    base = labels[C.KEYS].reset_index(drop=True).assign(odds=np.nan)
    out, audit = features_k.build(base, kyi.astype({k: "string" for k in C.KEYS}))
    out = out.drop(columns=[c for c in SAME_RACE_ODDS if c in out])
    return out, audit


def _build_known(base, sed):
    """features_s.build with one change: each prev_* metric is the last KNOWN value over the horse's past runs
    (7-day lag), not the value of the very last run. JRDB leaves IDM and the indices blank for jump races, so the
    last run of a jumper is usually blank. mean3_* / max5_idm / the last-run categories are as in 197."""
    facts = base[C.KEYS + ["race_date"]].merge(sed, on=C.KEYS, how="left", validate="one_to_one", indicator=True)
    C.require(facts[C.KEYS].equals(base[C.KEYS].reset_index(drop=True)), "S_JOIN_CHANGED_BASE")
    facts["source_exists"] = facts.pop("_merge").eq("both")
    facts.loc[~facts.josho.between(1, 4), "josho"] = np.nan
    facts.loc[~facts.course_tori.between(1, 5), "course_tori"] = np.nan
    facts.loc[~facts.corner4_course.between(1, 5), "corner4_course"] = np.nan
    facts["uma_minus_race_pace"] = facts.uma_pace - facts.race_pace
    facts["_day"] = C.days(facts.race_date)
    last = ["course_tori", "corner4_course", "josho", "race_pace", "uma_minus_race_pace"]
    metrics = list(features_s.METRICS)
    n = len(metrics)
    values = np.full((len(base), len(features_s.FEATURES)), np.nan)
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
        frame = pd.DataFrame(history[metrics].to_numpy(float))
        values[loc, :n] = frame.ffill().to_numpy(float)[off]
        values[loc, n : 2 * n] = frame.rolling(3, min_periods=1).mean().to_numpy(float)[off]
        values[loc, 2 * n] = frame[0].rolling(5, min_periods=1).max().to_numpy(float)[off]
        values[loc, 2 * n + 1 :] = history[last].to_numpy(float)[off]
        C.require(((part._day.to_numpy()[found] - dates[off]).astype(int) >= C.LAG_DAYS).all(), "S_FUTURE_SOURCE")
    out = base[C.KEYS].reset_index(drop=True).copy()
    out[list(features_s.FEATURES)] = values
    return out, {"rows": len(out), "source_rows": int(facts.source_exists.sum())}


def s_table(labels, sed):
    flat = C.load_base(C.KEYS + ["race_date"]).astype({k: "string" for k in C.KEYS})
    jumps = labels.loc[labels.result_status.isin(STARTED), [*C.KEYS, "race_date"]]
    C.require(not set(flat.race_id) & set(jumps.race_id), "OBSTACLE_FLAT_RACES_OVERLAP")
    targets = labels[[*C.KEYS, "race_date"]]
    # one table of every run that can be a source, plus the obstacle targets (a target that did not start is no source)
    extra = targets.loc[~targets.set_index(C.KEYS).index.isin(jumps.set_index(C.KEYS).index)]
    combined = pd.concat([flat, jumps, extra], ignore_index=True)
    combined = combined.sort_values(["race_date", *C.KEYS], kind="stable").reset_index(drop=True)
    sources = sed.astype({k: "string" for k in C.KEYS})
    not_source = combined.set_index(C.KEYS).index.isin(extra.set_index(C.KEYS).index)
    sources = sources.loc[~sources.set_index(C.KEYS).index.isin(combined.loc[not_source].set_index(C.KEYS).index)]
    out, audit = _build_known(combined, sources)
    out = targets[C.KEYS].merge(out, on=C.KEYS, how="left", validate="one_to_one")
    C.require(out[C.KEYS].equals(targets[C.KEYS].reset_index(drop=True)), "OBSTACLE_S_ROWS")
    return out, {"rows": len(out), "source_rows": audit["source_rows"],
                 "coverage": {c: float(out[c].notna().mean()) for c in features_s.FEATURES}}


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    labels = _labels()
    receipts = {"dataset_labels_sha256": file_sha(DATASET / "labels.parquet"), "kyi_raw_sha256": file_sha(KYI_RAW)}
    k, k_audit = k_table(labels, pd.read_parquet(KYI_RAW))
    s, s_audit = s_table(labels, features_s.read_sed())
    for name, table, audit in (("K", k, k_audit), ("S", s, s_audit)):
        path = OUT / f"{name}.parquet"
        table.to_parquet(path, index=False)
        audit = {**{x: audit[x] for x in audit if x != "coverage"}, "coverage": audit["coverage"], **receipts,
                 "sha256": file_sha(path)}
        (OUT / f"{name}.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1) + "\n")
        print(name, len(table), round(float(np.mean(list(audit["coverage"].values()))), 3))


if __name__ == "__main__":
    main()
