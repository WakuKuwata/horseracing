"""197 follow-up check (no fitting): does S+K still beat the control when the odds are not the final odds?

    live/.venv/bin/python -m scripts.jrdb_loop_probe197.odds_timing --stage confirm

Saved models are re-predicted on rows whose market inputs were rebuilt from an earlier price:
the 10:00 win odds recorded in the formal SED (hours before post; a deliberately harsh stand-in for
the decision-time price, which is about 3 minutes before post). ``market_structure`` (the one
production definition, also used by the 174 near-post path) rebuilds the market columns; K's
``log_odds_over_kijun`` is rebuilt from the same price. Every other column is unchanged.
The path is first checked by reproducing the saved predictions from the final odds.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import category_maps, design_matrix
from horseracing_training.market_ev import market_structure

from scripts.jrdb_clr_probe192.evaluate import weighted_raw
from scripts.jrdb_feature_probe181.evaluate import ensemble
from scripts.jrdb_feature_probe185 import evaluate as E185
from scripts.jrdb_race_probe190 import objective as O

from . import common as C
from . import evaluate as E
from . import features_k as K
from .fit import KEEP, load, out_dir, schema

MARKET = ["odds", "popularity", "q", "odds_rank", "fav_odds", "second_odds", "odds_gap12", "fav_q",
          "q_share_of_fav", "q_entropy_norm", "n_fav_under_2", "n_odds_under_10"]
RATIO = K.PREFIX + "log_odds_over_kijun"
HALF = {"native112": 0.5, "parent": 0.5}


def odds10(years):
    rows = []
    for day, path in C.raw_days("SED", dt.date(min(years), 1, 1), min(dt.date(max(years), 12, 31), C.WINDOW[1] - dt.timedelta(days=7))):
        for data in C.records("SED", path):
            rid, hid = C.race_and_horse(data, day)
            if rid is not None:
                rows.append((rid, hid, C.number(data, 297, 6)))
    return pd.DataFrame(rows, columns=["race_id", "horse_id", "odds10"])


def swap(target, price):
    """Rebuild every market-derived input of ``target`` from ``price`` (one positive value per horse)."""
    out = target.copy()
    out["odds"] = price.to_numpy(float)
    out = market_structure(out)
    out["popularity"] = out["odds_rank"]
    out[RATIO] = np.log(out["odds"] / out[K.PREFIX + "kijun_odds"].where(out[K.PREFIX + "kijun_odds"].gt(0)))
    return out


def _saved_dir(root, arm, year, seed):
    base = C.ROOT / "artifacts" / root / "training"
    return base / json.loads((base / f"completed/{arm}/year={year}/seed={seed}.json").read_text())["output"]


def predictors(frame, year, seeds):
    """(name, seed) -> function(rows) -> probability, for the three parents."""
    years = pd.to_datetime(frame.race_date).dt.year
    numeric, categorical = schema("S+K")
    maps, observed = category_maps(frame.loc[years.between(2007, year - 1)], categorical)
    sk_spec = {"numeric": numeric, "categorical": categorical, "cat_maps": maps, "observed_categories": observed}
    out = {}
    for seed in range(1, seeds + 1):
        d112, dclr = _saved_dir("jrdb-feature-probe182", "C112", year, seed), _saved_dir("jrdb-race-probe190", "CLR", year, seed)
        s112, sclr = json.loads((d112 / "feature_spec.json").read_text()), json.loads((dclr / "feature_spec.json").read_text())
        b112, bclr = lgb.Booster(model_file=str(d112 / "model.txt")), lgb.Booster(model_file=str(dclr / "model.txt"))
        bsk = lgb.Booster(model_file=str(out_dir("S+K", year, seed) / "model.txt"))

        def cond(booster, spec):
            return lambda rows: O.probabilities(
                booster.predict(design_matrix(rows, spec), raw_score=True, num_threads=1), O.sizes_from_ids(rows.race_id.to_numpy())
            )

        out[("native112", seed)] = lambda rows, b=b112, s=s112: np.asarray(b.predict(design_matrix(rows, s), num_threads=1), float)
        out[("clr", seed)] = cond(bclr, sclr)
        out[("sk", seed)] = cond(bsk, sk_spec)
    return out


def _frame(rows, p, seed):
    out = rows[KEEP].copy()
    out["p_raw"], out["seed"] = p, seed
    return out


def blends(rows, models, seeds):
    ids = list(range(1, seeds + 1))
    cand, ctrl = [], []
    for seed in ids:
        n112 = _frame(rows, models[("native112", seed)](rows), seed)
        cand.append(weighted_raw({"native112": n112, "parent": _frame(rows, models[("sk", seed)](rows), seed)}, HALF))
        ctrl.append(weighted_raw({"native112": n112, "parent": _frame(rows, models[("clr", seed)](rows), seed)}, HALF))
    return ensemble(cand, ids), ensemble(ctrl, ids)


def run(stage):
    spec = E.STAGES[stage]
    frame = load("S+K")
    price = odds10(spec["years"])
    frame = frame.merge(price, on=C.KEYS, how="left", validate="one_to_one")
    years = pd.to_datetime(frame.race_date).dt.year
    parts, report = {"final": [], "odds10": []}, {"stage": stage, "by_year": {}}
    for year in spec["years"]:
        target = frame.loc[years.eq(year)]
        models = predictors(frame, year, spec["seeds"])
        # 1. the path must reproduce the saved predictions from the final odds
        worst = 0.0
        for seed in (1, spec["seeds"]):
            for name, saved in (("native112", E.native112(year, seed)), ("clr", E.saved_clr_parent(year, seed)),
                                ("sk", pd.read_parquet(out_dir("S+K", year, seed) / "predictions.parquet"))):
                worst = max(worst, float(np.abs(models[(name, seed)](target) - saved.p_raw.to_numpy(float)).max()))
        C.require(worst <= 1e-12, "REPLAY_FROM_FINAL_ODDS_DIFFERS")
        rebuilt = swap(target, target.odds)  # 2. market_structure on the final odds reproduces the stored columns
        diff = max(float(np.nanmax(np.abs(rebuilt[c].to_numpy(float) - target[c].to_numpy(float)))) for c in [*MARKET, RATIO] if c != "popularity")
        pop_same = float((rebuilt.popularity.to_numpy() == target.popularity.to_numpy()).mean())
        ok = target.groupby("race_id").odds10.transform(lambda s: bool(s.notna().all() and (s >= 1).all()))
        usable = target.loc[ok]
        swapped = swap(usable, usable.odds10)
        cand_f, ctrl_f = blends(usable, models, spec["seeds"])
        cand_s, ctrl_s = blends(swapped.assign(odds=swapped.odds.clip(lower=1.0)), models, spec["seeds"])
        parts["final"].append((cand_f, ctrl_f))
        parts["odds10"].append((cand_s, ctrl_s))
        report["by_year"][str(year)] = {
            "replay_max_abs_diff": worst, "market_rebuild_max_abs_diff": diff, "popularity_equals_odds_rank": pop_same,
            "races": int(target.race_id.nunique()), "races_with_10am_odds": int(usable.race_id.nunique()),
            "median_abs_log_ratio_10am_vs_final": float(np.abs(np.log(usable.odds10 / usable.odds)).median()),
            "delta_final": E185.compare(cand_f, ctrl_f)["delta_nll"], "delta_odds10": E185.compare(cand_s, ctrl_s)["delta_nll"],
        }
    for key in ("final", "odds10"):
        cand, ctrl = (pd.concat([p[i] for p in parts[key]]) for i in (0, 1))
        r = E185.compare(cand, ctrl, bootstrap=True)
        report[key] = {
            "candidate_nll": r["candidate"]["winner_nll"], "control_nll": r["control"]["winner_nll"],
            "delta_nll": r["delta_nll"], "ci99": [r["ci_low"], r["ci_high"]],
            "ece": [r["candidate"]["ece"], r["control"]["ece"]], "races": r["candidate"]["n_races"],
            "top1": [E185.top1(cand)["correct"], E185.top1(ctrl)["correct"]],
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=list(E.STAGES))
    args = parser.parse_args(argv)
    report = run(args.stage)
    (C.ART / "evaluation").mkdir(parents=True, exist_ok=True)
    (C.ART / f"evaluation/odds-timing-{args.stage}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
