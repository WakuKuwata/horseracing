"""Test a sire's prior first-surface clock difference on the fixed 204 cohort."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_eval.metrics import ece_equal_mass
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from scripts import jrdb_maternal_clock204 as M
from scripts import jrdb_surface_switch_features as F

C, E, BASE, O, W, ROI = M.C, M.E, M.BASE, M.O, M.W, M.ROI
OUT = C.ROOT / "artifacts/sk-10am-sire-surface-clock204-20261125"
REG = OUT / "registration.json"
ARMS = ("current204", "sire_surface204")
THRESHOLD, STAKE = M.THRESHOLD, M.STAKE


def register():
    old = M.registration()
    prep = M.prepared(old)
    keys = ("204_registration", "clock_evidence", "clock_labels", "canonical_starts", "pins",
            "numeric", "categorical", "cat_maps", "observed_categories", "training_years",
            "test_years", "seeds_by_year", "rounds", "parameters", "fixed", "payout", "bet_policy")
    C.write(REG, C.seal({
        **{key: old[key] for key in keys},
        "registered_at": dt.datetime.now(dt.UTC).isoformat(),
        "code": [E.as_ref(Path(__file__).resolve()), E.as_ref(Path(F.__file__).resolve()),
                 E.as_ref(Path(M.F.__file__).resolve()), E.as_ref(Path(M.__file__).resolve())],
        "payout_preparation": E.as_ref(M.OUT / "preparation.json"),
        "payouts": prep["payouts"], "new_features": F.FEATURES,
        "surface_scope": "First observed flat JRA start on the opposite surface, after an actual start on the other surface; exclude horses born before 2005",
        "clock_cutoff": "Verified JRDB SED clocks. Prior calendar years only. Immediate prior actual start, both clocks required.",
        "teacher": "Change in condition-adjusted clock, less same-direction fitted mean from prior clock, career starts, layoff days and distance change",
        "pooling": {"shrink": F.SHRINK, "unit": "one distinct offspring per direction; sire name + birth year and target direction", "fallback": "missing"},
        "sire_identity": "UKC blood number + date of birth, name and sire birth year from same meeting date. Archived publication time is unproven.",
        "historical_eval_previously_used": True, "production_changes": 0,
    }, "registration_sha"), immutable=True)


def registration():
    reg = C.sealed(C.read(REG), "registration_sha")
    for ref in reg["code"]:
        E.verified(ref)
    assert E.verified(reg["204_registration"]) == E.REGISTRATION
    return reg


def prepare():
    reg = registration()
    columns = E.FIELDS + ["track_type", "career_starts", "distance"]
    train, held = [pd.read_parquet(E.verified(reg["pins"]["source"][k]), columns=columns)
                   for k in ("training", "evaluation")]
    assert train.race_id.nunique() == 31356 and train.race_date.max() < held.race_date.min()
    assert len(held) == 85515 and held.race_id.nunique() == 6249
    history = pd.read_parquet(E.verified(reg["canonical_starts"]),
                              columns=F.KEYS + ["track_type", "career_starts", "distance"])
    switches = F.first_switches(history)
    clocks = pd.read_parquet(E.verified(reg["clock_labels"]),
                            columns=F.KEYS + ["clock_target", "reference_last_day"])
    pairs = F.clock_pairs(switches, clocks)
    del history, clocks
    targets = pd.concat([train[F.KEYS + ["track_type"]], held[F.KEYS + ["track_type"]]], ignore_index=True)
    flags = switches[F.KEYS + ["track_type"]].assign(**{F.SWITCH: True})
    targets = targets.merge(flags, on=F.KEYS + ["track_type"], how="left", validate="one_to_one")
    targets[F.SWITCH] = targets[F.SWITCH].eq(True)
    ukc = {}
    relations, checks = M.F.read_pedigree(set(pairs.race_date) | set(targets.loc[targets[F.SWITCH], "race_date"]), ukc)
    names = relations[["race_date", "horse_id", "sire"]]
    targets = targets.merge(names, on=["race_date", "horse_id"], how="left", validate="many_to_one")
    pairs = pairs.merge(names, on=["race_date", "horse_id"], how="left", validate="many_to_one")
    outputs, coverage = [], {}
    for year, group in targets.groupby(targets.race_date.str[:4], sort=True):
        features, summary = F.feature_year(group, pairs, year)
        outputs.append(features)
        coverage[year] = summary
    combined = pd.concat(outputs, ignore_index=True)
    assert combined[F.KEYS].equals(targets[F.KEYS])
    assert combined.loc[~combined[F.SWITCH], F.FEATURES].isna().all().all()
    path = OUT / "features.parquet"
    assert not path.exists()
    combined.to_parquet(path, index=False)
    C.write(OUT / "preparation.json", C.seal({
        "registration_sha": reg["registration_sha"], "features": E.as_ref(path),
        "ukc_sources": ukc, "ukc_record_checks": checks, "coverage_by_year": coverage,
        "clock_pairs": len(pairs), "direction_counts": {a: int(n) for a, n in pairs.track_type.value_counts().items()},
        "held_switch_counts": {a: int(n) for a, n in targets.loc[targets.race_date.ge("2024-01-01")
                                          & targets[F.SWITCH]].track_type.value_counts().items()},
        "payouts": reg["payouts"], "historical_publication_time_proven": False,
    }, "prepare_sha"), immutable=True)
    W["emit"]("prepared", support={str(y): coverage[str(y)] for y in M.YEARS})


def prepared(reg):
    prep = C.sealed(C.read(OUT / "preparation.json"), "prepare_sha")
    assert prep["registration_sha"] == reg["registration_sha"]
    return prep


def train_fit(seeds):
    reg = registration()
    prep = prepared(reg)
    feature = pd.read_parquet(E.verified(prep["features"]))
    originals = [pd.read_parquet(E.verified(reg["pins"]["source"][k])) for k in ("training", "evaluation")]
    train, held = [frame.merge(feature, on=F.KEYS, how="left", validate="one_to_one", sort=False) for frame in originals]
    assert train[E.FIELDS].equals(originals[0][E.FIELDS]) and held[E.FIELDS].equals(originals[1][E.FIELDS])
    spec = {key: reg[key] for key in ("numeric", "categorical", "cat_maps", "observed_categories")}
    spec["numeric"] = [*spec["numeric"], *reg["new_features"]]
    names = spec["numeric"] + spec["categorical"]
    categories = list(range(len(spec["numeric"]), len(names)))
    x, xt = (design_matrix(frame, spec) for frame in (train, held))
    sizes, held_sizes = (O.sizes_from_ids(frame.race_id.to_numpy()) for frame in (train, held))
    y = train.won.to_numpy(float)
    loss = O.conditional_objective(sizes, y)
    dest = OUT / "fits"
    spec_path = C.write(dest / "feature-spec.json", spec, immutable=True)
    del train, originals, feature
    for seed in seeds:
        stage = dest / str(seed)
        if stage.exists():
            receipt = C.sealed(C.read(stage / "fit.json"), "fit_sha")
            assert receipt["registration_sha"] == reg["registration_sha"] and receipt["seed"] == seed
            E.verified(receipt["model"])
            E.verified(receipt["prediction"])
            continue
        start = monotonic()
        dataset = lgb.Dataset(x, label=y, feature_name=names, categorical_feature=categories)
        estimator = lgb.train({**reg["parameters"], "objective": loss, "seed": seed}, dataset,
                              num_boost_round=reg["rounds"])
        assert estimator.current_iteration() == reg["rounds"]
        raw = estimator.predict(xt, raw_score=True, num_threads=1)
        with TemporaryDirectory(dir=dest, prefix=f".{seed}-") as work:
            path = Path(work)
            estimator.save_model(str(path / "model.txt"))
            reload = lgb.Booster(model_file=str(path / "model.txt"))
            np.testing.assert_array_equal(raw, reload.predict(xt, raw_score=True, num_threads=1))
            held[E.FIELDS].assign(value=O.probabilities(raw, held_sizes)).to_parquet(path / "prediction.parquet", index=False)
            refs = {key: {"path": str(stage / filename), "sha256": E.sha(path / filename)}
                    for key, filename in (("model", "model.txt"), ("prediction", "prediction.parquet"))}
            C.write(path / "fit.json", C.seal({
                **refs, "seed": seed, "registration_sha": reg["registration_sha"],
                "features": E.as_ref(spec_path), "native_reload_matches": True,
                "rounds": reg["rounds"], "training_races": len(sizes), "seconds": monotonic() - start,
            }, "fit_sha"), immutable=True)
            path.rename(stage)
        W["emit"]("surface_fit_done", seed=seed, seconds=monotonic() - start)


def switch_quality(rows, arm, condition):
    p = rows[arm]
    selection = p.loc[condition]
    masses = p.groupby(rows.race_id).transform("sum")
    label = rows.loc[condition, "won"].to_numpy(float)
    raw = selection.to_numpy(float)
    clip = raw.clip(1e-15, 1 - 1e-15)
    wins = condition & rows.won
    return {
        "winner_nll": float(-np.log((p / masses).loc[wins]).mean()),
        "logloss": float(-(label * np.log(clip) + (1 - label) * np.log1p(-clip)).mean()),
        "brier": float(np.mean((raw-label)**2)), "ece": float(ece_equal_mass(raw, label, bins=10)["ece"]),
        "nll_races": int(wins.sum()), "n_horses": int(condition.sum()),
        "race_count": int(rows.loc[condition, "race_id"].nunique()),
    }


def tickets(rows):
    budgets = (rows.current204 * rows.odds > THRESHOLD).groupby(rows.race_id).sum()
    result = {}
    for arm in ARMS:
        value = rows[arm] * rows.odds
        selections = {
            "equal_points_per_race": ROI["choose"](rows, value, budgets).sort_values(),
            "existing_threshold": rows.index[value.gt(THRESHOLD)],
        }
        result[arm] = {name: ROI["result"](rows, picked, rows.gross, STAKE)[0] for name, picked in selections.items()}
    assert result[ARMS[0]]["equal_points_per_race"] == result[ARMS[0]]["existing_threshold"]
    assert result[ARMS[0]]["equal_points_per_race"]["bets"] == result[ARMS[1]]["equal_points_per_race"]["bets"]
    return result


def evaluate():
    reg = registration()
    prep = prepared(reg)
    held = pd.read_parquet(E.verified(reg["pins"]["source"]["evaluation"]))
    anchor = pd.read_parquet(E.verified(reg["pins"]["fixed204"]))
    feature = pd.read_parquet(E.verified(prep["features"]))
    subset = held[F.KEYS].merge(feature, on=F.KEYS, how="left", validate="one_to_one")
    assert held[E.FIELDS].equals(anchor[E.FIELDS]) and held[F.KEYS].equals(subset[F.KEYS])
    assert subset[F.SWITCH].notna().all()
    raw_heads, fits = [], {}
    for seed in M.SEEDS:
        path = OUT / "fits" / str(seed) / "fit.json"
        fit = C.sealed(C.read(path), "fit_sha")
        assert fit["registration_sha"] == reg["registration_sha"] and fit["seed"] == seed
        E.verified(fit["model"])
        saved = pd.read_parquet(E.verified(fit["prediction"]))
        assert saved[E.FIELDS].equals(held[E.FIELDS])
        raw_heads.append(saved.value.to_numpy(float))
        fits[str(seed)] = E.as_ref(path)
    raw_heads = np.stack(raw_heads)
    chunks = []
    for year, (use, field, sizes, bump, c112, current, _) in BASE["incumbent_inputs"](reg["pins"], held).items():
        np.testing.assert_array_equal(current, anchor.loc[use, "current204"])
        raw = M.EARLY["combine"](raw_heads[:E.SEEDS[year], use].mean(axis=0), sizes, bump, c112)
        candidate, _ = BASE["calibrate"](field, raw)
        chunks.append(field.assign(current204=current, sire_surface204=candidate,
                      **{F.SWITCH: subset.loc[use, F.SWITCH].to_numpy(), "track_type": held.loc[use, "track_type"].to_numpy(),
                         "year": year}))
    paired = pd.concat(chunks, ignore_index=True)
    payouts = pd.read_parquet(E.verified(reg["payouts"]))
    assert set(payouts.race_id) == set(paired.race_id)
    paired = paired.merge(payouts, on="race_id", validate="many_to_one", sort=False)
    assert paired[E.FIELDS].equals(held[E.FIELDS])
    paired["gross"] = np.where(paired.won, paired.win_payoff_yen, 0)
    periods = {"pooled": paired, **{str(y): paired.loc[paired.year.eq(y)] for y in M.YEARS}}
    result = {}
    for name, field in periods.items():
        views = {arm: field[E.FIELDS].assign(p_raw=field[arm]) for arm in ARMS}
        result[name] = {
            "all": {"quality": E.compare_pair(views[ARMS[1]], views[ARMS[0]]), "tickets": tickets(field)},
        }
        switching = field[F.SWITCH]
        conditions = {"switches": switching, "first_dirt": switching & field.track_type.eq("ダ"),
                      "first_turf": switching & field.track_type.eq("芝")}
        for label, cond in conditions.items():
            result[name][label] = {
                "quality": {arm: switch_quality(field, arm, cond) for arm in ARMS},
                "tickets": tickets(field.loc[cond]),
            }
    output = OUT / "paired-predictions.parquet"
    assert not output.exists()
    paired.to_parquet(output, index=False)
    C.write(OUT / "report.json", C.seal({
        "status": "COMPLETED", "registration": E.as_ref(REG), "preparation": E.as_ref(OUT / "preparation.json"),
        "predictions": E.as_ref(output), "fits": fits, "fixed_current204_replayed_exactly": True,
        "production_changes": 0, "scope_for_conditional_nll": "Full-field probability, averaged over races won by a qualifying starter",
        "results": result,
    }, "report_sha"), immutable=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "prepare", "fit", "evaluate"))
    action = cli.parse_args().action
    if action == "fit":
        with ProcessPoolExecutor(max_workers=2) as pool:
            list(pool.map(train_fit, (M.SEEDS[::2], M.SEEDS[1::2])))
    else:
        {"register": register, "prepare": prepare, "evaluate": evaluate}[action]()
