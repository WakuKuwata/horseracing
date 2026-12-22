"""Same-cohort 204 comparison with a two-column maternal sibling clock feature."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_eval.metrics import ece_equal_mass
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from scripts import jrdb_maternal_clock_features as F
from scripts.jrdb_morning184 import common as C

OUT = C.ROOT / "artifacts/sk-10am-maternal-clock204-20261125"
REG = OUT / "registration.json"
EARLY = runpy.run_path(str(C.ROOT / "artifacts/sk-10am-annual-early-stop-20261124/experiment.py"))
E, BASE, O, W, ROI = (EARLY[key] for key in ("E", "BASE", "O", "W", "ROI"))
CLOCK = C.ROOT / "artifacts/sk-10am-clock-pretrain-20261124/clock-evidence.json"
PROVENANCE = C.ROOT / "artifacts/source-exclusive180/dataset-base/provenance.json"
YEARS = tuple(E.SEEDS)
SEEDS = tuple(range(1, 16))
THRESHOLD, STAKE = 1.2, 100
ARMS = ("current204", "maternal_clock204")


def register():
    base = E.registration()
    clock = E.read(CLOCK)
    pins = EARLY["registration"]()["pins"]
    assert pins["source"] == {name: base["data"][name] for name in ("training", "evaluation")}
    C.write(REG, C.seal({
        "registered_at": dt.datetime.now(dt.UTC).isoformat(),
        "code": [E.as_ref(Path(__file__).resolve()), E.as_ref(Path(F.__file__).resolve())],
        "204_registration": E.as_ref(E.REGISTRATION), "clock_evidence": E.as_ref(CLOCK),
        "clock_labels": clock["clock_labels"], "canonical_starts": clock["canonical_results"],
        "provenance_watermark": E.as_ref(PROVENANCE), "pins": pins,
        "numeric": base["numeric"], "categorical": base["categorical"],
        "cat_maps": base["long_category_maps"], "observed_categories": base["long_observed_categories"],
        "training_years": [2010, 2023], "test_years": list(YEARS),
        "seeds_by_year": {str(k): v for k, v in E.SEEDS.items()},
        "rounds": E.F.ROUNDS, "parameters": W["PARAMS"],
        "new_features": F.FEATURES, "low_career_previous_starts_max": F.LOW_CAREER,
        "pedigree_keys": "same-day UKC; blood number plus birth date; parent name normalized and parent birth year; exclude conflicts",
        "clock_cutoff": "Prior calendar years only for both train and evaluation; first three observed flat JRA starts, missing clocks not replaced",
        "pooling": "Mean of available early clocks for each sibling, one observation per horse, self excluded. Mother shrunk to sire/damsire priors; missing if no sibling.",
        "pooling_strength": {"mother": F.MOTHER_PRIOR, "parents": F.PARENT_PRIOR},
        "fixed": {"old112": True, "market_adjustment": True, "calibration": BASE["CALIBRATION_EXPONENT"],
                  "conditional_weight": E.CONDITIONAL_WEIGHT, "market_weight": E.CORRECTION_WEIGHT},
        "payout": "Actual single-win payouts per 100 JPY from verified JRDB HJC; price for selection is JRDB 10am odds",
        "bet_policy": {"threshold": THRESHOLD, "stake_yen": STAKE},
        "historical_eval_previously_used": True, "production_changes": 0,
    }, "registration_sha"), immutable=True)


def registration():
    reg = C.sealed(C.read(REG), "registration_sha")
    runner, features = reg["code"]
    E.verified(features)
    active = E.as_ref(Path(__file__).resolve())
    if active != runner:
        revision = C.sealed(C.read(OUT / "scoring-amendment.json"), "amendment_sha")
        assert revision["registration_sha"] == reg["registration_sha"]
        assert revision["updated_runner"] == active
        preserved = revision["original_runner"]
        assert preserved["sha256"] == runner["sha256"]
        E.verified(preserved)
    assert E.verified(reg["204_registration"]) == E.REGISTRATION
    return reg


def prepare():
    reg = registration()
    training, held = (pd.read_parquet(E.verified(reg["pins"]["source"][kind]),
                                    columns=E.FIELDS + ["career_starts"]) for kind in ("training", "evaluation"))
    assert training.race_id.nunique() == 31356 and training.race_date.max() < held.race_date.min()
    assert len(held) == 85515 and held.race_id.nunique() == 6249
    starts = pd.read_parquet(E.verified(reg["canonical_starts"]), columns=F.KEYS + ["career_starts"])
    assert not starts.duplicated(F.KEYS).any()
    usable_starts = starts.loc[starts.career_starts.between(0, 2), F.KEYS]
    clocks = pd.read_parquet(E.verified(reg["clock_labels"]),
                            columns=F.KEYS + ["clock_target", "reference_last_day"])
    assert clocks.reference_last_day.str[:4].lt(clocks.race_date.str[:4]).all()
    assert np.isfinite(clocks.clock_target).all()
    events = usable_starts.merge(clocks[F.KEYS + ["clock_target"]], on=F.KEYS, validate="one_to_one")
    assert events.groupby("horse_id").size().le(3).all()
    targets = pd.concat([training[F.KEYS + ["career_starts"]], held[F.KEYS + ["career_starts"]]], ignore_index=True)
    assert not targets.duplicated(F.KEYS).any()
    ukc_pins, hjc_pins = {}, {}
    relations, record_checks = F.read_pedigree(set(events.race_date) | set(targets.race_date), ukc_pins)
    assert not relations.duplicated(["race_date", "horse_id"]).any()
    targets = targets.merge(relations, on=["race_date", "horse_id"], how="left", validate="many_to_one")
    events = events.merge(relations, on=["race_date", "horse_id"], how="left", validate="many_to_one")
    outputs, coverage = [], {}
    for year, group in targets.groupby(targets.race_date.str[:4], sort=True):
        subset = events.loc[events.race_date.lt(f"{year}-01-01")]
        data = F.family_features(group.reset_index(drop=True), subset)
        outputs.append(data)
        known = data[F.FEATURES[0]].notna()
        coverage[year] = {"rows": len(data), "low_career": int(group.career_starts.le(2).sum()),
                          "with_sibling_clock": int(known.sum()), "prior_clock_rows": len(subset),
                          "prior_latest_race_date": subset.race_date.max() if len(subset) else None}
    combined = pd.concat(outputs, ignore_index=True)
    assert combined[F.KEYS].equals(targets[F.KEYS])
    payouts = F.read_payouts(held, hjc_pins)
    provenance = C.read(E.verified(reg["provenance_watermark"]))
    assert C.digest(provenance["canonical_raw_watermark"]) == provenance["canonical_raw_watermark_sha"]
    hjc = {row["data_date"].replace("-", ""): row["sha256"] for row in provenance["canonical_raw_watermark"]
           if row["kind"] == "HJC" and row["source"] == "jrdb" and row["bytes_verified"] is True}
    assert all(hjc.get(Path(path).parent.name) == sha for path, sha in hjc_pins.items())
    assert set(payouts.race_id) == set(held.race_id)
    features_path, payout_path = OUT / "features.parquet", OUT / "payouts.parquet"
    assert not features_path.exists() and not payout_path.exists()
    combined.to_parquet(features_path, index=False)
    payouts.to_parquet(payout_path, index=False)
    C.write(OUT / "preparation.json", C.seal({
        "registration_sha": reg["registration_sha"], "features": E.as_ref(features_path),
        "payouts": E.as_ref(payout_path), "file_sha_by_kind": {"UKC": ukc_pins, "HJC": hjc_pins},
        "source_rows": len(events), "coverage_by_year": coverage, "ukc_record_checks": record_checks,
        "payout_races": len(payouts), "historical_publication_time_proven": False,
    }, "prepare_sha"), immutable=True)
    W["emit"]("prepared", evaluation_races=len(payouts), support={str(y): coverage[str(y)] for y in YEARS})


def prepared(reg):
    p = C.sealed(C.read(OUT / "preparation.json"), "prepare_sha")
    assert p["registration_sha"] == reg["registration_sha"]
    return p


def train_fit(seeds):
    reg = registration()
    proof = prepared(reg)
    feature = pd.read_parquet(E.verified(proof["features"]))
    data = [pd.read_parquet(E.verified(reg["pins"]["source"][kind])) for kind in ("training", "evaluation")]
    train, held = [orig.merge(feature, on=F.KEYS, how="left", validate="one_to_one", sort=False) for orig in data]
    assert train[E.FIELDS].equals(data[0][E.FIELDS]) and held[E.FIELDS].equals(data[1][E.FIELDS])
    spec = {key: reg[key] for key in ("numeric", "categorical", "cat_maps", "observed_categories")}
    spec["numeric"] = [*spec["numeric"], *reg["new_features"]]
    names = spec["numeric"] + spec["categorical"]
    categories = list(range(len(spec["numeric"]), len(names)))
    X, Y = (design_matrix(frame, spec) for frame in (train, held))
    sizes, held_sizes = (O.sizes_from_ids(frame.race_id.to_numpy()) for frame in (train, held))
    y = train.won.to_numpy(float)
    loss = O.conditional_objective(sizes, y)
    dest = OUT / "fits"
    spec_path = C.write(dest / "feature-spec.json", spec, immutable=True)
    for seed in seeds:
        stage = dest / str(seed)
        if stage.exists():
            receipt = C.sealed(C.read(stage / "fit.json"), "fit_sha")
            assert receipt["registration_sha"] == reg["registration_sha"] and receipt["seed"] == seed
            E.verified(receipt["model"])
            E.verified(receipt["prediction"])
            continue
        started = monotonic()
        dataset = lgb.Dataset(X, label=y, feature_name=names, categorical_feature=categories)
        estimator = lgb.train({**reg["parameters"], "objective": loss, "seed": seed}, dataset,
                              num_boost_round=reg["rounds"])
        assert estimator.current_iteration() == reg["rounds"]
        raw = estimator.predict(Y, raw_score=True, num_threads=1)
        with TemporaryDirectory(dir=dest, prefix=f".{seed}-") as work:
            path = Path(work)
            estimator.save_model(str(path / "model.txt"))
            replay = lgb.Booster(model_file=str(path / "model.txt"))
            np.testing.assert_array_equal(raw, replay.predict(Y, raw_score=True, num_threads=1))
            held[E.FIELDS].assign(value=O.probabilities(raw, held_sizes)).to_parquet(path / "prediction.parquet", index=False)
            items = {key: {"path": str(stage / filename), "sha256": E.sha(path / filename)}
                     for key, filename in (("model", "model.txt"), ("prediction", "prediction.parquet"))}
            C.write(path / "fit.json", C.seal({
                **items, "seed": seed, "registration_sha": reg["registration_sha"],
                "features": E.as_ref(spec_path), "native_reload_matches": True, "rounds": reg["rounds"],
                "training_races": len(sizes), "train_last": train.race_date.max(),
                "seconds": monotonic() - started,
            }, "fit_sha"), immutable=True)
            path.rename(stage)
        W["emit"]("maternal_fit_done", seed=seed, seconds=monotonic() - started)


def scores_low_history(rows, arm):
    p = rows[arm]
    selected = rows.career_starts.le(F.LOW_CAREER)
    race_mass = p.groupby(rows.race_id).transform("sum")
    winner_nll = -np.log((p / race_mass).loc[selected & rows.won]).mean()
    raw, label = p.loc[selected].to_numpy(), rows.loc[selected, "won"].to_numpy(float)
    clip = raw.clip(1e-15, 1 - 1e-15)
    return {"winner_nll": float(winner_nll), "logloss": float(-(label * np.log(clip) + (1-label) * np.log1p(-clip)).mean()),
            "brier": float(np.mean((raw-label)**2)), "ece": float(ece_equal_mass(raw, label, bins=10)["ece"]),
            "nll_races": int((selected & rows.won).sum()), "n_horses": int(selected.sum()),
            "n_races_with_low_career_entry": int(rows.loc[selected, "race_id"].nunique())}


def ticket_report(rows):
    budgets = (rows.current204 * rows.odds > THRESHOLD).groupby(rows.race_id).sum()
    metrics = {}
    for arm in ARMS:
        value = rows[arm] * rows.odds
        variants = {
            "equal_points_per_race": ROI["choose"](rows, value, budgets).sort_values(),
            "existing_threshold": rows.index[value.gt(THRESHOLD)],
        }
        metrics[arm] = {name: ROI["result"](rows, take, rows.gross, STAKE)[0] for name, take in variants.items()}
    assert metrics["current204"]["equal_points_per_race"] == metrics["current204"]["existing_threshold"]
    assert len({m["equal_points_per_race"]["bets"] for m in metrics.values()}) == 1
    return metrics


def evaluate():
    reg = registration()
    prep = prepared(reg)
    held = pd.read_parquet(E.verified(reg["pins"]["source"]["evaluation"]))
    anchor = pd.read_parquet(E.verified(reg["pins"]["fixed204"]))
    assert anchor[E.FIELDS].equals(held[E.FIELDS])
    parts, raw_heads, fits = [], [], {}
    for seed in SEEDS:
        path = OUT / "fits" / str(seed) / "fit.json"
        fit = C.sealed(C.read(path), "fit_sha")
        assert fit["registration_sha"] == reg["registration_sha"] and fit["seed"] == seed
        E.verified(fit["model"])
        rows = pd.read_parquet(E.verified(fit["prediction"]))
        assert rows[E.FIELDS].equals(held[E.FIELDS])
        raw_heads.append(rows.value.to_numpy(float))
        fits[str(seed)] = E.as_ref(path)
    raw_heads = np.stack(raw_heads)
    for year, (use, field, sizes, bump, c112, current, _) in BASE["incumbent_inputs"](reg["pins"], held).items():
        np.testing.assert_array_equal(current, anchor.loc[use, "current204"])
        prior = raw_heads[:E.SEEDS[year], use].mean(axis=0)
        raw = EARLY["combine"](prior, sizes, bump, c112)
        candidate, _ = BASE["calibrate"](field, raw)
        parts.append(field.assign(current204=current, maternal_clock204=candidate,
                                  career_starts=held.loc[use, "career_starts"].to_numpy(), year=year))
    paired = pd.concat(parts, ignore_index=True)
    assert paired[E.FIELDS].equals(held[E.FIELDS])
    payouts = pd.read_parquet(E.verified(prep["payouts"]))
    paired = paired.merge(payouts, on="race_id", validate="many_to_one", sort=False)
    assert paired[E.FIELDS].equals(held[E.FIELDS])
    paired["gross"] = np.where(paired.won, paired.win_payoff_yen, 0)
    reports = {}
    for name, frame in {"pooled": paired, **{str(y): paired.loc[paired.year.eq(y)] for y in YEARS}}.items():
        views = {arm: frame[E.FIELDS].assign(p_raw=frame[arm]) for arm in ARMS}
        low = {arm: scores_low_history(frame, arm) for arm in ARMS}
        reports[name] = {
            "races": int(frame.race_id.nunique()),
            "all_quality": E.compare_pair(views[ARMS[1]], views[ARMS[0]]),
            "low_career_quality": low,
            "low_career_delta_nll": low[ARMS[1]]["winner_nll"] - low[ARMS[0]]["winner_nll"],
            "all_tickets": ticket_report(frame),
            "low_career_tickets": ticket_report(frame.loc[frame.career_starts.le(F.LOW_CAREER)]),
        }
    path = OUT / "paired-predictions.parquet"
    assert not path.exists()
    paired.to_parquet(path, index=False)
    C.write(OUT / "report.json", C.seal({
        "status": "COMPLETED", "registration": E.as_ref(REG),
        "preparation": E.as_ref(OUT / "preparation.json"), "predictions": E.as_ref(path), "fits": fits,
        "fixed_current204_replayed_exactly": True, "results": reports,
        "low_career_nll": "Full-field mass; mean for races won by an entrant with <=2 previous starts",
        "low_career_tickets": "Compare wagers only within entrants with <=2 previous starts",
        "production_changes": 0,
    }, "report_sha"), immutable=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "prepare", "fit", "evaluate"))
    action = cli.parse_args().action
    if action == "fit":
        with ProcessPoolExecutor(max_workers=2) as pool:
            list(pool.map(train_fit, (SEEDS[::2], SEEDS[1::2])))
    else:
        {"register": register, "prepare": prepare, "evaluate": evaluate}[action]()
