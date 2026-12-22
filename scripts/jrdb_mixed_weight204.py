"""Train and evaluate annual 204 with race weights set by the 10:00 win odds."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
import hashlib
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from scripts import jrdb_204_error_attribution as attribution
from scripts import jrdb_pedigree_profile_retrain as prior

C, E, O, BASE, EARLY, W = prior.C, prior.E, prior.O, prior.BASE, prior.EARLY, prior.W
OUT = C.ROOT / "artifacts/sk-10am-mixed-weight204-20261126"
REG, SELECTION, REPORT = (OUT / name for name in ("registration.json", "selection.json", "report.json"))
ATTRIBUTION = attribution.OUT / "ten-am.json"
DECAY = C.ROOT / "artifacts/sk-10am-decay-walk-forward-20261123/decay.py"
WEIGHTS = (1.25, 1.5, 2.0)
INNER = (2022, 2023)
EVAL_SEEDS = {2024: tuple(range(1, 4)), 2025: tuple(range(1, 4)), 2026: tuple(range(1, 16))}
CUTOFF, MISS, ROUNDS, WORKERS = .25, .05, 300, 4


def race_flags(race_ids, odds):
    sizes = O.sizes_from_ids(race_ids)
    prices = np.asarray(odds, dtype=float)
    assert prices.shape == (int(sizes.sum()),) and np.isfinite(prices).all() and (prices >= 1).all()
    starts = np.r_[0, sizes.cumsum()[:-1]]
    inv = 1 / prices
    shares = inv / np.repeat(np.add.reduceat(inv, starts), sizes)
    top = np.maximum.reduceat(shares, starts)
    return sizes, shares, top <= CUTOFF


def weights_for(mixed, multiplier):
    unscaled = np.where(mixed, multiplier, 1.0)
    weights = unscaled / unscaled.mean()
    assert np.isfinite(weights).all() and (weights > 0).all()
    np.testing.assert_allclose(weights.mean(), 1, atol=1e-15)
    return weights


def register():
    annual = EARLY["registration"]()
    old = prior.registration()
    report = C.sealed(C.read(ATTRIBUTION), "report_sha")
    assert len(annual["numeric"] + annual["categorical"]) == 234
    E.verified(report["stage_predictions"])
    assert W["ROUNDS"] == ROUNDS and W["PARAMS"] == old["parameters"]
    check = runpy.run_path(str(DECAY))["objective_checks"]()
    sizes, _, flags = race_flags(np.array(["a"] * 4 + ["b"] * 3), [4, 4, 4, 4, 2, 4, 4])
    np.testing.assert_array_equal(sizes, [4, 3])
    np.testing.assert_array_equal(flags, [True, False])
    w = weights_for(flags, 1.5)
    np.testing.assert_allclose(w[0] / w[1], 1.5)
    C.write(REG, C.seal({
        "status": "REGISTERED_BEFORE_NEW_FITS", "registered_at": dt.datetime.now(dt.UTC).isoformat(),
        "code": E.as_ref(__file__), "objective_code": E.as_ref(DECAY),
        "annual": E.as_ref(EARLY["REG"]), "baseline_registration": E.as_ref(prior.REG),
        "official_payouts_and_oof": E.as_ref(prior.D.REG), "prior_attribution": E.as_ref(ATTRIBUTION),
        "objective_checks": check, "candidate_multipliers": list(WEIGHTS), "control_multiplier": 1.0,
        "race_flag": "max inverse JRDB 10:00 win odds divided by its race's inverse-odds sum <= 0.25",
        "weight_rule": "one weight per race; divide by the mean weight per training race; multiply both derivatives",
        "rounds": ROUNDS, "fit_params": W["PARAMS"], "first_training_year": 2010,
        "selection_years": list(INNER), "selection_seeds": [1],
        "selection_rule": "pick best nonuniform multiplier by pooled all-race NLL on 2022-23; compare with uniform control; no win calibration",
        "fixed_post_processing": "same annual204 market bump, old112 share and production win calibration",
        "evaluation_seeds": {str(k): list(v) for k, v in EVAL_SEEDS.items()},
        "evaluation_cohort_seen_in_earlier_research": True,
    }, "registration_sha"), immutable=True)


def registration():
    reg = C.sealed(C.read(REG), "registration_sha")
    for key in ("code", "objective_code", "annual", "baseline_registration", "prior_attribution"):
        E.verified(reg[key])
    assert reg["code"] == E.as_ref(__file__)
    return reg


def fit_dir(year, mult, seed):
    return OUT / "fits" / str(year) / f"x{mult:g}" / f"{seed:02d}"


def fit_group(task):
    year, mult, seeds = task
    reg = registration()
    seeds = [s for s in seeds if not (fit_dir(year, mult, s) / "fit.json").exists()]
    if not seeds:
        return
    start = monotonic()
    annual = EARLY["registration"]()
    train = EARLY["read_rows"](annual, 2010, year - 1)
    held = EARLY["read_rows"](annual, year, year)
    assert train.race_date.max() < held.race_date.min() and set(train.race_id).isdisjoint(held.race_id)
    sizes, shares, mixed = race_flags(train.race_id.to_numpy(), train.odds.to_numpy())
    np.testing.assert_allclose(shares, train.q.to_numpy(float), atol=1e-12, rtol=0)
    weights = weights_for(mixed, mult)
    labels = train.won.to_numpy(float)
    objective = runpy.run_path(str(E.verified(reg["objective_code"])))["weighted_objective"](sizes, labels, weights)
    schema = EARLY["schema"](annual, train)
    features = schema["numeric"] + schema["categorical"]
    categories = list(range(len(schema["numeric"]), len(features)))
    x, xt = (design_matrix(rows, schema) for rows in (train, held))
    held_sizes = O.sizes_from_ids(held.race_id.to_numpy())
    folder = fit_dir(year, mult, 1).parent
    schema_path = C.write(folder / "schema.json", C.seal(schema, "schema_sha"), immutable=True)
    trace = {
        "registration_sha": reg["registration_sha"], "year": year, "multiplier": mult,
        "train_first": train.race_date.min(), "train_last": train.race_date.max(),
        "train_races": len(sizes), "train_rows": len(train), "train_mixed_races": int(mixed.sum()),
        "weight_mean_per_race": float(weights.mean()),
        "weight_min": float(weights.min()), "weight_max": float(weights.max()),
        "weights_sha256": hashlib.sha256(weights.astype("<f8").tobytes()).hexdigest(),
        "features": E.as_ref(schema_path), "rounds": reg["rounds"],
        "fresh_dataset_per_seed": True,
    }
    frame = held[E.FIELDS]
    del train, held, shares
    for seed in seeds:
        destination = fit_dir(year, mult, seed)
        W["emit"]("mixed_weight_fit_started", year=year, multiplier=mult, seed=seed)
        fit_start = monotonic()
        dataset = lgb.Dataset(x, label=labels, feature_name=features, categorical_feature=categories)
        model = lgb.train({**reg["fit_params"], "objective": objective, "seed": seed}, dataset,
                          num_boost_round=reg["rounds"])
        assert model.current_iteration() == reg["rounds"]
        with TemporaryDirectory(dir=folder, prefix=f"fit-{seed}-") as work:
            stage = Path(work) / "complete"
            stage.mkdir()
            weights_path, prediction_path = stage / "model.txt", stage / "prediction.parquet"
            model.save_model(str(weights_path))
            replay = lgb.Booster(model_file=str(weights_path))
            scores = replay.predict(xt, raw_score=True, num_threads=1)
            np.testing.assert_array_equal(scores, model.predict(xt, raw_score=True, num_threads=1))
            frame.assign(parent=O.probabilities(scores, held_sizes)).to_parquet(prediction_path, index=False)
            assets = {name: {"path": str(destination / file.name), "sha256": E.sha(file)}
                      for name, file in (("model", weights_path), ("prediction", prediction_path))}
            C.write(stage / "fit.json", C.seal({**trace, **assets, "seed": seed, "native_replay_equal": True,
                                               "fit_seconds": monotonic() - fit_start,
                                               "elapsed": monotonic() - start}, "fit_sha"), immutable=True)
            stage.rename(destination)
        W["emit"]("mixed_weight_fit_finished", year=year, multiplier=mult, seed=seed,
                  seconds=round(monotonic() - fit_start, 2))


def run_jobs(tasks):
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(fit_group, tasks))


def member(reg, year, mult, seed, held):
    path = fit_dir(year, mult, seed) / "fit.json"
    fit = C.sealed(C.read(path), "fit_sha")
    assert (fit["year"], fit["multiplier"], fit["seed"]) == (year, mult, seed)
    assert fit["registration_sha"] == reg["registration_sha"]
    assert fit["train_last"] < held.race_date.min() and fit["native_replay_equal"]
    E.verified(fit["model"])
    E.verified(fit["features"])
    frame = pd.read_parquet(E.verified(fit["prediction"]))
    assert frame[E.FIELDS].equals(held[E.FIELDS])
    return frame.parent.to_numpy(float), E.as_ref(path)


def select(reg):
    annual = EARLY["registration"]()
    baseline = prior.registration()
    data = prior.D.registration()
    oof = pd.read_parquet(E.verified(data["oof_components"]))
    result = {f"{w:g}": {} for w in (1.0, *WEIGHTS)}
    for year in INNER:
        held = EARLY["read_rows"](annual, year, year)
        folded = oof.loc[oof.year.eq(year)].reset_index(drop=True)
        assert held[E.FIELDS + ["q"]].equals(folded[E.FIELDS + ["q"]])
        sizes, _, mixed = race_flags(held.race_id.to_numpy(), held.odds)
        plain, refs = prior.base_members(baseline, annual, year, held, 1, (ROUNDS,))
        arms = {1.0: (plain[ROUNDS][0], refs[0])}
        arms.update({mult: member(reg, year, mult, 1, held) for mult in WEIGHTS})
        for mult, (parent, fit) in arms.items():
            p = EARLY["combine"](parent, sizes, folded.market_bump.to_numpy(float), folded.c112.to_numpy(float))
            losses = EARLY["race_losses"](held, p)
            result[f"{mult:g}"][str(year)] = {
                "races": len(sizes), "mixed_races": int(mixed.sum()), "all_nll_sum": float(losses.sum()),
                "mixed_nll_sum": float(losses[mixed].sum()), "other_nll_sum": float(losses[~mixed].sum()), "fit": fit,
            }
    chosen = min(WEIGHTS, key=lambda w: (sum(v["all_nll_sum"] for v in result[f"{w:g}"].values()), w))
    C.write(SELECTION, C.seal({"registration_sha": reg["registration_sha"], "selected_multiplier": chosen,
                              "folds": result}, "selection_sha"), immutable=True)
    W["emit"]("mixed_weight_selected", multiplier=chosen)


def miss_mask(rows, arm):
    p = rows[arm]
    normalized = p / p.groupby(rows.race_id, sort=False).transform("sum")
    return normalized[rows.won].le(MISS)


def summarize(rows):
    base, challenger = (rows[E.FIELDS].assign(p_raw=rows[m]) for m in ("annual204", "weighted204"))
    reference_miss = miss_mask(rows, "annual204")
    candidate_miss = miss_mask(rows, "weighted204")
    return {
        "races": rows.race_id.nunique(), "horses": len(rows),
        "quality": E.compare_pair(challenger, base),
        "winner_probability_le_5pct": {
            "annual204": int(reference_miss.sum()), "weighted204": int(candidate_miss.sum()),
            "avoided": int((reference_miss & ~candidate_miss).sum()),
            "added": int((~reference_miss & candidate_miss).sum()),
        },
        "tickets": prior.ticket_report(rows, ("annual204", "weighted204")),
    }


def panels(group):
    return {"all": summarize(group), "mixed": summarize(group.loc[group.mixed]),
            "other": summarize(group.loc[~group.mixed])}


def evaluate(reg, multiplier):
    annual = EARLY["registration"]()
    attribution_report = C.sealed(C.read(E.verified(reg["prior_attribution"])), "report_sha")
    baseline = pd.read_parquet(E.verified(attribution_report["stage_predictions"]))
    held = EARLY["read_rows"](annual, 2024, 2026)
    assert baseline[E.FIELDS].equals(held[E.FIELDS]) and held.race_id.nunique() == 6249
    output, evidence = [], {}
    for year, (take, _, sizes, bump, old, *_rest) in BASE["incumbent_inputs"](annual["pins"], held).items():
        rows = held.loc[take].reset_index(drop=True)
        frame = baseline.loc[take, E.FIELDS + ["year", "odds_only", "annual204", "winner_head", "lead_minutes", "gross"]].reset_index(drop=True)
        assert rows[E.FIELDS].equals(frame[E.FIELDS])
        members = [member(reg, year, multiplier, seed, rows) for seed in EVAL_SEEDS[year]]
        evidence[str(year)] = [ref for _, ref in members]
        parent = np.mean([p for p, _ in members], axis=0)
        same_parent = frame.winner_head.to_numpy(float)
        unchanged = BASE["calibrate"](frame, EARLY["combine"](same_parent, sizes, bump, old))[0]
        np.testing.assert_array_equal(unchanged, frame.annual204)
        p = BASE["calibrate"](frame, EARLY["combine"](parent, sizes, bump, old))[0]
        _, q, mixed = race_flags(rows.race_id.to_numpy(), rows.odds)
        np.testing.assert_allclose(q, frame.odds_only, rtol=0, atol=1e-12)
        output.append(frame.assign(weighted204=p, weighted_winner_head=parent, mixed=np.repeat(mixed, sizes)))
    rows = pd.concat(output, ignore_index=True)
    assert rows[E.FIELDS].equals(held[E.FIELDS]) and rows.loc[rows.mixed, "race_id"].nunique() == 3083
    predictions = OUT / "stage-predictions.parquet"
    rows.to_parquet(predictions, index=False)
    early = rows.loc[rows.lead_minutes.between(90, 150)]
    result = {str(k): panels(g) for k, g in [("pooled", rows), *rows.groupby("year")]}
    result["10am_90_150"] = {str(k): panels(g) for k, g in [("pooled", early), *early.groupby("year")]}
    note = C.seal({
        "status": "COMPLETED", "registration": E.as_ref(REG), "selection": E.as_ref(SELECTION),
        "predictions": E.as_ref(predictions), "fit_receipts": evidence,
        "baseline_replay_bit_equal": True, "selected_multiplier": multiplier,
        "span": [rows.race_date.min(), rows.race_date.max()], "races": 6249, "results": result,
        "new_training_fits": 2 * len(WEIGHTS) + sum(map(len, EVAL_SEEDS.values())), "production_changes": 0,
    }, "report_sha")
    print(C.write(REPORT, note, immutable=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "select", "evaluate"))
    stage = parser.parse_args().stage
    if not REG.exists():
        register()
    reg = registration()
    if not SELECTION.exists():
        if stage == "evaluate":
            raise FileNotFoundError(SELECTION)
        run_jobs([(year, mult, (1,)) for year in INNER for mult in WEIGHTS])
        select(reg)
    if stage == "select" or REPORT.exists():
        return
    selection = C.sealed(C.read(SELECTION), "selection_sha")
    assert selection["registration_sha"] == reg["registration_sha"]
    multiplier = selection["selected_multiplier"]
    if stage == "run":
        run_jobs([(year, multiplier, seeds[start:start + 3])
                  for year, seeds in EVAL_SEEDS.items() for start in range(0, len(seeds), 3)])
    evaluate(reg, multiplier)


if __name__ == "__main__":
    main()
