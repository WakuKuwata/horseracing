"""Retrain annual 204 on matching historical rows with raw or compressed JRDB profiles."""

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

from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from scripts import jrdb_annual15_forward as Annual
from scripts import jrdb_dam_phenotype204 as D

C, E, O, BASE, EARLY, W = D.C, D.E, D.O, D.BASE, D.M.EARLY, D.M.W
OUT = C.ROOT / "artifacts/sk-10am-pedigree-profile-retrain-20261126"
PROOF = OUT / "feature-proof.json"
REG, SELECT = OUT / "registration.json", OUT / "checkpoint-selection.json"
GROUPS = ("existing", "profile", "pca16")
ARMS = ("annual204", *GROUPS)
KEYS = ["race_id", "horse_id", "race_date"]
INNER, OUTER, SEEDS = (2022, 2023), (2024, 2025, 2026), (1, 2, 3)
GRID = (150, 200, 250, 300)
COMPONENTS = 16
WORKERS = 4
PAIRS = tuple((k, ARMS[0]) for k in GROUPS) + (
    ("profile", "existing"), ("pca16", "existing"), ("pca16", "profile"),
)


def load_proof():
    value = C.read(PROOF)
    for key in ("proof_sha", "feature_proof_sha", "report_sha", "receipt_sha"):
        if key in value:
            C.sealed(value, key)
            break
    else:
        raise ValueError("Missing feature proof seal")
    assert set(value["profile_columns"]).isdisjoint(value["support_columns"])
    assert len(value["profile_columns"]) > COMPONENTS
    assert E.verified(value["features"]) == OUT / "features.parquet"
    return value


def verify_runner(reference):
    code = Path(__file__).resolve()
    assert Path(reference["path"]) == code
    for candidate in (code, OUT / "registered-runner.py", OUT / "selection-runner.py"):
        if candidate.is_file() and E.sha(candidate) == reference["sha256"]:
            return
    raise ValueError("Registered runner version is missing")


def registration():
    reg = C.sealed(C.read(REG), "registration_sha")
    verify_runner(reg["code"])
    assert E.verified(reg["feature_proof"]) == PROOF
    assert E.verified(reg["annual_early"]) == EARLY["REG"]
    assert E.verified(reg["previous_payouts_and_baseline"]) == D.REG
    return reg


def register():
    proof = load_proof()
    annual = EARLY["registration"]()
    native15 = C.read(Annual.RESEARCH / "report.json")
    assert len(native15["fit_receipts"]) == 15
    C.write(REG, C.seal({
        "registered_at": dt.datetime.now(dt.UTC).isoformat(),
        "code": E.as_ref(Path(__file__).resolve()), "feature_proof": E.as_ref(PROOF),
        "materialized_features": E.as_ref(OUT / "features.parquet"),
        "annual_early": E.as_ref(EARLY["REG"]), "previous_payouts_and_baseline": E.as_ref(D.REG),
        "annual15_report": E.as_ref(Annual.RESEARCH / "report.json"),
        "base_reference_fit": {
            **{str(year): annual["validation_fits"][str(year)]["winner"][:1] for year in INNER},
            **{str(year): annual["evaluation_fits"][str(year)] for year in OUTER[:2]},
            "2026": native15["fit_receipts"],
        },
        "parameters": W["PARAMS"], "selection_years": list(INNER), "selection_seed": 1,
        "evaluation_years": list(OUTER), "initial_evaluation_seeds": list(SEEDS),
        "boosting_checkpoint_grid": list(GRID), "training_first_year": 2010,
        "tuning_rule": "minimum race-weighted 2022–2023 NLL with prior-year-only 112 and market, no winner calibration",
        "outer_stack": "fixed old112, market correction, 0.648 share and 1.045513 mass-preserving calibration",
        "pca_components": COMPONENTS, "pca_source": "train-only centered and scaled profile measurements; common availability flags and support columns",
        "profile_columns": proof["profile_columns"], "support_columns": proof["support_columns"],
        "evaluation_cohort_seen_previously": True, "threads_per_fit": 1, "fit_workers": WORKERS,
    }, "registration_sha"), immutable=True)


def paths(year, arm, seed):
    return OUT / "fits" / str(year) / arm / f"{seed:02d}"


def transform(train, held, profile, arm, reg):
    measurements = reg["profile_columns"]
    support = reg["support_columns"]
    raw = []
    for rows in (train, held):
        merged = rows[KEYS].merge(profile, on=KEYS, how="left", validate="one_to_one", sort=False, indicator=True)
        assert merged[KEYS].equals(rows[KEYS]) and merged.pop("_merge").eq("both").all()
        raw.append(merged)
    training, evaluation = (v[measurements].to_numpy(float) for v in raw)
    assert not np.isinf(training).any() and not np.isinf(evaluation).any()
    seen = np.isfinite(training).any(axis=0)
    mean = np.zeros(len(measurements))
    scale = np.ones(len(measurements))
    mean[seen] = np.nanmean(training[:, seen], axis=0)
    scale[seen] = np.maximum(np.nanstd(training[:, seen], axis=0), 1e-6)
    observed = [np.isfinite(v) & seen for v in (training, evaluation)]
    standardized = [
        np.where(valid, np.clip((v - mean) / scale, -8, 8), 0).astype(np.float32)
        for v, valid in zip((training, evaluation), observed, strict=True)
    ]
    spec = {"measurement_columns": measurements, "support_columns": support, "train_observed": seen.tolist(),
            "mean": mean.tolist(), "scale": scale.tolist()}
    if arm == "pca16":
        x = standardized[0].astype(np.float64)
        center = x.mean(axis=0)
        centered = x - center
        eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered / len(x))
        components = eigenvectors[:, -COMPONENTS:][:, ::-1]
        sign = np.sign(components[np.argmax(np.abs(components), axis=0), np.arange(COMPONENTS)])
        components = components * sign
        total = max(1e-30, float(eigenvalues.sum()))
        spec.update(center=center.tolist(), components=components.tolist(),
                    explained_ratio=float(eigenvalues[-COMPONENTS:].sum() / total))
        additions = [(v - center) @ components for v in standardized]
        added_names = [f"pedigree_pc_{k:02}" for k in range(1, COMPONENTS + 1)]
    else:
        additions = standardized
        added_names = measurements
    names = added_names + support + [f"present_{c}" for c in measurements]
    values = [
        np.column_stack((new, block[support].to_numpy(float), valid.astype(np.float32)))
        for block, new, valid in zip(raw, additions, observed, strict=True)
    ]
    return names, values, spec


def fit_group(task):
    year, arm, seeds, rounds = task
    reg = registration()
    missing = [s for s in seeds if not (paths(year, arm, s) / "fit.json").is_file()]
    if not missing:
        return
    annual = EARLY["registration"]()
    train = EARLY["read_rows"](annual, 2010, year - 1)
    held = EARLY["read_rows"](annual, year, year)
    assert train.race_date.max() < held.race_date.min() and set(train.race_id).isdisjoint(held.race_id)
    schema = EARLY["schema"](annual, train)
    names = schema["numeric"] + schema["categorical"]
    cat = list(range(len(schema["numeric"]), len(names)))
    x, xt = (design_matrix(rows, schema) for rows in (train, held))
    profile = pd.read_parquet(E.verified(reg["materialized_features"]))
    extra, (left, right), encoder = transform(train, held, profile, arm, reg)
    names += extra
    x = np.column_stack((x, left)).astype(np.float32, copy=False)
    xt = np.column_stack((xt, right)).astype(np.float32, copy=False)
    assert len(set(names)) == len(names)
    sizes, test_sizes = (O.sizes_from_ids(rows.race_id.to_numpy()) for rows in (train, held))
    labels = train.won.to_numpy(float)
    objective = O.conditional_objective(sizes, labels)
    folder = paths(year, arm, 1).parent
    folder.mkdir(parents=True, exist_ok=True)
    transform_file = C.write(folder / "schema.json", C.seal({
        "input": schema, "output": names, "profile": encoder, "year": year, "arm": arm,
        "fitted_last_date": train.race_date.max(),
    }, "schema_sha"), immutable=True)
    trace = {
        "registration_sha": reg["registration_sha"], "schema": E.as_ref(transform_file),
        "training_code": E.as_ref(Path(__file__).resolve()), "fresh_dataset_per_seed": True,
        "train_first": train.race_date.min(), "train_last": train.race_date.max(),
        "train_races": len(sizes), "train_rows": len(train), "year": year, "arm": arm, "rounds": rounds,
    }
    output = held[E.FIELDS].copy()
    del profile, left, right, train, held
    steps = GRID if year in INNER else (rounds,)
    for seed in missing:
        destination = paths(year, arm, seed)
        W["emit"]("profile_fit_started", year=year, arm=arm, seed=seed, rounds=rounds)
        start = monotonic()
        dataset = lgb.Dataset(x, label=labels, feature_name=names, categorical_feature=cat)
        fitted = lgb.train({**reg["parameters"], "objective": objective, "seed": seed}, dataset,
                           num_boost_round=rounds)
        assert fitted.current_iteration() == rounds
        with TemporaryDirectory(dir=destination.parent, prefix=f"train-{seed}-") as tmp:
            stage = Path(tmp) / "ready"
            stage.mkdir()
            fitted.save_model(str(stage / "model.txt"))
            replay = lgb.Booster(model_file=str(stage / "model.txt"))
            parent = {}
            for step in steps:
                raw_score = fitted.predict(xt, num_iteration=step, raw_score=True, num_threads=1)
                saved_score = replay.predict(xt, num_iteration=step, raw_score=True, num_threads=1)
                np.testing.assert_array_equal(raw_score, saved_score)
                parent[f"n_{step}"] = O.probabilities(saved_score, test_sizes)
            output.assign(**parent).to_parquet(stage / "predictions.parquet", index=False)
            assets = {key: {"path": str(destination / filename), "sha256": E.sha(stage / filename)}
                      for key, filename in (("model", "model.txt"), ("predictions", "predictions.parquet"))}
            C.write(stage / "fit.json", C.seal({
                **trace, **assets, "seed": seed, "seconds": monotonic() - start, "native_replay_equal": True,
            }, "fit_sha"), immutable=True)
            stage.rename(destination)
        W["emit"]("profile_fit_finished", year=year, arm=arm, seed=seed, seconds=monotonic()-start)


def run_jobs(jobs):
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(fit_group, jobs))


def member(reg, year, arm, seed, held):
    path = paths(year, arm, seed) / "fit.json"
    receipt = C.sealed(C.read(path), "fit_sha")
    assert receipt["registration_sha"] == reg["registration_sha"]
    assert (receipt["year"], receipt["arm"], receipt["seed"]) == (year, arm, seed)
    assert receipt["train_last"] < held.race_date.min() and receipt["native_replay_equal"]
    if seed > 1:
        assert receipt["fresh_dataset_per_seed"]
    if "training_code" in receipt:
        verify_runner(receipt["training_code"])
    for k in ("model", "schema"):
        E.verified(receipt[k])
    scores = pd.read_parquet(E.verified(receipt["predictions"]))
    assert scores[E.FIELDS].equals(held[E.FIELDS])
    return scores, E.as_ref(path)


def base_members(reg, annual, year, held, seed_count, checkpoints):
    checkpoints = tuple(dict.fromkeys(checkpoints))
    train = EARLY["read_rows"](annual, 2010, year - 1)
    schema = EARLY["schema"](annual, train)
    x = design_matrix(held, schema)
    refs = reg["base_reference_fit"][str(year)][:seed_count]
    assert len(refs) == seed_count
    sizes = O.sizes_from_ids(held.race_id.to_numpy())
    results = {step: [] for step in checkpoints}
    for seed, ref in enumerate(refs, 1):
        fit = C.read(E.verified(ref))
        assert fit.get("seed") == seed or (year, seed) == (2023, 1) and "seed" not in fit
        if year == 2024:
            assert fit["reg_sha"] == E.sha(E.REGISTRATION) and fit["rounds"] == GRID[-1]
            assert E.registration()["long_training_years"] == list(range(2010, year))
            train_end = train.race_date.max()
        else:
            train_end = fit.get("train_end", fit.get("training_through", fit.get("train_last")))
        assert train_end is not None and str(train_end) < held.race_date.min()
        model = EARLY["winner_booster"](annual, fit)
        previous = pd.read_parquet(E.verified(fit["prediction"]))
        if year == 2024:
            previous = previous.loc[previous.race_date.str[:4].eq(str(year))].reset_index(drop=True)
        assert previous[E.FIELDS].equals(held[E.FIELDS])
        replay = model.predict(x, num_iteration=GRID[-1], raw_score=True, num_threads=1)
        if "raw_score" in previous:
            np.testing.assert_array_equal(replay, previous.raw_score)
        else:
            name = "value" if year == 2024 else "parent" if "parent" in previous else "p_parent"
            p = previous[name]
            np.testing.assert_array_equal(O.probabilities(replay, sizes), p)
        for step in checkpoints:
            raw = replay if step == GRID[-1] else model.predict(x, num_iteration=step, raw_score=True, num_threads=1)
            results[step].append(O.probabilities(raw, sizes))
    return results, refs


def tune(reg):
    annual = EARLY["registration"]()
    past = D.registration()
    parts = pd.read_parquet(E.verified(past["oof_components"]))
    records = {arm: {} for arm in GROUPS}
    for year in INNER:
        held = EARLY["read_rows"](annual, year, year)
        folded = parts.loc[parts.year.eq(year)].reset_index(drop=True)
        assert folded[E.FIELDS + ["q"]].equals(held[E.FIELDS + ["q"]])
        sizes = O.sizes_from_ids(held.race_id.to_numpy())
        existing, base_proofs = base_members(reg, annual, year, held, 1, GRID)
        for arm in GROUPS:
            if arm == "existing":
                candidates = {step: existing[step][0] for step in GRID}
                evidence = base_proofs
            else:
                frame, proof = member(reg, year, arm, 1, held)
                candidates = {step: frame[f"n_{step}"].to_numpy(float) for step in GRID}
                evidence = [proof]
            losses = {}
            for step, probabilities in candidates.items():
                raw = EARLY["combine"](probabilities, sizes, folded.market_bump.to_numpy(float),
                                       folded.c112.to_numpy(float))
                losses[str(step)] = float(EARLY["race_losses"](held, raw).sum())
            records[arm][str(year)] = {"races": len(sizes), "nll_sum": losses, "models": evidence}
    choices = {
        arm: min(GRID, key=lambda step: sum(f["nll_sum"][str(step)] for f in folds.values()))
        for arm, folds in records.items()
    }
    C.write(SELECT, C.seal({
        "registration_sha": reg["registration_sha"], "code": E.as_ref(Path(__file__).resolve()),
        "folds": records, "selected_rounds": choices,
    }, "selection_sha"), immutable=True)
    W["emit"]("checkpoints_selected", **choices)


def evaluate(reg, rounds, extend):
    annual = EARLY["registration"]()
    residual = runpy.run_path(str(D.RESIDUAL_SOURCE))
    past = D.registration()
    incumbent = D.baseline(past, residual)
    held = EARLY["read_rows"](annual, 2024, 2026)
    panels = BASE["incumbent_inputs"](annual["pins"], held)
    outputs, references = [], {}
    for year in OUTER:
        take, _, sizes, bump, old112, _, _ = panels[year]
        test = held.loc[take].reset_index(drop=True)
        frame = incumbent.loc[take, E.FIELDS + ["year", "annual204"]].reset_index(drop=True)
        assert test[E.FIELDS].equals(frame[E.FIELDS])
        count = 15 if extend and year == 2026 else 3
        refs, proofs = base_members(reg, annual, year, test, count, (rounds["existing"], GRID[-1]))
        references[str(year)] = {"existing": proofs}
        a = refs[rounds["existing"]]
        selections = {"existing": np.mean(a, axis=0)}
        exact_raw = EARLY["combine"](np.mean(refs[GRID[-1]], axis=0), sizes, bump, old112)
        native, _ = BASE["calibrate"](frame, exact_raw)
        if year != 2026 or extend:
            np.testing.assert_array_equal(native, frame.annual204)
        frame["annual204_matched_seeds"] = native
        for arm in GROUPS[1:]:
            fitted = [member(reg, year, arm, seed, test) for seed in range(1, count + 1)]
            selections[arm] = np.mean([m[f"n_{rounds[arm]}"].to_numpy(float) for m, _ in fitted], axis=0)
            references[str(year)][arm] = [r for _, r in fitted]
        for arm, p in selections.items():
            raw = EARLY["combine"](p, sizes, bump, old112)
            frame[arm], _ = BASE["calibrate"](frame, raw)
        frame["career_starts"] = test.career_starts
        outputs.append(frame)
    rows = pd.concat(outputs, ignore_index=True)
    assert rows[E.FIELDS].equals(held[E.FIELDS]) and rows.race_id.nunique() == 6249
    post = pd.read_parquet(E.verified(past["inputs"]["evaluation"]), columns=KEYS + ["post_hhmm"])
    assert post[KEYS].equals(rows[KEYS])
    hh, mm = divmod(post.post_hhmm.astype(int), 100)
    rows["lead_minutes"] = hh * 60 + mm - 600
    pay = pd.read_parquet(E.verified(past["payouts"]))
    rows = rows.merge(pay, on="race_id", validate="many_to_one", sort=False)
    rows["gross"] = np.where(rows.won, rows.win_payoff_yen, 0)
    assert rows.win_payoff_yen.ge(100).all()
    proof = load_proof()
    source = pd.read_parquet(E.verified(reg["materialized_features"]), columns=KEYS + proof["support_columns"])
    rows = rows.merge(source, on=KEYS, validate="one_to_one", how="left", sort=False)
    scopes = dict(early_90_to_150=rows.lead_minutes.between(90, 150))
    small_sire = rows.pp_sire_known.eq(1) & rows.pp_sire_clock_log_n.lt(np.log1p(20))
    reports = {}
    for key, panel in {"pooled": rows, **{str(y): g for y, g in rows.groupby("year")}}.items():
        quiet = {name: panel[panel.index.isin(flag[flag].index)] for name, flag in scopes.items()}
        for name, flag in (("debut", panel.career_starts.eq(0)), ("low_career", panel.career_starts.le(2))):
            selected = panel.loc[flag]
            mark = {arm: D.subgroup_stats(panel, arm, flag) for arm in ARMS}
            quiet[name] = {"metrics": mark, "tickets": ticket_report(selected, ARMS)}
        reports[key] = {
            "all": score(panel),
            **{name: score(v) if name.startswith("early") else v for name, v in quiet.items()},
        }
        mask = small_sire.loc[panel.index]
        reports[key]["small_sire"] = {
            "metrics": {arm: D.subgroup_stats(panel, arm, mask) for arm in ARMS},
            "tickets": ticket_report(panel.loc[mask], ARMS),
        }
    tag = "15seed" if extend else "3seed"
    dst = OUT / f"predictions-{tag}.parquet"
    rows.to_parquet(dst, index=False)
    path = C.write(OUT / f"report-{tag}.json", C.seal({
        "status": "COMPLETED", "registration": E.as_ref(REG), "selection": E.as_ref(SELECT),
        "evaluation_code": E.as_ref(Path(__file__).resolve()),
        "predictions": E.as_ref(dst), "fit_receipts": references, "rounds": rounds,
        "matched_seeds_by_year": {"2024": 3, "2025": 3, "2026": 15 if extend else 3},
        "deployed_reference_sizes": {"2024": 3, "2025": 3, "2026": 15},
        "span": [rows.race_date.min(), rows.race_date.max()], "races": 6249, "results": reports,
        "production_changes": 0, "evaluation_fit_workers": WORKERS,
    }, "report_sha"), immutable=True)
    print(path, flush=True)


def ticket_report(rows, arms):
    budget = (rows.annual204 * rows.odds > D.THRESHOLD).groupby(rows.race_id).sum()
    out = {}
    for arm in arms:
        ev = rows[arm] * rows.odds
        chosen = D.ROI["choose"](rows, ev, budget).sort_values()
        out[arm] = {
            "equal_points": D.ROI["result"](rows, chosen, rows.gross, D.STAKE)[0],
            "existing_threshold": D.ROI["result"](rows, rows.index[ev.gt(D.THRESHOLD)], rows.gross, D.STAKE)[0],
        }
    assert len({v["equal_points"]["bets"] for v in out.values()}) == 1
    return out


def score(panel):
    comparison = (*PAIRS, *((a, "annual204_matched_seeds") for a in GROUPS))
    frame = {a: panel[E.FIELDS].assign(p_raw=panel[a]) for a in (*ARMS, "annual204_matched_seeds")}
    return {
        "races": panel.race_id.nunique(),
        "quality": {f"{a}_vs_{b}": E.compare_pair(frame[a], frame[b]) for a, b in comparison},
        "tickets": ticket_report(panel, ARMS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "extend", "evaluate"))
    args = parser.parse_args()
    if not REG.exists():
        register()
    reg = registration()
    if not SELECT.exists():
        run_jobs([(year, arm, (1,), GRID[-1]) for year in INNER for arm in GROUPS[1:]])
        tune(reg)
    selection = C.sealed(C.read(SELECT), "selection_sha")
    assert selection["registration_sha"] == reg["registration_sha"]
    verify_runner(selection["code"])
    rounds = selection["selected_rounds"]
    extend = args.action == "extend"
    if args.action == "run":
        run_jobs([(year, arm, SEEDS, rounds[arm]) for year in OUTER for arm in GROUPS[1:]])
    elif extend:
        chunks = (tuple(range(1, 9)), tuple(range(9, 16)))
        run_jobs([(2026, arm, seeds, rounds[arm]) for arm in GROUPS[1:] for seeds in chunks])
    tag = "15seed" if extend else "3seed"
    if not (OUT / f"report-{tag}.json").exists():
        evaluate(reg, rounds, extend)


if __name__ == "__main__":
    main()
