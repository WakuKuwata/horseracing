"""Walk-forward S+K winner fits, with the fixed 204 market and matched ticket budgets."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import (
    FIXED_PARAMS,
    category_maps,
    design_matrix,
)

OUT = Path(__file__).resolve().parent
ART = OUT.parent
BASE_CODE = ART / "sk-10am-ability-no-current-odds/experiment.py"
BASE = runpy.run_path(str(BASE_CODE))
E = BASE["E"]
objective_module = E.O
ROI_CODE = ART / "sk-10am-residual-payout-20261123/experiment.py"
ROI = runpy.run_path(str(ROI_CODE))
REG = OUT / "registration.json"
YEARS = (2024, 2025, 2026)
SEEDS = (1, 2, 3)
WINDOWS = ("recent_1", "recent_3", "expanding")
PARAMS = {**FIXED_PARAMS, "metric": "None", "boost_from_average": False}
ROUNDS = E.F.ROUNDS


def emit(event, **detail):
    print(json.dumps({"event": event, **detail}, ensure_ascii=False), flush=True)


def first_year(year, arm):
    return {"recent_1": year - 1, "recent_3": year - 3, "expanding": 2010}[arm]


def pin_shared(source):
    return {
        "long_registration": E.as_ref(E.REGISTRATION),
        "source": {k: source["data"][k] for k in ("training", "evaluation")},
        "closing": E.as_ref(E.C.BASE_ROWS),
        "relative204": E.as_ref(ART / "sk-10am-market204/relative-report.json"),
        "replay208": E.as_ref(ART / "sk-10am-c112-retrain208/report.json"),
        "fixed204": E.as_ref(
            ART / "sk-10am-winner-nll-correction/paired-predictions.parquet"
        ),
        "roi_match": E.as_ref(ROI_CODE),
        "short_registration": E.as_ref(E.PREVIOUS / "registration.json"),
        "prior_components": E.as_ref(BASE_CODE),
        "objective_file": E.as_ref(Path(objective_module.__file__)),
        "design_matrix_file": E.as_ref(Path(design_matrix.__code__.co_filename)),
    }


def read_subset(reg, start, until):
    columns = list(
        dict.fromkeys(E.FIELDS + ["year", "q"] + reg["numeric"] + reg["categorical"])
    )
    frames = [
        pd.read_parquet(
            E.verified(item),
            columns=columns,
            filters=[("year", ">=", start), ("year", "<=", until)],
        )
        for item in reg["pins"]["source"].values()
    ]
    data = pd.concat([frame for frame in frames if not frame.empty], ignore_index=True)
    assert (pd.to_datetime(data.race_date).dt.year == data.year).all()
    assert data.year.between(start, until).all() and not data.duplicated(E.C.KEYS).any()
    size = data.groupby("race_id", sort=False).horse_id.transform("size")
    assert size.eq(data.field_size).all()
    inverse = 1 / data.odds
    np.testing.assert_allclose(
        data.q,
        inverse / inverse.groupby(data.race_id, sort=False).transform("sum"),
        rtol=0,
        atol=1e-12,
    )
    objective_module.validate_labels(
        data.won.to_numpy(float),
        objective_module.sizes_from_ids(data.race_id.to_numpy()),
    )
    return data


def register():
    source = E.registration()
    assert source["canonical_base_sha"] == E.sha(E.C.BASE_ROWS)
    protocol = {
        "status": "REGISTERED_BEFORE_WALK_FORWARD_FITS",
        "registered_at": dt.datetime.now(dt.UTC).isoformat(),
        "code": E.as_ref(Path(__file__).resolve()),
        "pins": pin_shared(source),
        "numeric": source["numeric"],
        "categorical": source["categorical"],
        "evaluation_years": list(YEARS),
        "seeds_per_candidate": list(SEEDS),
        "windows": {
            str(year): {arm: [first_year(year, arm), year - 1] for arm in WINDOWS}
            for year in YEARS
        },
        "fit_params": PARAMS,
        "rounds": ROUNDS,
        "max_workers": 2,
        "shared": "same 234 features, training-only category map, S+K winner objective, 0.648 share, old112, fixed through-2023 204 market correction, exponent 1.045513",
        "references": "reported current204 (historical seed counts 3/3/15) and frozen_2023_3seed (matched to candidate seed count)",
        "run_control": "reuse exact equal prior artifacts for 2024 recent_3 and expanding; new fits limited to other 7 fold-arms × 3 seeds",
        "precision": "paired NLL / binary logloss / Brier / ECE on the same full fields and JRDB 10:00 odds",
        "settlement": "JRDB canonical closing odds proxy per winning ticket; not observed JRA official payouts on this cohort",
        "ticket_rule": "100 yen flat, fixed budget per race from current204 p*10am quote >1.2; candidate p*same quote top-k",
        "test_overlap_with_earlier_project_studies": True,
        "historical_original_point_in_time_proven": False,
        "fit_uses_future_rows": False,
        "automatic_production_adoption": False,
    }
    assert len(protocol["numeric"] + protocol["categorical"]) == 234
    assert not set(protocol["numeric"] + protocol["categorical"]) & {
        "won",
        "finish_order",
        "result_status",
        "q_close",
    }
    short = E.read(E.PREVIOUS / "registration.json")
    same = read_subset(protocol, 2021, 2023)
    compare_fields = list(
        dict.fromkeys(E.FIELDS + protocol["numeric"] + protocol["categorical"])
    )
    old_path = E.PREVIOUS / "priced-cohort.parquet"
    assert E.sha(old_path) == short["cohort_file_sha"]
    old = pd.read_parquet(old_path)
    pd.testing.assert_frame_equal(
        old.loc[old.year.isin((2021, 2022, 2023)), compare_fields].reset_index(
            drop=True
        ),
        same[compare_fields],
        check_exact=True,
        check_dtype=False,
    )
    assert (
        short["numeric"] == protocol["numeric"]
        and short["categorical"] == protocol["categorical"]
    )
    maps, seen = category_maps(same, protocol["categorical"])
    assert (maps, seen) == (short["cat_maps"], short["observed_categories"])
    protocol["same_2024_recent_3_train_frame"] = E.as_ref(old_path)
    protocol["reused_fit_references"] = []
    for seed in SEEDS:
        tail = E.OUT / "fits" / "long_win" / str(seed)
        head = E.PREVIOUS / "fits" / f"seed-{seed:02d}"
        for folder, model_name, pred_name in (
            (tail, "model.txt", "predictions.parquet"),
            (head, "model.txt", "prediction.parquet"),
        ):
            protocol["reused_fit_references"].extend(
                E.as_ref(folder / name)
                for name in ("result.json", model_name, pred_name)
            )
    E.write(REG, protocol)
    emit("registered", sha=E.sha(REG), max_new_fits=21)


def registration(*, scoring=False):
    reg = E.read(REG)
    current = Path(__file__).resolve()
    if scoring and E.sha(current) != reg["code"]["sha256"]:
        amendment = E.read(OUT / "scoring-amendment.json")
        assert E.verified(amendment["registration"]) == REG
        assert E.verified(amendment["corrected_source"]) == current
        assert E.sha(E.verified(amendment["original_source"])) == reg["code"]["sha256"]
    else:
        assert E.verified(reg["code"]) == current
    assert reg["seeds_per_candidate"] == list(SEEDS)
    return reg


def job(year, arm):
    return OUT / "fits" / str(year) / arm


def train_arm(task):
    year, arm = task
    reg = registration()
    begin = first_year(year, arm)
    train = read_subset(reg, begin, year - 1)
    held = read_subset(reg, year, year)
    assert train.race_date.max() < held.race_date.min() and not set(
        train.race_id
    ) & set(held.race_id)
    races = objective_module.sizes_from_ids(train.race_id.to_numpy())
    sizes = objective_module.sizes_from_ids(held.race_id.to_numpy())
    maps, seen = category_maps(train, reg["categorical"])
    spec = {k: reg[k] for k in ("numeric", "categorical")} | {
        "cat_maps": maps,
        "observed_categories": seen,
    }
    features = spec["numeric"] + spec["categorical"]
    encoding = list(range(len(spec["numeric"]), len(features)))
    folder = job(year, arm)
    folder.mkdir(parents=True, exist_ok=True)
    spec_path = folder / "feature-spec.json"
    if not spec_path.exists():
        E.write(spec_path, spec)
    assert E.read(spec_path) == spec
    x, xt = design_matrix(train, spec), design_matrix(held, spec)
    labels = train.won.to_numpy(float)
    objective = objective_module.conditional_objective(races, labels)
    metadata = {
        "train_start": train.race_date.min(),
        "train_end": train.race_date.max(),
        "train_races": len(races),
        "train_rows": len(train),
        "test_races": len(sizes),
        "test_year": year,
        "arm": arm,
        "registration_sha": E.sha(REG),
        "feature_spec": E.as_ref(spec_path),
    }
    for seed in SEEDS:
        dest = folder / str(seed)
        if dest.exists():
            done = E.read(dest / "fit.json")
            assert (
                done["registration_sha"] == metadata["registration_sha"]
                and done["seed"] == seed
            )
            E.verified(done["model"])
            E.verified(done["prediction"])
            continue
        emit("fit_start", **metadata, seed=seed)
        started = monotonic()
        data = lgb.Dataset(
            x, label=labels, feature_name=features, categorical_feature=encoding
        )
        model = lgb.train(
            {**PARAMS, "objective": objective, "seed": seed},
            data,
            num_boost_round=ROUNDS,
        )
        assert model.current_iteration() == ROUNDS
        raw = model.predict(xt, raw_score=True, num_threads=1)
        assert np.isfinite(raw).all()
        with TemporaryDirectory(dir=folder, prefix=f".{seed}-") as work:
            stage = Path(work)
            model.save_model(str(stage / "model.txt"))
            replay = lgb.Booster(model_file=str(stage / "model.txt"))
            np.testing.assert_array_equal(
                raw, replay.predict(xt, raw_score=True, num_threads=1)
            )
            held[E.FIELDS].assign(
                parent=objective_module.probabilities(raw, sizes)
            ).to_parquet(stage / "predictions.parquet", index=False)
            duration = monotonic() - started
            E.write(
                stage / "fit.json",
                {
                    **metadata,
                    "seconds": duration,
                    "seed": seed,
                    "native_replay_equal": True,
                    **{
                        key: {"path": str(dest / name), "sha256": E.sha(stage / name)}
                        for key, name in (
                            ("model", "model.txt"),
                            ("prediction", "predictions.parquet"),
                        )
                    },
                },
            )
            stage.rename(dest)
        emit("fit_done", year=year, arm=arm, seed=seed, seconds=duration)


def fit():
    tasks = [
        (year, arm)
        for arm in reversed(WINDOWS)
        for year in reversed(YEARS)
        if (year, arm) not in ((2024, "recent_3"), (2024, "expanding"))
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(train_arm, tasks))


def matched_roi(frame, arms, gross):
    budget = (frame.current204 * frame.odds > 1.2).groupby(frame.race_id).sum()
    metrics, daily = {}, {}
    for arm in arms:
        picked = ROI["choose"](frame, frame[arm] * frame.odds, budget)
        metrics[arm], daily[arm] = ROI["result"](frame, picked, gross, 100)
    control = daily["current204"]
    for arm, row in metrics.items():
        score = daily[arm]
        assert control.stake_yen.equals(score.stake_yen)
        row["delta_roi_vs_current"] = row["roi"] - metrics["current204"]["roi"]
        row["delta_roi_ci95"] = ROI["interval"](
            (score.return_yen - control.return_yen).to_numpy(),
            control.stake_yen.to_numpy(),
        )
    return metrics


def evaluate():
    reg = registration(scoring=True)
    for item in reg["reused_fit_references"]:
        E.verified(item)
    for key, item in reg["pins"].items():
        if key != "source":
            E.verified(item)
    E.verified(reg["same_2024_recent_3_train_frame"])
    held = read_subset(reg, min(YEARS), max(YEARS))
    assert held.race_id.nunique() == 6249 and len(held) == 85515
    panels = BASE["incumbent_inputs"](reg["pins"], held)
    baseline = pd.read_parquet(E.verified(reg["pins"]["fixed204"]))
    assert baseline[E.FIELDS].equals(held[E.FIELDS])
    long = E.predictions("long_win", held, SEEDS)
    short = E.short_parents(held, E.registration()["baseline_registration_sha"])[
        : len(SEEDS)
    ]
    parts, manifests = [], {}
    for year, (use, field, sizes, bump, c112, current, _) in panels.items():
        np.testing.assert_array_equal(current, baseline.loc[use, "current204"])
        field["current204"] = current
        cases = {"frozen_2023_3seed": long[:, use].mean(axis=0)}
        for arm in WINDOWS:
            if year == 2024 and arm in ("expanding", "recent_3"):
                previous = long if arm == "expanding" else short
                cases[arm] = previous[:, use].mean(axis=0)
                manifests[f"{year}/{arm}"] = {
                    "source": "EXACT_FROZEN_FIT_REUSE",
                    "train_years": [first_year(year, arm), year - 1],
                    "train_races": 31356 if arm == "expanding" else 6747,
                }
                continue
            values, evidence = [], []
            for seed in SEEDS:
                path = job(year, arm) / str(seed) / "fit.json"
                done = E.read(path)
                assert done["registration_sha"] == E.sha(REG) and done["seed"] == seed
                assert (
                    done["train_end"] < field.race_date.min()
                    and done["test_year"] == year
                )
                E.verified(done["model"])
                model = pd.read_parquet(E.verified(done["prediction"]))
                assert model[E.FIELDS].equals(field[E.FIELDS].reset_index(drop=True))
                values.append(model.parent.to_numpy(float))
                evidence.append(E.as_ref(path))
            cases[arm] = np.mean(values, axis=0)
            manifests[f"{year}/{arm}"] = {
                "source": "NEW_WALK_FORWARD_FITS",
                "train_years": [first_year(year, arm), year - 1],
                "train_races": done["train_races"],
                "fits": evidence,
            }
        for arm, parent in cases.items():
            adjusted = objective_module.probabilities(np.log(parent) + bump, sizes)
            field[arm], _ = BASE["calibrate"](
                field, c112 + E.CONDITIONAL_WEIGHT * adjusted
            )
        if year == 2024:
            np.testing.assert_array_equal(field["expanding"], field["current204"])
        parts.append(field)
    all_rows = pd.concat(parts, ignore_index=True)
    assert all_rows[E.FIELDS].equals(held[E.FIELDS])
    close = pd.read_parquet(
        E.verified(reg["pins"]["closing"]),
        columns=E.C.KEYS + ["odds", "won", "race_date"],
    )
    close = close.rename(
        columns={"odds": "close", "won": "close_won", "race_date": "close_date"}
    )
    data = all_rows.merge(
        close, on=E.C.KEYS, validate="one_to_one", how="left", sort=False
    )
    assert data[E.FIELDS].equals(all_rows[E.FIELDS])
    assert (
        data.close.ge(1).all()
        and data.won.equals(data.close_won)
        and data.race_date.equals(data.close_date)
    )
    gross = (100 * data.close * data.won).round().astype(int)
    predpath = OUT / "paired-predictions.parquet"
    assert not predpath.exists()
    all_rows.to_parquet(predpath, index=False)
    results = {}
    arms = ("current204", "frozen_2023_3seed", *WINDOWS)
    for label, sample in {
        **{str(y): data.loc[data.race_date.str.startswith(str(y))] for y in YEARS},
        "pooled": data,
    }.items():
        formatted = {key: sample[E.FIELDS].assign(p_raw=sample[key]) for key in arms}
        metrics = {
            a: E.compare_pair(formatted[a], formatted["current204"]) for a in arms
        }
        windows = {
            a: E.compare_pair(formatted[a], formatted["expanding"])
            for a in ("recent_1", "recent_3")
        }
        results[label] = {
            "scored_races": int(sample.race_id.nunique()),
            "versus_current": metrics,
            "recency_versus_same_year_expanding": windows,
            "matched_bets": matched_roi(sample, arms, gross),
        }
    E.write(
        OUT / "report.json",
        {
            "status": "WALK_FORWARD_COMPARISON_COMPLETED",
            "registration": E.as_ref(REG),
            "scoring_amendment": E.as_ref(OUT / "scoring-amendment.json"),
            "predictions": E.as_ref(predpath),
            "fit_manifests": manifests,
            "new_fits": 21,
            "reused_fits": 6,
            "results": results,
            "production_changes": 0,
            "network_requests": 0,
            "database_writes": 0,
        },
    )
    emit("evaluated", report=str(OUT / "report.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("register", "fit", "evaluate"))
    {"register": register, "fit": fit, "evaluate": evaluate}[cli.parse_args().action]()
