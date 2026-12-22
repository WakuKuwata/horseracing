"""Place production-native hurdle inputs inside a full walk-forward ranker fit."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_clock_release as clock_release
from . import stable_obstacle_idm_followup as indices
from . import stable_v7_hurdle_full_walkforward as original

baseline, common, native, training = (
    original.baseline,
    original.common,
    original.native,
    original.training,
)
KEYS, HEADS, LABELS = original.KEYS, original.HEADS, original.LABELS
OUT = baseline.ref.ROOT / "stable-v7-hurdle-native-inputs-walkforward-20261203-v1"
KYI = ("idm", "idm_field_delta", "idm_field_percentile", *indices.KYI)
CLOCK = (
    "sed_clock_quality",
    "sed_early_position",
    "sed_late_position",
    "sed_passing_gain",
    "sed_clock_support",
    "sed_passing_support",
    "sed_course_clock",
    "sed_course_support",
)
COLLATERAL = ("rival_flat_form_margin", "rival_flat_form_level")
ARMS = {
    "halfyear_kyi": KYI,
    "halfyear_kyi_clock": (*KYI, *CLOCK),
    "annual_kyi_clock_collateral": (*KYI, *CLOCK, *COLLATERAL),
    "halfyear_kyi_clock_collateral": (*KYI, *CLOCK, *COLLATERAL),
    "halfyear_kyi_clock_collateral_route": (
        *KYI,
        *CLOCK,
        *COLLATERAL,
        *original.CONTEXT,
    ),
}


def _kyi(rows, cards):
    rows = rows.merge(
        cards[[*KEYS, "idm", *indices.KYI]], on=KEYS, how="left", validate="one_to_one"
    )
    idm = rows.idm.where(rows.idm.gt(0) & rows.idm.le(999.9))
    races = idm.groupby(rows.race_id, sort=False)
    return rows.assign(
        idm=idm,
        idm_field_delta=idm - races.transform("mean"),
        idm_field_percentile=races.rank(pct=True),
    )


def _collateral(rows, raw):
    sizes = training.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    study = baseline.past
    output = study.CollateralBook(raw).project(
        SimpleNamespace(rows=rows, starts=starts, sizes=sizes)
    )
    version = study.HALF_LIVES.index(baseline.deployed.RECIPE["half_life"])
    marks = output[:, version, [8, 9]]
    centered = 5 * (
        marks
        - np.repeat(
            np.add.reduceat(marks, starts, axis=0) / sizes[:, None], sizes, axis=0
        )
    )
    return pd.DataFrame(centered, columns=COLLATERAL, index=rows.index)


def _production_inputs(archive, morning, pins, receipt_proof):
    data_dir, root = baseline.ref.DATA, baseline.deployed.ROOT
    dataset = training._read(data_dir / "manifest.json", "manifest_sha")
    cards, morning_cards = indices.shared.verified_cards(dataset, pins)
    comparison = indices._comparison_cards(dataset, pins)
    cards = cards.merge(comparison, on=KEYS, validate="one_to_one", how="left")
    archive, morning = _kyi(archive, cards), _kyi(morning, morning_cards)
    for name, rows in (("archive", archive), ("morning", morning)):
        print(name, {col: int(rows[col].notna().sum()) for col in KYI}, flush=True)

    clock_path = baseline.serving.obstacle_clock_release_path(root)
    release = baseline.risk.reference._read(clock_path, "release_sha", pins)
    _, _, clocks = clock_release.verify_release(root, release)
    path = training._manifest_file(clock_path.parent, release, "clock-history.parquet")
    pins[str(path)] = common.file_sha(path)
    version = clock_release.RECIPE["clock_version"]
    archived_clocks = clock_release.clock.project(archive, clocks)[:, version]
    morning_clocks, receipts = clock_release.clock.morning_features(
        morning, clocks, dataset
    )
    common.require(
        receipts == {day: value["formal_sed"] for day, value in receipt_proof.items()},
        "HURDLE_NATIVE_REFIT_CLOCK_RECEIPTS",
    )
    archive = archive.assign(**dict(zip(CLOCK, archived_clocks.T, strict=True)))
    morning = morning.assign(
        **dict(zip(CLOCK, morning_clocks[:, version].T, strict=True))
    )
    print("Clock form projected", flush=True)

    history_file = training._manifest_file(data_dir, dataset, "history.parquet")
    history = pd.read_parquet(history_file, columns=native.HISTORY)
    archive = pd.concat([archive, _collateral(archive, history)], axis=1)
    morning_collateral = []
    for stamp, rows in morning.groupby("race_date", sort=True):
        receipt = receipt_proof[stamp]
        day = date.fromisoformat(stamp)
        start = (day - timedelta(days=3 * baseline.past.WINDOW)).isoformat()
        known, recent = native.production_history(
            root,
            day,
            datetime.fromisoformat(receipt["forecast_cutoff"]),
            history.loc[history.race_date.ge(start)],
            archive_ready_at=datetime.fromisoformat(dataset["archive_ready_at"]),
        )
        common.require(
            recent == receipt["formal_sed"], "HURDLE_NATIVE_REFIT_COLLATERAL_RECEIPTS"
        )
        morning_collateral.append(_collateral(rows, known))
    morning = pd.concat([morning, pd.concat(morning_collateral)], axis=1)
    print("Collateral form projected", flush=True)
    return archive, morning


def _fit(archive, frozen, recipe, features, name, store):
    fit = archive.loc[
        archive.race_date.between(frozen["fit_first"], frozen["fit_last"])
    ]
    tune = archive.loc[
        archive.race_date.between(
            frozen["calibration_first"], frozen["calibration_last"]
        )
    ]
    common.require(
        fit.race_id.nunique() == frozen["fit_races"]
        and tune.race_id.nunique() == frozen["calibration_races"]
        and (
            date.fromisoformat(frozen["anchor"])
            - date.fromisoformat(frozen["calibration_last"])
        ).days
        >= original.TRAIN_LABEL_LAG
        and len(set(features)) == len(features)
        and all(
            "odds" not in field and field not in [*KEYS, *LABELS] for field in features
        ),
        "HURDLE_NATIVE_REFIT_BOUNDARY",
    )
    model, spec = training._model(fit, tune, recipe, features)
    path = store.write_bytes(
        f"models/{frozen['anchor']}-{name}.txt", model.model_to_string().encode()
    )
    spec_path = store.write_json(f"models/{frozen['anchor']}-{name}.json", spec)
    loaded = lgb.Booster(model_file=str(path))
    common.require(
        loaded.feature_name() == features
        and loaded.current_iteration() == recipe["trees"],
        "HURDLE_NATIVE_REFIT_TREE_ARTIFACT",
    )
    split_count = dict(
        zip(
            features[len(native.FEATURES) :],
            map(int, loaded.feature_importance()[len(native.FEATURES) :]),
            strict=True,
        )
    )
    fitted = {
        **{
            key: value
            for key, value in frozen.items()
            if key not in {"model", "model_inputs", "context_split_counts"}
        },
        "arm": name,
        "new_feature_split_counts": split_count,
        "model": {
            "path": str(path.relative_to(store.root)),
            "sha256": common.file_sha(path),
        },
        "model_inputs": {
            "path": str(spec_path.relative_to(store.root)),
            "sha256": common.file_sha(spec_path),
        },
    }
    print(frozen["anchor"], name, sum(split_count.values()), flush=True)
    return loaded, spec, fitted


def _score(rows):
    columns = ("production_v7", *original.ARMS, *ARMS)
    p = {
        name: rows[[f"{name}_{head}" for head in HEADS]].to_numpy(float)
        for name in columns
    }
    result = original._score(rows, p)
    result["all_three_lower_than_v7"] += [
        name
        for name in ARMS
        if all(
            value["difference_vs_v7"] < 0 for value in result["scores"][name].values()
        )
    ]
    return result


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    modules = (
        original,
        indices,
        indices.shared,
        clock_release,
        clock_release.clock,
        baseline.past,
        baseline.deployed,
    )
    pins = {
        str(Path(path)): common.file_sha(Path(path))
        for path in (__file__, *(mod.__file__ for mod in modules))
    }
    archive, morning, control, recipe, v7_release, receipts = original._load_data(pins)
    read = baseline.risk.reference._read
    first = read(original.OUT / "report.json", "report_sha", pins)
    prereq = read(original.OUT / "registration.json", "registration_sha", pins)
    previous = baseline.risk.reference._parquet(
        original.OUT / "predictions.parquet", first["predictions_sha"], pins
    )
    common.require(
        prereq["registration_sha"] == first["registration_sha"]
        and prereq["v7_release_sha"] == v7_release["v7_release_sha"]
        and prereq["inputs"][str(Path(original.__file__))]
        == pins[str(Path(original.__file__))]
        and prereq["lightgbm_recipe"] == recipe
        and receipts == first["morning_receipts"],
        "HURDLE_NATIVE_REFIT_PREREQUISITE",
    )
    archive, morning = _production_inputs(archive, morning, pins, receipts)
    anchored = {
        row["anchor"]: row for row in first["fits"] if not row["context_split_counts"]
    }
    registration = common.seal(
        {
            "inputs": pins,
            "same_day_odds_in_predictors": False,
            "v7_release_sha": v7_release["v7_release_sha"],
            "tree_recipe": recipe,
            "arms": ARMS,
            "fit_cutoffs": anchored,
            "archive_timing_limit": "Retrospective archived KYI and formal SED; original timestamp-by-timestamp publication unrecoverable. All SED features use dates no later than race day−7; fit and calibration stop at least 8 days before anchor.",
            "morning_timing": "Saved 09:00 original KYI and signed formal SED actually received by those prediction instants. V7 baseline uses exact deployed probabilities.",
            "current_race_prices": "No odds fields are read or passed to model estimation or inference. Only IDM, stable and workout indices are taken from KYI.",
            "collateral_contract": "Signed v7 native 365-day preceding-rival flat crossover with exact in-race centering, learned inside the trees. Prior production fitted shifts and all incumbent probabilities are excluded from the feature list.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    fitted, parts, periods = {}, [], {}
    for cohort, rows in [
        *(
            (str(year), archive.loc[archive.race_date.str.startswith(str(year))])
            for year in original.YEARS
        ),
        ("morning", morning),
    ]:
        incumbent = original._aligned(rows, cohort, control)
        output = previous.loc[previous.cohort.eq(cohort)].copy().reset_index(drop=True)
        baseline._align(rows, output, [*KEYS, *LABELS])
        np.testing.assert_array_equal(
            incumbent,
            output[[f"production_v7_{head}" for head in HEADS]].to_numpy(float),
        )
        days = pd.to_datetime(rows.race_date)
        for name, extra in ARMS.items():
            values = np.empty((len(rows), 3))
            halfyear = days.dt.month.gt(6) & name.startswith("halfyear_")
            for h2 in sorted(halfyear.unique()):
                take = halfyear.eq(h2).to_numpy(bool)
                anchor = date(int(days.dt.year.iloc[0]), 7 if h2 else 1, 1).isoformat()
                key = (anchor, extra)
                if key not in fitted:
                    fitted[key] = _fit(
                        archive,
                        anchored[anchor],
                        recipe,
                        [*native.FEATURES, *extra],
                        name,
                        store,
                    )
                values[take] = original._predict(*fitted[key], rows.loc[take])
            output = output.assign(
                **{
                    f"{name}_{head}": value
                    for head, value in zip(HEADS, values.T, strict=True)
                }
            )
        periods[cohort] = _score(output)
        parts.append(output)
    predictions = pd.concat(parts, ignore_index=True)
    teacher = predictions.loc[
        predictions.cohort.isin([str(y) for y in original.YEARS[:2]])
    ]
    periods["teacher_2024_2025"] = _score(teacher)
    path = store.write_parquet("predictions.parquet", predictions)
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "periods": periods,
                "predictions_sha": common.file_sha(path),
                "additional_fits": len(fitted),
                "fits": [row[2] for row in fitted.values()],
                "source_coverage": {
                    group: {
                        column: int(rows[column].notna().sum())
                        for column in (*KYI, *CLOCK, *COLLATERAL)
                    }
                    for group, rows in (("archive", archive), ("morning", morning))
                },
                "minimum_anchor_gap_days": min(
                    (
                        date.fromisoformat(row["anchor"])
                        - date.fromisoformat(row["calibration_last"])
                    ).days
                    for row in anchored.values()
                ),
                "all_three_lower_in_teacher_2026_and_morning": sorted(
                    set.intersection(
                        *(
                            set(periods[cohort]["all_three_lower_than_v7"])
                            for cohort in ("teacher_2024_2025", "2026", "morning")
                        )
                    )
                ),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
