"""Preserve the active 10:00 winner model and build auditable annual candidates."""

import argparse
import datetime as dt
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts import jrdb_10am_feature_winner as winner
from scripts import jrdb_10am_purchase_live as live
from scripts import jrdb_10am_recent_precision_search as research


C = winner.C
ROOT = live.RELEASE.parent / "winner-releases"
META = [*winner.KEYS, "odds", "race_date", "year"]
WINDOW = 6


def save_new_file(target, write):
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with NamedTemporaryFile(dir=target.parent) as temporary:
            write(temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
            os.link(temporary.name, target)
            folder = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(folder)
            finally:
                os.close(folder)


def preserve(reference, target):
    source = winner.verified(reference)
    save_new_file(target, lambda stream: stream.write(source.read_bytes()))
    copy = winner.ref(target)
    C.require(copy["sha256"] == reference["sha256"], "TEN_AM_ARCHIVED_BYTES_DIFFER")
    return copy


def replay_inputs(manifest):
    registration = C.sealed(C.read(winner.verified(manifest["historical_registration"])), "registration_sha")
    features = winner.verified(registration["sources"]["features"])
    source = pd.read_parquet(features, columns=[*META, *(x for x in manifest["columns"] if x not in winner.DERIVED)],
                             filters=[("year", "==", manifest["year"])])
    forecast = pd.read_parquet(winner.verified(manifest["replay"]["forecast"]))
    pd.testing.assert_frame_equal(source[META], forecast[META], check_exact=True, check_dtype=False)
    return source.assign(current=forecast.current, candidate=forecast.candidate, won=forecast.won)


def verify_replay(model, inputs):
    baseline = inputs[winner.KEYS + ["odds"]].assign(p_raw=inputs.current)
    forecast, trace = model.predict(baseline, inputs)
    np.testing.assert_array_equal(forecast.p_raw, inputs.candidate)
    return trace["adjusted_prediction_sha"]


def archive_release(old, directory):
    archive = directory / "revision-before-storage-migration"
    old_release = preserve(live.ref(live.RELEASE), archive / "release.json")
    old_code = preserve(old["implementation"], archive / "implementation.py")
    prior = old["winner_adjustment"]["manifest"]
    preserve(prior, archive / "winner-manifest.json")
    return old_release, old_code


def migrate():
    with C.lock(live.RELEASE.parent / "winner-release.lock"):
        old = live.load_release()
        descriptor = old["winner_adjustment"]
        source = winner.load(winner.verified(descriptor["manifest"]), year=dt.date.fromisoformat(old["first_day"]).year)
        manifest = source.manifest
        directory = ROOT / str(manifest["year"]) / manifest["model"]["sha256"]
        manifest_path = directory / "manifest.json"
        if Path(descriptor["manifest"]["path"]) == manifest_path:
            return manifest_path
        today = live.now_utc().astimezone(live.JST).date()
        C.require(today.isoformat() < old["first_day"] and not (live.OUTPUT / old["first_day"] / "automatic1000").exists(),
                  "TEN_AM_RELEASE_ALREADY_IN_USE")
        model = preserve(manifest["model"], directory / "model.txt")
        source_fields = ("training_job", "training_result", "historical_registration", "historical_report")
        evidence = {key: preserve(manifest[key], directory / f"{key}.json") for key in source_fields}
        archive_forecast = preserve(manifest["replay"]["forecast"], directory / "forecast.parquet")
        inputs = replay_inputs(manifest)
        replay_path = directory / "replay-inputs.parquet"
        save_new_file(replay_path, lambda stream: inputs.to_parquet(stream, index=False))
        pd.testing.assert_frame_equal(pd.read_parquet(replay_path), inputs, check_exact=True)
        proof = manifest["replay"] | {"forecast": archive_forecast, "inputs": winner.ref(replay_path)}
        registered = C.seal({**manifest, **evidence, "model": model, "replay": proof,
                             "original_model": manifest["model"], "original_manifest": descriptor["manifest"],
                             "baseline": {key: value for key, value in descriptor.items() if key != "manifest"}}, "manifest_sha")
        C.write(manifest_path, registered, immutable=True)
        migrated = winner.load(manifest_path, year=manifest["year"])
        C.require(verify_replay(migrated, inputs) == proof["computed_rows_sha"], "TEN_AM_WINNER_REPLAY_DIFFERS")
        previous_release, previous_implementation = archive_release(old, directory)
        release = C.seal({**old, "winner_adjustment": {**descriptor, "manifest": winner.ref(manifest_path)},
                          "previous_release": previous_release, "previous_implementation": previous_implementation}, "release_sha")
        C.write(directory / "storage-migration.json", C.seal({"model": model, "source_model": manifest["model"],
                 "release": release, "previous_release": previous_release, "replay_races": proof["races"],
                 "exact_prediction_replay": True}, "migration_sha"), immutable=True)
        try:
            C.write(live.RELEASE, release)
            assert live.load_release() == release
            plan = live.run()
            assert plan["winner_adjustment"]["manifest_sha"] == migrated.manifest["manifest_sha"]
        except BaseException:
            C.write(live.RELEASE, old)
            raise
        return manifest_path


def data_for_year(registration, columns, first, last):
    refs = registration["sources"]
    filters = [("year", ">=", first), ("year", "<=", last)]
    raw = pd.read_parquet(winner.verified(refs["features"]), filters=filters,
                          columns=[*META, *(x for x in columns if x not in winner.DERIVED)])
    target = pd.read_parquet(winner.verified(refs["labels"]), filters=filters, columns=META + ["won"])
    baseline = pd.read_parquet(winner.verified(refs["incumbent"]), filters=filters, columns=META + ["won", "current"])
    pd.testing.assert_frame_equal(raw[META], baseline[META], check_exact=True, check_dtype=False)
    pd.testing.assert_frame_equal(target, baseline[target.columns], check_exact=True, check_dtype=False)
    assert not raw.duplicated(winner.KEYS).any() and raw.year.is_monotonic_increasing
    return raw.assign(won=baseline.won, current=baseline.current)


def fit(rows, columns, *, year):
    dates = pd.to_datetime(rows.race_date)
    C.require(list(sorted(rows.year.unique())) == list(range(year - WINDOW, year))
              and dates.dt.year.eq(rows.year).all(), "TEN_AM_ANNUAL_TRAINING_WINDOW_INCOMPLETE")
    p = rows[winner.KEYS + ["odds"]].assign(p_raw=rows.current)
    values = winner.matrix(p, rows, columns).to_numpy(float)
    sizes = research.O.sizes_from_ids(rows.race_id)
    labels = rows.won.to_numpy(float)
    offset = np.log(rows.current.to_numpy(float))
    objective = research.O.conditional_objective(sizes, labels)
    checked = False

    def loss(scores, data):
        nonlocal checked
        if not checked:
            np.testing.assert_array_equal(scores, offset)
            checked = True
        return objective(scores, data)

    params = research.CAPACITY["interactions"].copy()
    iterations = params.pop("trees")
    data = lgb.Dataset(values, label=labels, init_score=offset, feature_name=columns)
    model = lgb.train({**research.previous.PARAMETERS, **params, "objective": loss}, data, num_boost_round=iterations)
    assert checked and model.current_iteration() == iterations
    return model


def audit_years(directory, manifest):
    path = directory / "year-forward-replay.json"
    source = C.sealed(C.read(winner.verified(manifest["historical_registration"])), "registration_sha")
    report = C.sealed(C.read(winner.verified(manifest["historical_report"])), "report_sha")
    arm = next(row for row in report["confirmed"] if row["round"] == manifest["round"])
    records = []
    for year, ref in zip((2024, 2025, 2026), arm["forecast_refs"], strict=True):
        data = data_for_year(source, manifest["columns"], year - WINDOW, year)
        train, holdout = data.loc[data.year.lt(year)], data.loc[data.year.eq(year)].reset_index(drop=True)
        expected = pd.read_parquet(winner.verified(ref))
        pd.testing.assert_frame_equal(holdout[META + ["won", "current"]], expected[META + ["won", "current"]],
                                      check_exact=True, check_dtype=False)
        new = fit(train, manifest["columns"], year=year)
        with TemporaryDirectory(prefix="round204-year-forward-") as tmp:
            model_path = Path(tmp) / "model.txt"
            new.save_model(str(model_path))
            model_ref = {"path": str(model_path), "sha256": C.file_sha(model_path.resolve())}
            engine = winner.Winner({**manifest, "model": model_ref}, lgb.Booster(model_file=str(model_path)))
            verify_replay(engine, holdout.assign(candidate=expected.candidate))
        per_year = arm["confirmation"]["by_year"][str(year)]
        records.append({"year": year, "train_first": train.race_date.min(), "train_last": train.race_date.max(),
                        "evaluated_races": int(holdout.race_id.nunique()), "exact_prediction_replay": True,
                        "delta_nll": per_year["candidate"]["nll"] - per_year["current"]["nll"], "model_sha256": model_ref["sha256"]})
    result = {"status": "VERIFIED", "recipe_years": WINDOW, "years": records,
              "source_registration": manifest["historical_registration"], "source_report": manifest["historical_report"],
              "implementation": winner.ref(__file__), "total_races": sum(row["evaluated_races"] for row in records)}
    return C.write(path, C.seal(result, "audit_sha"), immutable=True)


def annual_plan(year, dataset, manifest, calendar, config, audit):
    training = data_for_year(dataset, manifest["columns"], year - WINDOW, year - 1)
    day_map = calendar["venues_by_day"]
    stamp = str(year - 1)
    scheduled = {day for day in day_map if day.startswith(stamp + "-")}
    sample = training.loc[training.year.eq(year - 1)]
    captured = set(sample.race_date)
    last = max(captured, default=None)
    # Older archives count days with eligible 10:00 rows. A later approved
    # corpus can explicitly reconcile an excluded scheduled day in its seal.
    approved = dataset.get("annual_coverage", {}).get(stamp, {})
    excluded = approved.get("excluded_days", {})
    C.require(isinstance(excluded, dict) and set(excluded) <= scheduled and not set(excluded) & captured
              and all(isinstance(reason, str) and reason for reason in excluded.values()), "TEN_AM_ANNUAL_COVERAGE_INVALID")
    calendar_complete = bool(scheduled) and calendar["coverage_from"] <= stamp + "-01-01" and calendar["coverage_through"] >= stamp + "-12-31"
    race_ids_by_day = {day: sorted(part.race_id.unique().tolist()) for day, part in sample.groupby("race_date")}
    cutoffs = approved.get("baseline_training_through_by_year", {})
    baseline_verified = (isinstance(cutoffs, dict) and set(cutoffs) == {str(y) for y in range(year - WINDOW, year)}
                         and all(str(dt.date.fromisoformat(date)) == date < stamp + "-01-01" for stamp, date in cutoffs.items()))
    complete = (calendar_complete and (captured | set(excluded)) == scheduled
                and approved.get("eligible_races_by_day") == race_ids_by_day
                and baseline_verified)
    ready = config["model_year"] == year == winner.YEAR and dt.date.fromisoformat(config["serving_through"]).year == year
    return {"year": year, "training": [year - WINDOW, year - 1], "available_through": last,
            "last_scheduled_race_day": max(scheduled, default=None), "scheduled_days_after_archive": sorted(d for d in scheduled if last is None or d > last),
            "previous_season_races": int(sample.race_id.nunique()), "season_coverage_verified": complete,
            "serving_year_supported": ready, "walk_forward_audit": winner.ref(audit),
            "status": "READY_TO_TRAIN" if complete else "AWAITING_VERIFIED_PREVIOUS_SEASON"}, training


def stage(year, dataset_path, directory, manifest, calendar, config, audit):
    dataset = C.sealed(C.read(dataset_path), "registration_sha")
    plan, training = annual_plan(year, dataset, manifest, calendar, config, audit)
    status = directory / "status.json"
    C.write(status, C.seal({**plan, "input_registration": winner.ref(dataset_path)}, "status_sha"))
    if plan["status"] != "READY_TO_TRAIN":
        return status
    model = fit(training, manifest["columns"], year=year)
    with TemporaryDirectory(prefix="ten-am-annual-") as tmp:
        path = Path(tmp).resolve() / "model.txt"
        model.save_model(str(path))
        # The held-out reference is only a serving-shape canary for the fresh
        # model. No accuracy of the new year is inferred from these rows.
        canary = pd.read_parquet(winner.verified(manifest["replay"]["inputs"]))
        base = canary[winner.KEYS + ["odds"]].assign(p_raw=canary.current)
        matrix = winner.matrix(base, canary, manifest["columns"]).to_numpy(float)
        loaded = lgb.Booster(model_file=str(path))
        np.testing.assert_array_equal(model.predict(matrix, raw_score=True, num_threads=1), loaded.predict(matrix, raw_score=True, num_threads=1))
        winner.adjust(base, loaded.predict(matrix, raw_score=True, num_threads=1), manifest["strength"])
        blob = {"path": str(path), "sha256": C.file_sha(path)}
        version = directory / blob["sha256"]
        output = version / "model.txt"
        save_new_file(output, lambda stream: stream.write(path.read_bytes()))
        assert C.file_sha(output) == blob["sha256"]
    candidate = C.seal({**plan, "status": "CANDIDATE_PREPARED", "model": winner.ref(output), "columns": manifest["columns"],
                        "round": manifest["round"], "strength": manifest["strength"], "train_first": training.race_date.min(),
                        "train_last": training.race_date.max(), "input_registration": winner.ref(dataset_path),
                        "exact_native_reload": True, "canary_scope": "historical live-shaped input, inference only"}, "candidate_sha")
    path = C.write(version / "candidate.json", candidate, immutable=True)
    C.write(status, C.seal({**plan, "status": "CANDIDATE_PREPARED", "candidate": winner.ref(path)}, "status_sha"))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("migrate")
    sub.add_parser("verify-annual")
    annual = sub.add_parser("prepare-year")
    annual.add_argument("year", type=int)
    annual.add_argument("--input-registration", type=Path)
    options = parser.parse_args()
    if options.command == "migrate":
        print(migrate())
        return
    release = live.load_release()
    descriptor = release["winner_adjustment"]["manifest"]
    manifest = C.sealed(C.read(winner.verified(descriptor)), "manifest_sha")
    directory = Path(descriptor["path"]).parent
    audit = directory / "year-forward-replay.json"
    with C.lock(ROOT / "annual.lock"):
        if not audit.exists():
            audit_years(directory, manifest)
        C.sealed(C.read(audit), "audit_sha")
        if options.command == "verify-annual":
            print(audit)
            return
        _, config, _ = C.load_settings(live.SETTINGS)
        calendar = config["official_calendar"]
        source = options.input_registration or Path(manifest["historical_registration"]["path"])
        print(stage(options.year, source, ROOT / "annual" / str(options.year), manifest, calendar, config, audit))


if __name__ == "__main__":
    main()
