"""Reconstruct or replay the frozen v7 probabilities for matched ROI research."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_seasonal_update_gates as dirt
from . import stable_turf_feature_interactions as turf
from . import stable_turf_identity_release as live

c, d, mix, cal, common = dirt.c, dirt.d, dirt.mix, dirt.cal, dirt.common
q, w, prior = turf.q, turf.w, turf.prior
YEARS = ("2023", "2024", "2025", "2026")
PREDICTIONS = list(live.serving.PROBABILITIES)
NATIVE = list(w.rank.PREDICTIONS)
LABELS = ["finish_order", "win", "top2", "top3", "place", "place_training_eligible"]
COLUMNS = c.KEYS + LABELS + PREDICTIONS
SURFACES = {"turf": 1, "dirt": 2}


def _merge(rows, predictions):
    for pred in predictions.values():
        c.REQUIRE(
            not pred.duplicated(c.KEYS).any(),
            "STABLE_V7_ROI_PREDICTION_KEY_DUPLICATED",
        )
    expected = {
        key: rows[c.KEYS].loc[rows.track_code.eq(track)].reset_index(drop=True)
        for key, track in SURFACES.items()
    }
    values = {
        key: mix._aligned(keys, predictions[key]) for key, keys in expected.items()
    }
    out = rows[c.KEYS + LABELS].copy()
    probs = np.empty((len(rows), len(PREDICTIONS)))
    for name, code in SURFACES.items():
        probs[rows.track_code.eq(code).to_numpy()] = values[name]
    sizes = d.refine.prev._fast_layout(rows)[0]
    c.REQUIRE(
        np.isfinite(probs).all()
        and probs.min() >= -1e-12
        and probs.max() <= 1 + 1e-12
        and (np.diff(probs, axis=1) >= -1e-12).all()
        and np.allclose(
            np.add.reduceat(probs, np.r_[0, sizes.cumsum()[:-1]], axis=0),
            [1, 2, 3],
            atol=1e-10,
            rtol=0,
        ),
        "STABLE_V7_ROI_MIXTURE_INVALID",
    )
    return out.assign(**dict(zip(PREDICTIONS, probs.T, strict=True)))


def _archive_dirt(states, refs):
    old, selected, strict, _, context, matched = states
    staged, _ = dirt._development(refs, context, matched, old)
    _, rows, forecasts, _ = staged
    result = {
        "2024": rows[c.KEYS].assign(
            **dict(zip(NATIVE, forecasts[dirt.FIXED].T, strict=True))
        )
    }
    rule = selected["rules"][0]["id"]
    for period in ("2023", "2025", "2026", "morning"):
        report, directory = (
            (strict, dirt.STRICT)
            if period in ("2026", "morning")
            else (old, dirt.ORIGINAL)
        )
        key = f"{period}/predictions.parquet"
        raw = mix._read(directory / key, report["outputs"][key], refs)
        result[period] = raw.rename(columns={f"{rule}_{k}": k for k in NATIVE})[
            c.KEYS + NATIVE
        ]
    return result


def _archive_turf(path, report, refs, archive_earlier, save):
    axes, spec, original_path, release, pins, snapshots, old_selection, evidence = (
        q._load_history()
    )
    refs.update(pins)
    c.REQUIRE(
        original_path == path and live.serving.REFINED_MODEL == release["model"],
        "STABLE_V7_ROI_GLOBAL_RELEASE_CHANGED",
    )
    labels_2023 = prior.audit._probabilities(path, release, archive_earlier, refs)[2023]
    old = next(t for t in old_selection["candidates"] if t["id"] == w.ANCHOR)
    years = axes.race_date.str[:4].astype(int)
    receipts = {}
    for period in ("2023", "2024", "2025"):
        year = int(period)
        before = axes.loc[years.between(2016, year - 2)].reset_index(drop=True)
        test = axes.loc[years.eq(year)].reset_index(drop=True)
        snapshot = date.fromisoformat(test.race_date.min())
        old_so_far = prior._anchor_for(
            year, before, test, spec, labels_2023, snapshots, old, evidence
        )
        test, probabilities = w._slice(test, old_so_far)
        eligible = axes.loc[years.between(2016, year - 1)].reset_index(drop=True)
        fitted, fit_record = turf._fit(
            eligible, test, spec, snapshot, year, {"identity_card": {70}}, None
        )
        anchor, new = probabilities["production"], fitted["identity_card"][70]
        incumbent = probabilities[w.ANCHOR]
        pred = incumbent + 0.50 * ((0.60 * anchor + 0.40 * new) - incumbent)
        name = f"{period}/results.json"
        source = live.STUDY / name
        c.REQUIRE(
            common.file_sha(source) == report["outputs"][name],
            "STABLE_V7_ROI_TURF_RESULT_PIN_CHANGED",
        )
        refs[str(source)] = report["outputs"][name]
        published = common.read(source)
        candidate = next(t for t in published["trials"] if t["id"] == live.RULE)
        max_day = fit_record["identity_card"]["date_last"]
        c.REQUIRE(
            candidate["applied_races"] == test.race_id.nunique()
            and fit_record["identity_card"]
            == report["training"][period]["identity_card"]
            and date.fromisoformat(max_day) <= snapshot - timedelta(days=8)
            and c._hash(pred) == candidate["prediction_sha"],
            "STABLE_V7_ROI_TURF_REFIT_DIFFERS",
        )
        save(period, test[c.KEYS].assign(**dict(zip(NATIVE, pred.T, strict=True))))
        receipts[period] = {
            "first_evaluation_day": snapshot.isoformat(),
            "new_turf_training_last_day": max_day,
            "new_turf_training_races": int(fit_record["identity_card"]["races"]),
            "probability_values_sha256": candidate["prediction_sha"],
        }
        print(
            "v7 turf",
            period,
            test.race_id.nunique(),
            "races and exact research hash",
            flush=True,
        )
    return receipts


def _configuration(refs):
    root = live.ROOT

    def read(path, key):
        refs[str(path)] = common.file_sha(path)
        return c._sealed(path, key)

    identity_path = live.serving.turf_identity_release_path(root)
    activated_path = live.serving.turf_identity_activation_path(root)
    season_path = live.serving.season_release_path(root)
    base_path = live.serving.refined_release_path(root)
    activation = read(activated_path, "active_sha")
    identity = read(identity_path, "release_sha")
    season = read(season_path, "release_sha")
    base = read(base_path, "release_sha")
    turf_report = read(live.STUDY / "report.json", "report_sha")
    old = read(dirt.ORIGINAL / "report.json", "report_sha")
    strict = read(dirt.STRICT / "report.json", "report_sha")
    selected = read(dirt.ORIGINAL / "selection.json", "selection_sha")
    detail = read(mix.release.EVIDENCE / "report.json", "report_sha")
    context = read(cal.STUDY / "report.json", "report_sha")
    matched = read(cal.STUDY / "selection.json", "selection_sha")
    archive_earlier = read(prior.audit.LONG / "report.json", "report_sha")
    now = datetime.now(UTC)
    deployed = live.serving.release_for(
        root, date.fromisoformat(activation["effective_date"]), now=now
    )
    c.REQUIRE(
        deployed == activation
        and activation["release_sha"] == identity["release_sha"]
        and identity["research_sha"] == turf_report["report_sha"]
        and activation["season_release_sha"]
        == identity["season_release_sha"]
        == season["release_sha"]
        and identity["base_release_sha"]
        == season["base_release_sha"]
        == base["release_sha"]
        and identity["recipe"] == live.RULE
        and identity["trees"] == 70
        and identity["specialist_weight"] == 0.4
        and identity["specialist_replacement"] == 0.5
        and season["training_report_sha"] == strict["report_sha"]
        and season["replacement_share"] == 0.125
        and season["dirt_weights"] == [0.25, 0.5, 0.5]
        and refs[str(dirt.ORIGINAL / "selection.json")]
        == old["outputs"]["selection.json"]
        and refs[str(cal.STUDY / "selection.json")]
        == context["outputs"]["selection.json"],
        "STABLE_V7_ROI_RELEASE_CHANGED",
    )
    for name, pin in identity["files"].items():
        released = identity_path.with_name(name)
        c.REQUIRE(
            common.file_sha(released)
            == pin
            == turf_report["outputs"][f"{live.MODEL_FOLDER}/{name}"],
            "STABLE_V7_ROI_TURF_MODEL_CHANGED",
        )
        refs[str(released)] = pin
    for name, pin in season["files"].items():
        released = season_path.with_name(name)
        c.REQUIRE(
            common.file_sha(released) == pin == strict["outputs"][f"2026/{name}"],
            "STABLE_V7_ROI_DIRT_MODEL_CHANGED",
        )
        refs[str(released)] = pin
    refs[str(Path(__file__))] = common.file_sha(Path(__file__))
    return (
        identity,
        base_path,
        turf_report,
        (old, selected, strict, detail, context, matched),
        archive_earlier,
    )


def run(output):
    store = ArtifactStore(output.resolve())
    refs = {}
    deployed, base, turf_report, dirt_proof, archive = _configuration(refs)
    formation = common.seal(
        {
            "release_sha": deployed["release_sha"],
            "years": list(YEARS),
            "market_prices_at_target_used": False,
            "history": "Prediction family and blend are the deployed v7 configuration. Archived seasons use matching vintage models and reconstructed JRDB race-card features. Original morning receipts are unavailable for the historical years.",
            "morning": "The original JRDB morning archive and verified official result receipts supply matched observations. These are counterfactual forecasts, not historical v7 live emissions.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", formation)
    context = dirt_proof[4]
    needed = list(dict.fromkeys(c.KEYS + LABELS + ["track_code"]))
    history_path = dirt.t.HISTORY
    hist = mix._read(
        history_path,
        context["source_pins"][str(history_path)],
        refs,
        needed,
    )
    c.REQUIRE(not hist[c.KEYS].duplicated().any(), "STABLE_V7_ROI_HISTORY_DUPLICATED")
    old_report = c._sealed(q.PRIOR / "report.json", "report_sha")
    old_book = c._sealed(q.PRIOR / "selection.json", "selection_sha")
    old_turf = next(t for t in old_book["candidates"] if t["id"] == w.ANCHOR)
    observed, _, morning_proof = q._morning(base, [old_turf], old_report)
    for name in (c.MORNING, c.REPLAY, c.RESULT_EVIDENCE):
        refs[str(name)] = common.file_sha(name)
    dirt_frames = _archive_dirt(dirt_proof, refs)
    report = {}
    expected_counts = {
        "2023": 3151,
        "2024": 3129,
        "2025": 3083,
        "2026": 2670,
        "morning": 96,
    }

    def save(year, turf_frame):
        rows = (
            observed
            if year == "morning"
            else hist.loc[hist.race_date.str.startswith(year)].reset_index(drop=True)
        )
        frame = _merge(rows, {"turf": turf_frame, "dirt": dirt_frames[year]})
        c.REQUIRE(
            frame.columns.tolist() == COLUMNS
            and frame.race_id.nunique() == expected_counts[year],
            "STABLE_V7_ROI_COHORT_CHANGED",
        )
        name = f"{year}/forecasts.parquet"
        store.write_parquet(name, frame)
        report[year] = {
            "races": frame.race_id.nunique(),
            "runners": len(frame),
            "days": frame.race_date.nunique(),
            "turf_races": turf_frame.race_id.nunique(),
            "dirt_races": dirt_frames[year].race_id.nunique(),
        }
        print("saved v7", year, report[year], flush=True)

    for period in ("2026", "morning"):
        book = "saved_morning" if period == "morning" else period
        name = f"{book}/predictions/{live.RULE}.parquet"
        save(period, mix._read(live.STUDY / name, turf_report["outputs"][name], refs))
    fits = _archive_turf(base, turf_report, refs, archive, save)
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": formation["registration_sha"],
                "release_sha": deployed["release_sha"],
                "model_version": deployed["model"],
                "sources": refs,
                "periods": report,
                "turf_exact_refits": fits,
                "morning_receipts": morning_proof,
                "archived_features_point_in_time_proven": False,
                "historical_v7_live_emissions": False,
                "outputs": {
                    str(f.relative_to(store.root)): common.file_sha(f)
                    for f in store.root.rglob("*")
                    if f.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
