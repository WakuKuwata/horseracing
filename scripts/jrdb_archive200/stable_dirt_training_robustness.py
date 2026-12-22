"""Refit the v5 dirt specialist with frozen columns and alternative training weights."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_rank_calibration as calibration

ctx, mix, d, c, common = (
    calibration.context,
    calibration.mix,
    calibration.dirt,
    calibration.core,
    calibration.common,
)
a, s, rank = mix.m, mix.s, d.rank
METRICS, PRED = calibration.METRICS, calibration.PRED
V5 = "previous_25_50_50"
HISTORY = mix.release.HISTORICAL / "features.parquet"
TRAIN_FIRST = 2016
FITS = {
    "recent4": ([0.40, 0.30, 0.30], "recency4"),
    "recent8_top2": ([0.35, 0.45, 0.20], "recency8"),
    "distance1800": ([0.40, 0.30, 0.30], "distance1800"),
    "recent6_near1900": ([0.35, 0.35, 0.30], "recent6_near1900"),
    "sparse_history": ([0.40, 0.30, 0.30], "sparse_history"),
    "full_field_third": ([0.30, 0.30, 0.40], "full_field"),
}


def _weight(frame, year, name):
    ages = year - 2 - frame.race_date.str[:4].astype(int).to_numpy()
    metres = frame.distance.to_numpy(dtype=float)
    if name == "recency4":
        weights = np.exp2(-ages / 4)
    elif name == "recency8":
        weights = np.exp2(-ages / 8)
    elif name == "distance1800":
        weights = np.maximum(0.25, np.exp2(-np.abs(metres - 1800) / 550))
    elif name == "recent6_near1900":
        weights = np.exp2(-ages / 6) * np.maximum(
            0.25, np.exp2(-np.abs(metres - 1900) / 700)
        )
    elif name == "sparse_history":
        sparse = frame.form_surface_starts.fillna(0).le(2)
        weights = 0.65 + sparse.groupby(frame.race_id).transform("mean").to_numpy()
    elif name == "full_field":
        weights = 0.75 + 0.5 * np.clip(
            (frame.field_size.to_numpy(dtype=float) - 5) / 13, 0, 1
        )
    else:
        raise ValueError(name)
    c.REQUIRE(
        np.isfinite(weights).all() and np.min(weights) > 0,
        "DIRT_TRAINING_WEIGHT_INVALID",
    )
    return weights / weights.mean()


def _morning(form, cards, detail, refs):
    _, rows, _, _, _ = mix._morning(refs, detail)
    saved = c._sealed(c.REPLAY, "morning_sha")
    original = rank._read(c.REPLAY, saved["files"]["morning-features.parquet"], None)
    manifest = common.read(c.MORNING)
    pieces = []
    for stamp, group in rows.groupby("race_date", sort=True):
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        facts, _ = d._recent_form(date.fromisoformat(stamp), cutoff, form, saved)
        horses = set(group.horse_id)
        eligible = pd.concat(
            [
                cards.loc[cards.horse_id.isin(horses)],
                original.loc[
                    original.race_date.lt(stamp) & original.horse_id.isin(horses)
                ],
                original.loc[
                    original.race_date.eq(stamp) & original.race_id.isin(group.race_id)
                ],
            ],
            ignore_index=True,
        )
        eligible, _ = a._feature_groups(eligible, facts)
        target = eligible.loc[eligible.race_date.eq(stamp)].reset_index(drop=True)
        target = pd.concat([target, s._prior_experience(target, facts)], axis=1)
        added = [name for name in target if name not in group]
        pieces.append(
            group.merge(
                target[c.KEYS + added], on=c.KEYS, how="left", validate="one_to_one"
            )
        )
    return pd.concat(pieces, ignore_index=True)


def _data(refs, pinned_spec, release_record):
    raw, form, original_spec, path, release, sources = a._read_inputs()
    refs.update(sources)
    rows, groups = a._feature_groups(raw, form)
    features = s._prior_experience(rows, form)
    expected = (
        original_spec["numeric"]
        + [name for g in a.FAMILIES["combined_jrdb"] for name in groups[g]]
        + list(features.columns)
    )
    numeric, categorical = pinned_spec["numeric"], pinned_spec["categorical"]
    c.REQUIRE(
        numeric == expected
        and categorical == original_spec["categorical"]
        and set(numeric + categorical).isdisjoint(c.LABELS)
        and release["release_sha"] == release_record["base_release_sha"],
        "DIRT_TRAINING_FEATURE_CONTRACT_CHANGED",
    )
    columns = list(dict.fromkeys([*c.KEYS, *c.LABELS, *numeric, *categorical]))
    rows = pd.concat([rows, features], axis=1).loc[rows.track_code.eq(2), columns]
    episodes = {}
    for year, batch in c.historic_batches(path, release, refs):
        region = batch.rows.track_code.eq(2).to_numpy()
        episodes[str(year)] = (
            batch.rows.loc[region, c.KEYS]
            .assign(**dict(zip(PRED, batch.base[region].T, strict=True)))
            .reset_index(drop=True)
        )
    return rows, raw, form, episodes


def _fit(train, year, names, spec, store):
    c.REQUIRE(
        train.race_date.min()[:4] == str(TRAIN_FIRST)
        and train.race_date.max()[:4] == str(year - 2),
        "DIRT_TRAINING_CUTOFF_CHANGED",
    )
    numeric, cats = spec["numeric"], spec["categorical"]
    cat_maps, observed = a.category_maps(train, cats)
    fit_spec = {**spec, "cat_maps": cat_maps, "observed_categories": observed}
    matrix = np.asfortranarray(a.design_matrix(train, fit_spec))
    offset = d.refine._offset(train)
    models = {}
    for name in names:
        factors, scheme = FITS[name]
        weights = _weight(train, year, scheme)
        labels, objective = d.turf._objective(train, weights, factors)
        dataset = lgb.Dataset(
            matrix,
            label=labels,
            init_score=offset,
            feature_name=numeric + cats,
            categorical_feature=cats,
        )
        model = lgb.train(
            {
                **rank.PARAMS,
                "objective": objective,
                "num_leaves": 25,
                "learning_rate": 0.08,
                "min_data_in_leaf": 100,
                "lambda_l2": 10,
                "num_threads": 1,
            },
            dataset,
            num_boost_round=50,
        )
        bin_path = store.write_bytes(
            f"{year}/models/{name}.txt", model.model_to_string().encode()
        )
        models[name] = lgb.Booster(model_file=str(bin_path))
        print("fit", year, name, train.race_id.nunique(), flush=True)
    store.write_json(f"{year}/inputs.json", fit_spec)
    return models, fit_spec


def _marginals(model, rows, spec, sizes):
    c.REQUIRE(
        model.feature_name() == spec["numeric"] + spec["categorical"],
        "DIRT_TRAINING_RELOAD_DIFFERS",
    )
    raw = model.predict(a.design_matrix(rows, spec), raw_score=True, num_threads=1)
    return s._compose("joint", raw + d.refine._offset(rows), (), sizes)


def _eval(batch, base, models, spec, rules, store, *, development):
    period, rows, anchors, expected = batch
    labels = d.refine.prev._fast_layout(rows)
    sizes = labels[0]
    start = np.r_[0, sizes.cumsum()[:-1]]
    bands = d._fields(rows, sizes)
    days = rows.race_date.to_numpy()[start]
    specialist_weight = np.repeat(np.where(bands["short"], 0.25, 0.5), sizes)[:, None]
    control_events = {
        key: a._events(rows, probabilities, labels)
        for key, probabilities in anchors.items()
    }
    reference = {key: d._summaries(ev, bands) for key, ev in control_events.items()}
    c.REQUIRE(
        all(
            scores["races"] == expected[key][band]["races"]
            and all(abs(scores[m] - expected[key][band][m]) <= 1e-12 for m in METRICS)
            for key, measures in reference.items()
            for band, scores in measures.items()
        ),
        "DIRT_TRAINING_ANCHOR_SCORES_CHANGED",
    )
    full = {
        key: base + (_marginals(model, rows, spec, sizes) - base) * specialist_weight
        for key, model in models.items()
    }
    prior = anchors[V5]
    result, predictions = [], {}
    for r in rules:
        values = prior + r["replacement_share"] * (full[r["scheme"]] - prior)
        c.REQUIRE(
            np.isfinite(values).all()
            and values.min() >= -1e-12
            and values.max() <= 1 + 1e-12
            and (np.diff(values, axis=1) >= -1e-12).all()
            and np.allclose(
                np.add.reduceat(values, start, axis=0), [1, 2, 3], atol=1e-10, rtol=0
            ),
            "DIRT_TRAINING_PREDICTION_INVALID",
        )
        events = a._events(rows, values, labels)
        metrics = d._summaries(events, bands)
        delta = {
            key: ctx._all_deltas(metrics, control) for key, control in reference.items()
        }
        overall = max(
            delta[V5]["all_dirt"][m] / reference[V5]["all_dirt"][m] for m in METRICS
        )
        guarded = max(
            overall,
            *(delta[V5]["long"][m] / reference[V5]["long"][m] for m in METRICS),
            delta[V5]["middle"]["top2_brier"] / reference[V5]["middle"]["top2_brier"],
        )
        row = {
            **r,
            "metrics": metrics,
            "delta": delta,
            "overall": overall,
            "guarded": guarded,
            "prediction_sha256": c._hash(values),
        }
        if not development:
            row["paired_day95"] = {
                key: {
                    band: d._paired(events, ref, gate, days)
                    for band, gate in bands.items()
                    if gate.any()
                }
                for key, ref in control_events.items()
            }
            if period == "morning":
                row["leave_one_day_out"] = calibration._omit_a_day(
                    events, control_events, days
                )
            predictions.update(
                {f"{r['id']}_{key}": values[:, j] for j, key in enumerate(PRED)}
            )
        result.append(row)
    if predictions:
        store.write_parquet(
            f"{period}/predictions.parquet", rows[c.KEYS].assign(**predictions)
        )
    report = {
        "races": len(sizes),
        "days": int(len(set(days))),
        "anchors": reference,
        "rules": result,
    }
    store.write_json(f"{period}/results.json", report)
    print(period, "scored", len(sizes), "races", len(result), "rules", flush=True)
    return report


def run(output):
    store = ArtifactStore(output.resolve())
    refs = {}
    study_path = calibration.STUDY / "report.json"
    selection_path = calibration.STUDY / "selection.json"
    detail_path = mix.release.EVIDENCE / "report.json"
    release_path = c.serving.distance_release_path(mix.release.ROOT)
    study = c._sealed(study_path, "report_sha")
    selection = c._sealed(selection_path, "selection_sha")
    detail = c._sealed(detail_path, "report_sha")
    release = c._sealed(release_path, "release_sha")
    activation = c.serving.distance_activation(mix.release.ROOT, now=datetime.now(UTC))
    c.REQUIRE(
        activation["model_version"] == release["model"] == c.serving.DISTANCE_MODEL
        and activation["release_sha"] == release["release_sha"]
        and release["dirt_weights"] == [0.25, 0.5, 0.5],
        "DIRT_TRAINING_V5_CHANGED",
    )
    model_path = mix.release.EVIDENCE / "2026/models/all_dirt/existing/joint"
    files = (
        study_path,
        selection_path,
        detail_path,
        release_path,
        Path(__file__),
        model_path / "inputs.json",
        model_path / "model.txt",
    )
    refs.update({str(p): common.file_sha(p) for p in files})
    c.REQUIRE(
        refs[str(selection_path)] == study["outputs"]["selection.json"]
        and selection["registration_sha"] == study["registration_sha"]
        and all(
            refs[str(p)]
            == detail["output_pins"][str(p.relative_to(mix.release.EVIDENCE))]
            for p in (model_path / "inputs.json", model_path / "model.txt")
        ),
        "DIRT_TRAINING_PIN_CHANGED",
    )
    spec = common.read(model_path / "inputs.json")
    rules = [
        {"scheme": name, "replacement_share": share, "id": common.digest([name, share])}
        for name in FITS
        for share in (0.5, 1.0)
    ]
    registration = common.seal(
        {
            "release_sha": release["release_sha"],
            "market": "No target-day JRA prices in training or prediction.",
            "settings": FITS,
            "rules": rules,
            "training": "Frozen v5 dirt features. 2016 to evaluation-year minus two. Full-field weighting.",
            "forecast": "Preserve the v5 band mix and replace half or all of its existing specialist contribution.",
            "selection": "2024 only. Select minimax all-dirt and minimax with long-depth and middle top-two safeguards. 2023 is optional for candidates that pass all three other cohorts.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    rows, raw, form, episodes = _data(refs, spec, release)
    years = rows.race_date.str[:4].astype(int)

    def historical(year):
        return calibration._read_cohort(
            str(year), rows.loc[years.eq(year)], study, selection, refs
        )

    def fit(year, names):
        return _fit(
            rows.loc[years.between(TRAIN_FIRST, year - 2)].reset_index(drop=True),
            year,
            names,
            spec,
            store,
        )

    def compare_year(year, candidates, *, development=False):
        batch = historical(year)
        if year == 2023:
            older, _ = ctx._older(
                refs, c._sealed(ctx.PRIOR / "report.json", "report_sha")
            )
            c.REQUIRE(
                batch[1][c.KEYS].equals(older[1][c.KEYS]),
                "DIRT_TRAINING_2023_KEYS_CHANGED",
            )
            base = older[2]
        else:
            base = mix._aligned(batch[1], episodes[str(year)])
        models, current_spec = fit(year, sorted({r["scheme"] for r in candidates}))
        return (
            _eval(
                batch,
                base,
                models,
                current_spec,
                candidates,
                store,
                development=development,
            ),
            models,
            current_spec,
        )

    development, _, _ = compare_year(2024, rules, development=True)
    decisions = {
        objective: min(
            development["rules"],
            key=lambda r: (r[objective], r["replacement_share"], r["id"]),
        )["id"]
        for objective in ("overall", "guarded")
    }
    frozen = [r for r in rules if r["id"] in decisions.values()]
    store.write_json(
        "selection.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "decisions": decisions,
                "rules": frozen,
                "development_sha": common.file_sha(store.root / "2024/results.json"),
            },
            "selection_sha",
        ),
    )
    results, _, _ = compare_year(2025, frozen)
    holdout = {"2025": results}
    holdout["2026"], models, current_spec = compare_year(2026, frozen)
    morning = _morning(form, raw, detail, refs)
    morning_batch = calibration._read_cohort("morning", morning, study, selection, refs)
    pfile = "morning/predictions.parquet"
    saved = mix._read(mix.release.EVIDENCE / pfile, detail["output_pins"][pfile], refs)
    base = mix._aligned(
        morning_batch[1], saved.rename(columns={f"production_{k}": k for k in PRED})
    )
    sizes = d.refine.prev._fast_layout(morning_batch[1])[0]
    specialist = _marginals(
        lgb.Booster(model_file=str(model_path / "model.txt")),
        morning_batch[1],
        spec,
        sizes,
    )
    bands = d._fields(morning_batch[1], sizes)
    w = np.repeat(np.where(bands["short"], 0.25, 0.5), sizes)[:, None]
    c.REQUIRE(
        np.allclose(
            base + w * (specialist - base), morning_batch[2][V5], atol=1e-12, rtol=0
        ),
        "DIRT_TRAINING_MORNING_FEATURE_REPLAY_DIFFERS",
    )
    holdout["morning"] = _eval(
        morning_batch, base, models, current_spec, frozen, store, development=False
    )
    pass_by_period = {
        period: [
            r["id"]
            for r in report["rules"]
            if all(x < 0 for x in r["delta"][V5]["all_dirt"].values())
        ]
        for period, report in holdout.items()
    }
    candidates = [
        r
        for r in frozen
        if all(r["id"] in success for success in pass_by_period.values())
    ]
    if candidates:
        holdout["2023"], _, _ = compare_year(2023, candidates)
        pass_by_period["2023"] = [
            r["id"]
            for r in holdout["2023"]["rules"]
            if all(x < 0 for x in r["delta"][V5]["all_dirt"].values())
        ]
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "release_sha": release["release_sha"],
                "evidence": holdout,
                "fits": {
                    str(y): len(list((store.root / str(y) / "models").glob("*.txt")))
                    for y in (2024, 2025, 2026, 2023)
                },
                "distinct_development_predictions": len(
                    {r["prediction_sha256"] for r in development["rules"]}
                ),
                "decisions": decisions,
                "all_three_improved_by_period": pass_by_period,
                "passed_all_required_cohorts": [r["id"] for r in candidates],
                "fresh_future_holdout": False,
                "source_pins": refs,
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
