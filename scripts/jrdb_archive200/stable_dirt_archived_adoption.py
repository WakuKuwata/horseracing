"""Compare the frozen dirt candidates in the 2020 and 2021 JRDB archives."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_frozen_residual as residual
from . import stable_dirt_previous_season as previous
from . import stable_dirt_residual_shadow as shadow

t, d, a, c, mix, common = (
    residual.t,
    residual.d,
    residual.a,
    residual.c,
    residual.mix,
    residual.common,
)
refine = d.refine
YEARS = (2020, 2021)
MODELS = ("v5", "fixed_12_5", "residual_24")
COMPARISONS = (
    ("fixed_12_5", "v5"),
    ("residual_24", "v5"),
    ("residual_24", "fixed_12_5"),
)
METRICS = residual.METRICS


def _base(year, registration, trial, folder):
    source = c.PRIOR / "features.parquet"
    refine._init(source, registration["sources"][str(source)], registration)
    try:
        fit = refine._fit(trial, year, folder)
    finally:
        refine._STATE.clear()
    probabilities = pd.read_parquet(folder / "predictions.parquet")
    count = probabilities.race_id.nunique()
    values = probabilities[refine.rank.PREDICTIONS].to_numpy()
    c.REQUIRE(
        fit["training_last_day"].startswith(str(year - 2))
        and fit["calibration_year"] == year - 1
        and fit["trees_fitted"] == 55
        and c._hash(values) == fit["prediction_values_sha256"]
        and not probabilities.duplicated(c.KEYS).any(),
        "DIRT_ADOPTION_BASE_REPLAY_CHANGED",
    )
    return probabilities, {**fit, "races": int(count)}


def _specialist(rows, test, year, spec, folder):
    old = rows.loc[
        rows.race_date.str[:4].astype(int).between(t.TRAIN_FIRST, year - 2)
    ].reset_index(drop=True)
    key = ("all_dirt", "existing", "joint")
    d._job_state(old, test, {}, spec["numeric"], spec["categorical"])
    try:
        pred, count = d._fit(key, folder)
    finally:
        d.STATE.clear()
    root = folder.joinpath(*key)
    model = lgb.Booster(model_file=str(root / "model.txt"))
    generated = common.read(root / "inputs.json")
    c.REQUIRE(
        count == old.race_id.nunique()
        and model.num_trees() == 50
        and np.array_equal(pred, residual._raw(model, test, generated)),
        "DIRT_ADOPTION_TEACHER_REPLAY_CHANGED",
    )
    return model, generated, {"last_day": old.race_date.max(), "races": int(count)}


def _predict(rows, year, spec, registration, trial, rule, store):
    test = rows.loc[rows.race_date.str.startswith(str(year))].reset_index(drop=True)
    c.REQUIRE(
        not test.empty and not test.duplicated(c.KEYS).any(),
        "DIRT_ADOPTION_EVALUATION_EMPTY",
    )
    first = test.race_date.min()
    cutoff = min(
        date(year - 1, 12, 31), date.fromisoformat(first) - timedelta(days=8)
    ).isoformat()
    base_frame, global_fit = _base(
        year, registration, trial, store.root / str(year) / "global"
    )
    base = mix._aligned(
        test,
        base_frame.loc[base_frame.race_id.isin(test.race_id)].reset_index(drop=True),
    )
    old_model, old_spec, old_fit = _specialist(
        rows, test, year, spec, store.root / str(year) / "v5"
    )
    strict, strict_spec, strict_fit = previous._fit(
        rows.loc[rows.race_date.le(cutoff)],
        year,
        first,
        spec,
        ArtifactStore(store.root / "fixed"),
    )
    more, new_fit = residual._fit(
        rows,
        year,
        first,
        [rule],
        old_model,
        old_spec,
        old_fit["last_day"],
        ArtifactStore(store.root / "residual"),
    )
    c.REQUIRE(
        strict_fit["last_training_day"] == new_fit["residual_last_day"] <= cutoff
        and strict_fit["days_between"] >= 8,
        "DIRT_ADOPTION_CUTOFF_CHANGED",
    )
    labels = d.refine.prev._fast_layout(test)
    sizes = labels[0]
    band = d._fields(test, sizes)
    weights = np.repeat(np.where(band["short"], 0.25, 0.50), sizes)[:, None]
    old_score = residual._raw(old_model, test, old_spec) + refine._offset(test)
    old = residual.s._compose("joint", old_score, (), sizes)
    refit = t._marginals(strict[previous.SCHEME], test, strict_spec, sizes)
    layer, layer_spec = more[rule["panel"]]
    added = residual._raw(layer, test, layer_spec, rule["trees"])
    adjusted = residual.s._compose(
        "joint", old_score + rule["strength"] * added, (), sizes
    )
    v5 = base + weights * (old - base)
    predictions = {
        "v5": v5,
        "fixed_12_5": v5 + shadow.fixed.SHARE * (base + weights * (refit - base) - v5),
        "residual_24": v5 + weights * (adjusted - old),
    }
    for p in predictions.values():
        c.REQUIRE(
            np.isfinite(p).all()
            and p.min() >= -1e-12
            and p.max() <= 1 + 1e-12
            and (np.diff(p, axis=1) >= -1e-12).all()
            and np.allclose(
                np.add.reduceat(p, np.r_[0, sizes.cumsum()[:-1]], axis=0),
                (1, 2, 3),
                atol=1e-10,
                rtol=0,
            ),
            "DIRT_ADOPTION_BROKEN_PROBABILITIES",
        )
    columns = {
        f"{name}_{col}": values[:, i]
        for name, values in predictions.items()
        for i, col in enumerate(residual.PRED)
    }
    store.write_parquet(f"{year}/predictions.parquet", test[c.KEYS].assign(**columns))
    receipts = {
        "global": global_fit,
        "v5_dirt": old_fit,
        "fixed_12_5": strict_fit,
        "residual": new_fit,
    }
    store.write_json(f"{year}/training.json", receipts)
    return test, predictions


def _score(rows, predictions):
    labels = d.refine.prev._fast_layout(rows)
    sizes = labels[0]
    first = np.r_[0, sizes.cumsum()[:-1]]
    days = rows.race_date.to_numpy()[first]
    groups = d._fields(rows, sizes)
    events = {name: a._events(rows, p, labels) for name, p in predictions.items()}
    scores = {name: d._summaries(data, groups) for name, data in events.items()}
    return {
        "races": len(sizes),
        "days": len(set(days)),
        "place_runners": len(labels[4]),
        "scores": scores,
        "comparisons": {
            f"{name}_vs_{base}": {
                band: {
                    "races": int(mask.sum()),
                    "delta": {
                        metric: scores[name][band][metric] - scores[base][band][metric]
                        for metric in METRICS
                    },
                    "day95": d._paired(events[name], events[base], mask, days),
                }
                for band, mask in groups.items()
                if mask.any()
            }
            for name, base in COMPARISONS
        },
    }


def run(output):
    store = ArtifactStore(output.resolve())
    refs = {}

    def read(path, seal):
        refs[str(path)] = common.file_sha(path)
        return c._sealed(path, seal)

    v5_path = c.serving.distance_release_path(mix.release.ROOT)
    active = c.serving.distance_activation(mix.release.ROOT, now=datetime.now(UTC))
    v5 = read(v5_path, "release_sha")
    source = read(shadow.STUDY / "report.json", "report_sha")
    selection = read(shadow.STUDY / "selection.json", "selection_sha")
    fixed = shadow.fixed._plan()
    candidate, linked_fixed = shadow._registry()
    baseline = read(c.PRIOR / "report.json", "report_sha")
    registration = read(c.PRIOR / "registration.json", "registration_sha")
    baseline_release = read(
        c.serving.refined_release_path(mix.release.ROOT), "release_sha"
    )
    rule = next(r for r in selection["rules"] if r["id"] == shadow.RULE)
    release_choice = baseline["selected"]["winner_nll"]
    trial = {k: release_choice[k] for k in ("id", "config")}
    c.REQUIRE(
        active["release_sha"]
        == v5["release_sha"]
        == candidate["release_sha"]
        == fixed["release_sha"]
        and fixed["registry_sha"] == linked_fixed["registry_sha"]
        and baseline_release["recipe"] == trial["id"]
        and baseline_release["release_sha"] == v5["base_release_sha"]
        and baseline_release["search_report_sha"] == baseline["report_sha"]
        and baseline["registration_sha"] == registration["registration_sha"]
        and candidate["research_sha"] == source["report_sha"]
        and source["registration_sha"] == selection["registration_sha"]
        and source["outputs"]["selection.json"]
        == refs[str(shadow.STUDY / "selection.json")]
        and rule == {**shadow.RECIPE, "id": shadow.RULE},
        "DIRT_ADOPTION_PROTOCOL_CHANGED",
    )
    spec_path = mix.release.EVIDENCE / "2026/models/all_dirt/existing/joint/inputs.json"
    report = read(mix.release.EVIDENCE / "report.json", "report_sha")
    refs[str(spec_path)] = common.file_sha(spec_path)
    c.REQUIRE(
        refs[str(spec_path)]
        == report["output_pins"]["2026/models/all_dirt/existing/joint/inputs.json"],
        "DIRT_ADOPTION_SPEC_CHANGED",
    )
    for path in (
        Path(__file__),
        Path(previous.__file__),
        Path(residual.__file__),
        Path(refine.__file__),
        Path(d.__file__),
    ):
        refs[str(path)] = common.file_sha(path)
    archive = read(
        shadow.STUDY.with_name("long-2007-20261108-v1") / "manifest.json",
        "manifest_sha",
    )
    c.REQUIRE(
        archive["availability"] == "historical_reconstructed"
        and archive["historical_point_in_time_proven"] is False,
        "DIRT_ADOPTION_ARCHIVE_AVAILABILITY_CHANGED",
    )
    registered = common.seal(
        {
            "years": YEARS,
            "rule": rule,
            "global_trial": trial,
            "fixed_share": shadow.fixed.SHARE,
            "sources": refs,
            "refit_only": True,
            "day_lag": 8,
            "point_in_time": "Archive rebuilt from prerace product families and historical results. Original race-day morning receipt time was not observed for these years.",
            "exposure": "2020 and 2021 are new evaluation years for the frozen residual rule. They were previously used to train later-year models and to assess other model families.",
            "decision": "Require lower point estimates for all three losses in both extra years and pooled. Use paired intervals and distance bands to identify uncertainty and adverse signal. A positive repeated error in the early-era archive is evidence against a full replacement.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    inputs, *_ = t._data(refs, common.read(spec_path), v5)
    cohorts = []
    scores = {}
    for year in YEARS:
        rows, probabilities = _predict(
            inputs, year, common.read(spec_path), registration, trial, rule, store
        )
        cohorts.append((rows, probabilities))
        scores[str(year)] = _score(rows, probabilities)
        store.write_json(f"{year}/results.json", scores[str(year)])
        print(
            year,
            scores[str(year)]["races"],
            {
                k: v["all_dirt"]["delta"]
                for k, v in scores[str(year)]["comparisons"].items()
            },
            flush=True,
        )
    scores["pooled"] = _score(
        pd.concat([r for r, _ in cohorts], ignore_index=True),
        {name: np.concatenate([p[name] for _, p in cohorts]) for name in MODELS},
    )
    passed = {
        comparison: all(
            max(s["comparisons"][comparison]["all_dirt"]["delta"].values()) < 0
            for s in scores.values()
        )
        for comparison in scores["pooled"]["comparisons"]
    }
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registered["registration_sha"],
                "reconstructed_only": True,
                "observed_morning_receipt": False,
                "scored": scores,
                "three_losses_lower_across_years": passed,
                "source_pins": refs,
                "outputs": {
                    str(p.relative_to(store.root)): common.file_sha(p)
                    for p in store.root.rglob("*")
                    if p.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
