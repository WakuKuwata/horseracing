"""Test a preceding-season update to the unchanged v5 dirt specialist."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_training_robustness as training

c, d, a, s, common = training.c, training.d, training.a, training.s, training.common
mix, ctx, cal = training.mix, training.ctx, training.calibration
V5, PRED = training.V5, training.PRED
SHARES = (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
SCHEME = "previous_season"


def _fit(rows, year, first_evaluation, original_spec, store):
    earliest = date.fromisoformat(first_evaluation)
    year_end = date(year - 1, 12, 31)
    limit = min(year_end, earliest - timedelta(days=a.LAG)).isoformat()
    train = rows.loc[
        rows.race_date.between(f"{training.TRAIN_FIRST}-01-01", limit)
    ].reset_index(drop=True)
    final = train.race_date.max()
    c.REQUIRE(
        earliest.year == year
        and train.race_date.min().startswith(str(training.TRAIN_FIRST))
        and final.startswith(str(year - 1))
        and (earliest - date.fromisoformat(final)).days >= a.LAG,
        "DIRT_PREVIOUS_SEASON_TRAINING_BOUNDARY_CHANGED",
    )
    previous_races = train.loc[
        train.race_date.str.startswith(str(year - 1))
    ].race_id.nunique()
    numeric, categories = original_spec["numeric"], original_spec["categorical"]
    maps, observed = a.category_maps(train, categories)
    spec = {**original_spec, "cat_maps": maps, "observed_categories": observed}
    ranks, loss, _ = s._loss(train, "joint")
    frame = np.asfortranarray(a.design_matrix(train, spec))
    data = lgb.Dataset(
        frame,
        label=ranks,
        init_score=d.refine._offset(train),
        feature_name=numeric + categories,
        categorical_feature=categories,
    )
    model = lgb.train(
        {
            **d.rank.PARAMS,
            "objective": loss,
            "num_leaves": 25,
            "learning_rate": 0.08,
            "min_data_in_leaf": 100,
            "lambda_l2": 10,
            "num_threads": 1,
        },
        data,
        num_boost_round=50,
    )
    path = store.write_bytes(f"{year}/model.txt", model.model_to_string().encode())
    store.write_json(f"{year}/inputs.json", spec)
    evidence = {
        "last_training_day": final,
        "first_evaluation": first_evaluation,
        "training_cutoff": limit,
        "days_between": (earliest - date.fromisoformat(final)).days,
        "training_races": int(train.race_id.nunique()),
        "preceding_season_races": int(previous_races),
        "model_sha256": common.file_sha(path),
    }
    store.write_json(f"{year}/fit.json", evidence)
    print(
        "fit",
        year,
        len(train),
        "runners",
        previous_races,
        "added races through",
        final,
        flush=True,
    )
    return {SCHEME: lgb.Booster(model_file=str(path))}, spec, evidence


def _matches(record, rule):
    return all(change < 0 for change in record["delta"][rule]["all_dirt"].values())


def run(output):
    store = ArtifactStore(output.resolve())
    release_path = c.serving.distance_release_path(mix.release.ROOT)
    detail_path = mix.release.EVIDENCE / "report.json"
    context_path = cal.STUDY / "report.json"
    selection_path = cal.STUDY / "selection.json"
    model_path = mix.release.EVIDENCE / "2026/models/all_dirt/existing/joint"
    detail = c._sealed(detail_path, "report_sha")
    reference = c._sealed(context_path, "report_sha")
    selection = c._sealed(selection_path, "selection_sha")
    deployed = c._sealed(release_path, "release_sha")
    activation = c.serving.distance_activation(mix.release.ROOT, now=datetime.now(UTC))
    paths = (
        Path(__file__),
        Path(training.__file__),
        release_path,
        detail_path,
        context_path,
        selection_path,
        model_path / "inputs.json",
        model_path / "model.txt",
    )
    refs = {str(p): common.file_sha(p) for p in paths}
    c.REQUIRE(
        activation["model_version"] == deployed["model"] == c.serving.DISTANCE_MODEL
        and activation["release_sha"] == deployed["release_sha"]
        and deployed["dirt_weights"] == [0.25, 0.5, 0.5]
        and refs[str(selection_path)] == reference["outputs"]["selection.json"]
        and selection["registration_sha"] == reference["registration_sha"]
        and all(
            refs[str(p)]
            == detail["output_pins"][str(p.relative_to(mix.release.EVIDENCE))]
            for p in (model_path / "inputs.json", model_path / "model.txt")
        ),
        "DIRT_PREVIOUS_SEASON_V5_BINDING_CHANGED",
    )
    original_spec = common.read(model_path / "inputs.json")
    rules = [
        {
            "scheme": SCHEME,
            "replacement_share": share,
            "id": common.digest([SCHEME, share]),
        }
        for share in SHARES
    ]
    registration = common.seal(
        {
            "v5_release_sha": deployed["release_sha"],
            "protocol": "One same-architecture specialist per evaluation year. Train through preceding calendar year with at least seven calendar days to the first evaluation. Original publication of historical JRDB outcomes is reconstructed.",
            "anchors": ["current v5 with dirt 25/50/50", "v4 with dirt 25"],
            "estimand": "Replace a share of the v5 specialist probability with a preceding-season specialist. Preserve v5 global-versus-specialist band fractions and the v5 stage temperatures.",
            "calibration": "Existing fixed v5 specialist temperatures, no evaluation-year calibration.",
            "market": "No target JRA win/place quotes in features, training, rule selection, or scores.",
            "selection": "2024 only, smallest worst relative loss vs v5 across three all-dirt scores, and a separate choice additionally constrained by long's three scores and middle top-two Brier. Anchor retained as decision if experimental candidates fail.",
            "candidates": rules,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    rows, raw, form, episodes = training._data(refs, original_spec, deployed)
    years = rows.race_date.str[:4].astype(int)
    model_evidence = {}

    def historical(year, choices, *, development=False):
        target = rows.loc[years.eq(year)]
        batch = cal._read_cohort(str(year), target, reference, selection, refs)
        if year == 2023:
            base_record = ctx.PRIOR / "report.json"
            refs[str(base_record)] = common.file_sha(base_record)
            old, _ = ctx._older(refs, c._sealed(base_record, "report_sha"))
            c.REQUIRE(
                list(old[1][c.KEYS].itertuples(index=False, name=None))
                == list(batch[1][c.KEYS].itertuples(index=False, name=None)),
                "DIRT_PREVIOUS_SEASON_2023_KEY_MISMATCH",
            )
            base = old[2]
        else:
            base = mix._aligned(batch[1], episodes[str(year)])
        models, spec, evidence = _fit(
            rows, year, target.race_date.min(), original_spec, store
        )
        model_evidence[str(year)] = evidence
        metrics = training._eval(
            batch, base, models, spec, choices, store, development=development
        )
        return metrics, models, spec

    board, _, _ = historical(2024, rules, development=True)
    decisions = {
        score: min(
            board["rules"],
            key=lambda item: (item[score], item["replacement_share"], item["id"]),
        )["id"]
        for score in ("overall", "guarded")
    }
    frozen = [rule for rule in rules if rule["id"] in decisions.values()]
    store.write_json(
        "selection.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "development_sha": common.file_sha(store.root / "2024/results.json"),
                "decisions": decisions,
                "rules": frozen,
            },
            "selection_sha",
        ),
    )
    first, _, _ = historical(2025, frozen)
    latest, models, spec = historical(2026, frozen)
    old, _, _ = historical(2023, frozen)
    results = {"2025": first, "2026": latest, "2023": old}
    morning = training._morning(form, raw, detail, refs)
    batch = cal._read_cohort("morning", morning, reference, selection, refs)
    name = "morning/predictions.parquet"
    saved = mix._read(mix.release.EVIDENCE / name, detail["output_pins"][name], refs)
    base = mix._aligned(
        batch[1], saved.rename(columns={f"production_{k}": k for k in PRED})
    )
    sizes = d.refine.prev._fast_layout(batch[1])[0]
    existing = lgb.Booster(model_file=str(model_path / "model.txt"))
    p = training._marginals(existing, batch[1], original_spec, sizes)
    bands = d._fields(batch[1], sizes)
    w = np.repeat(np.where(bands["short"], 0.25, 0.5), sizes)[:, None]
    c.REQUIRE(
        np.allclose(base + w * (p - base), batch[2][V5], atol=1e-12, rtol=0),
        "DIRT_PREVIOUS_SEASON_MORNING_ANCHOR_CHANGED",
    )
    results["morning"] = training._eval(
        batch, base, models, spec, frozen, store, development=False
    )
    point_pass = {
        year: {
            anchor: [r["id"] for r in data["rules"] if _matches(r, anchor)]
            for anchor in (V5, "v4")
        }
        for year, data in results.items()
    }
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "model_fits": model_evidence,
                "development_candidates": len(board["rules"]),
                "development_distinct_outputs": len(
                    {r["prediction_sha256"] for r in board["rules"]}
                ),
                "decisions": decisions,
                "evidence": results,
                "point_pass_by_cohort": point_pass,
                "passed_all_historical": [
                    r["id"]
                    for r in frozen
                    if all(
                        r["id"] in point_pass[yr][V5] for yr in ("2023", "2025", "2026")
                    )
                ],
                "passed_all_including_morning": [
                    r["id"]
                    for r in frozen
                    if all(r["id"] in row[V5] for row in point_pass.values())
                ],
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
