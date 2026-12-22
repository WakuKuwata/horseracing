"""Learn small rank residuals on the one season excluded from the old dirt model."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_seasonal_update_gates as gates

t, d, a, s, c, cal, mix, common = (
    gates.t,
    gates.d,
    gates.a,
    gates.mix.s,
    gates.c,
    gates.cal,
    gates.mix,
    gates.common,
)
V5, FIXED, METRICS, PRED = gates.V5, gates.FIXED, gates.METRICS, gates.PRED
ROUNDS = (2, 4, 6, 9, 12, 18, 24)
STRENGTHS = (0.125, 0.25, 0.5, 1.0)
PANELS = {
    "tempo_context": {
        "numeric": [
            "distance",
            "field_size",
            "idm",
            "age",
            "field_idm_standard",
            "pace_rival_front",
            "pace_front_draw",
            "pace_late_under_pressure",
            "pace_early_under_pressure",
            "pace_post_fraction",
            "distance_clock",
        ],
        "categorical": ["venue_code", "joken_code"],
    },
    "history_quality": {
        "numeric": [
            "distance",
            "idm",
            "age",
            "last5_runs",
            "last5_finish_sd",
            "last5_weighted_finish",
            "rest_log",
            "rest_missing",
            "exp_starts",
            "exp_surface_starts",
            "exp_days_same_surface",
            "exp_surface_share",
            "exp_field_history_share",
            "exp_distance_switch_limited",
        ],
        "categorical": ["joken_code"],
    },
}


def _cases():
    rules = [
        {"panel": panel, "trees": trees, "strength": share}
        for panel, trees, share in product(PANELS, ROUNDS, STRENGTHS)
    ]
    return [{**r, "id": common.digest(r)} for r in rules]


def _model(path, pins, relative, refs):
    return gates._hash_path(path / relative, pins[relative], refs)


def _teacher(year, original, old_23, detail, refs):
    if year == 2023:
        root, report = t.ctx.DIAGNOSTIC, old_23
        folder = "2023/model/all_dirt/existing/joint"
        trained = report["results"]["training_last_day"]
    else:
        root, report = gates.ORIGINAL, original
        folder = str(year - 1)
        trained = report["model_fits"][folder]["last_training_day"]
    pins = report["outputs"]
    path = _model(root, pins, f"{folder}/model.txt", refs)
    spec = common.read(_model(root, pins, f"{folder}/inputs.json", refs))
    m = lgb.Booster(model_file=str(path))
    c.REQUIRE(
        m.num_trees() == 50
        and m.feature_name() == spec["numeric"] + spec["categorical"]
        and trained.startswith(str(year - 2)),
        "DIRT_RESIDUAL_TEACHER_CHANGED",
    )
    if year == 2026:
        key = "2026/models/all_dirt/existing/joint/model.txt"
        c.REQUIRE(
            common.file_sha(path) == detail["output_pins"][key],
            "DIRT_RESIDUAL_V5_TEACHER_CHANGED",
        )
    return m, spec, trained


def _raw(model, rows, spec, trees=None):
    return model.predict(
        a.design_matrix(rows, spec), raw_score=True, num_iteration=trees, num_threads=1
    )


def _fit(rows, year, first, selected, teacher, teacher_spec, last_teacher_day, store):
    cutoff = min(date(year - 1, 12, 31), date.fromisoformat(first) - timedelta(days=8))
    train = rows.loc[
        rows.race_date.between(f"{year - 1}-01-01", cutoff.isoformat())
    ].reset_index(drop=True)
    c.REQUIRE(
        len(train) > 12000
        and last_teacher_day
        < train.race_date.min()
        <= train.race_date.max()
        <= cutoff.isoformat(),
        "DIRT_RESIDUAL_TRAINING_WINDOW_CHANGED",
    )
    old_score = _raw(teacher, train, teacher_spec) + d.refine._offset(train)
    labels, loss, _ = s._loss(train, "joint")
    models = {}
    for panel in sorted({r["panel"] for r in selected}):
        cols = PANELS[panel]
        keys = cols["categorical"]
        maps, seen = a.category_maps(train, keys)
        spec = {**cols, "cat_maps": maps, "observed_categories": seen}
        x = np.asfortranarray(a.design_matrix(train, spec))
        ds = lgb.Dataset(
            x,
            label=labels,
            init_score=old_score,
            feature_name=cols["numeric"] + keys,
            categorical_feature=keys,
        )
        n = max(r["trees"] for r in selected if r["panel"] == panel)
        model = lgb.train(
            {
                **d.rank.PARAMS,
                "objective": loss,
                "num_leaves": 7,
                "max_depth": 3,
                "min_data_in_leaf": 160,
                "learning_rate": 0.035,
                "lambda_l2": 20.0,
                "num_threads": 1,
            },
            ds,
            num_boost_round=n,
        )
        out = store.write_bytes(
            f"{year}/models/{panel}.txt", model.model_to_string().encode()
        )
        reloaded = lgb.Booster(model_file=str(out))
        c.REQUIRE(reloaded.num_trees() == n, "DIRT_RESIDUAL_TREE_COUNT_CHANGED")
        models[panel] = (reloaded, spec)
        store.write_json(f"{year}/models/{panel}.json", spec)
        print("fit", year, panel, n, train.race_id.nunique(), flush=True)
    evidence = {
        "frozen_teacher_last_training": last_teacher_day,
        "residual_first_day": train.race_date.min(),
        "residual_last_day": train.race_date.max(),
        "first_evaluation": first,
        "fit_cutoff": cutoff.isoformat(),
        "training_races": int(train.race_id.nunique()),
        "training_runners": len(train),
        "fits": len(models),
    }
    store.write_json(f"{year}/fit.json", evidence)
    return models, evidence


def _compare(
    batch, base, teacher, teacher_spec, models, selected, store, *, development
):
    period, rows, anchors, expected = batch
    labels = d.refine.prev._fast_layout(rows)
    sizes = labels[0]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    days = rows.race_date.to_numpy()[starts]
    bands = d._fields(rows, sizes)
    w = np.repeat(np.where(bands["short"], 0.25, 0.5), sizes)[:, None]
    teacher_score = _raw(teacher, rows, teacher_spec) + d.refine._offset(rows)
    old_specialist = s._compose("joint", teacher_score, (), sizes)
    c.REQUIRE(
        np.allclose(
            base + w * (old_specialist - base), anchors[V5], atol=1e-12, rtol=0
        ),
        "DIRT_RESIDUAL_TEACHER_REPLAY_DIFFERS",
    )
    controls = {key: a._events(rows, value, labels) for key, value in anchors.items()}
    metrics = {key: d._summaries(e, bands) for key, e in controls.items()}
    c.REQUIRE(
        all(
            scores["races"] == expected[key][band]["races"]
            and all(abs(scores[m] - expected[key][band][m]) <= 1e-12 for m in METRICS)
            for key, panel in metrics.items()
            if key in (V5, FIXED)
            for band, scores in panel.items()
        ),
        "DIRT_RESIDUAL_CAUSAL_COMPARATOR_CHANGED",
    )
    effects = {
        (panel, trees): _raw(models[panel][0], rows, models[panel][1], trees)
        for panel, trees in {(r["panel"], r["trees"]) for r in selected}
    }
    findings, predicted = [], {}
    for rule in selected:
        change = effects[rule["panel"], rule["trees"]]
        updated = s._compose(
            "joint", teacher_score + rule["strength"] * change, (), sizes
        )
        value = anchors[V5] + w * (updated - old_specialist)
        c.REQUIRE(
            np.isfinite(value).all()
            and value.min() >= -1e-12
            and value.max() <= 1 + 1e-12
            and (np.diff(value, axis=1) >= -1e-12).all()
            and np.allclose(
                np.add.reduceat(value, starts, axis=0), [1, 2, 3], atol=1e-10, rtol=0
            ),
            "DIRT_RESIDUAL_PROBABILITIES_INVALID",
        )
        ev = a._events(rows, value, labels)
        score = d._summaries(ev, bands)
        delta = {
            key: t.ctx._all_deltas(score, baseline) for key, baseline in metrics.items()
        }
        overall = max(
            delta[key]["all_dirt"][m] / metrics[key]["all_dirt"][m]
            for key, m in product((V5, FIXED), METRICS)
        )
        guarded = max(
            overall,
            *(delta[FIXED]["long"][m] / metrics[FIXED]["long"][m] for m in METRICS),
            delta[FIXED]["middle"]["top2_brier"]
            / metrics[FIXED]["middle"]["top2_brier"],
        )
        result = {
            **rule,
            "metrics": score,
            "delta": delta,
            "overall": overall,
            "guarded": guarded,
            "predictions_sha256": c._hash(value),
        }
        if not development:
            result["paired_day95"] = {
                key: {
                    band: d._paired(ev, control, mask, days)
                    for band, mask in bands.items()
                    if mask.any()
                }
                for key, control in controls.items()
            }
            if period == "morning":
                result["leave_one_day_out"] = cal._omit_a_day(ev, controls, days)
            predicted.update(
                {f"{rule['id']}_{key}": value[:, j] for j, key in enumerate(PRED)}
            )
        findings.append(result)
    if predicted:
        store.write_parquet(
            f"{period}/predictions.parquet", rows[c.KEYS].assign(**predicted)
        )
    answer = {
        "races": len(sizes),
        "days": len(set(days)),
        "anchors": metrics,
        "rules": findings,
    }
    store.write_json(f"{period}/results.json", answer)
    print("scored", period, len(sizes), "races", len(findings), "rules", flush=True)
    return answer


def run(output):
    store = ArtifactStore(output.resolve())
    refs = {}

    def read(path, key):
        refs[str(path)] = common.file_sha(path)
        return c._sealed(path, key)

    original = read(gates.ORIGINAL / "report.json", "report_sha")
    strict = read(gates.STRICT / "report.json", "report_sha")
    selection = read(gates.ORIGINAL / "selection.json", "selection_sha")
    detail = read(mix.release.EVIDENCE / "report.json", "report_sha")
    reference = read(cal.STUDY / "report.json", "report_sha")
    reference_selection = read(cal.STUDY / "selection.json", "selection_sha")
    old_23 = read(t.ctx.DIAGNOSTIC / "report.json", "report_sha")
    release = read(c.serving.distance_release_path(mix.release.ROOT), "release_sha")
    refs[str(Path(__file__))] = common.file_sha(Path(__file__))
    c.REQUIRE(
        refs[str(gates.ORIGINAL / "selection.json")]
        == original["outputs"]["selection.json"]
        and refs[str(cal.STUDY / "selection.json")]
        == reference["outputs"]["selection.json"]
        and release["dirt_weights"] == [0.25, 0.5, 0.5]
        and strict["fit"]["days_between"] >= 8,
        "DIRT_RESIDUAL_FROZEN_STUDY_CHANGED",
    )
    cohort_id = selection["rules"][0]["id"]
    grid = _cases()
    registration = common.seal(
        {
            "candidates": grid,
            "panels": PANELS,
            "current_jra_odds": False,
            "fresh_future_holdout": False,
            "hypothesis": "Train only a shallow additive rank residual on the preceding year that the old specialist has never seen. Keep the original trees, stage temperatures and v5 distance weights frozen.",
            "training_cutoff": "Year Y−1 only, with at least eight calendar days to the first evaluation. Historical original publish times are reconstructed.",
            "selection": "2024 only, worst proper loss change against v5 and previous strict 12.5% with optional long and middle safeguards. Also retain one guarded rule per residual panel.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    root = mix.release.EVIDENCE
    published = "2026/models/all_dirt/existing/joint/inputs.json"
    design = common.read(_model(root, detail["output_pins"], published, refs))
    rows, raw, form, base = t._data(refs, design, release)
    years = rows.race_date.str[:4].astype(int)
    fitted = {}

    def compare_year(year, rules, *, development=False):
        target = rows.loc[years.eq(year)]
        if development:
            _, field, anchors, expected = cal._read_cohort(
                "2024", target, reference, reference_selection, refs
            )
            stage_base = mix._aligned(field, base["2024"])
            revised_path = _model(
                gates.ORIGINAL, original["outputs"], "2024/model.txt", refs
            )
            revised_spec = common.read(
                _model(gates.ORIGINAL, original["outputs"], "2024/inputs.json", refs)
            )
            sizes = d.refine.prev._fast_layout(field)[0]
            revised = t._marginals(
                lgb.Booster(model_file=str(revised_path)), field, revised_spec, sizes
            )
            w = np.repeat(np.where(d._fields(field, sizes)["short"], 0.25, 0.5), sizes)[
                :, None
            ]
            full = stage_base + w * (revised - stage_base)
            fixed = anchors[V5] + 0.125 * (full - anchors[V5])
            scores = _model(
                gates.ORIGINAL, original["outputs"], "2024/results.json", refs
            )
            record = next(
                r
                for r in common.read(scores)["rules"]
                if r["replacement_share"] == 0.125
            )
            c.REQUIRE(
                c._hash(fixed) == record["prediction_sha256"],
                "DIRT_RESIDUAL_REVISED_2024_CHANGED",
            )
            batch = (
                "2024",
                field,
                {**anchors, FIXED: fixed},
                {**expected, FIXED: record["metrics"]},
            )
        else:
            prediction_source, dir_ = (
                (strict, gates.STRICT) if year == 2026 else (original, gates.ORIGINAL)
            )
            batch = gates._cohort(
                str(year),
                target,
                reference,
                reference_selection,
                prediction_source,
                dir_,
                cohort_id,
                refs,
            )
        if year == 2023:
            earlier, _ = t.ctx._older(
                refs, read(t.ctx.PRIOR / "report.json", "report_sha")
            )
            values = mix._aligned(
                batch[1],
                earlier[1][c.KEYS].assign(**dict(zip(PRED, earlier[2].T, strict=True))),
            )
        else:
            values = mix._aligned(batch[1], base[str(year)])
        teacher, spec, last_day = _teacher(year, original, old_23, detail, refs)
        models, info = _fit(
            rows, year, target.race_date.min(), rules, teacher, spec, last_day, store
        )
        fitted[str(year)] = info
        return _compare(
            batch, values, teacher, spec, models, rules, store, development=development
        ), (teacher, spec, models)

    board, _ = compare_year(2024, grid, development=True)
    chosen = {}
    for family, goal in (
        ("overall", "overall"),
        ("guarded", "guarded"),
        *((p, "guarded") for p in PANELS),
    ):
        candidates = [
            r
            for r in board["rules"]
            if family in ("overall", "guarded") or r["panel"] == family
        ]
        chosen[family] = min(
            candidates, key=lambda r: (r[goal], r["trees"], r["strength"], r["id"])
        )["id"]
    fixed = [r for r in grid if r["id"] in chosen.values()]
    store.write_json(
        "selection.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "rules": fixed,
                "picks": chosen,
                "development_sha": common.file_sha(store.root / "2024/results.json"),
            },
            "selection_sha",
        ),
    )
    evidence = {}
    evidence["2025"], _ = compare_year(2025, fixed)
    evidence["2026"], (teacher, spec, models) = compare_year(2026, fixed)
    evidence["2023"], _ = compare_year(2023, fixed)
    morning = t._morning(form, raw, detail, refs)
    batch = gates._cohort(
        "morning",
        morning,
        reference,
        reference_selection,
        strict,
        gates.STRICT,
        cohort_id,
        refs,
    )
    file = "morning/predictions.parquet"
    source = mix._read(root / file, detail["output_pins"][file], refs)
    values = mix._aligned(
        batch[1], source.rename(columns={f"production_{k}": k for k in PRED})
    )
    evidence["morning"] = _compare(
        batch, values, teacher, spec, models, fixed, store, development=False
    )
    passes = gates._passes(evidence)
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "picks": chosen,
                "development_count": len(grid),
                "unique_development_predictions": len(
                    {r["predictions_sha256"] for r in board["rules"]}
                ),
                "tests": len(fixed),
                "fits": fitted,
                "evidence": evidence,
                "passes": passes,
                "all_four_passes": {
                    key: [
                        r["id"]
                        for r in fixed
                        if all(r["id"] in part[key] for part in passes.values())
                    ]
                    for key in (V5, FIXED)
                },
                "fresh_future_holdout": False,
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
    print(run(parser.parse_args().output))
