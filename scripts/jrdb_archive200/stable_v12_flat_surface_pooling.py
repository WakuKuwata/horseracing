"""Compare exact sharing, specialization and partial pooling across flat surfaces."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_cross_surface_feature_transfer as previous
from . import stable_v12_v4_balanced_objective as panels
from . import stable_v12_v4_joint_scores as scores
from . import stable_v7_feature_residual as residual

p, c, base = panels.p, panels.c, panels.source
KEYS, HEADS, METRICS = p.KEYS, p.HEADS, p.METRICS
SURFACES = tuple(p.SURFACES)
RELEASE_FEATURES = {
    "foundation": (
        "idm",
        "form_time_gap_km_mean3",
        "form_finish_frac_mean3",
        "last5_finish_trend",
        "last5_finish_sd",
        "form_surface_starts",
        "course_surface_finish",
        "band_surface_finish",
        "previous_days_ago",
        "age",
        "carried_weight",
    ),
    "route": (
        "idm",
        "form_last_same_surface",
        "form_last_distance_gap",
        "form_surface_starts",
        "course_surface_count",
        "course_surface_finish",
        "band_surface_finish",
        "band_surface_top3",
        "form_last3f_frac_mean3",
        "form_time_gap_km_mean3",
        "form_finish_frac_mean3",
    ),
}
BASE_COLUMNS = tuple(dict.fromkeys(x for grp in RELEASE_FEATURES.values() for x in grp))
MODELS = ("shared", "separate", "surface_partial", "surface_and_trip_partial")
SCALES = {"surface_partial": 0.70, "surface_and_trip_partial": 0.55}
CUTOFF = "2024-07-01"


def _sources(pins):
    archive_path = p.forecast.dirt.t.HISTORY
    registered = p.forecast.c.REPLAY
    info = base.audit._sealed(registered, "morning_sha", pins)
    saved_path = registered.with_name("morning-features.parquet")
    req = info["files"][saved_path.name]["sha256"]
    c.require(
        c.file_sha(archive_path) == pins[str(archive_path)]
        and c.file_sha(saved_path) == req
        and info["odd_prices_at_target_used"] is False,
        "FLAT_POOL_SOURCE_BYTES",
    )
    pins[str(saved_path)] = req
    columns = [*KEYS, "track_code", "distance", *BASE_COLUMNS]
    return (
        pd.read_parquet(
            archive_path, columns=columns, filters=[("race_date", ">=", "2024-01-01")]
        ),
        pd.read_parquet(saved_path, columns=columns),
    )


def _combined(panels, period):
    return p.Panel(
        pd.concat([panels[s][period].rows for s in SURFACES], ignore_index=True)
    )


def _features(panel, source):
    rows = panel.rows[KEYS].merge(source, on=KEYS, validate="one_to_one", how="left")
    np.testing.assert_array_equal(
        rows[KEYS].to_numpy(object), panel.rows[KEYS].to_numpy(object)
    )
    c.require(
        rows.track_code.isin(p.SURFACES.values()).all() and rows.distance.gt(0).all(),
        "FLAT_POOL_NATIVE_CARD",
    )
    track = rows.track_code.to_numpy(int)
    trip = np.digitize(rows.distance.to_numpy(float), [1401, 2001])
    for value in (track, trip):
        np.testing.assert_array_equal(value, value[panel.starts][panel.races])
    x = {
        name: previous.centered(
            panel, rows[list(cols)].to_numpy(float, na_value=np.nan)
        )
        for name, cols in RELEASE_FEATURES.items()
    }
    return x, track, trip


def _model_matrix(x, track, trip, model, surface_share):
    if model == "shared":
        return x
    by_surface = [x * (track == code)[:, None] for code in p.SURFACES.values()]
    if model == "separate":
        return np.column_stack(
            [
                value / np.sqrt(surface_share[code])
                for value, code in zip(by_surface, p.SURFACES.values(), strict=True)
            ]
        )
    blocks = [x, *(value * SCALES[model] for value in by_surface)]
    if model == "surface_and_trip_partial":
        blocks.extend(
            x * ((track == code) & (trip == distance))[:, None] * 0.30
            for code, distance in product(p.SURFACES.values(), range(3))
        )
    return np.column_stack(blocks)


def _cut(panel, keep):
    return scores._subset(panel, np.asarray(keep, bool))


def _forecast(panel, structure, rules, fit, shares):
    data, surface, trip = structure
    evaluated = {}
    for key, trial in rules.items():
        recipe = tuple(trial[k] for k in ("family", "model", "penalty"))
        if recipe not in evaluated:
            matrix = _model_matrix(data[recipe[0]], surface, trip, recipe[1], shares)
            evaluated[recipe] = panel._balanced(matrix @ fit[recipe]) - panel.p
        values = panel.p + trial["share"] * evaluated[recipe]
        panel.check(values)
        yield key, values


@threadpool_limits.wrap(limits=1)
def run(output):
    pins = {
        str(Path(src)): c.file_sha(Path(src))
        for src in (__file__, panels.__file__, previous.__file__, residual.__file__)
    }
    flat, _, filled, added, matched = panels._data(pins)
    archive, saved_source = _sources(pins)
    store = ArtifactStore(output.resolve())
    rules = {
        c.digest(rule): rule
        for rule in (
            dict(family=family, model=model, penalty=penalty, share=share)
            for family, model, penalty, share in product(
                RELEASE_FEATURES, MODELS, (0.06, 0.24), (0.20, 0.45)
            )
        )
    }
    reg = c.seal(
        {
            "v12_release_sha": flat["release_sha"],
            "fit_before": CUTOFF,
            "select_from": CUTOFF,
            "source_sha": pins,
            "same_day_odds_used": False,
            "rules": rules,
            "feature_groups": RELEASE_FEATURES,
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    complete = _combined(filled, "2024")
    learn = _cut(complete, complete.days < CUTOFF)
    learn_x, learn_surface, learn_trip = _features(learn, archive)
    ratios = {
        code: float(np.mean(learn_surface == code)) for code in p.SURFACES.values()
    }
    fit = {
        (family, model, penalty): residual._fit(
            learn,
            _model_matrix(learn_x[family], learn_surface, learn_trip, model, ratios),
            penalty,
        )
        for family, model, penalty in product(RELEASE_FEATURES, MODELS, (0.06, 0.24))
    }
    results = {}
    for surface in SURFACES:
        y = filled[surface]["2024"]
        dev = _cut(y, y.days >= CUTOFF)
        dev_struct = _features(dev, archive)
        board = {
            k: scores._score(dev, values, np.ones(len(dev.sizes), bool))
            for k, values in _forecast(dev, dev_struct, rules, fit, ratios)
        }
        prepared = {
            min(
                (
                    key
                    for key, val in rules.items()
                    if val["family"] == family and val["model"] == model
                ),
                key=lambda key: (board[key]["worst_relative"], key),
            )
            for family, model in product(RELEASE_FEATURES, MODELS)
        }
        frozen = {k: rules[k] for k in sorted(prepared)}
        choice = c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "fixed": frozen,
                "scores": board,
                "fitting_surface_share": {str(k): v for k, v in ratios.items()},
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", choice)
        history, morning_vectors = {}, []
        for span in ("2025", "2026", "morning"):
            panel = filled[surface][span]
            raw_source = saved_source if span == "morning" else archive
            shape = _features(panel, raw_source)
            subgroups = {span: np.ones(len(panel.sizes), bool)}
            if span == "morning":
                e = added[surface]
                subgroups.update({"morning_original": ~e, "morning_additional": e})
            else:
                race = panel.rows.race_id.iloc[panel.starts]
                got = race.isin(matched[surface, span]).to_numpy(bool)
                assert int(got.sum()) == len(matched[surface, span])
                subgroups[f"{span}_matched"] = got
            for key, values in _forecast(panel, shape, frozen, fit, ratios):
                for name, mask in subgroups.items():
                    history.setdefault(name, {})[key] = scores._score(
                        panel, values, mask, detail=True
                    )
                if span == "morning":
                    item = panel.rows[KEYS].assign(candidate=key)
                    columns = {
                        f"{name}_{head}": v[:, i]
                        for name, v in (("base", panel.p), ("candidate", values))
                        for i, head in enumerate(HEADS)
                    }
                    morning_vectors.append(item.assign(**columns))
        chosen = [
            k
            for k in frozen
            if all(
                s[k]["delta"] and max(s[k]["delta"].values()) < 0
                for s in history.values()
            )
        ]
        out = store.write_parquet(
            f"{surface}-morning-vectors.parquet",
            pd.concat(morning_vectors, ignore_index=True),
        )
        results[surface] = {
            "screened": len(rules),
            "fixed": frozen,
            "holdouts": history,
            "selection_sha": choice["selection_sha"],
            "passes_three": chosen,
            "morning_prediction_sha": c.file_sha(out),
        }
        print(surface, len(rules), len(frozen), chosen, flush=True)
    print(
        store.write_json(
            "report.json",
            c.seal(
                {
                    "v12_release_sha": flat["release_sha"],
                    "registration_sha": reg["registration_sha"],
                    "same_day_odds_used": False,
                    "results": results,
                    "source_sha": pins,
                    "limits": [
                        "Historical features are reconstructed.",
                        "The compared nested blocks share fitted effects; saved dates are reused.",
                    ],
                },
                "report_sha",
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
