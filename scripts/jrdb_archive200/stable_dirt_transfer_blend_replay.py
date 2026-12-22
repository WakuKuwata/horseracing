"""Validate fixed blends of the dirt context fits with the adopted foundation."""

from pathlib import Path

import lightgbm as lgb
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_base_transfer_study as study

OUT = study.OUT.with_name("stable-dirt-transfer-blends-20261203-v1")
SHARES = (0.125, 0.25, 0.5)


def _blends(frames, recipes):
    baseline = frames["control"]
    result = {"control": baseline}
    for tag, (name, fraction) in recipes.items():
        shifted = []
        for control, candidate in zip(baseline, frames[name], strict=True):
            if control is None:
                shifted.append(None)
                continue
            pd.testing.assert_frame_equal(
                control[study.KEYS], candidate[study.KEYS], check_dtype=False
            )
            weights = (1 - fraction) * control[study.HEADS].to_numpy(
                float
            ) + fraction * candidate[study.HEADS].to_numpy(float)
            shifted.append(
                control[study.KEYS].assign(
                    **dict(zip(study.HEADS, weights.T, strict=True))
                )
            )
        result[tag] = tuple(shifted)
    return result


@threadpool_limits.wrap(limits=1)
def run():
    c, flat = study.c, study.flat
    store = ArtifactStore(OUT)
    pins = {str(Path(f).resolve()): c.file_sha(f) for f in (__file__, study.__file__)}
    read = flat.production._doc
    parent = read(study.OUT / "report.json", "report_sha", pins)
    reg = read(study.OUT / "registration.json", "registration_sha", pins)
    chosen = read(study.OUT / "selection.json", "selection_sha", pins)
    c.require(
        parent["registration_sha"]
        == reg["registration_sha"]
        == chosen["registration_sha"]
        and parent["selection_sha"] == chosen["selection_sha"]
        and reg["same_day_jra_odds_used"] is False,
        "DIRT_TRANSFER_BLEND_LINEAGE",
    )
    recipes = {
        f"{arm}-{share}": (arm, share) for arm in chosen["selected"] for share in SHARES
    }
    rows, _, _, _, controls, _, _, _ = study._load(pins)
    dirt = {"dirt": controls["dirt"]}
    all_dev = []
    for year in ("2024", "2025"):
        for split in reg["anchors"][year]:
            day = split["anchor"]
            test = rows.loc[
                rows.race_date.ge(day)
                & rows.race_date.lt(split["next_anchor"])
                & rows.track_code.eq(2)
            ]
            model, spec = study.earlier._lookup(pins, day)
            predictions = {"control": (flat._predict(model, test, spec), None)}
            for name in chosen["selected"]:
                paths = {
                    Path(k).name: flat._checked_file(study.OUT / k, v, pins)
                    for k, v in parent["fits"][day][name].items()
                }
                spec = c.read(paths["model-inputs.json"])
                estimator = lgb.Booster(model_file=str(paths["model.txt"]))
                predictions[name] = flat._predict(estimator, test, spec), None
            all_dev.append(predictions)
    registration = c.seal(
        {
            "inputs": pins,
            "recipes": recipes,
            "parent": parent["report_sha"],
            "same_day_jra_odds_used": False,
            "selection_periods": ["2024", "2025"],
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    method = study.scores
    dev = method._summaries(
        method._panels(dirt, ("2024", "2025")),
        _blends(method._combine(all_dev), recipes),
    )
    prior = [
        name
        for name in recipes
        if dev["dirt"][name]["vs_halfyear_foundation"]["pooled"]["all_three_improved"]
    ]
    pinned = c.seal(
        {"registration_sha": registration["registration_sha"], "shortlist": prior},
        "selection_sha",
    )
    store.write_json("selection.json", pinned)
    futures = {}
    for name in ("control", *chosen["selected"]):
        paths = [
            f"predictions/{name}-{part}.parquet" for part in ("archive", "morning")
        ]
        futures[name] = tuple(
            flat.production._table(
                study.OUT / path, parent["prediction_sha"][path], pins
            )
            for path in paths
        )
    observed = _blends(futures, recipes)
    trial = method._summaries(method._panels(dirt, ("2026", "morning")), observed)
    passed = [
        name
        for name in prior
        if all(
            trial["dirt"][name]["vs_halfyear_foundation"][role]["all_three_improved"]
            for role in ("2026", "morning")
        )
    ]
    projected = {}
    for name, roles in observed.items():
        for role, frame in zip(("archive", "morning"), roles, strict=True):
            file = store.write_parquet(f"predictions/{name}-{role}.parquet", frame)
            projected[str(file.relative_to(store.root))] = c.file_sha(file)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": pinned["selection_sha"],
                "inputs": pins,
                "dev": dev,
                "confirmation": trial,
                "qualified": passed,
                "prediction_sha": projected,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
