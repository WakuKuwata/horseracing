"""Test fixed whole-race gates for the previously trained dirt context models."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_novice_base_study as source

OUT = source.OUT.with_name("stable-dirt-novice-gate-20261203-v1")
GATES = ("all", "novice_field", "experienced_field", "young_field")
SHARES = (0.25, 0.50)
c, flat, scores = source.c, source.flat, source.scores
KEYS, HEADS = flat.KEYS, flat.HEADS


def _gates(rows):
    starters = rows.form_surface_starts.to_numpy(float, na_value=np.nan)
    young = rows.age.le(3).fillna(False)
    novice = np.nan_to_num(starters, nan=0) <= 2
    group = rows.race_id
    high_novice = pd.Series(novice, index=rows.index).groupby(
        group, sort=False
    ).transform("mean") >= (1 / 3)
    return rows[KEYS].assign(
        all=True,
        novice_field=high_novice,
        experienced_field=~high_novice,
        young_field=young.groupby(group, sort=False).transform("mean") >= 0.50,
    )


def _mix(predictions, gates, recipes):
    base = predictions["control"]
    result = {"control": base}
    for tag, (arm, gate, share) in recipes.items():
        parts = []
        for index, (control, changed) in enumerate(
            zip(base, predictions[arm], strict=True)
        ):
            if control is None:
                parts.append(None)
                continue
            pd.testing.assert_frame_equal(
                control[KEYS], changed[KEYS], check_dtype=False
            )
            enable = flat._join(control[KEYS], gates[index], [gate])[gate].to_numpy(
                bool
            )
            original, other = (
                control[HEADS].to_numpy(float),
                changed[HEADS].to_numpy(float),
            )
            p = original + share * enable[:, None] * (other - original)
            parts.append(control[KEYS].assign(**dict(zip(HEADS, p.T, strict=True))))
        result[tag] = tuple(parts)
    return result


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    pins = {str(Path(f).resolve()): c.file_sha(f) for f in (__file__, source.__file__)}
    read = flat.production._doc
    original = read(source.OUT / "report.json", "report_sha", pins)
    setup = read(source.OUT / "registration.json", "registration_sha", pins)
    choice = read(source.OUT / "selection.json", "selection_sha", pins)
    c.require(
        original["registration_sha"]
        == setup["registration_sha"]
        == choice["registration_sha"]
        and original["selection_sha"] == choice["selection_sha"]
        and original["same_day_odds_mutation_invariance"] is True,
        "DIRT_NOVICE_GATE_PARENT",
    )
    rows, morning, _, _, controls, _, _, _ = source._load(pins)
    dirt = rows.track_code.eq(2)
    gates = (_gates(rows.loc[dirt]), _gates(morning.loc[morning.track_code.eq(2)]))
    previous = choice["development"]["dirt"]
    candidates = [
        name
        for name in choice["finalists"]
        if any(previous[name]["vs_halfyear_foundation"]["pooled"]["delta"].values())
    ]
    recipes = {
        f"{arm}-{gate}-{share}": (arm, gate, share)
        for arm in candidates
        for gate in GATES
        for share in SHARES
    }
    archived = []
    for year in source.PERIODS:
        for fold in setup["folds"][year]:
            day = fold["anchor"]
            test = rows.loc[
                dirt & rows.race_date.ge(day) & rows.race_date.lt(fold["next_anchor"])
            ]
            model, spec = source.structure._lookup(pins, day)
            predictions = {"control": (flat._predict(model, test, spec), None)}
            for arm in candidates:
                paths = {
                    Path(k).name: flat._checked_file(source.OUT / k, v, pins)
                    for k, v in original["fits"][day][arm].items()
                }
                fit = lgb.Booster(model_file=str(paths["model.txt"]))
                predictions[arm] = (
                    flat._predict(fit, test, c.read(paths["model-inputs.json"])),
                    None,
                )
            archived.append(predictions)
    registration = c.seal(
        {
            "sources": pins,
            "parent": original["report_sha"],
            "recipes": recipes,
            "same_day_jra_odds_used": False,
            "selection": "all three improved on 2024–25 only",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    development = scores._summaries(
        scores._panels(controls, source.PERIODS),
        _mix(scores._combine(archived), gates, recipes),
    )
    final = [
        n
        for n in recipes
        if development["dirt"][n]["vs_halfyear_foundation"]["pooled"][
            "all_three_improved"
        ]
    ]
    selected = c.seal(
        {"registration_sha": registration["registration_sha"], "candidates": final},
        "selection_sha",
    )
    store.write_json("selection.json", selected)
    current = {}
    for name in ("control", *candidates):
        paths = [
            f"predictions/{name}-{role}.parquet" for role in ("archive", "morning")
        ]
        current[name] = tuple(
            flat.production._table(source.OUT / k, original["predictions_sha"][k], pins)
            for k in paths
        )
    tested = _mix(current, gates, recipes)
    confirmation = scores._summaries(
        scores._panels(controls, ("2026", "morning")), tested
    )
    good = [
        n
        for n in final
        if all(
            confirmation["dirt"][n]["vs_halfyear_foundation"][role][
                "all_three_improved"
            ]
            for role in ("2026", "morning")
        )
    ]
    hashes = {}
    for name in ("control", *good):
        for role, frame in zip(("archive", "morning"), tested[name], strict=True):
            path = store.write_parquet(f"predictions/{name}-{role}.parquet", frame)
            hashes[str(path.relative_to(store.root))] = c.file_sha(path)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": selected["selection_sha"],
                "development": development,
                "confirmation": confirmation,
                "qualified": good,
                "inputs": pins,
                "prediction_sha": hashes,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
