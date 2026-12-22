"""Recover v20 day-sample scores from the completed, immutable fitted trees."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm as lgb
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_day_subsample as prior

c, flat, fitting, baseline = prior.c, prior.flat, prior.fitting, prior.baseline
KEYS, LABELS, HEADS = prior.KEYS, prior.LABELS, prior.HEADS
ARMS = (prior.CONTROL, prior.CANDIDATE)
BASE_COLUMNS = [*KEYS, *LABELS, *(f"{prior.CONTROL}_{head}" for head in HEADS)]
SAMPLES = ("training_day_sample_a", "training_day_sample_b")


def _read_models(root, configuration):
    files, models = {}, {}
    for stamp, fold in configuration["halfyear"].items():
        c.require(fold["window"]["anchor"] == stamp, "DIRT_DAY_RECOVERY_ANCHOR")
        models[stamp], files[stamp] = {}, {}
        for name in SAMPLES:
            models[stamp][name], files[stamp][name] = {}, {}
            for role in prior.parent.adopted.COMPONENTS:
                prefix = f"fits/{stamp}/{name}/{role}"
                model_file = f"{prefix}/stage-1.txt"
                spec_file = f"{prefix}/model-inputs.json"
                model = lgb.Booster(model_file=str(root / model_file))
                spec = c.read(root / spec_file)
                c.require(
                    model.feature_name() == spec["numeric"] + spec["categorical"]
                    and set(prior.parent.ODDS_PROBES).isdisjoint(model.feature_name())
                    and set(baseline.FEATURES.values()).issubset(model.feature_name())
                    and spec["reference_offset"] == 0.65 and model.num_trees() == 82,
                    "DIRT_DAY_RECOVERY_MODEL_CONTRACT",
                )
                models[stamp][name][role] = (model, spec)
                files[stamp][name].update({n: c.file_sha(root / n) for n in (model_file, spec_file)})
    return models, files


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    original = c.sealed(c.read(store.root / "registration.json"), "registration_sha")
    with TemporaryDirectory(prefix="recover-fixed-dirt-day-sample-") as directory:
        plan, _, held, ledger, tape, graph_plan, grade, _, _, controls, recorded_raw, corrected_witness, pins = prior._inputs(ArtifactStore(Path(directory).resolve()))
    c.require(plan == original, "DIRT_DAY_RECOVERY_ORIGINAL_REGISTRATION_CHANGED")
    models, previous_fits = _read_models(store.root, original)
    repair = c.seal(
        {
            "registration_sha": plan["registration_sha"], "unchanged_fitted_models": previous_fits,
            "recovery_source_sha": c.file_sha(__file__), "recovery_tree_fits": 0,
            "purpose": "Correct the exact incumbent parity columns to the frozen v20 predictor names. No model, coefficient, training date or scoring rule is changed.",
        }, "recovery_sha",
    )
    store.write_json("recovery-registration.json", repair)
    target = baseline.project(prior.peer._project_verified(held), ledger)
    parts = []
    for stamp, rule in plan["halfyear"].items():
        rows = fitting._rows_for_fold(target, rule["window"])
        forest = {prior.CONTROL: controls[stamp], **models[stamp]}
        forecast = prior._predict(rows, forest)
        pd.testing.assert_frame_equal(forecast, prior._predict(rows.assign(**prior.parent.ODDS_PROBES), forest), check_exact=True)
        parts.append(forecast)
    raw = flat._order(pd.concat(parts, ignore_index=True))
    pd.testing.assert_frame_equal(raw[BASE_COLUMNS], recorded_raw[BASE_COLUMNS], check_dtype=False, check_exact=True)
    pd.testing.assert_frame_equal(raw[[*KEYS, *LABELS]], tape[[*KEYS, *LABELS]], check_dtype=False, check_exact=True)
    with patch.object(baseline.signed_v19, "ARMS", ARMS):
        corrected, parity = baseline.signed_v19._correct(raw, tape, graph_plan, grade, pins)
    pd.testing.assert_frame_equal(corrected[BASE_COLUMNS], corrected_witness[BASE_COLUMNS], check_dtype=False, check_exact=True)
    files = {name: c.file_sha(store.write_parquet(name, frame)) for name, frame in (("raw.parquet", raw), ("corrected.parquet", corrected))}
    return store.write_json("report.json", c.seal({
        "registration_sha": plan["registration_sha"], "recovery_sha": repair["recovery_sha"],
        "tree_fits": 8, "recovery_tree_fits": 0, "fit_files": previous_fits,
        "raw": fitting.measure(raw, reference=prior.CONTROL, arms=ARMS),
        "corrected": fitting.measure(corrected, reference=prior.CONTROL, arms=ARMS),
        "stock_correction_a_a_max_abs": parity, "v20_raw_and_corrected_parity_bitwise": True,
        "same_day_quote_mutation_bitwise": True, "saved_morning_used": False,
        "production_changed": False, "files": files,
    }, "report_sha"))


if __name__ == "__main__":
    print(run(prior.OUT), flush=True)
