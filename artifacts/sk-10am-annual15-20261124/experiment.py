"""Train the annual 204 winner head to 15 seeds and compare against native 204."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval.metrics import ece_equal_mass
from horseracing_training.jrdb_feature_cycle179.model import design_matrix

OUT = Path(__file__).resolve().parent
ART = OUT.parent
sys.path.insert(0, str(ART.parent))
EARLY_CODE = ART / "sk-10am-annual-early-stop-20261124" / "experiment.py"
EARLY = runpy.run_path(str(EARLY_CODE))
E, O, W, BASE = (EARLY[key] for key in ("E", "O", "W", "BASE"))
REG = OUT / "registration.json"
YEAR, ROUNDS = 2026, 300
REUSED, NEW = (1, 2, 3), tuple(range(4, 16))
ARMS = ("current204", "frozen3", "annual3", "annual15")


def fit_path(seed):
    return OUT / "fits" / f"{seed:02d}"


def register():
    assert not REG.exists()
    early = EARLY["registration"]()
    assert EARLY["selected"]() == ROUNDS
    early_report = EARLY["OUT"] / "report.json"
    report = E.read(early_report)
    assert E.verified(report["registration"]) == EARLY["REG"]
    assert E.verified(report["selection"]) == EARLY["CHOICE"]
    assert report["selected_rounds"] == ROUNDS
    train = EARLY["read_rows"](early, 2010, YEAR - 1)
    held = EARLY["read_rows"](early, YEAR, YEAR)
    assert (len(train), train.race_id.nunique()) == (500364, 35733)
    assert (len(held), held.race_id.nunique()) == (25603, 1872)
    assert train.race_date.max() < held.race_date.min()
    assert not set(train.race_id).intersection(held.race_id)
    specs = early["evaluation_fits"][str(YEAR)]
    spec = EARLY["schema"](early, train)
    pinned = []
    for seed, item in zip(REUSED, specs, strict=True):
        fit = E.read(E.verified(item))
        assert fit["seed"] == seed and fit["test_year"] == YEAR
        assert fit["train_end"] == train.race_date.max()
        assert fit["train_rows"] == len(train) and fit["train_races"] == train.race_id.nunique()
        assert E.read(E.verified(fit["feature_spec"])) == spec
        pinned.append(item)
    names = spec["numeric"] + spec["categorical"]
    assert len(names) == len(set(names)) == 234
    E.write(OUT / "feature-spec.json", spec)
    E.write(REG, {
        "code": E.as_ref(Path(__file__).resolve()),
        "feature_spec": E.as_ref(OUT / "feature-spec.json"),
        "early_experiment": E.as_ref(EARLY_CODE),
        "early_report": E.as_ref(early_report),
        "early_predictions": report["predictions"],
        "walk_code": early["walk_code"],
        "pins": early["pins"],
        "numeric": spec["numeric"],
        "categorical": spec["categorical"],
        "train_years": [2010, 2025],
        "train_first": train.race_date.min(),
        "train_last": train.race_date.max(),
        "train_rows": len(train),
        "train_races": int(train.race_id.nunique()),
        "evaluation_year": YEAR,
        "evaluation_first": held.race_date.min(),
        "evaluation_last": held.race_date.max(),
        "evaluation_rows": len(held),
        "evaluation_races": int(held.race_id.nunique()),
        "reused_fits": pinned,
        "reused_seeds": list(REUSED),
        "new_seeds": list(NEW),
        "rounds": ROUNDS,
        "parameters": W["PARAMS"],
        "worker_limit": 2,
        "comparison": "Annual15 vs current204 15-seed under identical 2026 10am odds; same fixed old112, market correction, mix and calibration.",
        "shadow_entry_rule": "Year-2026 point NLL improvement and existing raw-quality tolerance; shadow only.",
        "automatic_production_adoption": False,
        "evaluation_dates_previously_seen": True,
    })
    W["emit"]("registration_frozen", sha=E.sha(REG), rows=len(train), races=35733)


def registration():
    plan = E.read(REG)
    for name in ("code", "feature_spec", "early_experiment", "early_report", "early_predictions", "walk_code"):
        E.verified(plan[name])
    assert E.verified(plan["code"]) == Path(__file__).resolve()
    assert plan["parameters"] == W["PARAMS"]
    assert (plan["rounds"], plan["new_seeds"]) == (ROUNDS, list(NEW))
    return plan


def data(plan):
    train = EARLY["read_rows"](plan, 2010, YEAR - 1)
    held = EARLY["read_rows"](plan, YEAR, YEAR)
    assert (len(train), len(held)) == (plan["train_rows"], plan["evaluation_rows"])
    assert train.race_date.max() == plan["train_last"] < held.race_date.min()
    assert not set(train.race_id).intersection(held.race_id)
    return train, held


def fit_group(seeds):
    plan = registration()
    train, held = data(plan)
    spec = E.read(E.verified(plan["feature_spec"]))
    x, xt = (design_matrix(rows, spec) for rows in (train, held))
    train_sizes, test_sizes = (O.sizes_from_ids(rows.race_id.to_numpy()) for rows in (train, held))
    names = spec["numeric"] + spec["categorical"]
    cat_cols = list(range(len(spec["numeric"]), len(names)))
    labels = train.won.to_numpy(float)
    objective = O.conditional_objective(train_sizes, labels)
    for seed in seeds:
        dest = fit_path(seed)
        if dest.exists():
            fit = E.read(dest / "fit.json")
            assert fit["registration_sha"] == E.sha(REG) and fit["seed"] == seed
            E.verified(fit["model"])
            E.verified(fit["prediction"])
            continue
        start = monotonic()
        W["emit"]("fit_start", seed=seed, races=len(train_sizes), rounds=ROUNDS)
        dataset = lgb.Dataset(x, label=labels, feature_name=names, categorical_feature=cat_cols)
        model = lgb.train({**plan["parameters"], "objective": objective, "seed": seed},
                          dataset, num_boost_round=ROUNDS)
        assert model.current_iteration() == ROUNDS
        raw = model.predict(xt, raw_score=True, num_threads=1)
        assert np.isfinite(raw).all()
        with TemporaryDirectory(dir=dest.parent, prefix=f".{seed}-") as buf:
            stage = Path(buf)
            model.save_model(str(stage / "model.txt"))
            replay = lgb.Booster(model_file=str(stage / "model.txt"))
            np.testing.assert_array_equal(raw, replay.predict(xt, raw_score=True, num_threads=1))
            held[E.FIELDS].assign(parent=O.probabilities(raw, test_sizes)).to_parquet(
                stage / "predictions.parquet", index=False,
            )
            E.write(stage / "fit.json", {
                "registration_sha": E.sha(REG),
                "train_start": plan["train_first"],
                "train_end": plan["train_last"],
                "train_races": len(train_sizes),
                "train_rows": len(train),
                "rounds": ROUNDS,
                "seed": seed,
                "test_year": YEAR,
                "feature_spec": plan["feature_spec"],
                "native_replay_equal": True,
                "seconds": monotonic() - start,
                **{key: {"path": str(dest / filename), "sha256": E.sha(stage / filename)}
                   for key, filename in (("model", "model.txt"), ("prediction", "predictions.parquet"))},
            })
            stage.rename(dest)
        W["emit"]("fit_done", seed=seed, seconds=monotonic() - start)


def fit():
    registration()
    (OUT / "fits").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(fit_group, (NEW[::2], NEW[1::2])))


def evaluation_members(plan, held):
    spec = E.read(E.verified(plan["feature_spec"]))
    x = design_matrix(held, spec)
    sizes = O.sizes_from_ids(held.race_id.to_numpy())
    refs = plan["reused_fits"] + [E.as_ref(fit_path(seed) / "fit.json") for seed in NEW]
    members, models = [], []
    for seed, item in enumerate(refs, start=1):
        meta = E.read(E.verified(item))
        assert meta["seed"] == seed and meta["test_year"] == YEAR
        assert meta["train_end"] == plan["train_last"] and meta["train_rows"] == plan["train_rows"]
        assert meta["train_races"] == plan["train_races"] and meta["native_replay_equal"]
        assert E.read(E.verified(meta["feature_spec"])) == spec
        if seed in NEW:
            assert meta["registration_sha"] == E.sha(REG)
        model = lgb.Booster(model_file=str(E.verified(meta["model"])))
        assert model.feature_name() == plan["numeric"] + plan["categorical"]
        assert model.current_iteration() == ROUNDS
        raw = model.predict(x, raw_score=True, num_threads=1)
        parent = O.probabilities(raw, sizes)
        saved = pd.read_parquet(E.verified(meta["prediction"]))
        assert saved[E.FIELDS].equals(held[E.FIELDS])
        np.testing.assert_array_equal(parent, saved.parent)
        members.append(parent)
        models.append(meta["model"])
    return np.stack(members), refs, models


def calibrations(frame):
    sort = frame.sort_values(["race_id", "odds", "horse_number"])
    ranks = (sort.groupby("race_id", sort=False).cumcount() + 1).reindex(frame.index)
    masks = {
        "morning_favourite": ranks.eq(1),
        "morning_rank_2_3": ranks.between(2, 3),
        "morning_rank_4_6": ranks.between(4, 6),
        "morning_rank_7_plus": ranks.ge(7),
        "current_ev_1.1_to_1.3": (frame.current204 * frame.odds).between(1.1, 1.3),
    }
    groups = {}
    for group, mask in masks.items():
        rows = frame.loc[mask]
        observed = float(rows.won.mean())
        groups[group] = {
            "horses": len(rows),
            "races": int(rows.race_id.nunique()),
            "observed_win_rate": observed,
            "by_arm": {
                name: {
                    "mean_win_probability": float(rows[name].mean()),
                    "mean_error": float(rows[name].mean()) - observed,
                    "ece": ece_equal_mass(rows[name], rows.won, bins=10)["ece"],
                } for name in ARMS
            },
        }
    return groups


def evaluate():
    plan = registration()
    assert not (OUT / "report.json").exists()
    held = EARLY["read_rows"](plan, 2024, YEAR)
    assert len(held) == 85515 and held.race_id.nunique() == 6249
    use, frame, sizes, bump, c112, current, _ = BASE["incumbent_inputs"](plan["pins"], held)[YEAR]
    frame = frame.reset_index(drop=True)
    test = held.loc[use].reset_index(drop=True)
    benchmark = pd.read_parquet(E.verified(plan["early_predictions"]))
    assert benchmark[E.FIELDS].equals(held[E.FIELDS])
    old = benchmark.loc[use].reset_index(drop=True)
    np.testing.assert_array_equal(current, old.current204)
    assert (len(test), len(sizes)) == (plan["evaluation_rows"], plan["evaluation_races"])
    frame["current204"], frame["frozen3"] = current, old.fixed_300
    members, receipts, models = evaluation_members(plan, test)
    for name, size in (("annual3", 3), ("annual15", 15)):
        parent = members[:size].mean(axis=0)
        raw = EARLY["combine"](parent, sizes, bump, c112)
        frame[name], _ = BASE["calibrate"](frame, raw)
    np.testing.assert_array_equal(frame.annual3, old.annual_300)
    comparisons = {}
    scores = {arm: frame[E.FIELDS].assign(p_raw=frame[arm]) for arm in ARMS}
    for name in ("annual15", "annual3", "frozen3"):
        comparisons[f"{name}_vs_current204"] = E.compare_pair(scores[name], scores["current204"])
    comparisons["annual15_vs_annual3"] = E.compare_pair(scores["annual15"], scores["annual3"])
    close = pd.read_parquet(E.verified(plan["pins"]["closing"]), columns=E.C.KEYS + ["odds", "won", "race_date"])
    close = close.rename(columns={"odds": "close", "won": "close_won", "race_date": "close_date"})
    with_close = frame.merge(close, on=E.C.KEYS, how="left", validate="one_to_one", sort=False)
    assert with_close[E.FIELDS].equals(frame[E.FIELDS]) and with_close.close.ge(1).all()
    assert with_close.won.equals(with_close.close_won) and with_close.race_date.equals(with_close.close_date)
    gross = (100 * with_close.won * with_close.close).round().astype(int)
    roi = W["matched_roi"](with_close, ARMS, gross)
    decision = comparisons["annual15_vs_current204"]
    shadow = bool(decision["delta_nll"] < -1e-12 and decision["raw_quality_pass"])
    output = OUT / "paired-predictions.parquet"
    assert not output.exists()
    frame.to_parquet(output, index=False)
    E.write(OUT / "report.json", {
        "status": "COMPLETED",
        "registration": E.as_ref(REG),
        "predictions": E.as_ref(output),
        "models": models,
        "fit_receipts": receipts,
        "new_fits": len(NEW),
        "reused_fits": len(REUSED),
        "current204_AA": True,
        "annual3_AA": True,
        "n_races": len(sizes),
        "n_rows": len(test),
        "start": test.race_date.min(),
        "end": test.race_date.max(),
        "comparisons": comparisons,
        "matched_roi_proxy": roi,
        "quality_by_group": calibrations(frame),
        "shadow_eligible": shadow,
        "production_changes": 0,
    })
    W["emit"]("complete", shadow_eligible=shadow, delta_nll=decision["delta_nll"])




def main():
    actions = {"register": register, "fit": fit, "evaluate": evaluate}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=tuple(actions))
    actions[parser.parse_args().action]()


if __name__ == "__main__":
    main()
