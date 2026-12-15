"""Evaluate the registered fits with race-relative, identifiable movement before clipping."""

import numpy as np
import pandas as pd

import experiment as E

PROTOCOL = E.OUT / "relative-evaluation-registration.json"
ARMS = ("current", "long", "short_market", "long_market")


def movement(delta, q10, sizes):
    q_close_prediction = E.O.probabilities(np.log(q10) + delta, sizes)
    return (np.log(q_close_prediction) - np.log(q10)).clip(-E.MOVE_LIMIT, E.MOVE_LIMIT)


def arm_frames(reg):
    baseline = pd.read_parquet(E.verified(reg["baseline"]))
    evaluation = pd.read_parquet(E.verified(reg["data"]["evaluation"]))
    assert baseline[E.FIELDS].equals(evaluation[E.FIELDS])
    short = E.short_parents(baseline, reg["baseline_registration_sha"])
    long = E.predictions("long_win", baseline, range(1, 16))
    moves = {
        arm: E.predictions(arm, baseline, E.MARKET_SEEDS).mean(axis=0)
        for arm in ARMS[-2:]
    }
    target_year = pd.to_datetime(baseline.race_date).dt.year
    for year, seeds in E.SEEDS.items():
        selected = target_year.eq(year).to_numpy()
        field = baseline.loc[selected, E.FIELDS].copy()
        sizes = E.O.sizes_from_ids(field.race_id.to_numpy())
        q10 = evaluation.q.to_numpy(float)[selected]
        np.testing.assert_allclose(np.add.reduceat(q10, np.r_[0, sizes.cumsum()[:-1]]), 1, atol=1e-12)
        current = baseline.loc[selected, "p_raw"].to_numpy(float)
        p_short = short[:seeds, selected].mean(axis=0)
        p_long = long[:seeds, selected].mean(axis=0)
        p112 = (current - E.CONDITIONAL_WEIGHT * p_short) / (1 - E.CONDITIONAL_WEIGHT)
        assert np.isfinite(p112).all() and ((p112 >= 0) & (p112 <= 1)).all()
        contribution = (1 - E.CONDITIONAL_WEIGHT) * p112
        np.testing.assert_allclose(
            contribution + E.CONDITIONAL_WEIGHT * E.O.probabilities(np.log(p_short), sizes),
            current, atol=1e-12, rtol=0,
        )
        field["current"] = current
        field["long"] = contribution + E.CONDITIONAL_WEIGHT * p_long
        for arm, parent in zip(ARMS[-2:], (p_short, p_long), strict=True):
            adjustment = movement(moves[arm][selected], q10, sizes)
            # A race-common logit shift must not change any clipped correction.
            np.testing.assert_allclose(
                adjustment, movement(moves[arm][selected] + 1.0, q10, sizes), atol=1e-12, rtol=0,
            )
            corrected = E.O.probabilities(np.log(parent) + E.CORRECTION_WEIGHT * adjustment, sizes)
            field[arm] = contribution + E.CONDITIONAL_WEIGHT * corrected
        yield str(year), field


def register():
    reg = E.registration()
    E.write(PROTOCOL, {
        "status": "REGISTERED_BEFORE_WINNER_METRIC_EVALUATION",
        "input_registration": E.as_ref(E.REGISTRATION),
        "scorer_file_sha": E.sha(__file__),
        "correction": "log(softmax(log(q_10am)+mean_seed_delta)/q_10am), clip, then scale",
        "coefficient": reg["correction_weight"],
        "clip": reg["market_log_change_cap"],
        "purpose": "Make clipping invariant to a common logit shift in each race",
    })


def evaluate():
    plan = E.read(PROTOCOL)
    assert E.verified(plan["input_registration"]) == E.REGISTRATION
    assert plan["scorer_file_sha"] == E.sha(__file__)
    reg = E.registration()
    parts = dict(arm_frames(reg))
    parts["pooled"] = pd.concat(parts.values(), ignore_index=True)
    predictions_path = E.OUT / "relative-paired-predictions.parquet"
    assert not predictions_path.exists()
    parts["pooled"].to_parquet(predictions_path, index=False)
    report = {}
    for period, frame in parts.items():
        scored = {arm: frame[E.FIELDS].assign(p_raw=frame[arm]) for arm in ARMS}
        report[period] = {
            f"{alternative}_vs_{baseline}": E.compare_pair(scored[alternative], scored[baseline])
            for alternative, baseline in (
                ("long", "current"), ("short_market", "current"),
                ("long_market", "current"), ("long_market", "long"),
            )
        }
    report_path = E.OUT / "relative-report.json"
    E.write(report_path, {
        "status": "COMPARED",
        "evaluation_registration_sha": E.sha(PROTOCOL),
        "closing_prices_used_at_inference": False,
        "prediction": E.as_ref(predictions_path),
        "training_races": {"short": 6747, "long": 31356},
        "new_fits": {"long_win": 15, "short_market": 3, "long_market": 3},
        "results": report,
    })
    E.emit("relative_evaluation_finished", path=str(report_path))


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["register"]:
        register()
    elif sys.argv[1:] == ["evaluate"]:
        evaluate()
    else:
        raise SystemExit("Expected register or evaluate")
