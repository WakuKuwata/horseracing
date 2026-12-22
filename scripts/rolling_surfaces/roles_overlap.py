"""Descriptive overlap of dirt win changes, before scoring or fitting another model.

x is the 10% winner blend minus the current raw probability. For each row,
y is either one existing adjustment or the candidate-minus-reference difference
at a named stage. sum_abs_ratio = sum(|y|)/sum(|x|), not a score improvement.
Labels are not used. All dates include complete fields of eight or more.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from .gap_fit_score import AR, DOC, K, c

OLD = AR / "four-check-v1/dirt"
REFIT = AR / "refit5-v1"
ORIGINS = [f"{y}-{m}-01" for y in (2024, 2025) for m in ("01", "07")]


def read(path, signature, columns):
    receipt = c.sealed(c.read(path.with_suffix(".json")), signature)
    assert receipt["sha"] == c.file_sha(path) and receipt["odds_invariant"]
    frame = pd.read_parquet(
        path,
        columns=K + columns,
        filters=[("race_date", ">=", "2024-01-01"), ("race_date", "<", "2026-01-01")],
    )
    assert not frame.duplicated(K).any()
    return frame.set_index(K).sort_index(), receipt


def forecasts():
    raw, _ = read(
        REFIT / "root/roots.parquet",
        "root_sha",
        [
            f"{tag}_{stage}_win"
            for tag in (
                "locked",
                "control",
                "conversion",
                "fixed",
                "control_conversion",
            )
            for stage in ("raw", "v7")
        ],
    )
    pre, forms = read(
        AR / "rolling-retention-v1/dirt/inputs.parquet",
        "input_sha",
        ["new_win", "field_size", "distance"],
    )
    joint, history = read(
        AR / "rolling-dirt-second-v1/replay/history.parquet",
        "history_sha",
        ["v30_win", "v32_win"],
    )
    branches = {
        tag: read(
            REFIT / f"dirt/{tag}.parquet",
            "pred_sha",
            ["v30_win", "v32_win", f"{tag}_final_win"],
        )[0]
        for tag in ("frozen", "full", "matched")
    }
    upper = {
        tag: read(REFIT / f"dirt/{tag}-upper.parquet", "upper_sha", ["new_win"])[
            0
        ].new_win
        for tag in ("podium", "full", "matched")
    }
    current = pd.concat(
        [
            read(
                OLD / f"{year}.parquet",
                "pred_sha",
                ["control_final_win", "control_raw_win", "locked_raw_win"],
            )[0]
            for year in (2024, 2025)
        ]
    )
    for other in [pre, joint, current, *branches.values(), *upper.values()]:
        pd.testing.assert_index_equal(raw.index, other.index)
    assert len(raw) == 44215
    np.testing.assert_array_equal(
        raw.groupby(level="race_id").control_raw_win.transform("size"), pre.field_size
    )
    np.testing.assert_allclose(
        raw[["control_raw_win", "locked_raw_win"]],
        current[["control_raw_win", "locked_raw_win"]],
        atol=1e-10,
        rtol=0,
    )
    x = raw.locked_raw_win - raw.control_raw_win
    # Existing specialist contribution is held fixed in replace_global().
    np.testing.assert_allclose(
        raw.locked_v7_win - raw.control_v7_win,
        x * np.where(pre.distance <= 1400, 0.75, 0.50),
        atol=1e-12,
        rtol=0,
    )
    existing = {
        "conversion": raw.control_conversion_raw_win - raw.control_raw_win,
        "distance": raw.control_conversion_v7_win - raw.control_conversion_raw_win,
        "draw_to_incident": pre.new_win - raw.control_conversion_v7_win,
        "history": joint.v30_win - pre.new_win,
        "podium": joint.v32_win - joint.v30_win,
        "all": current.control_final_win - raw.control_raw_win,
    }
    # The frozen correction branch uses the upper predictions of podium.
    frozen = {
        "conversion": raw.fixed_raw_win - raw.control_conversion_raw_win,
        "distance": raw.fixed_v7_win - raw.control_conversion_v7_win,
        "draw_to_incident": upper["podium"] - pre.new_win,
        "history": branches["frozen"].v30_win - joint.v30_win,
        "podium": branches["frozen"].v32_win - joint.v32_win,
        "final": branches["frozen"].frozen_final_win - current.control_final_win,
    }
    # Difference against the same rolling schedule fitted to the unchanged root.
    full, matched = branches["full"], branches["matched"]
    rolling = {
        "conversion": raw.conversion_raw_win - raw.control_conversion_raw_win,
        "distance": raw.conversion_v7_win - raw.control_conversion_v7_win,
        "draw_to_incident": upper["full"] - upper["matched"],
        "history": full.v30_win - matched.v30_win,
        "podium": full.v32_win - matched.v32_win,
        "final": full.full_final_win - matched.matched_final_win,
    }
    # The deployed recipe restores the incumbent for short fields after v32.
    active = pre.field_size.ge(8)
    for name, panel in branches.items():
        np.testing.assert_array_equal(
            panel.loc[~active, name + "_final_win"],
            current.loc[~active, "control_final_win"],
        )
    for branch in (frozen, rolling):
        np.testing.assert_allclose(
            branch["podium"][active], branch["final"][active], atol=1e-12, rtol=0
        )
    return (
        x,
        pre.field_size.ge(8),
        dict(
            incumbent_adjustment=existing,
            frozen_minus_control=frozen,
            full_minus_matched=rolling,
        ),
        forms,
        history,
    )


def shared_features(forms, history):
    records = []
    for stamp in ORIGINS:
        proof = c.sealed(c.read(OLD / f"{stamp}.json"), "stage_sha")
        assert proof["odds_invariant"] and proof["calibration"] < stamp
        path = OLD / f"{stamp}-locked_1.txt"
        assert c.file_sha(path) == proof["models"]["locked_1"]["sha"]
        tree = lgb.Booster(model_file=str(path))
        counts = dict(zip(tree.feature_name(), tree.feature_importance(), strict=True))
        rec = history["folds"][stamp]
        assert rec["last"] < stamp
        features = {
            "conversion": forms["features"],
            "history": rec["params"]["0_history"]["features"],
            "podium": rec["model"]["spec"]["features"],
        }
        for stage, names in features.items():
            common = sorted(counts.keys() & set(names))
            records.append(
                dict(
                    period=stamp,
                    comparison="exact_feature_names",
                    stage=stage,
                    head_cols=len(counts),
                    correction_cols=len(names),
                    common_cols=len(common),
                    splits_on_common=sum(counts[j] for j in common),
                    head_splits=sum(counts.values()),
                    common_names="|".join(common),
                )
            )
    return records


def main():
    x, active, branches, forms, history = forecasts()
    assert active.sum() == 44017 and x[active].ne(0).all()
    records = []
    for period in ["pooled", "2024", "2025"]:
        mask = (
            active
            if period == "pooled"
            else active & x.index.get_level_values("race_date").str.startswith(period)
        )
        a = x[mask]
        for label, changes in branches.items():
            for stage, delta in changes.items():
                b = delta[mask]
                assert np.isfinite(a).all() and np.isfinite(b).all()
                records.append(
                    dict(
                        period=period,
                        comparison=label,
                        stage=stage,
                        races=a.index.get_level_values("race_id").nunique(),
                        runners=len(a),
                        pearson=a.corr(b),
                        same_sign=(a * b > 0).mean(),
                        opposite_count=int((a * b < 0).sum()),
                        zero_count=int(b.eq(0).sum()),
                        mean_abs_x=a.abs().mean(),
                        mean_abs_y=b.abs().mean(),
                        sum_abs_ratio=b.abs().sum() / a.abs().sum(),
                        projection_ratio=a.dot(b) / a.dot(a),
                    )
                )
    records.extend(shared_features(forms, history))
    pd.DataFrame(records).to_csv(
        DOC / "roles-overlap.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
