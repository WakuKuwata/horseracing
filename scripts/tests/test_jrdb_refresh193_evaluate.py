import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_refresh193 import evaluate as E


def fixture_frame(days=2, races_per_day=2, probabilities=(0.6, 0.3)):
    rows = []
    for day in range(days):
        date = pd.Timestamp("2026-09-01") + pd.Timedelta(days=day)
        for race in range(races_per_day):
            for horse, probability in enumerate(probabilities, 1):
                rows.append(
                    {
                        "race_id": f"{202600000000 + day * 100 + race:012d}",
                        "horse_id": f"{2020000000 + horse:010d}",
                        "horse_number": horse,
                        "race_date": date,
                        "won": int(horse == 1),
                        "finish_order": horse,
                        "result_status": "finished",
                        "odds": float(horse + 1),
                        "field_size": len(probabilities),
                        "p_raw": probability,
                    }
                )
    return pd.DataFrame(rows)


def test_mix_and_seed_mean_preserve_raw_mass():
    a = fixture_frame(probabilities=(0.6, 0.3))
    b = fixture_frame(probabilities=(0.8, 0.4))
    combined = E.mix(a, b)
    np.testing.assert_allclose(combined.groupby("race_id").p_raw.sum(), 1.05)
    np.testing.assert_allclose(E.ensemble([a, b], [1, 2]).p_raw, combined.p_raw)
    assert E.summary(combined)[0]["winner_nll"] == pytest.approx(-np.log(2 / 3))


def test_seed_label_or_field_mismatch_refused():
    a = fixture_frame()
    b = a.assign(seed=3)
    with pytest.raises(ValueError, match="SEED_IDENTITY"):
        E.ensemble([a, b], [1, 2])
    b = a.copy()
    b.loc[0, "odds"] += 1
    with pytest.raises(ValueError, match="BLEND_FIELDS"):
        E.mix(a, b)


def test_latest_is_point_only_not_failed_or_passed_inference():
    a = fixture_frame()
    a["race_date"] = a.race_date + pd.Timedelta(days=74)
    # Nov14/15; the newly allowed dates must remain within193, not oldNov8.
    out = E.compare(a, a, a, inferential=False)
    assert out["status"] == "INSUFFICIENT_STATISTICAL_POPULATION"
    assert out["improvement_supported"] is None
    assert out["noninferiority_pass"] is None
    assert out["familywise_improvement_ci"] is None


def test_broad_equal_predictions_noninferior_not_improved():
    a = fixture_frame(days=20, races_per_day=5)
    out = E.compare(a, a, a, inferential=True)
    assert out["noninferiority_pass"] is True
    assert out["improvement_supported"] is False
    assert out["ordinary_99_ci"]["ci_high"] == 0
    assert out["familywise_improvement_ci"]["confidence"] == 0.9975
    assert out["familywise_improvement_ci"]["family_hypotheses"] == 4


def test_raw_secondary_gate_cannot_be_rescued_by_primary_improvement():
    candidate = fixture_frame(days=20, races_per_day=5, probabilities=(0.6, 0.4))
    control = fixture_frame(days=20, races_per_day=5, probabilities=(0.55, 0.45))
    secondary = fixture_frame(days=20, races_per_day=5, probabilities=(0.99, 0.01))
    out = E.compare(candidate, control, secondary, inferential=True)
    assert out["delta_nll"] < 0
    assert out["raw_quality"]["secondary_reference"]["pass"] is False
    assert out["improvement_supported"] is False
    assert out["noninferiority_pass"] is False


def test_direct_frozen_reference_diagnostic_does_not_run_hypothesis():
    a = fixture_frame(days=20, races_per_day=5)
    out = E.compare(a, a, a, inferential=True, primary=False)
    assert out["status"] == "POINT_ONLY" and out["improvement_supported"] is None


def test_nonfinished_loser_remains_valid_but_cannot_be_winner():
    a = fixture_frame()
    a.loc[1, "result_status"] = "stopped"
    a.loc[1, "finish_order"] = np.nan
    assert len(E.fields(a)) == len(a)
    a.loc[1, "won"] = 1
    a.loc[0, "won"] = 0
    with pytest.raises(ValueError, match="STATUS_RANK_LABEL"):
        E.fields(a)


def test_finished_rank_and_winner_label_must_agree():
    a = fixture_frame()
    a.loc[0, "finish_order"] = 2
    with pytest.raises(ValueError, match="STATUS_RANK_LABEL"):
        E.fields(a)


def test_nullable_finished_rank_cannot_pass_skipna_all():
    a = fixture_frame()
    a["finish_order"] = a.finish_order.astype("Int64")
    a.loc[1, "finish_order"] = pd.NA
    with pytest.raises(ValueError, match="STATUS_RANK_LABEL"):
        E.fields(a)


@pytest.mark.parametrize(
    "kind", ["duplicate", "missing_horse", "two_winners", "future", "nonfinite"]
)
def test_incomplete_or_invalid_field_rejected(kind):
    a = fixture_frame()
    if kind == "duplicate":
        a = pd.concat([a, a.iloc[:1]], ignore_index=True)
    elif kind == "missing_horse":
        a = a.iloc[1:]
    elif kind == "two_winners":
        a.loc[1, "won"] = 1
    elif kind == "future":
        a["race_date"] = "2026-11-16"
    else:
        a.loc[0, "p_raw"] = np.nan
    with pytest.raises(ValueError):
        E.fields(a)
