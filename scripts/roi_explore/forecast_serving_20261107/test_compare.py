import datetime as dt
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from . import compare as subject
from horseracing_eval.dataset import EvalRace, ScoringLabel
from horseracing_eval.predictor import HorseEntry, RaceContext
from horseracing_training.target_encoding import TargetEncoder


def fake_model():
    return SimpleNamespace(
        feature_cols=["jockey_id", "weight", "going"], categorical_cols=["going"],
        categorical_vocab={"going": ["良"]},
        encoders={"jockey_id": TargetEncoder("jockey_id", .2, {"known-a": .4, "known-b": .3}, 10.)},
        raw_predict=lambda frame: np.exp(frame.jockey_id.to_numpy(float)),
        calibrator=SimpleNamespace(transform=lambda values: values/4),
    )


def test_known_unknown_null_raw_to_encoded_routes_are_exact_without_inverting_ids():
    member = SimpleNamespace(id="fake-member", model=fake_model())
    models = {"candidate": SimpleNamespace(bundle=SimpleNamespace(members=[member]))}
    report = subject.adapter_parity(models)
    assert set(report) == {"fake-member/preweight", "fake-member/full"}
    assert all(value["max_abs_difference"] == 0 for value in report.values())


def test_encoded_adapter_never_calls_target_encoder():
    model = fake_model()
    rows = subject.synthetic_rows(model)
    rows["jockey_id"] = [.4, .2, .2, .3]
    model.encoders = {"jockey_id": SimpleNamespace(transform=lambda values: (_ for _ in ()).throw(AssertionError("must not reencode")))}
    result = subject.encoded_base(model, rows)
    assert result.shape == (4, 3)
    np.testing.assert_allclose(result.sum(axis=0), [1, 2, 3], rtol=0, atol=1e-8)


def test_encoded_adapter_rejects_duplicate_horses_and_nonfinite_values():
    model = fake_model()
    rows = subject.synthetic_rows(model)
    rows["jockey_id"] = [.4, .2, .2, .3]
    bad = rows.copy()
    bad.loc[0, "horse_id"] = bad.loc[1, "horse_id"]
    with pytest.raises(ValueError):
        subject.encoded_base(model, bad)
    rows.loc[0, "jockey_id"] = np.inf
    with pytest.raises(ValueError):
        subject.encoded_base(model, rows)


def fixtures():
    records, predictions = [], []
    for index, day in enumerate((dt.date(2026, 8, 29), dt.date(2026, 8, 30))):
        race_id = f"20260829010{index+1}"
        ids = ("a", "b", "c", "d")
        winner = ids[index]
        labels = tuple(ScoringLabel(horse_id, int(horse_id == winner), int(horse_id in ("a", "b")), int(horse_id != "d")) for horse_id in ids)
        context = RaceContext(race_id, day, tuple(HorseEntry(horse_id) for horse_id in ids))
        records.append(subject.recent.RecentRace(EvalRace(context, labels, 4), ids))
        for regime in subject.REGIMES:
            for arm, win in [("control", [.5, .3, .15, .05]), ("candidate", [.2, .6, .15, .05])]:
                heads = subject.common.heads_from_win(win)
                for j, horse_id in enumerate(ids):
                    predictions.append({"race_id": race_id, "race_date": day, "horse_id": horse_id,
                        "horse_number": j+1, "regime": regime, "arm": arm,
                        **{f"p_{head}": heads[j, k] for k, head in enumerate(subject.common.HEADS)}})
    return records, pd.DataFrame(predictions)


def test_complete_fields_score_each_arm_selection_and_report_every_day():
    records, predictions = fixtures()
    reports, ranking, days = subject.score_records(records, predictions.sample(frac=1, random_state=9))
    assert len(ranking) == 8
    assert len(days) == 8
    assert all(report["control"]["n_eligible_races"] == 2 for report in reports.values())
    assert reports["preweight"]["control"]["ranking_descriptive"]["top1_win"] == .5
    assert reports["preweight"]["candidate"]["ranking_descriptive"]["top1_win"] == .5
    assert set(ranking.loc[ranking.arm.eq("control"), "top1_horse_id"]) == {"a"}
    assert set(ranking.loc[ranking.arm.eq("candidate"), "top1_horse_id"]) == {"b"}
    assert "primary_paired_nll" not in reports["full"]


def test_partial_fields_fail_closed_instead_of_intersecting():
    records, predictions = fixtures()
    predictions = predictions.iloc[1:]
    with pytest.raises(ValueError, match="whole fields"):
        subject.score_records(records, predictions)


def test_score_cannot_read_outcomes_before_execution_seal(monkeypatch):
    monkeypatch.setattr(subject, "verify_protocol", lambda: {})
    monkeypatch.setattr(subject, "read_json", lambda path: {"status": "NOT_SEALED"})
    monkeypatch.setattr(subject, "load_pickle", lambda path: (_ for _ in ()).throw(AssertionError("read labels before seal")))
    with pytest.raises(ValueError, match="sealed"):
        subject.score()
