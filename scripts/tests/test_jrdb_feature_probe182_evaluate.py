"""Synthetic 182 field/calibration/gate checks; no actual fits or HTTP/DB."""

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_feature_probe182 import evaluate as E


def example(races=100, probabilities=(0.5, 0.2)):
    return pd.DataFrame(
        [
            dict(
                race_id=f"2021{r:08}",
                horse_id=f"202000000{number}",
                horse_number=number,
                race_date=pd.Timestamp("2021-01-01") + pd.Timedelta(days=r // 4),
                won=int(number == 1),
                finish_order=number,
                result_status="finished",
                odds=3.0,
                field_size=2,
                p_raw=p,
            )
            for r in range(races)
            for number, p in enumerate(probabilities, start=1)
        ]
    )


def test_nll_normalizes_only_the_race_and_raw_quality_cannot_hide_behind_it():
    baseline = example(probabilities=(0.5, 0.5))
    scaled = example(probabilities=(0.9, 0.9))
    result = E.compare(scaled, baseline, bootstrap=True, replicates=51)
    assert result["delta_nll"] == pytest.approx(0, abs=1e-15)
    assert result["candidate"]["logloss"] > result["control"]["logloss"]
    assert result["candidate"]["mean_sum_p"] == pytest.approx(1.8)
    assert not result["raw_quality_pass"] and not result["improvement_supported"]


def test_improving_winner_probability_has_negative_delta_and_day_ci():
    result = E.compare(
        example(probabilities=(0.55, 0.2)), example(), bootstrap=True, replicates=51
    )
    expected = -np.log(0.55 / 0.75) + np.log(0.5 / 0.7)
    assert result["delta_nll"] == pytest.approx(expected)
    assert result["ci_low"] == pytest.approx(expected)
    assert result["ci_high"] == pytest.approx(expected)
    assert result["confidence"] == 0.99 and result["improvement_supported"]


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "label", "price", "nonfinite", "date"]
)
def test_no_intersection_or_field_trimming_can_create_a_pass(mutation):
    baseline = example()
    candidate = baseline.copy()
    if mutation == "missing":
        candidate = candidate.iloc[1:]
    elif mutation == "duplicate":
        candidate = pd.concat([candidate, candidate.iloc[:1]], ignore_index=True)
    elif mutation == "label":
        candidate.loc[:1, "won"] = [0, 1]
    elif mutation == "price":
        candidate.loc[0, "odds"] = 4
    elif mutation == "date":
        candidate.loc[:1, "race_date"] += pd.Timedelta(days=1)
    else:
        candidate.loc[0, "p_raw"] = np.nan
    with pytest.raises(ValueError):
        E.compare(candidate, baseline)


def test_seed_mean_requires_the_same_field_and_identity():
    a, b = example().assign(seed=1), example(probabilities=(0.6, 0.3)).assign(seed=2)
    got = E.ensemble([a, b], [1, 2])
    assert np.allclose(got.p_raw, (a.p_raw + b.p_raw) / 2)
    with pytest.raises(ValueError, match="SEED_IDENTITY"):
        E.ensemble([a, b], [2, 1])
    with pytest.raises(ValueError):
        E.ensemble([a, b.iloc[2:]], [1, 2])


def phases():
    def outcome():
        return {
            "raw_quality_pass": True,
            "sufficient_population": True,
            "improvement_supported": True,
            "noninferiority_pass": True,
            "diagnostic_95": {"noninferiority_pass": True},
        }

    historical = {
        "arms": {
            "C112": {
                "by_year": {str(y): outcome() for y in range(2019, 2026)},
                "pooled": outcome(),
                "pooled_2021_2025": outcome(),
                "pooled_2024_2025": outcome(),
            }
        }
    }
    final = {
        "arms": {
            "C112": {
                "by_year": {"2026": outcome()},
                "pooled": outcome(),
            }
        }
    }
    return historical, final


@pytest.mark.parametrize("phase_name", ["historical", "final"])
def test_either_primary_failure_blocks_overall_improvement(phase_name):
    historical, final = phases()
    assert E.overall_conclusion(historical, final)["improvement_supported"]
    failed = (
        historical["arms"]["C112"]["pooled_2021_2025"]
        if phase_name == "historical"
        else final["arms"]["C112"]["pooled"]
    )
    failed["improvement_supported"] = False
    failed["noninferiority_pass"] = False
    got = E.overall_conclusion(historical, final)
    assert got["status"] == "NOT_SUPPORTED"
    assert not got["improvement_supported"] and not got["noninferiority_pass"]
    assert got["diagnostic_95_noninferiority_pass"]
    assert not got["diagnostic_95_can_rescue_primary"]


@pytest.mark.parametrize("year", range(2021, 2027))
def test_each_2021_2026_raw_quality_is_mandatory(year):
    historical, final = phases()
    phase = final if year == 2026 else historical
    phase["arms"]["C112"]["by_year"][str(year)]["raw_quality_pass"] = False
    got = E.overall_conclusion(historical, final)
    assert got["status"] == "NOT_SUPPORTED"
    assert not got["all_2021_2026_year_raw_quality_pass"]


def test_2019_2020_are_diagnostics_and_missing_years_are_refused():
    historical, final = phases()
    for year in ("2019", "2020"):
        historical["arms"]["C112"]["by_year"][year]["raw_quality_pass"] = False
    assert E.overall_conclusion(historical, final)["improvement_supported"]
    historical["arms"]["C112"]["by_year"].pop("2021")
    with pytest.raises(ValueError, match="OVERALL_YEARS_INCOMPLETE"):
        E.overall_conclusion(historical, final)


def test_equivalent_race_distribution_roundoff_cannot_claim_improvement():
    reference = example(probabilities=(0.31, 0.22))
    candidate = reference.copy()
    candidate["p_raw"] *= 1.00001
    report = E.compare(candidate, reference, bootstrap=True, replicates=51)
    assert abs(report["delta_nll"]) < 1e-12
    assert not report["improvement_supported"]


def test_same_day_draws_make_95_diagnostic_without_rescuing_99(monkeypatch):
    calls = []
    values = tuple([0.001] * 19600 + [0.003] * 400)

    def bootstrap(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(
            row=lambda _: SimpleNamespace(
                ci_low=0.001, ci_high=0.003, no_decision=False, replicates=values
            )
        )

    monkeypatch.setattr(E, "race_block_ratio_bootstrap_ci_v1", bootstrap)
    got = E.compare(example(), example(), bootstrap=True)
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert len(args[2]) == 25  # Daily clusters, not individual horses or races.
    assert kwargs["b"] == 20000 and kwargs["seed"] == 20261116
    assert kwargs["alpha"] == pytest.approx(0.01)
    assert not got["improvement_supported"] and not got["noninferiority_pass"]
    assert got["diagnostic_95"]["ci_high"] == pytest.approx(0.001)
    assert got["diagnostic_95"]["noninferiority_pass"]
    assert got["diagnostic_95"]["primary_decision_input"] is False


def test_insufficient_population_never_has_bootstrap_support():
    got = E.compare(example(races=96), example(races=96), bootstrap=True, replicates=51)
    assert got["status"] == "INSUFFICIENT"
    assert got["ci_high"] is None
    assert not got["noninferiority_pass"]


def test_date_representation_normalization_only_changes_comparison_copies():
    reference = example()
    candidate = reference.copy()
    candidate["race_date"] = candidate.race_date.dt.date.astype(str)
    original = candidate.copy(deep=True)
    result = E.compare(candidate, reference)
    assert result["delta_nll"] == pytest.approx(0)
    pd.testing.assert_frame_equal(candidate, original)
    assert isinstance(candidate.race_date.iloc[0], str)


def test_baseline_wrapper_uses_win100_and_never_modifies_old_globals(monkeypatch):
    from scripts.jrdb_feature_probe181 import evaluate as old

    old_gate = copy.deepcopy(old.GATE)
    calls = []
    sentinel = object()
    monkeypatch.setattr(
        E,
        "_saved_baseline_predictions",
        lambda *args, **kwargs: calls.append((args, kwargs)) or sentinel,
    )
    assert E.baseline_predictions({"baseline": "test"}, 2026, seeds=15) is sentinel
    assert calls[0][1] == {"head": "win100", "seeds": 15}
    assert old.GATE == old_gate


@pytest.fixture
def evaluated(tmp_path, monkeypatch):
    reg = {
        "artifact_root": str(tmp_path / "training"),
        "registration_sha": "a" * 64,
        "evaluation_gate": E.GATE,
    }
    store = E.ArtifactStore(reg["artifact_root"])
    for stage in E.R.STAGES:
        jobs = E.R.stage_jobs(reg, stage)
        E.R.write_sealed(
            store,
            f"stages/{stage}.json",
            {
                "status": "STAGE_COMPLETE",
                "stage": stage,
                "registration_sha": reg["registration_sha"],
                "jobs": len(jobs),
                "receipts": [E.identity_sha(j) for j in jobs],
            },
            "stage_sha",
        )
    monkeypatch.setattr(E.R, "validate_registration", lambda _: reg)
    monkeypatch.setattr(
        E.R,
        "completed_job",
        lambda _reg, job, **kwargs: {"receipt_sha": E.identity_sha(job)},
    )
    calls = []

    def frame(year):
        data = example(probabilities=(0.5, 0.5))
        data["race_id"] = data.race_id.str.replace("2021", str(year), n=1)
        data["race_date"] += pd.Timestamp(f"{year}-01-01") - pd.Timestamp("2021-01-01")
        return data

    def baseline(_reg, year, *, head="win100", seeds=3):
        calls.append((head, year, seeds))
        return frame(year), [{"job": {"head": head, "year": year}, "seeds": seeds}]

    monkeypatch.setattr(E, "baseline_predictions", baseline)
    monkeypatch.setattr(
        E,
        "candidate_predictions",
        lambda _reg, year, seeds: (
            frame(year),
            [{"job": {"arm": "C112", "year": year}, "seeds": seeds}],
        ),
    )
    compare = E.compare
    # Restrict only the synthetic computation; the registered gate stays untouched.
    monkeypatch.setattr(
        E, "compare", lambda a, b, **kwargs: compare(a, b, **kwargs, replicates=31)
    )
    return reg, store, calls


def test_all_fixed_years_pools_reports_and_primary_secondary_are_saved(evaluated):
    reg, store, calls = evaluated
    historical = E.evaluate_stage("synthetic-registration.json", "historical")
    assert set(historical["arms"]["C112"]["by_year"]) == {
        str(y) for y in range(2019, 2026)
    }
    detail = historical["arms"]["C112"]
    assert detail["pooled"]["candidate"]["n_races"] == 700
    assert detail["pooled_2021_2025"]["candidate"]["n_races"] == 500
    assert detail["pooled_2024_2025"]["candidate"]["n_races"] == 200
    assert detail["pooled_2021_2025"]["primary_decision_input"]
    assert not detail["pooled"]["primary_decision_input"]
    final = E.evaluate_stage("synthetic-registration.json", "final")
    assert calls == [("win100", y, 3) for y in range(2019, 2026)] + [
        ("win100", 2026, 15),
        ("win77", 2026, 15),
    ]
    assert final["overall_conclusion"]["status"] == "RETROSPECTIVE_NONINFERIOR"
    assert not final["overall_conclusion"]["improvement_supported"]
    assert not final["secondary_77"]["primary_decision_input"]
    assert final["historical_report_sha"] == historical["report_sha"]
    for stage in E.R.STAGES:
        report = E._verify_report(reg, stage)
        assert len(report["ensemble_files"]) == 2
        assert store.path(f"evaluation/{stage}/report.json").is_file()
        assert report["report_sha"] == E.identity_sha(
            {k: v for k, v in report.items() if k != "report_sha"}
        )


def test_final_refuses_changed_historical_ensemble(evaluated):
    _reg, store, _ = evaluated
    E.evaluate_stage("synthetic-registration.json", "historical")
    store.path("evaluation/historical/C112-ensemble.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="EVALUATION_BYTES_CHANGED"):
        E.evaluate_stage("synthetic-registration.json", "final")
