"""Apply the frozen 2026 weight models to archived pre-post official inputs."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts import jrdb_long_10am_expected_weight as study


C, E = study.C, study.E
OUT = study.settlement.ART / "sk-weight-surprise-t5-20261127"
SOURCE, REPORT = OUT / "report.json", OUT / "model-replay.json"


def verified_history(features, refs):
    frames = []
    for day, rows in features.groupby("race_date", sort=False):
        paths = [path for path in refs if path.endswith("/raw.parquet") and
                 (f"/runs/{day}/" in path or (day == "2026-11-21" and "through-20261115-v2" in path))]
        assert len(paths) == 1
        raw = pd.read_parquet(E.verified({"path": paths[0], "sha256": refs[paths[0]]}),
                              columns=list(study.HISTORY_FIELDS),
                              filters=[("horse_id", "in", sorted(rows.horse_id.unique()))])
        raw["race_date"] = pd.to_datetime(raw.race_date).dt.strftime("%Y-%m-%d")
        assert raw.race_date.lt(day).all()
        result = study.chronological_history(rows, raw)
        for name in study.WEIGHT_PREDICTORS[4:]:
            np.testing.assert_allclose(result[name], rows[name], rtol=0, atol=0, equal_nan=True)
        assert result.weight_history_last_date.fillna("").equals(rows.previous_weight_date.fillna(""))
        frames.append(result)
    return pd.concat(frames).sort_index()


def main():
    if REPORT.exists():
        C.sealed(C.read(REPORT), "report_sha")
        return
    historical = C.sealed(C.read(study.REPORT), "report_sha")
    source = C.sealed(C.read(SOURCE), "report_sha")
    frame = pd.read_parquet(E.verified(source["replay_inputs"]))
    assert frame.race_id.nunique() == 18 and frame.year.eq(2026).all()
    timestamps = frame[["nominal_cutoff", "weight_observed_at", "quote_official_at", "quote_observed_at",
                        "prediction_committed_at", "scheduled_post_at"]].apply(pd.to_datetime, utc=True, format="ISO8601")
    assert (timestamps.weight_observed_at <= timestamps.nominal_cutoff).all()
    assert (timestamps.quote_official_at <= timestamps.quote_observed_at).all()
    assert (timestamps.quote_observed_at <= timestamps.prediction_committed_at).all()
    assert (timestamps.prediction_committed_at < timestamps.scheduled_post_at).all()
    assert (frame.exact_t5_quote == timestamps.quote_official_at.eq(timestamps.nominal_cutoff)).all()
    assert frame.won.groupby(frame.race_id, sort=False).sum().eq(1).all()
    assert frame.weight.between(300, 700).all()
    frame = verified_history(frame, source["physical_references"])
    expected_pin = C.sealed(C.read(E.verified(historical["expected_fits"]["2026"])), "fit_sha")
    assert expected_pin["train_last"] < "2026-01-01"
    expected = lgb.Booster(model_file=str(E.verified(expected_pin["files"]["model.txt"])))
    assert expected.feature_name() == list(study.WEIGHT_PREDICTORS)
    frame = study.measured_features(frame, expected.predict(study.expected_matrix(frame), num_threads=1))
    fallback = {}
    for method in study.METHODS[1:]:
        pin = C.sealed(C.read(E.verified(historical["winner_fits"]["2026"][method])), "fit_sha")
        assert pin["train_last"] < "2026-01-01"
        model = lgb.Booster(model_file=str(E.verified(pin["model"])))
        assert model.feature_name() == list(study.WEIGHT_WIN_FEATURES[method])
        frame[method], fallback[method] = study.apply_winner(frame, model, method)
    for method in study.METHODS:
        frame[f"buy_display_{method}"] = frame[method].mul(frame.odds).gt(1.20)
    scopes = {"available_pre_post": frame, **{str(k): f for k, f in frame.groupby("head", sort=False)},
              **{str(k): f for k, f in frame.groupby("race_date", sort=False)}}
    results = {}
    for key, f in scopes.items():
        result = {"races": int(f.race_id.nunique()), "rows": len(f), "methods": {
            m: study.replay.reproduce_stats(f, m, f[f"buy_display_{m}"]) for m in study.METHODS
        }}
        results[key] = result
    exact = frame.loc[frame.exact_t5_quote]
    output = OUT / "paired-model-replay.parquet"
    frame.to_parquet(output, index=False)
    C.write(REPORT, C.seal({
        "state": "COMPLETED", "scope": "Retrospective rescore with archived pre-post committed incumbent and quote.",
        "historical_weights_study": E.as_ref(study.REPORT), "official_inputs": E.as_ref(SOURCE), "code": E.as_ref(__file__),
        "held_weights_validated_by_nominal_cutoff": int(frame.race_id.nunique()),
        "literal_official_t5_quote_races": int(exact.race_id.nunique()),
        "quote_lead_races": {str(k): int(v) for k, v in frame.groupby("quote_lead_minutes").race_id.nunique().items()},
        "stake_yen": 100, "threshold": 1.20, "fallback_races": fallback,
        "predictions": E.as_ref(output), "results": results,
    }, "report_sha"), immutable=True)
    print(REPORT, flush=True)


if __name__ == "__main__":
    main()
