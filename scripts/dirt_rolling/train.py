"""Refit the approved conversion, mature and retention heads; certify serving parity."""

import datetime as dt
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.rolling_surfaces import retention_dirt as rd
from scripts.rolling_surfaces.retention_inputs import OUT, K, BASE, EVENTS, cv, c
from . import model as m


def witness():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    receipt = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    evaluation = c.sealed(c.read(OUT / "evaluation.json"), "evaluation_sha")
    c.require(
        proof["source"] == receipt["sha"] == c.file_sha(OUT / "inputs.parquet")
        and receipt["odds_invariant"]
        and proof["odds_invariant"]
        and proof["code"] == c.file_sha(rd.__file__)
        and evaluation["training"] == c.file_sha(OUT / "report.json")
        and proof["predictions"] == c.file_sha(OUT / "predictions.parquet")
        and evaluation["files"]["metrics"] == c.file_sha(OUT / "metrics.csv"),
        "DIRT_RETENTION_STUDY",
    )
    scores = pd.read_csv(OUT / "metrics.csv")
    eligible = scores.loc[
        scores.model.eq("history_simple") & scores.period.str.fullmatch(r"\d{4}")
    ]
    c.require(
        len(eligible) == 24 and eligible.delta.lt(0).all(), "DIRT_RETENTION_ANNUAL"
    )
    return proof, receipt


@threadpool_limits.wrap(limits=1)
def fit(anchor, folder):
    proof, receipt = witness()
    c.require(
        str(anchor) in proof["folds"], "DIRT_RETENTION_REQUIRE_UPDATED_WALK_FORWARD"
    )
    history_doc = c.sealed(c.read(folder / "history.json"), "history_sha")
    path = folder / "history.parquet"
    c.require(c.file_sha(path) == history_doc["sha"], "DIRT_RETENTION_HISTORY")
    history = pd.read_parquet(path)
    rows = pd.read_parquet(OUT / "inputs.parquet")
    rows = rows.join(rd.mistakes(rows))
    golden = pd.read_parquet(OUT / "predictions.parquet")
    source, past = cv.source()
    source = source.loc[source.race_date.ge("2021")].reset_index(drop=True)
    pd.testing.assert_frame_equal(source[K], rows[K], check_dtype=False)
    x = cv.features(source, past)
    checks = {}
    for stamp in sorted(proof["folds"]):
        day = dt.date.fromisoformat(stamp)
        start = day.replace(year=day.year - 3)
        cutoff = day - dt.timedelta(days=8)
        end = dt.date(day.year + (day.month == 7), 7 if day.month == 1 else 1, 1)
        train = rows.race_date.between(str(start), str(cutoff))
        mask = rows.race_date.between(
            stamp, str(end), inclusive="left"
        ) & rows.field_size.ge(8)
        learn = rows.loc[train & rows.field_size.ge(8)]
        expected = receipt["folds"][stamp]["fit"]
        podium = cv.train(source.loc[train], x.loc[train].to_numpy(), 3, False)
        for key in ("coef", "scale", "mean"):
            np.testing.assert_allclose(podium[key], expected[key], rtol=0, atol=1e-12)
        offsets, designs = m.design(learn)
        params = {}
        for i, name in enumerate(m.PARAMS):
            take = (learn.age.ge(4), ~learn.win, ~learn.top2)[i]
            features = designs[name.split("_")[1]].loc[take]
            out = rd.fit(
                features, offsets[i][take], learn.loc[take, EVENTS[i]].to_numpy(float)
            )
            params[name] = out
            locked = proof["folds"][stamp]["params"][name]
            for k in ("mean", "scale", "weights"):
                np.testing.assert_allclose(out[k], locked[k], rtol=0, atol=1e-12)
        test = rows.loc[mask].reset_index(drop=True)
        ref = golden.loc[golden.race_date.between(stamp, str(end), inclusive="left")]
        ref = ref.loc[
            ref.groupby("race_id").horse_number.transform("size").ge(8)
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(test[K], ref[K], check_dtype=False)
        z, matrix = m.enrich(test, history)
        np.testing.assert_allclose(matrix, x.loc[mask].to_numpy(), rtol=0, atol=1e-12)
        raw = source.loc[mask].reset_index(drop=True)
        np.testing.assert_allclose(
            m.podium(raw, matrix, podium),
            cv.predict(raw, matrix, 3, False, expected),
            rtol=0,
            atol=1e-12,
        )
        keys = BASE + ["opp_shift", "opp_top2_shift", "conversion_shift"]
        z[keys] = test[keys]
        predicted = m.predict(z, params)
        error = np.abs(
            predicted - ref[["history_simple_" + k for k in EVENTS]].to_numpy(float)
        ).max()
        c.require(error < 1e-12, "DIRT_RETENTION_SERVING_DRIFT")
        checks[stamp] = dict(
            first=learn.race_date.min(),
            last=learn.race_date.max(),
            races=learn.race_id.nunique(),
            rows=len(learn),
            podium_races=source.loc[train].race_id.nunique(),
            test_races=z.race_id.nunique(),
            test_rows=len(z),
            max_abs=float(error),
        )
        print(stamp, checks[stamp], flush=True)
        if day == anchor:
            selected = dict(
                train_from=str(start),
                cutoff=str(cutoff),
                anchor=stamp,
                valid_until=str(end),
                podium=podium,
                params=params,
            )
    fit = c.seal(
        dict(
            **selected,
            folds=checks,
            history_sha=history_doc["sha"],
            history_rows=len(history),
            last_settled=history.race_date.max(),
            history_receipt_sha=c.file_sha(folder / "history.json"),
            recipe="history_simple",
            target_market_prices_used=False,
            trainer_sha=c.file_sha(__file__),
            evidence_sha=c.file_sha(OUT / "evaluation.json"),
            model_sha=c.file_sha(m.__file__),
        ),
        "fit_sha",
    )
    c.write(folder / "fit.json", fit, immutable=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("anchor", type=dt.date.fromisoformat)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    fit(args.anchor, args.folder)
