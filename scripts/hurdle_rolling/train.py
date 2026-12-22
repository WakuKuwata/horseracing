"""Produce a bounded release only when the frozen recommendation reproduces."""

import argparse
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from horseracing_training import field_anchor as a
from scripts.rolling_surfaces import (
    hurdle_field as study,
    field_anchor_export as export,
)
from . import model as m

c = study.c


def approved():
    root = study.OUT
    decision = c.sealed(c.read(root / "decision.json"), "decision_sha")
    scores = c.sealed(c.read(root / "scores.json"), "evaluation_sha")
    proof = c.sealed(c.read(root / "report.json"), "report_sha")
    gate = c.sealed(c.read(study.gate.OUT / "report.json"), "report_sha")
    source = c.sealed(c.read(study.pool.OUT / "inputs.json"), "input_sha")
    c.require(
        decision["decision_sha"]
        == "ef80fa913d83f46b2e2f40c3e1a9ac46ed089075e1adef56924cf296bea510ab"
        and decision["recommendation"] == m.RECIPE
        and decision["weight"] == m.WEIGHT
        and decision["frozen"] == m.LOCK
        and decision["evaluation"] == scores["evaluation_sha"]
        and scores["report"] == proof["report_sha"]
        and proof["plan"]["parent"] == gate["report_sha"]
        and proof["odds_invariant"]
        and gate["odds_invariant"]
        and proof["code"] == c.file_sha(study.__file__)
        and proof["joint"] == c.file_sha(study.joint.__file__)
        and proof["sha"] == c.file_sha(root / "predictions.npz")
        and source["sha"] == c.file_sha(study.pool.OUT / "panel.parquet"),
        "HURDLE_FIELD_CANDIDATE",
    )
    return proof, gate, decision


def pack(stamp, proof, gate):
    fold = proof["folds"][stamp]
    lock = gate["folds"][stamp]
    day = dt.date.fromisoformat(stamp)
    for item in (fold, lock):
        c.require(
            item["start"] == str(day.replace(year=day.year - 3))
            and item["last"] <= item["cutoff"] == str(day - dt.timedelta(days=8)),
            "HURDLE_FIELD_DATES",
        )
    fits = lock["fits"]

    def choose(group):
        key, use = lock["config"][m.LOCK][group]
        c.require(use in (0, 1), "HURDLE_FIELD_GATE")
        return fits[group][key if use else study.gate.FIX]

    return dict(
        common=fits["common"]["base"],
        maiden=choose("maiden"),
        open=choose("open"),
        weak=fits["maiden"][study.gate.WEAK],
        extra=lock["extra"][m.LOCK],
        joint=fold["models"][m.RECIPE.removesuffix("_10")],
    )


def refit(z, model):
    learn = z[study.active(z)].copy()
    learn[study.inp.RANK] = learn[study.BASE].to_numpy()
    card = study.joint.Podium(learn.race_id)
    offset = card.anchor(learn[study.BASE].to_numpy(float))
    spec = study.h.spec(learn, study.FULL)
    fit = card.fit(
        study.n.matrix(learn, spec),
        offset,
        learn[study.inp.LABEL].to_numpy(float),
        study.pool.BASIS["shared"][:, :3],
        0.48,
    )
    c.require(
        spec == model["scaler"] and fit["races"] == model["races"], "HURDLE_FIELD_SPEC"
    )
    np.testing.assert_allclose(fit["beta"], model["beta"], atol=1e-9, rtol=0)


def compare(q, history, raw, params, models, golden):
    scores = []
    active = 0
    for _, field in q.groupby("race_id", sort=False):
        ids = field.index
        frame = a.features(field, history)
        base = a.anchor(frame, raw[ids], params)
        np.testing.assert_allclose(
            base, field[study.inp.RANK].to_numpy(float), atol=2e-10, rtol=0
        )
        result = m.predict(frame, base, models)
        active += int(not frame.op.iloc[0] and frame.two.any())
        np.testing.assert_allclose(result.sum(0), [1, 2, 3], atol=1e-9, rtol=0)
        if len(field) < 8:
            result[:, 2] = result[:, 1]
        scores.append(result)
    error = abs(np.vstack(scores) - golden).max()
    c.require(error < 2e-10, "HURDLE_FIELD_DRIFT " + str(error))
    return dict(
        races=len(scores), runners=len(q), maiden_active=active, max_diff=float(error)
    )


@threadpool_limits.wrap(limits=1)
def fit(folder, anchor):
    from . import history

    proof, gate, decision = approved()
    c.require(anchor in proof["folds"], "HURDLE_FIELD_REQUIRE_UPDATED_RESEARCH")
    folder.mkdir(exist_ok=False, parents=True)
    pins = {}
    h = history.build(pins)
    h.to_parquet(folder / "history.parquet", index=False)
    readback = pd.read_parquet(folder / "history.parquet")
    c.require(readback.attrs == h.attrs, "HURDLE_FIELD_HISTORY_METADATA")
    prepared = a.prepare(readback)
    z = pd.read_parquet(study.pool.OUT / "panel.parquet")
    base = pd.read_parquet(
        study.inp.b.OUT / "panel.parquet", columns=study.n.K + ["p1", "p2", "p3"]
    )
    pd.testing.assert_frame_equal(z[study.n.K], base[study.n.K])
    z[["p1", "p2", "p3"]] = base[["p1", "p2", "p3"]]
    z = z[z.race_date.ge("2018")].reset_index(drop=True)
    with np.load(study.OUT / "predictions.npz") as arrays:
        golden = arrays[m.RECIPE]
    panel = study.panel(gate)
    checks = {}
    for stamp, _, _, learn, _ in study.inp.old.folds(panel):
        models = pack(stamp, proof, gate)
        refit(learn, models["joint"])
        params = export.export_anchor(stamp)
        end = str(pd.Timestamp(stamp).date() + pd.DateOffset(months=6))[:10]
        rows = z[z.race_date.between(stamp, end, inclusive="left")]
        q = rows.reset_index(drop=True)
        checks[stamp] = compare(
            q,
            prepared,
            q[["p1", "p2", "p3"]].to_numpy(float),
            params,
            models,
            golden[rows.index],
        )
        print(stamp, checks[stamp], flush=True)
    c.require(
        sum(v["races"] for v in checks.values()) == len(z.race_id.unique()),
        "HURDLE_FIELD_COVERAGE",
    )
    window = proof["folds"][anchor]
    fit = c.seal(
        dict(
            anchor=anchor,
            valid_until=str(pd.Timestamp(anchor) + pd.DateOffset(months=6))[:10],
            recipe=m.RECIPE,
            weight=m.WEIGHT,
            decision_sha=decision["decision_sha"],
            train_from=window["start"],
            cutoff=window["cutoff"],
            checks=checks,
            params=export.export_anchor(anchor),
            models=pack(anchor, proof, gate),
            target_market_prices_used=False,
            trainer_sha=c.file_sha(__file__),
            model_sha=c.file_sha(m.__file__),
            anchor_sha=c.file_sha(a.__file__),
            history_code_sha=c.file_sha(history.__file__),
            history_sha=c.file_sha(folder / "history.parquet"),
            sources={str(key): val for key, val in pins.items()},
            history_rows=len(h),
            last_settled=h.race_date.max(),
        ),
        "fit_sha",
    )
    c.write(folder / "fit.json", fit, immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--anchor", default="2026-07-01")
    args = parser.parse_args()
    fit(args.folder, args.anchor)
