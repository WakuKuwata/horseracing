"""Replay the fixed turf specialist and re-fit common v29/v31 on dated control history."""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.turf_podium import model as podium

from .gap_fit_turf import (
    K,
    EVENTS,
    STAMPS,
    EXTRA,
    OUT,
    INPUT,
    PROBE,
    a,
    c,
    fit,
    replay,
    study,
)


def trained_arms(frame):
    results, receipts = {}, {}
    assert (
        c.file_sha(INPUT)
        == c.sealed(c.read(INPUT.with_suffix(".json")), "input_sha")["sha"]
    )
    for arm in EXTRA:
        path = OUT / (arm + ".parquet")
        rec = c.sealed(c.read(path.with_suffix(".json")), "root_sha")
        assert (
            rec["arm"] == arm
            and rec["extra"] == EXTRA[arm]
            and rec["sha"] == c.file_sha(path)
        )
        assert rec["price_invariant"] and rec["code"] == c.file_sha(
            Path(__file__).with_name("gap_fit_turf.py")
        )
        if arm != "control":
            assert rec["source"][str(INPUT)] == c.file_sha(INPUT)
        block = pd.read_parquet(path)
        pd.testing.assert_frame_equal(frame[K], block[K], check_dtype=False)
        results[arm] = a._forecast(block, "foundation")
        receipts[arm] = rec["root_sha"]
    np.testing.assert_array_equal(results["control"], a._forecast(frame, "foundation"))
    return results, receipts


def podium_learner(train):
    rows = train[train.field_size.ge(8)].reset_index(drop=True)
    key = study.BASE
    x = study.joint.h.spec(rows, podium.FEATURES)
    assert x["features"] == study.FORM == podium.FEATURES
    design = study.joint.n.matrix(rows, x)
    offset = np.empty((len(rows), 3))
    for _, g in rows.groupby(rows.groupby("race_id").ngroup() // 300):
        offset[g.index] = study.joint.Podium(g.race_id).anchor(g[key].to_numpy(float))
    model = study.joint.Podium(rows.race_id).fit(
        design,
        offset,
        rows[EVENTS].to_numpy(float),
        study.joint.pool.BASIS["shared"][:, :3],
        0.12,
    )
    return dict(recipe=podium.RECIPE, weight=podium.WEIGHT, model=dict(model, spec=x))


def paid(p, small):
    q = p.copy()
    q[small, 2] = q[small, 1]
    return q


def chain(frame, arms, history, witness):
    ctx = fit.load()
    ix = np.flatnonzero((ctx.days >= STAMPS[0]) & (ctx.days < "2024-01-01"))
    pd.testing.assert_frame_equal(
        ctx.root.iloc[ix][K].reset_index(drop=True), frame[K], check_dtype=False
    )
    prior = {k: v.copy() for k, v in ctx.prior.items()}
    ctx.p7 = ctx.p7.copy()
    prior[10] = ctx.p7
    x13 = ctx.x13.copy()
    weight = 1 - a.specialist.WEIGHT
    assert weight == 0.6 and podium.WEIGHT == 0.25
    control7 = a._forecast(frame, "v7")
    old = a._forecast(frame, "candidate_corrected")
    outputs = []
    logs = {}
    for stamp in STAMPS:
        day = pd.Timestamp(stamp)
        since = str((day - pd.DateOffset(years=3)).date())
        through = str((day - pd.Timedelta(days=8)).date())
        learn = np.flatnonzero((ctx.days >= since) & (ctx.days <= through))
        now = np.flatnonzero(frame.training_anchor.eq(stamp))
        idx = ix[now]
        view = frame.iloc[now].reset_index(drop=True)
        detail = witness["folds"][stamp]
        assert (
            ctx.days[learn][-1]
            == detail["last"]
            <= through
            < stamp
            <= view.race_date.min()
        )
        # July uses only control out-of-time predictions for the completed first half.
        theta, ledger = fit.train(ctx, prior, x13, learn, fit.RECIPES, False)
        for key, beta in theta.items():
            np.testing.assert_allclose(
                beta, detail["fit"][str(key)], rtol=0, atol=1e-10
            )
        earlier = history[history.race_date.between(since, through)]
        assert (
            earlier.race_date.min().startswith("2022")
            and earlier.race_date.max() <= through
        )
        bundle = podium_learner(earlier)
        serve = equi_join(view, history)
        small = serve.field_size.lt(8).to_numpy(bool)
        signed = paid(old[now], small)
        np.testing.assert_allclose(
            signed, serve[study.BASE].to_numpy(float), atol=1e-12, rtol=0
        )
        cards = serve[K + ["track_code"] + podium.INPUTS]
        tape = view[K + EVENTS].copy()
        trace = {}
        for arm, root in arms.items():
            # At v7 the shared specialist has weight .40. Inject the new upstream
            # probability delta without changing either specialist component.
            ctx.p7[idx] = control7[now] + weight * (root[now] - arms["control"][now])
            p, parents, matched = fit.predict(ctx, idx, {}, theta, ledger)
            np.testing.assert_array_equal(
                p, fit.predict(ctx, idx, {}, theta, ledger, True)[0]
            )
            if arm == "control":
                np.testing.assert_allclose(p, old[now], rtol=0, atol=1e-9)
                for k in (13, 15, 16):
                    prior[k][idx] = parents[k]
                x13[idx] = matched
            base = paid(p, small)
            final = podium.correct(cards, base, bundle)
            np.testing.assert_array_equal(
                final, podium.correct(cards.assign(**PROBE), base, bundle)
            )
            np.testing.assert_array_equal(final[small], base[small])
            trace[arm] = dict(v29_vs_control_max_abs=float(np.abs(base - signed).max()))
            for stage, prob in [("raw", paid(root[now], small)), ("final", final)]:
                assert np.isfinite(prob).all() and prob.min() > 0 and prob.max() < 1
                assert np.diff(prob, axis=1).min() >= 0
                np.testing.assert_allclose(
                    pd.DataFrame(prob).groupby(view.race_id).sum(),
                    view[EVENTS].groupby(view.race_id).sum().to_numpy(float),
                    rtol=0,
                    atol=1e-9,
                )
                tape[[f"{arm}_{stage}_{k}" for k in EVENTS]] = prob
        ctx.p7[idx] = control7[now]
        logs[stamp] = dict(
            since=since,
            through=through,
            v29_start=ctx.days[learn][0],
            v29_last=ctx.days[learn][-1],
            v29_races=ctx.root.iloc[learn].race_id.nunique(),
            v31_start=earlier.race_date.min(),
            v31_last=earlier.race_date.max(),
            v31=bundle,
            arm_checks=trace,
            races=view.race_id.nunique(),
            v31_active=cards.loc[~small, "race_id"].nunique(),
        )
        outputs.append(tape)
        print(stamp, logs[stamp]["v31_active"], trace, flush=True)
    return pd.concat(outputs, ignore_index=True), logs


def equi_join(view, history):
    block = view[K].merge(history, on=K, validate="1:1", how="left")
    pd.testing.assert_frame_equal(view[K], block[K], check_dtype=False)
    assert block.track_code.eq(1).all() and block.track_code.notna().all()
    return block


@threadpool_limits.wrap(limits=1)
def main():
    plan = c.sealed(c.read(study.OUT / "plan.json"), "plan_sha")
    paths = c.read(replay.OUT / "history.json")["inputs"]
    for path, digest in {**paths, str(study.F): plan["sources"][str(study.F)]}.items():
        assert digest == plan["sources"][path] == c.file_sha(path)
    file = replay.OUT / "predictions.parquet"
    witness = c.read(replay.OUT / "replay.json")
    assert witness["sha"] == paths[str(file)]
    frame = pd.read_parquet(file)
    arms, receipts = trained_arms(frame)
    history = study.panel("turf")
    history = history[history.race_date.lt("2024-01-01")]
    pred, logs = chain(frame, arms, history, witness)
    assert (
        len(pred) == 21314
        and pred.race_id.nunique() == 1590
        and not pred.duplicated(K).any()
    )
    path = OUT / "predictions.parquet"
    pred.to_parquet(path, index=False)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                roots=receipts,
                folds=logs,
                fixed_arms=EXTRA,
                odds_invariant=True,
                predictions=c.file_sha(path),
                history=paths,
                podium_plan=plan["plan_sha"],
                v29_witness=c.file_sha(replay.OUT / "replay.json"),
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    main()
