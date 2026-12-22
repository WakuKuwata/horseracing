"""Supplementary turf check. January retains v29, July uses a half-year podium fit."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .gap_fit_turf_early import OUT, STAMPS
from .gap_fit_turf_correct import equi_join, paid, podium_learner, podium
from .gap_fit_turf import a, c, e, fit, study, PROBE, K, EVENTS


@threadpool_limits.wrap(limits=1)
def main():
    witness = c.read(fit.OUT / "2022.json")
    assert witness["sha"] == c.file_sha(fit.OUT / "2022.parquet")
    frame = pd.read_parquet(fit.OUT / "2022.parquet")
    archive = e.OUT / "2022-v16-analogue-predictions.parquet"
    assert (
        c.file_sha(archive)
        == c.sealed(c.read(e.OUT / "report.json"), "report_sha")["files"][archive.name]
    )
    signed = pd.read_parquet(archive)
    pd.testing.assert_frame_equal(signed[K], frame[K], check_dtype=False)
    v7 = a._forecast(signed, "v7_" + e.CANDIDATE)
    plan = c.sealed(c.read(study.OUT / "plan.json"), "plan_sha")
    assert c.file_sha(study.F) == plan["sources"][str(study.F)]
    assert witness["sha"] == plan["sources"][str(fit.OUT / "2022.parquet")]
    h = study.panel("turf")
    history = h[h.race_date.str.startswith("2022")]
    arms, receipts = {}, {}
    for arm in ("control", "both"):
        rec = c.sealed(c.read(OUT / (arm + ".json")), "root_sha")
        assert (
            rec["sha"] == c.file_sha(OUT / (arm + ".parquet"))
            and rec["price_invariant"]
        )
        block = pd.read_parquet(OUT / (arm + ".parquet"))
        pd.testing.assert_frame_equal(frame[K], block[K], check_dtype=False)
        arms[arm] = a._forecast(block, "foundation")
        receipts[arm] = rec["root_sha"]
    np.testing.assert_array_equal(
        arms["control"], a._forecast(signed, "raw_" + e.CANDIDATE)
    )
    ctx = fit.load()
    selected = np.flatnonzero((ctx.days >= STAMPS[0]) & (ctx.days < "2023-01-01"))
    pd.testing.assert_frame_equal(
        ctx.root.iloc[selected][K].reset_index(drop=True), frame[K], check_dtype=False
    )
    ctx.p7 = ctx.p7.copy()
    prior = {k: v.copy() for k, v in ctx.prior.items()}
    prior[10] = ctx.p7
    x13 = ctx.x13.copy()
    logs, outputs = {}, []
    for stamp in STAMPS:
        day = pd.Timestamp(stamp)
        since = str((day - pd.DateOffset(years=3)).date())
        through = str((day - pd.Timedelta(days=8)).date())
        learn = np.flatnonzero((ctx.days >= since) & (ctx.days <= through))
        pos = np.flatnonzero(frame.training_anchor.eq(stamp))
        idx = selected[pos]
        view = frame.iloc[pos].reset_index(drop=True)
        detail = witness["traces"]["all_3"][stamp]
        assert (
            ctx.days[learn][-1]
            == detail["last"]
            <= through
            < stamp
            <= view.race_date.min()
        )
        theta, ledger = fit.train(ctx, prior, x13, learn, fit.RECIPES, False)
        for key, beta in theta.items():
            np.testing.assert_allclose(
                beta, detail["fit"][str(key)], rtol=0, atol=1e-10
            )
        earlier = history[history.race_date.between(since, through)]
        assert earlier.empty == (stamp == STAMPS[0])
        bundle = None if earlier.empty else podium_learner(earlier)
        serve = equi_join(view, history)
        small = serve.field_size.lt(8).to_numpy(bool)
        old = paid(a._forecast(view, "all_3"), small)
        np.testing.assert_allclose(
            old, serve[study.BASE].to_numpy(float), rtol=0, atol=1e-12
        )
        cards = serve[K + ["track_code"] + podium.INPUTS]
        tape = view[K + EVENTS].copy()
        trace = {}
        for arm, root in arms.items():
            ctx.p7[idx] = v7[pos] + (1 - a.specialist.WEIGHT) * (
                root[pos] - arms["control"][pos]
            )
            p, parents, x = fit.predict(ctx, idx, {}, theta, ledger)
            np.testing.assert_array_equal(
                p, fit.predict(ctx, idx, {}, theta, ledger, True)[0]
            )
            if arm == "control":
                np.testing.assert_allclose(
                    p, a._forecast(view, "all_3"), rtol=0, atol=1e-10
                )
                for key in (13, 15, 16):
                    prior[key][idx] = parents[key]
                x13[idx] = x
            parent = paid(p, small)
            final = parent if bundle is None else podium.correct(cards, parent, bundle)
            if bundle is not None:
                np.testing.assert_array_equal(
                    final, podium.correct(cards.assign(**PROBE), parent, bundle)
                )
            np.testing.assert_array_equal(final[small], parent[small])
            trace[arm] = dict(v29_vs_control_max_abs=float(np.abs(parent - old).max()))
            for stage, prob in [("raw", paid(root[pos], small)), ("final", final)]:
                assert np.isfinite(prob).all() and prob.min() > 0 and prob.max() < 1
                assert np.diff(prob, axis=1).min() >= 0
                np.testing.assert_allclose(
                    pd.DataFrame(prob).groupby(view.race_id).sum(),
                    view[EVENTS].groupby(view.race_id).sum().to_numpy(float),
                    rtol=0,
                    atol=1e-9,
                )
                tape[[f"{arm}_{stage}_{k}" for k in EVENTS]] = prob
        ctx.p7[idx] = v7[pos]
        logs[stamp] = dict(
            since=since,
            through=through,
            v29_start=ctx.days[learn][0],
            v29_last=ctx.days[learn][-1],
            v29_races=ctx.root.iloc[learn].race_id.nunique(),
            v31_start=None if earlier.empty else earlier.race_date.min(),
            v31_last=None if earlier.empty else earlier.race_date.max(),
            v31=bundle,
            arm_checks=trace,
            races=view.race_id.nunique(),
            v31_active=0 if earlier.empty else cards.loc[~small, "race_id"].nunique(),
        )
        outputs.append(tape)
        print(stamp, logs[stamp]["v31_active"], trace, flush=True)
    pred = pd.concat(outputs, ignore_index=True)
    assert (
        len(pred) == 20723
        and pred.race_id.nunique() == 1552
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
                odds_invariant=True,
                predictions=c.file_sha(path),
                v29_witness=c.file_sha(fit.OUT / "2022.json"),
                scope="diagnostic only. 2022 H1 v29 only, H2 v31 with the available 2022 H1 parents.",
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    main()
