"""Inject conditional exact-place scores, then replay v7/v29/v31 with locked wins."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import gap_five_one as train
from .gap_five_one import ARMS, STAMPS, OUT, WEIGHT
from .gap_fit_turf import K, EVENTS, a, c, e, fit, replay, study, PROBE
from .gap_fit_turf_correct import paid, podium
from .dirt_direct_predict import marginal


def checked(path, digest):
    assert c.file_sha(path) == digest
    return pd.read_parquet(path)


def heads(year):
    blocks = []
    hashes = []
    for stamp in STAMPS:
        if not stamp.startswith(year):
            continue
        rec = c.sealed(c.read(OUT / (stamp + ".json")), "fit_sha")
        assert rec["odds_invariant"] and rec["code"] == c.file_sha(train.__file__)
        assert rec["last_cal"] <= rec["window"]["results_through"] < stamp
        for key, meta in rec["models"].items():
            p = OUT / (stamp + "-" + key + ".txt")
            assert meta["sha"] == c.file_sha(p)
            assert meta["spec"] == c.file_sha(p.with_suffix(".json"))
        hashes.append(rec["fit_sha"])
        blocks.append(checked(OUT / (stamp + ".parquet"), rec["sha"]))
    return pd.concat(blocks, ignore_index=True), hashes


def source(year):
    folder = study.AR / "gap-fit-v1" / ("turf" if year == "2023" else "turf2022")
    rec = c.sealed(c.read(folder / "report.json"), "report_sha")
    assert rec["odds_invariant"]
    base = checked(folder / "predictions.parquet", rec["predictions"])
    r = c.sealed(c.read(folder / "control.json"), "root_sha")
    ctrl = checked(folder / "control.parquet", r["sha"])
    pd.testing.assert_frame_equal(ctrl[K], base[K], check_dtype=False)
    if year == "2023":
        p = replay.OUT / "replay.json"
        witness = c.read(p)
        frame = checked(replay.OUT / "predictions.parquet", witness["sha"])
        coeff = witness["folds"]
        v7 = a._forecast(frame, "v7")
    else:
        p = fit.OUT / "2022.json"
        witness = c.read(p)
        frame = checked(fit.OUT / "2022.parquet", witness["sha"])
        coeff = witness["traces"]["all_3"]
        archive = e.OUT / "2022-v16-analogue-predictions.parquet"
        files = c.sealed(c.read(e.OUT / "report.json"), "report_sha")["files"]
        signed = checked(archive, files[archive.name])
        pd.testing.assert_frame_equal(signed[K], frame[K], check_dtype=False)
        v7 = a._forecast(signed, "v7_" + e.CANDIDATE)
    assert c.file_sha(p) == rec["v29_witness"]
    pd.testing.assert_frame_equal(base[K], frame[K], check_dtype=False)
    return base, rec, frame, coeff, v7, a._forecast(ctrl, "foundation")


def forecast(ctx, history, year):
    base, rec, frame, coeff, v7, root = source(year)
    block, hashes = heads(year)
    pd.testing.assert_frame_equal(block[K], frame[K], check_dtype=False)
    chosen = np.flatnonzero(
        (ctx.days >= year + "-01-01") & (ctx.days < str(int(year) + 1) + "-01-01")
    )
    pd.testing.assert_frame_equal(
        ctx.root.iloc[chosen][K].reset_index(drop=True), frame[K], check_dtype=False
    )
    ctx.p7 = ctx.p7.copy()
    prior = {k: v.copy() for k, v in ctx.prior.items()}
    prior[10] = ctx.p7
    x13 = ctx.x13.copy()
    output = []
    trace = {}
    for stamp, fold in rec["folds"].items():
        assert fold["v29_last"] <= fold["through"] < stamp
        learn = np.flatnonzero(
            (ctx.days >= fold["since"]) & (ctx.days <= fold["through"])
        )
        # Only the frozen parent predictions enter the dated rider/trainer ledger.
        past = fit.prev.panelize(ctx.root.iloc[learn], prior[15][learn])
        rows = a.flat._join(
            past.rows, ctx.cards.iloc[learn], ["track_code", *a.v15.CONNECTIONS]
        )
        ledger = a._history_ledger(rows)
        theta = {int(k): np.array(v) for k, v in coeff[stamp]["fit"].items()}
        assert set(theta) == set(fit.RECIPES)
        now = np.flatnonzero(frame.training_anchor.eq(stamp))
        idx = chosen[now]
        feed = block.iloc[now].reset_index(drop=True)
        view = base.iloc[now].reset_index(drop=True)
        small = feed.field_size.lt(8).to_numpy(bool)
        cards = view[K].merge(
            history[K + ["track_code"] + podium.INPUTS], on=K, validate="1:1"
        )
        pd.testing.assert_frame_equal(cards[K], view[K], check_dtype=False)
        bundle = fold["v31"]
        if bundle is not None:
            assert fold["v31_last"] <= fold["through"]
        else:
            assert stamp == "2022-01-01"
        tape = view[K + EVENTS].copy()
        trace[stamp] = {}
        for arm in ("control", *ARMS):
            p = root[now].copy()
            if arm != "control":
                scores = feed.assign(
                    logit2=feed[arm + "_logit2"], logit3=feed[arm + "_logit3"]
                )
                full = marginal(scores, p)
                p[:, 1:] += WEIGHT * (full[:, 1:] - p[:, 1:])
            ctx.p7[idx] = v7[now] + (1 - a.specialist.WEIGHT) * (p - root[now])
            pred, parents, matched = fit.predict(ctx, idx, {}, theta, ledger)
            np.testing.assert_array_equal(
                pred, fit.predict(ctx, idx, {}, theta, ledger, True)[0]
            )
            if arm == "control":
                for k in (13, 15, 16):
                    prior[k][idx] = parents[k]
                x13[idx] = matched
            parent = paid(pred, small)
            final = (
                parent.copy()
                if bundle is None
                else podium.correct(cards, parent, bundle)
            )
            if bundle is not None:
                np.testing.assert_array_equal(
                    final, podium.correct(cards.assign(**PROBE), parent, bundle)
                )
            corrected = view["control_final_win"].to_numpy(float)
            trace[stamp][arm] = float(np.abs(final[:, 0] - corrected).max())
            final[:, 0] = corrected
            for stage, forecast in [("raw", paid(p, small)), ("final", final)]:
                old = view["control_" + stage + "_win"].to_numpy(float)
                np.testing.assert_array_equal(forecast[:, 0], old)
                assert (
                    np.isfinite(forecast).all()
                    and (forecast > 0).all()
                    and (forecast < 1).all()
                    and (np.diff(forecast, axis=1) >= 0).all()
                )
                np.testing.assert_allclose(
                    pd.DataFrame(forecast).groupby(view.race_id).sum(),
                    view[EVENTS].groupby(view.race_id).sum().to_numpy(float),
                    atol=1e-9,
                    rtol=0,
                )
                ref = view[["control_" + stage + "_" + k for k in EVENTS]].to_numpy(
                    float
                )
                np.testing.assert_array_equal(forecast[small], ref[small])
                if arm == "control":
                    np.testing.assert_array_equal(forecast, ref)
                    assert trace[stamp][arm] == 0.0
                tape[[arm + "_" + stage + "_" + k for k in EVENTS]] = forecast
        ctx.p7[idx] = v7[now]
        output.append(tape)
    result = pd.concat(output, ignore_index=True)
    assert result[K].equals(base[K])
    path = OUT / (year + ".parquet")
    result.to_parquet(path, index=False)
    c.write(
        path.with_suffix(".json"),
        c.seal(
            dict(
                sha=c.file_sha(path),
                source=rec["report_sha"],
                heads=hashes,
                years=year,
                n=len(result),
                races=result.race_id.nunique(),
                win_lock=True,
                prelock_max=trace,
                odds_invariant=True,
                code=c.file_sha(Path(__file__)),
            ),
            "report_sha",
        ),
    )
    print(year, trace, flush=True)


@threadpool_limits.wrap(limits=1)
def main():
    ctx = fit.load()
    plan = c.sealed(c.read(study.OUT / "plan.json"), "plan_sha")
    assert c.file_sha(study.F) == plan["sources"][str(study.F)]
    history = study.panel("turf")
    for year in ["2023", "2022"]:
        forecast(ctx, history[history.race_date.str.startswith(year)], year)


if __name__ == "__main__":
    main()
