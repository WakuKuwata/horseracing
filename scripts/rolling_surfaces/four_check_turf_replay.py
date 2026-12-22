"""Turf candidates, 2024–25. Replay each dated production correction on common history."""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import four_check_turf_replay_base as base
from .dirt_win33_predict import win, update
from .four_check_inputs import DATES
from .gap_fit_turf import K, EVENTS, PROBE, a, c, e, fit, study
from .gap_fit_turf_correct import paid, podium

OUT = base.OUT


def with_lock(frame, forecast, old):
    """Hold wins and short fields fixed, reducing one common step per field if necessary."""
    delta = forecast - old
    delta[:, 0] = 0
    delta[frame.field_size.lt(8).to_numpy(bool)] = 0
    step = np.ones(len(frame))
    for _ in range(40):
        trial = old + step[:, None] * delta
        bad = (np.diff(trial, axis=1) <= 0).any(axis=1) & frame.field_size.ge(
            8
        ).to_numpy(bool)
        if not bad.any():
            np.testing.assert_array_equal(trial[:, 0], old[:, 0])
            return trial, int(frame.loc[step < 1, "race_id"].nunique())
        step[frame.race_id.isin(frame.loc[bad, "race_id"]).to_numpy(bool)] *= 0.5
    raise ValueError("Cannot preserve turf win probability")


def logits(stamp, frame, cutoff):
    scores, signatures = {}, {}
    for name in ["win", *e.long.v2.STREAMS]:
        path = OUT / "logits" / stamp / (name + ".parquet")
        receipt = c.sealed(c.read(path.with_suffix(".json")), "fit_sha")
        assert receipt["odds_invariant"] and receipt["last_cal"] <= cutoff < stamp
        assert receipt["sha"] == c.file_sha(path)
        assert receipt["code"] == c.file_sha(
            Path(__file__).with_name("four_check_turf_fit.py")
        )
        assert receipt["model"] == c.file_sha(path.with_suffix(".txt"))
        assert receipt["info"] == c.file_sha(path.with_suffix(".meta.json"))
        assert receipt["test"] == frame.race_date.min() and receipt["n"] == len(frame)
        signatures[name] = receipt["fit_sha"]
        columns = ["logit1"] if name == "win" else ["logit2", "logit3"]
        src = pd.read_parquet(path, columns=K + columns)
        data = frame[K + ["field_size"]].merge(src, on=K, validate="1:1")
        assert (
            len(src) == len(frame) and np.isfinite(data[columns].to_numpy(float)).all()
        )
        pd.testing.assert_frame_equal(frame[K], data[K], check_dtype=False)
        scores[name] = data
    return scores, signatures


def roots(stamp, frame, control, vintage, fields, cutoff, pins):
    scores, signatures = logits(stamp, frame, cutoff)
    trees, cat, _ = base.models(stamp, cutoff, pins)
    args = (trees, vintage["v3"][stamp], vintage["v4"][stamp], fields, cat)

    def predict(rows, feed):
        z = feed["win"]
        expert, bound = update(z, control, win(z), 10)
        np.testing.assert_array_equal(expert[:, 1:], control[:, 1:])
        changed = base.graph(rows, *args, feed)
        direct, reduced = with_lock(rows, changed, control)
        return dict(control=control, expert=expert, direct=direct), dict(
            expert=bound, direct=reduced
        )

    raw, limits = predict(frame, scores)
    alt, _ = predict(
        frame.assign(**PROBE), {name: z.assign(**PROBE) for name, z in scores.items()}
    )
    for arm in raw:
        np.testing.assert_array_equal(raw[arm], alt[arm])
    return raw, limits, signatures


def production():
    proof = c.read(fit.OUT / "all_3.json")
    assert proof["script"] == c.file_sha(fit.__file__)
    assert proof["source"] == c.file_sha(fit.OUT / "source.json")
    assert proof["protocol"] == c.file_sha(fit.PLAN)
    assert proof["sha"] == c.file_sha(fit.OUT / "all_3.parquet")
    plan = c.sealed(c.read(study.OUT / "plan.json"), "plan_sha")
    assert c.file_sha(study.F) == plan["sources"][str(study.F)]
    post = c.sealed(c.read(study.OUT / "turf.json"), "fit_sha")
    assert post["plan"] == c.file_sha(study.OUT / "plan.json")
    assert post["odds_invariant"] and post["predictions"] == c.file_sha(
        study.OUT / "turf.parquet"
    )
    path = study.AR / "market-progress-v1/adopted.parquet"
    report = c.sealed(c.read(path.with_name("report.json")), "report_sha")
    assert report["predictions"] == c.file_sha(path)
    cols = [k + "_" + h for k in ("v29", "new") for h in EVENTS]
    ref = pd.read_parquet(
        path,
        filters=[("surface", "=", "turf"), ("race_date", "<", "2026-01-01")],
        columns=K + EVENTS + cols,
    )
    info = dict(
        v29=c.file_sha(fit.OUT / "all_3.json"),
        v31=post["fit_sha"],
        adopted=report["predictions"],
    )
    return proof["folds"], post["folds"], ref, info


def ledger(ctx, prior15, stamp, through, v29, v31):
    since = str((pd.Timestamp(stamp) - pd.DateOffset(years=3)).date())
    old = np.flatnonzero((ctx.days >= since) & (ctx.days <= through))
    assert len(old) == v29["rows"] and v29["first"] == ctx.days[old[0]]
    assert v29["last"] == ctx.days[old[-1]] <= through < stamp
    assert since <= v31["first"] <= v31["last"] <= through
    past = fit.prev.panelize(ctx.root.iloc[old], prior15[old])
    rows = a.flat._join(
        past.rows, ctx.cards.iloc[old], ["track_code", *a.v15.CONNECTIONS]
    )
    return a._history_ledger(rows)


def check(p, view, small, old):
    assert np.isfinite(p).all() and p.min() > 0 and p.max() < 1
    assert (np.diff(p, axis=1) >= 0).all()
    np.testing.assert_array_equal(p[small], old[small])
    np.testing.assert_allclose(
        pd.DataFrame(p).groupby(view.race_id).sum(),
        view[EVENTS].groupby(view.race_id).sum().to_numpy(float),
        atol=1e-9,
        rtol=0,
    )


def forecast(ctx, prior15, stamp, v29, v31, ref, rows, raw, limit, through):
    history = ledger(ctx, prior15, stamp, through, v29, v31)
    theta = {int(k): np.array(v) for k, v in v29["fit"].items()}
    assert set(theta) == set(fit.RECIPES)
    bundle = dict(
        recipe=podium.RECIPE, weight=podium.WEIGHT, model=v31["fits"]["form_shared_12"]
    )
    assert podium.RECIPE == "form_shared_12_b25" and podium.WEIGHT == 0.25
    idx = np.flatnonzero(ctx.root.training_anchor.eq(stamp))
    view = ctx.root.iloc[idx][K + EVENTS].reset_index(drop=True)
    pd.testing.assert_frame_equal(view[K], rows[K], check_dtype=False)
    cards = rows[K + ["track_code"] + podium.INPUTS]
    signed = view[K].merge(ref, on=K, validate="1:1")
    pd.testing.assert_frame_equal(signed[K + EVENTS], view, check_dtype=False)
    small = cards.field_size.lt(8).to_numpy(bool)
    v7 = ctx.p7[idx].copy()
    control = {}
    gaps = {}
    for arm, p in raw.items():
        assert a.specialist.WEIGHT == 0.40
        ctx.p7[idx] = v7 + 0.60 * (p - raw["control"])
        scores, parents, _ = fit.predict(ctx, idx, {}, theta, history)
        np.testing.assert_array_equal(
            scores, fit.predict(ctx, idx, {}, theta, history, True)[0]
        )
        before = paid(scores, small)
        final = podium.correct(cards, before, bundle)
        np.testing.assert_array_equal(
            final, podium.correct(cards.assign(**PROBE), before, bundle)
        )
        if arm == "control":
            prior15[idx] = parents[15]
            for label, probs in [("v29", before), ("new", final)]:
                incumbent = signed[[label + "_" + h for h in EVENTS]].to_numpy(float)
                gaps[label] = float(np.abs(probs - incumbent).max())
                np.testing.assert_allclose(probs, incumbent, rtol=0, atol=1e-9)
            control = dict(raw=paid(p, small), final=final)
        elif arm == "direct":
            final, limit["direct_final"] = with_lock(cards, final, control["final"])
        for stage, prob in [("raw", paid(p, small)), ("final", final)]:
            check(prob, view, small, control[stage])
            if arm == "direct":
                np.testing.assert_array_equal(prob[:, 0], control[stage][:, 0])
            view[[f"{arm}_{stage}_{k}" for k in EVENTS]] = prob
    ctx.p7[idx] = v7
    return view, dict(
        parity=gaps,
        limits=limit,
        through=through,
        v29_last=v29["last"],
        v31_last=v31["last"],
        v31_first=v31["first"],
        races=view.race_id.nunique(),
        active=cards.loc[~small, "race_id"].nunique(),
    )


@threadpool_limits.wrap(limits=1)
def main():
    proof = c.sealed(c.read(OUT / "foundation.json"), "root_sha")
    assert proof["code"] == c.file_sha(base.__file__) and proof["odds_invariant"]
    assert proof["sha"] == c.file_sha(OUT / "foundation.parquet")
    pins = {}
    stock, data, vintage, fields = base.sources(pins)
    pd.testing.assert_frame_equal(stock, pd.read_parquet(OUT / "foundation.parquet"))
    full = a._forecast(stock, "raw_control")
    v29, v31, ref, info = production()
    cards = study.panel("turf")[K + ["track_code"] + podium.INPUTS]
    ctx = fit.load()
    ctx.p7 = ctx.p7.copy()
    prior15 = ctx.prior[15].copy()
    for year in ("2024", "2025"):
        blocks, folds = [], {}
        for stamp in [s for s in DATES if s.startswith(year)]:
            cutoff = proof["folds"][stamp]["cutoff"]
            end = str((pd.Timestamp(stamp) + pd.DateOffset(months=6)).date())
            ix = data.race_date.between(stamp, end, inclusive="left").to_numpy(bool)
            frame = data[ix].reset_index(drop=True)
            idx = np.flatnonzero(ctx.root.training_anchor.eq(stamp))
            np.testing.assert_array_equal(
                ctx.p7[idx], a._forecast(stock[ix], "v7_control")
            )
            raw, limits, hashes = roots(
                stamp, frame, full[ix], vintage, fields, cutoff, pins
            )
            rows = frame[K].merge(cards, on=K, validate="1:1")
            pd.testing.assert_frame_equal(frame[K], rows[K], check_dtype=False)
            out, trace = forecast(
                ctx,
                prior15,
                stamp,
                v29[stamp],
                v31[stamp],
                ref,
                rows,
                raw,
                limits,
                cutoff,
            )
            blocks.append(out)
            print(stamp, trace, flush=True)
            folds[stamp] = dict(**trace, stages=hashes)
        assert all(proof["pins"][k] == val for k, val in pins.items())
        result = pd.concat(blocks, ignore_index=True)
        assert not result.duplicated(K).any() and len(result) == len(
            ref[ref.race_date.str.startswith(year)]
        )
        path = OUT / (year + ".parquet")
        result.to_parquet(path, index=False)
        c.write(
            path.with_suffix(".json"),
            c.seal(
                dict(
                    **info,
                    code=c.file_sha(__file__),
                    sha=c.file_sha(path),
                    foundation=proof["root_sha"],
                    folds=folds,
                    odds_invariant=True,
                    protocol=c.file_sha(
                        Path(__file__).with_name("four_check_protocol.json")
                    ),
                    races=result.race_id.nunique(),
                    runners=len(result),
                ),
                "pred_sha",
            ),
        )


if __name__ == "__main__":
    main()
