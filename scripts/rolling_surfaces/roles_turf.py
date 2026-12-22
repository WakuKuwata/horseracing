"""2026 supplemental replay of the frozen refit5 turf joint recipe."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .roles_turf_fit import DATES, OUT, ROOT
from . import four_check_turf_replay as old
from .four_check_turf_replay import (
    base,
    fit,
    a,
    e,
    c,
    study,
    K,
    EVENTS,
    podium,
    PROBE,
    forecast,
    production,
    win,
    update,
    with_lock,
)


def sources(pins):
    receipt = a._frame(e.long.OUT / "inputs.json", "input_sha", pins)

    def source(name):
        return base.replay.checked(e.long.OUT / name, receipt["files"][name], pins)

    vintage = c.read(source("registered-vintages.json"))
    filters = [
        ("track_code", "=", 1),
        ("race_date", ">=", DATES[0]),
        ("race_date", "<", "2027-01-01"),
    ]
    train = pd.read_parquet(source("long-rival-training.parquet"), filters=filters)
    rows = e.flat._order(train)
    missing = sorted(set(e.rules.CARD).union(e.prior.CARD) - set(rows))
    proof = a._frame(e.flat.SOURCE / "registration.json", "registration_sha", pins)
    path = e.flat.SOURCE / "features.parquet"
    extra = pd.read_parquet(
        base.replay.checked(path, proof["sources"][str(path)], pins),
        columns=K + missing,
        filters=filters,
    )
    rows = e.flat._join(rows, extra, missing).drop(columns="finish_order")
    fields = a._frame(e.branch.OUT / "registration.json", "registration_sha", pins)[
        "added_rival_features"
    ]
    assert not set(rows) & set(PROBE)
    sign = c.read(fit.OUT / "source.json")["pins"]
    control = fit.prev.OUT / "2026.parquet"
    stock = pd.read_parquet(base.replay.checked(control, sign[str(control)], pins))
    pd.testing.assert_frame_equal(rows[K], stock[K], check_dtype=False)
    return stock, rows, vintage, fields


def warm(ctx, prior15, v29, ref):
    for stamp in old.DATES:
        cutoff = str((pd.Timestamp(stamp) - pd.Timedelta(days=8)).date())
        model = v29[stamp]
        history = old.ledger(ctx, prior15, stamp, cutoff, model, model)
        idx = np.flatnonzero(ctx.root.training_anchor.eq(stamp))
        theta = {int(k): np.array(value) for k, value in model["fit"].items()}
        result, parents, _ = fit.predict(ctx, idx, {}, theta, history)
        prior15[idx] = parents[15]
        expected = ctx.root.iloc[idx][K].merge(ref, on=K, validate="1:1")
        assert len(expected) == len(idx)
        small = expected.groupby("race_id").horse_id.transform("size").lt(8)
        np.testing.assert_allclose(
            old.paid(result, small.to_numpy(bool)),
            expected[["v29_" + event for event in EVENTS]],
            rtol=0,
            atol=1e-10,
        )
    return prior15


def source_models():
    pins = {}
    stock, data, vintage, fields = sources(pins)
    full = a._forecast(stock, "raw_control")
    v29, v31, past, info = production()
    ctx = fit.load()
    ctx.p7 = ctx.p7.copy()
    prior15 = warm(ctx, ctx.prior[15].copy(), v29, past)
    ref = pd.read_parquet(
        study.AR / "market-progress-v1/adopted.parquet",
        filters=[
            ("surface", "=", "turf"),
            ("race_date", ">=", DATES[0]),
            ("race_date", "<", "2027-01-01"),
        ],
        columns=K + EVENTS + [x + "_" + y for x in ("v29", "new") for y in EVENTS],
    )
    assert len(ref) == len(data) == 18361 and ref.race_id.nunique() == 1362
    assert set(ref.race_id).isdisjoint(past.race_id)
    cards = study.panel("turf")[K + ["track_code"] + podium.INPUTS]
    models = {}
    for stamp in DATES:
        day = pd.Timestamp(stamp)
        cutoff = str((day - pd.Timedelta(days=8)).date())
        end = str((day + pd.DateOffset(months=6)).date())
        ix = data.race_date.between(stamp, end, inclusive="left").to_numpy(bool)
        frame = data.loc[ix].reset_index(drop=True)
        idx = np.flatnonzero(ctx.root.training_anchor.eq(stamp))
        np.testing.assert_array_equal(ctx.p7[idx], a._forecast(stock[ix], "v7_control"))
        v3, v4 = vintage["v3"][stamp], vintage["v4"][stamp]
        assert (
            max(*[v["trained_through"] for v in v3], *[v["fit"]["through"] for v in v4])
            <= cutoff
        )
        trees, cat, trace = base.models(stamp, cutoff, pins)
        args = (trees, v3, v4, fields, cat)
        control = full[ix]
        actual = base.graph(frame, *args)
        np.testing.assert_array_equal(actual, base.graph(frame.assign(**PROBE), *args))
        np.testing.assert_allclose(actual, control, rtol=0, atol=1e-10)
        rows = frame[K].merge(cards, on=K, validate="1:1")
        pd.testing.assert_frame_equal(frame[K], rows[K], check_dtype=False)
        models[stamp] = (cutoff, frame, args, control, rows, trace)
    return ctx, prior15, v29, v31, ref, models, info, pins


def logits(stamp, frame, cutoff):
    scores, signatures = {}, {}
    for name in ["win", *e.long.v2.STREAMS]:
        path = ROOT / stamp / (name + ".parquet")
        receipt = c.sealed(c.read(path.with_suffix(".json")), "fit_sha")
        assert receipt["odds_invariant"] and receipt["last_cal"] <= cutoff < stamp
        assert receipt["sha"] == c.file_sha(path)
        assert receipt["code"] == c.file_sha(
            Path(__file__).with_name("roles_turf_fit.py")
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


def roots(stamp, frame, control, args, cutoff):
    scores, signatures = logits(stamp, frame, cutoff)

    def predict(rows, feed):
        direct, reduced = with_lock(rows, base.graph(rows, *args, feed), control)
        stage = feed["win"]
        joint, bound = update(stage, direct, win(stage), 10)
        np.testing.assert_array_equal(joint[:, 1:], direct[:, 1:])
        return dict(control=control, direct=direct, joint=joint), dict(
            direct=reduced, joint=bound
        )

    raw, limits = predict(frame, scores)
    alt, _ = predict(
        frame.assign(**PROBE), {name: z.assign(**PROBE) for name, z in scores.items()}
    )
    for arm in raw:
        np.testing.assert_array_equal(raw[arm], alt[arm])
    return raw, limits, signatures


@threadpool_limits.wrap(limits=1)
def main():
    ctx, prior15, v29, v31, ref, models, info, pins = source_models()
    blocks, folds = [], {}
    for stamp, (cutoff, frame, args, control, rows, trace) in models.items():
        raw, limits, hashes = roots(stamp, frame, control, args, cutoff)
        out, checks = forecast(
            ctx, prior15, stamp, v29[stamp], v31[stamp], ref, rows, raw, limits, cutoff
        )
        blocks.append(out)
        print(stamp, checks, flush=True)
        folds[stamp] = dict(**trace, **checks, stages=hashes)
    result = pd.concat(blocks, ignore_index=True)
    assert not result.duplicated(K).any() and len(result) == len(ref)
    details = c.sealed(c.read(OUT / "workouts.json"), "input_sha")
    path = OUT / "workouts.parquet"
    assert details["sha"] == c.file_sha(path)
    fresh = pd.read_parquet(path)
    joined = result[K].merge(fresh, on=K, validate="1:1")
    assert len(joined) == len(ref)
    previous = c.read(Path(__file__).with_name("refit5_protocol.json"))
    assert previous["id"] == "refit5-v1"
    proof = Path(__file__).with_name("roles_protocol.json")
    assert c.read(proof)["joint"].startswith("Frozen refit5-v1")
    path = OUT / "2026.parquet"
    result.to_parquet(path, index=False)
    c.write(
        path.with_suffix(".json"),
        c.seal(
            dict(
                **info,
                code=c.file_sha(__file__),
                sha=c.file_sha(path),
                pins=pins,
                folds=folds,
                workouts=details["input_sha"],
                last_known=int(joined.cha_last_index.notna().sum()),
                odds_invariant=True,
                protocol=c.file_sha(proof),
                races=result.race_id.nunique(),
                runners=len(result),
                first=result.race_date.min(),
                last=result.race_date.max(),
                days=result.race_date.nunique(),
            ),
            "pred_sha",
        ),
    )


if __name__ == "__main__":
    main()
