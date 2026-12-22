"""Independently reconstruct dated winner logits, podium mixtures, and score deltas."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from . import dirt_stability_audit as base

c, KEY, Y, cols = base.c, base.KEY, base.Y, base.cols
ROOT = base.OUT.parent
OUT = ROOT / "rolling-dirt-win33-v1"
DIRECT = ROOT / "rolling-dirt-direct-v1"
DOC = c.ROOT / "docs/research/dirt-win33.csv"


def verify_trees():
    """Load the eight frozen boosters against their original dated raw projections."""
    result = c.sealed(c.read(OUT / "stage.json"), "stage_sha")
    assert (
        result["sha"] == c.file_sha(OUT / "stage.parquet") and result["odds_invariant"]
    )
    pred = pd.read_parquet(OUT / "stage.parquet")
    files = [
        ROOT / "rolling-surfaces-v1/dirt/projected.parquet",
        ROOT / "rolling-recheck-v1/age/test.parquet",
    ]
    columns = KEY + result["features"]
    tables = [
        pd.read_parquet(
            f,
            columns=columns,
            filters=[("track_code", "=", 2), ("race_date", ">=", "2023")],
        )
        for f in files
    ]
    assert len(result["folds"]) == 8 and not pred.duplicated(KEY).any()
    error = 0.0
    for stamp, item in sorted(result["folds"].items()):
        model_file = OUT / (stamp + "-p1.txt")
        spec_file = model_file.with_suffix(".json")
        assert item["heads"]["1"]["model"] == c.file_sha(model_file)
        assert item["heads"]["1"]["spec"] == c.file_sha(spec_file)
        assert (
            item["last"]
            <= str((pd.Timestamp(stamp) - pd.Timedelta(days=8)).date())
            < stamp
            <= item["evaluation"]
        )
        stop = str((pd.Timestamp(stamp) + pd.DateOffset(months=6)).date())
        model = lgb.Booster(model_file=str(model_file))
        params = c.read(spec_file)
        assert (
            model.feature_name()
            == params["numeric"] + params["categorical"]
            == result["features"]
        )
        assert not any("odds" in name or name in Y for name in model.feature_name())
        q = (
            pred[pred.race_date.between(stamp, stop, inclusive="left")]
            .drop(columns="field_size")
            .merge(tables[int(stamp >= "2026")], on=KEY, validate="one_to_one")
        )
        assert len(q) == item["test"]
        matrix = q[params["numeric"]].astype("float32")
        for cat in params["categorical"]:
            labels = {
                k: params["cat_maps"][cat].get(v, np.nan)
                for k, v in params["observed_categories"][cat].items()
            }
            matrix[cat] = q[cat].astype("string").map(labels).astype("float32")
        score = model.predict(matrix.to_numpy(), raw_score=True, num_threads=1)
        offset = q.ref_win.astype(float) - q.ref_win.astype(float).groupby(
            q.race_id
        ).transform("mean")
        expected = (score + 0.65 * offset.fillna(0).to_numpy(float)) / params[
            "temperatures"
        ][0]
        error = max(error, float(np.abs(q.logit1 - expected).max()))
    assert error < 1e-11, error
    return pred, error


def enumerate_orders(q, parent):
    """Exact probability of every distinct ordered triple in each race."""
    p = parent.copy()
    scores = q[["logit2", "logit3"]].to_numpy(float)
    for ix in q.groupby("race_id", sort=False).indices.values():
        if len(ix) < 8:
            continue
        exclude = ~np.eye(len(ix), dtype=bool)
        b, d = np.exp(scores[ix]).T
        two = b[None, :] * exclude
        pairs = p[ix, 0, None] * two / two.sum(1, keepdims=True)
        third = d[None, None, :] * exclude[:, None, :] * exclude[None, :, :]
        joint = pairs[:, :, None] * third / third.sum(2, keepdims=True)
        np.testing.assert_allclose(joint.sum(), 1.0, atol=1e-10, rtol=0)
        p[ix, 1] = p[ix, 0] + joint.sum((0, 2))
        p[ix, 2] = p[ix, 1] + joint.sum((0, 1))
    return p


def score_check(panel, arms, prices, early):
    quotes = panel[KEY].merge(
        pd.read_parquet(prices), on=KEY, how="left", validate="one_to_one"
    )
    odds = 1 / quotes.odds10_win
    assert odds.isna().groupby(panel.race_id).nunique().eq(1).all()
    ratio = panel.v33_win / (odds / odds.groupby(panel.race_id).transform("sum"))
    table = pd.read_csv(DOC.with_name("dirt-win33-confirm.csv") if early else DOC)
    assert set(table.arm) == set(arms)
    assert set(table.period) == (
        {"2023", "2023H1", "2023H2"} if early else base.PERIODS
    ) and set(table.reference) == {"v33"}
    assert not table.duplicated(["arm", "period"]).any()
    worst = 0.0
    for period, rows in table.groupby("period"):
        mask = (
            panel.race_date.ge("2025-07-01")
            if period == "late"
            else base.period_mask(panel.race_date, period)
        )
        q = panel[mask]
        k = ratio[mask].to_numpy(float)
        assert (
            rows.days.eq(q.race_date.nunique()).all()
            and rows.races.eq(q.race_id.nunique()).all()
        )
        assert (
            rows.rows.eq(len(q)).all()
            and rows.market_races.eq(q.race_id[np.isfinite(k)].nunique()).all()
        )
        assert (
            rows.higher.eq((k > 1.5).sum()).all()
            and rows.lower.eq((k < 2 / 3).sum()).all()
        )
        assert len(rows) == len(arms)
        control = base.measure(q, k, "v33")
        for _, row in rows.iterrows():
            trial = base.measure(q, k, row.arm)
            expected = np.concatenate((control, trial, trial - control))
            observed = row[
                [
                    name + "_" + suffix
                    for suffix in ["base", "new", "delta"]
                    for name in base.NAMES
                ]
            ].to_numpy(float)
            assert np.isfinite(expected).all() and np.isfinite(observed).all()
            change = abs(q[cols(row.arm)[0]] - q.v33_win).max()
            assert abs(change - row.max_win_change) < 1e-13
            worst = max(worst, float(np.abs(expected - observed).max()))
    assert worst < 1e-11, worst
    return dict(rows=len(table), error=worst)


def verify_decisions():
    receipt = c.sealed(c.read(OUT / "scores.json"), "score_sha")
    decisions = DOC.with_name("dirt-win33-decisions.csv")
    for key, path in {
        "decisions": decisions,
        "metrics": DOC,
        "check": DOC.with_name("dirt-win33-confirm.csv"),
        "source": OUT / "predictions.json",
        "confirmation": OUT / "confirm.json",
    }.items():
        assert receipt[key] == c.file_sha(path)
    frame = pd.read_csv(DOC)
    summary = pd.read_csv(decisions).set_index("arm")
    assert summary.index.is_unique
    assert set(frame.arm) == set(summary.index)
    required = {"2024", "2025", "2026", "all", "2025+", "latest_year", "late"}
    q = frame[frame.period.isin(required)]
    scores = q[["win_nll_delta", "top2_brier_delta", "place_brier_delta"]]
    strict = scores.lt(0).all(axis=1)
    valid = (
        strict | (q.max_win_change.eq(0) & scores.iloc[:, 1:].lt(0).all(axis=1))
    ) & q.market_pp_delta.lt(0)
    exact = q[q.period.eq("late")].set_index("arm").exact2_market_pp_delta.lt(0)
    eligible = valid.groupby(q.arm).all() & exact
    for answer, test in {
        "eligible": eligible,
        "strict_three": strict.groupby(q.arm).all(),
        "passed": valid.groupby(q.arm).sum(),
    }.items():
        np.testing.assert_array_equal(summary.loc[test.index, answer], test)
    assert sorted(receipt["eligible"]) == eligible[eligible].index.tolist()
    return dict(eligible=receipt["eligible"], scores=receipt["score_sha"])


def verify_heads(z, panel, params, labels, pct):
    suffix = f"_up{pct}" if pct else ""
    if pct:
        path = OUT / f"up{pct}.parquet"
        replay = c.sealed(c.read(OUT / "replay.json"), "replay_sha")
        assert replay["files"][str(pct)]["sha"] == c.file_sha(path)
        up = pd.read_parquet(path)
        pd.testing.assert_frame_equal(up[KEY], z[KEY])
        fields = cols("v30") + cols("v32")
        z = z.copy()
        z[fields] = up[fields]
    z = z[z.field_size.ge(8)]
    direct = enumerate_orders(z, z[cols("v32")].to_numpy(float))
    worst = 0.0
    for k in sorted(params):
        stop = str((pd.Timestamp(k) + pd.DateOffset(months=6)).date())
        mask = z.race_date.between(k, stop, inclusive="left")
        if not mask.any():
            continue
        prev = [params[t] for t in sorted(params) if t <= k]
        assert all(
            m["last"] <= str((pd.Timestamp(k) - pd.Timedelta(days=8)).date())
            for m in prev
        )
        m2, m3 = params[k]["second"], params[k]["third"]
        z0 = z[mask].copy()
        s3 = base.score(base.design(z0, True), m3, base.slopes(m3))
        design = base.design(z0)
        for name in labels:
            coef = base.slopes(m2)
            j = m2["features"].index("offset")
            if name != "v33":
                _, n, a = name.split("_")
                mean = np.mean([base.slopes(m["second"])[j] for m in prev[-int(n) :]])
                coef[j] += float(a) / 100 * (mean - coef[j])
            s2 = base.score(design, m2, coef)
            proj = panel.loc[z0.index, cols(name + suffix)].to_numpy(float)
            np.testing.assert_allclose(proj[:, 0], z0.v32_win, atol=1e-13, rtol=0)
            z0[cols("check")] = (proj - 0.10 * direct[mask]) / 0.90
            worst = max(worst, base.check_arm(z0, "check", s2, s3))
    return worst


def verify_panel(stage, early):
    name = "confirm" if early else "predictions"
    proof = c.sealed(c.read(OUT / f"{name}.json"), "pred_sha")
    path = OUT / f"{name}.parquet"
    assert proof["sha"] == c.file_sha(path) and proof["odds_invariant"]
    panel = pd.read_parquet(path)
    src = pd.read_parquet(base.OLD / "replay/history.parquet")
    z = src[src.race_date.str.startswith("2023") if early else src.race_date.ge("2024")]
    stage23 = pd.read_parquet(
        DIRECT / ("confirm-stage.parquet" if early else "stage.parquet")
    )
    z = z.merge(stage23[KEY + ["logit2", "logit3"]], on=KEY, validate="one_to_one")
    z = z.merge(stage[KEY + ["logit1", "finish_order"]], on=KEY, validate="one_to_one")
    shared = KEY + Y + ["field_size"]
    pd.testing.assert_frame_equal(
        z[shared], panel[shared], check_exact=True, check_dtype=False
    )
    orders = z.finish_order.fillna(4)
    expect = np.stack(
        [orders.eq(1), orders.le(2), orders.le(2 + z.field_size.ge(8))], axis=1
    )
    np.testing.assert_array_equal(panel[Y], expect)
    anchor = pd.read_parquet(
        base.OUT / "confirm.parquet" if early else DIRECT / "predictions.parquet"
    )
    if early:
        anchor = anchor[anchor.race_date.lt("2024")]
    np.testing.assert_array_equal(anchor[KEY], panel[KEY])
    ref = panel[cols("v33")].to_numpy(float)
    np.testing.assert_array_equal(
        ref, anchor[cols("control10" if early else "direct_fixed_10")]
    )
    starts = np.flatnonzero(~z.race_id.duplicated())
    n = np.diff(np.r_[starts, len(z)])
    assert np.array_equal(np.repeat(n, n), z.field_size)
    totals = np.add.reduceat(panel[Y].to_numpy(float), starts, axis=0)
    small = z.field_size.lt(8).to_numpy()
    for tag in proof["arms"]:
        vals = panel[cols(tag)].to_numpy(float)
        assert np.isfinite(vals).all() and vals.min() > 0 and vals.max() < 1
        assert np.diff(vals, axis=1).min() >= 0
        np.testing.assert_allclose(
            np.add.reduceat(vals, starts, axis=0), totals, atol=1e-10, rtol=0
        )
        np.testing.assert_array_equal(vals[small], ref[small])
    root = ref.copy()
    root[:, 0] = np.concatenate(
        [softmax(vals) for vals in np.split(z.logit1.to_numpy(float), starts[1:])]
    )
    root[small] = ref[small]
    joint = enumerate_orders(z, root)
    labels = ["v33"] + [f"ratio_{n}_{a}" for n in [2, 4, 6] for a in [50, 100]]
    worst = 0.0
    seen = set()
    for key in labels:
        seen.add(key)
        p = panel[cols(key)].to_numpy(float)
        delta = root[:, 0] - p[:, 0]
        room = p[:, 1] - p[:, 0]
        for pct in [5, 10, 20, 30, 100]:
            w = pct / 100
            limit = np.divide(room, delta, out=np.full(len(p), np.inf), where=delta > 0)
            cap = np.minimum.reduceat(limit, starts)
            weight = np.where(cap <= w, cap * (1 - 1e-6), w)
            tag = key + f"_win{pct}"
            assert proof["limits"][tag] == (cap <= w).sum()
            pred = p.copy()
            pred[:, 0] += np.repeat(weight, n) * delta
            trials = {tag: pred}
            if pct < 100:
                trials[key + f"_joint{pct}"] = p * (1 - w) + joint * w
            for tag, pred in trials.items():
                seen.add(tag)
                worst = max(
                    worst, float(np.abs(pred - panel[cols(tag)].to_numpy(float)).max())
                )
    assert worst < 1e-11, worst
    head_error = 0.0
    for pct in [0] if early else [0, 10, 20, 30]:
        if pct:
            seen.update([key + f"_up{pct}" for key in labels])
        head_error = max(
            head_error, verify_heads(z, panel, proof["models"], labels, pct)
        )
    assert seen == set(proof["arms"])
    verified = score_check(
        panel, seen - {"v33"}, ROOT / "rolling-surfaces-v1/market/market.parquet", early
    )
    return dict(
        races=len(starts),
        rows=len(panel),
        arms=len(seen) - 1,
        pred_sha=proof["pred_sha"],
        head_error=head_error,
        blend_error=worst,
        scores=verified,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        stage, error = verify_trees()
        results = dict(
            logit_error=error,
            code=c.file_sha(Path(__file__)),
            main=verify_panel(stage, False),
            early=verify_panel(stage, True),
            decision=verify_decisions(),
        )
        print(results)
        c.write(OUT / "audit.json", c.seal(results, "audit_sha"))
