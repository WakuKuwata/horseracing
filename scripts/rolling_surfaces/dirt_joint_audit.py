"""Independent checks of the frozen joint forecast and follow-up candidates."""

from pathlib import Path

import numpy as np
import pandas as pd

from .dirt_win33_audit import OUT as PREVIOUS, KEY, Y, cols, c

ROOT = PREVIOUS.parent / "rolling-dirt-joint-v1"
OUT = ROOT / "audit"
REF = ["v33", "v33_joint5"]


def anchor(early=False):
    name = "confirm" if early else "predictions"
    audit = c.sealed(c.read(PREVIOUS / "audit.json"), "audit_sha")
    proof = c.sealed(c.read(PREVIOUS / f"{name}.json"), "pred_sha")
    part = audit["early" if early else "main"]
    path = PREVIOUS / f"{name}.parquet"
    assert (
        part["pred_sha"] == proof["pred_sha"]
        and proof["sha"] == c.file_sha(path)
        and proof["odds_invariant"]
    )
    source = pd.read_parquet(
        path, columns=KEY + Y + ["field_size"] + cols(REF[0]) + cols(REF[1])
    )
    assert (
        not source.duplicated(KEY).any()
        and source.race_date.is_monotonic_increasing
        and source.race_id.nunique() == part["races"]
        and len(source) == part["rows"]
    )
    return source


def bands(source):
    """Report candidate bias with event-day uncertainty, not just winner NLL."""
    year = source.race_date.str[:4]
    for ref in REF:
        band = source[ref + "_win"].between(0.05, 0.10, inclusive="right")
        for period in ["all", *sorted(year.unique())]:
            frame = source if period == "all" else source[year == period]
            q = frame[band.loc[frame.index]]
            grouped = (
                pd.DataFrame(
                    {
                        "rows": np.ones(len(q)),
                        "win": q.win.astype(float),
                        "v33": q.v33_win,
                        "joint5": q.v33_joint5_win,
                    }
                )
                .groupby(q.race_date)
                .sum()
                .reindex(frame.race_date.unique(), fill_value=0)
            )
            n = len(grouped)
            w = np.random.default_rng(45821).multinomial(
                n, np.full(n, 1.0 / n), size=4000
            )
            rows, wins, v33, joint5 = (w @ grouped.to_numpy()).T
            diff = 100 * (wins - joint5) / rows
            lo, hi = np.quantile(diff, [0.025, 0.975])
            yield dict(
                reference=ref,
                period=period,
                races=q.race_id.nunique(),
                days=n,
                rows=len(q),
                wins=q.win.sum(),
                actual=q.win.mean(),
                v33=q.v33_win.mean(),
                joint5=q.v33_joint5_win.mean(),
                actual_minus_joint5_pp=100 * (q.win.mean() - q.v33_joint5_win.mean()),
                lo=lo,
                hi=hi,
            )


DOC = c.ROOT / "docs/research/dirt-joint.csv"
DEC = DOC.with_name("dirt-joint-decisions.csv")
METRICS = [
    "win_nll",
    "top2_brier",
    "place_brier",
    "market_pp",
    "exact2_brier",
    "exact2_market_pp",
]
REQUIRED = {"2024", "2025", "2026", "2025+", "all", "late", "latest_year"}


def verify_predictions(z, source):
    pd.testing.assert_frame_equal(
        z[source.columns], source, check_exact=True, check_dtype=False
    )
    by = z.groupby("race_id", sort=False)
    assert by.horse_id.transform("size").eq(z.field_size).all()
    small = z.field_size.lt(8).to_numpy()
    assert z.race_id[small].nunique() == 40
    limit = z.loc[small, cols("v33")].to_numpy()
    totals = by[Y].sum().to_numpy(float)
    ids = np.flatnonzero(~z.race_id.duplicated())
    assert len(totals) == len(ids) == 4417
    arms = sorted(name[:-4] for name in z if name.endswith("_win"))
    assert set(REF).issubset(arms)
    for arm in arms:
        p = z[cols(arm)].to_numpy(float)
        assert np.isfinite(p).all() and p.min() > 0 and p.max() < 1
        assert np.diff(p, axis=1).min() >= 0
        np.testing.assert_allclose(
            np.add.reduceat(p, ids, axis=0), totals, atol=1e-10, rtol=0
        )
        np.testing.assert_array_equal(p[small], limit)
    return arms


def market(z):
    path = PREVIOUS.parent / "rolling-surfaces-v1/market/market.parquet"
    old = c.sealed(c.read(PREVIOUS / "scores.json"), "score_sha")
    assert old["prices"] == c.file_sha(path)
    q = z[KEY].merge(pd.read_parquet(path), how="left", on=KEY, validate="one_to_one")
    price = 1 / q.odds10_win
    assert price.isna().groupby(q.race_id).nunique().eq(1).all()
    ratio = z.v33_win / (price / price.groupby(q.race_id).transform("sum"))
    assert z.race_id[price.notna()].nunique() == 2683
    assert (ratio > 1.5).sum() == 4766 and (ratio < 2 / 3).sum() == 14950
    return ratio.to_numpy(float)


def dates_of(d, key):
    if key in ("all", "2025+", "latest_year", "late"):
        cutoff = dict(
            zip(
                ["all", "2025+", "latest_year", "late"],
                ["2024", "2025", "2025-11-02", "2025-07-01"],
                strict=True,
            )
        )[key]
        return d.ge(cutoff).to_numpy()
    half = d.str[:4] + np.where(d.str[5:7].le("06"), "H1", "H2")
    return half.str.startswith(key).to_numpy()


def score_frames(z, arms, ratio):
    """Build a daily sufficient statistic for all six losses from indexed sums."""
    ids, days = pd.factorize(z.race_date)
    y = z[Y].to_numpy(float)
    high, low = ratio > 1.5, ratio < 2 / 3
    denom = np.column_stack([y[:, 0], np.ones(len(z)), high, low])

    def daily(a):
        return np.array([np.bincount(ids, weights=x) for x in a.T]).T

    values = {}
    for arm in arms:
        p = z[cols(arm)].to_numpy(float)
        residual = p - y
        second = residual[:, 1] - residual[:, 0]
        bias = np.column_stack((residual, second))
        errors = np.column_stack(
            [-np.log(p[:, 0]) * y[:, 0], residual[:, 1:] ** 2, second**2]
        )
        values[arm] = daily(
            np.column_stack((errors, bias * high[:, None], bias * low[:, None]))
        )
    return pd.Series(days), daily(denom), values


def sample(weights, counts, daily):
    races, rows, high, low = counts.T
    x = weights @ daily
    bias = 50 * (np.abs(x[:, 4:8]) / high[:, None] + np.abs(x[:, 8:]) / low[:, None])
    return np.column_stack(
        (
            x[:, 0] / races,
            x[:, 1:3] / rows[:, None],
            bias[:, :3].mean(1),
            x[:, 3] / rows,
            bias[:, 3],
        )
    )


def verify_metrics(z, arms, table):
    ratio = market(z)
    days, denom, stats = score_frames(z, arms, ratio)
    assert not table.duplicated(["period", "reference", "arm"]).any()
    assert set(table.period) == REQUIRED | {
        f"{y}H{h}" for y in [2024, 2025, 2026] for h in [1, 2]
    }
    assert set(table.cohort) == {"v33"}
    worst = 0.0
    for key, q in table.groupby("period"):
        keep = dates_of(days, key)
        n = keep.sum()
        active = dates_of(z.race_date, key)
        assert q.days.eq(n).all()
        assert (
            q.rows.eq(active.sum()).all()
            and q.races.eq(z.race_id[active].nunique()).all()
        )
        assert (
            q.higher.eq((ratio[active] > 1.5).sum()).all()
            and q.lower.eq((ratio[active] < 2 / 3).sum()).all()
        )
        assert q.market_races.eq(z.race_id[active & np.isfinite(ratio)].nunique()).all()
        w = np.random.default_rng(45821).multinomial(n, np.full(n, 1.0 / n), size=4000)
        w = np.vstack((np.ones(n), w))
        counts = w @ denom[keep]
        scores = {a: sample(w, counts, stats[a][keep]) for a in arms}
        for r in q.itertuples():
            first = scores[r.reference]
            last = scores[r.arm]
            d = last - first
            lo, hi = np.quantile(d[1:], [0.025, 0.975], axis=0)
            observed = np.array(
                [
                    [getattr(r, f"{m}_{s}") for m in METRICS]
                    for s in ("base", "new", "delta", "lo", "hi")
                ]
            )
            expected = np.array([first[0], last[0], d[0], lo, hi])
            assert np.isfinite(expected).all() and np.isfinite(observed).all()
            worst = max(worst, float(np.max(np.abs(expected - observed))))
            move = np.abs(
                z[r.reference + "_win"].to_numpy()[active]
                - z[r.arm + "_win"].to_numpy()[active]
            )
            assert abs(move.max() - r.max_win_change) < 1e-12
    assert worst < 1e-11, worst
    return dict(rows=len(table), max_error=worst)


def verify_decisions(df, arms):
    table = pd.read_csv(DEC).set_index(["reference", "arm"])
    assert table.index.is_unique
    valid = df[df.period.isin(REQUIRED)]
    assert set(valid.reference) == set(REF)
    assert set(arms) - set(REF) == set(valid.arm) - set(REF)
    by = valid.groupby(["reference", "arm"])
    assert set(by.groups) == set(table.index)
    assert by.size().eq(len(REQUIRED)).all()
    assert {(a, b) for a in REF for b in set(arms) - set(REF)}.issubset(by.groups)
    passing = []
    for pair, q in by:
        result = table.loc[pair]
        strict = q[[k + "_delta" for k in METRICS[:3]]].lt(0).all(axis=1)
        ok = strict & q.market_pp_delta.lt(0)
        exact = q[q.period.eq("late")].exact2_market_pp_delta.item()
        assert ok.sum() == result.passed and strict.all() == result.strict_three
        eligible = bool(ok.all() and exact < 0)
        assert eligible == result.eligible
        if eligible:
            passing.append(pair)
    return sorted(a for a in arms if all((ref, a) in passing for ref in REF))


def direction(source):
    q = source[source.v33_win.between(0.05, 0.10, inclusive="right")].copy()
    delta = q.v33_joint5_win - q.v33_win
    q["year"] = q.race_date.str[:4]
    q["direction"] = np.select([delta > 0, delta < 0], ["up", "down"], default="same")
    q["loss_diff"] = q.win * np.log(q.v33_win / q.v33_joint5_win)
    stats = q.groupby(["year", "direction"]).agg(
        rows=("win", "size"),
        wins=("win", "sum"),
        actual=("win", "mean"),
        v33=("v33_win", "mean"),
        joint5=("v33_joint5_win", "mean"),
        total_nll_diff=("loss_diff", "sum"),
    )
    stats.to_csv(OUT / "direction.csv")


def enumerate_joint(frame, fit):
    """Independent ordered-triple IPF for the first race of each field size."""
    from itertools import permutations

    errors = []
    for rid in frame.drop_duplicates("field_size").race_id:
        q = frame[frame.race_id.eq(rid)]
        p = q[cols(REF[1])].to_numpy(float)
        base = q[cols(REF[0])].to_numpy(float)
        band = (base[:, 0] > 0.05) & (base[:, 0] <= 0.10)
        t = np.diff(p, prepend=0.0, axis=1)
        order = np.array(list(permutations(range(len(q)), 3)))
        joint = np.ones(len(order)) / len(order)

        def marginal(d, j):
            return np.bincount(order[:, j], weights=d)

        for _ in range(500):
            for j in range(3):
                joint *= (t[:, j] / marginal(joint, j))[order[:, j]]
            if max(abs(marginal(joint, j) - t[:, j]).max() for j in range(3)) < 1e-13:
                break
        else:
            raise ValueError(rid)
        for key, m in fit["models"].items():
            x = np.log(p / base) * 20
            if m["more"]:
                x = np.column_stack((x, np.log(p), band, band & (base[:, 0] > p[:, 0])))
            log_odds = ((x - m["mean"]) / m["sd"]).clip(-4, 4) @ m["beta"]
            prob = joint * np.exp(sum(log_odds[order[:, j], j] for j in range(3)))
            prob /= prob.sum()
            cum = np.column_stack([marginal(prob, j) for j in range(3)]).cumsum(1)
            for pct in [5, 20]:
                actual = q[cols(f"joint_{key}_{pct}")].to_numpy(float)
                want = (1 - pct / 100) * p + pct / 100 * cum
                errors.append(float(abs(want - actual).max()))
    assert max(errors) < 1e-10
    return max(errors), len(errors) // 8


def verify_slopes(train, fit):
    """Check bounded quadratic optima and half-year-favorable coefficient filters."""
    p = train[cols(REF[1])].to_numpy(float)
    b = train[cols(REF[0])].to_numpy(float)
    y = train[Y].to_numpy(float)
    band = np.digitize(b[:, 0], [0.05, 0.1, 0.2], right=True)
    race = train.race_id

    def field(a):
        return (
            pd.DataFrame(a, index=train.index).groupby(race).transform("sum").to_numpy()
        )

    share = p * (1 - p) / field(p * (1 - p))
    changes = []
    for j in range(4):
        d = 20 * (p - b) * (band == j)[:, None]
        changes.append(d - field(d) * share)
    x = np.stack(changes, axis=-1)
    hit = train.win.to_numpy(bool)
    slope = x[hit, 0, :] / p[hit, :1]
    error = 0.0
    for label, values in fit["weights"].items():
        kind, penalty = label.split("_")
        w = np.array(values)
        diff = w - 0.05
        g = slope.T @ (slope @ diff - 1) / len(slope) + float(penalty) / 1000 * diff
        if kind == "all":
            v = x[:, 1:, :].reshape(-1, 4)
            g += 20 / len(y) * v.T @ (v @ diff + (p[:, 1:] - y[:, 1:]).ravel())
        error = max(error, float(np.abs(w - np.clip(w - g, 0.0, 0.2)).max()))
    assert error < 1e-7
    step = train["ratio_6_100_joint5_top2"] - train.v33_joint5_top2
    half = train.race_date.str[:4] + np.where(
        train.race_date.str[5:7].lt("07"), "H1", "H2"
    )
    for tag, (direct, filtered) in fit["adaptive"].items():
        target = p[:, 1] - y[:, 1]
        if tag.startswith("second"):
            target = target - (p[:, 0] - y[:, 0])
        for idx, w in enumerate(direct):
            take = band == idx if len(direct) > 1 else np.ones(len(p), bool)
            d = step[take]
            u = target[take]
            gain = (u**2 - (d + u) ** 2).groupby(half[take]).sum()
            best = -(u @ d) / (d @ d + 2000 * (d**2).mean())
            assert abs(w - np.clip(best, 0.0, 1.0)) < 1e-11
            allow = len(gain) >= 2 and (gain > 0).sum() * 3 >= len(gain) * 2
            assert filtered[idx] == (w if allow else 0.0)
    return error


def verify_fits(z):
    proof = c.sealed(c.read(ROOT / "fits.json"), "fit_sha")
    plan = c.sealed(c.read(ROOT / "plan.json"), "plan_sha")
    assert proof["odds_invariant"] and proof["plan"] == plan["plan_sha"]
    assert proof["sha"] == c.file_sha(ROOT / "candidate.parquet")
    y = pd.concat([anchor(True), anchor()], ignore_index=True)
    ratio = pd.concat(
        [
            pd.read_parquet(
                PREVIOUS / f"{name}.parquet", columns=KEY + ["ratio_6_100_joint5_top2"]
            )
            for name in ["confirm", "predictions"]
        ],
        ignore_index=True,
    )
    y = y.merge(ratio, on=KEY, validate="one_to_one")
    y = y[y.field_size.ge(8)]
    evidence = {}
    assert len(proof["folds"]) == 6
    for stamp, fit in sorted(proof["folds"].items()):
        day = pd.Timestamp(stamp)
        end = str((day + pd.DateOffset(months=6)).date())
        start = str((day - pd.DateOffset(years=3)).date())
        cut = str((day - pd.Timedelta(days=8)).date())
        train = y[y.race_date.between(start, cut)]
        panel = z[
            z.race_date.between(stamp, end, inclusive="left") & z.field_size.ge(8)
        ]
        assert (
            train.race_date.min() == fit["first"]
            and train.race_date.max() == fit["last"]
        )
        assert train.race_id.nunique() == fit["races"]
        m = train.v33_win.between(0.05, 0.1, inclusive="right")
        down = train.v33_win > train.v33_joint5_win
        for k, flag in {"band": m, "up": m & ~down, "down": m & down}.items():
            q = train[flag]
            avg = q.v33_joint5_win.mean()
            ratio = (q.win.sum() / avg - len(q)) / (len(q) + 2000)
            assert fit["lifts"][k]["n"] == len(q)
            assert abs(fit["lifts"][k]["delta"] - ratio) < 1e-12
            assert abs(fit["lifts"][k]["lift"] - np.clip(ratio, 0, 0.04)) < 1e-12
        err, n = enumerate_joint(panel, fit)
        evidence[stamp] = dict(
            races=fit["races"],
            last=fit["last"],
            orders_checked_races=n,
            order_error=err,
            slope_error=verify_slopes(train, fit),
        )
    return evidence


def verify_refit(z):
    pipeline = ROOT / "refit"
    plan = c.sealed(c.read(pipeline / "plan.json"), "plan_sha")
    proof = c.sealed(c.read(pipeline / "predictions.json"), "pred_sha")
    output = c.sealed(c.read(ROOT / "predictions.json"), "pred_sha")
    assert plan["code"] == c.file_sha(
        Path(__file__).with_name("dirt_joint_refit_up.py")
    )
    assert proof["code"] == c.file_sha(Path(__file__).with_name("dirt_joint_refit.py"))
    assert proof["plan"] == plan["plan_sha"] and proof["odds_invariant"]
    assert proof["sha"] == c.file_sha(pipeline / "predictions.parquet")
    assert output["refit"] == proof["pred_sha"] and output["sha"] == c.file_sha(
        ROOT / "predictions.parquet"
    )
    fields = KEY + sum(map(cols, proof["arms"]), [])
    pd.testing.assert_frame_equal(
        z[fields],
        pd.read_parquet(pipeline / "predictions.parquet")[fields],
        check_exact=True,
    )
    saved = {}
    for arm, models in proof["folds"].items():
        if arm in {"refit_full", "refit_root"}:
            upper = c.sealed(c.read(pipeline / f"{arm}.json"), "up_sha")
            assert upper["up_sha"] == proof["up"][arm] and upper["odds_invariant"]
            assert upper["sha"] == c.file_sha(pipeline / f"{arm}.parquet")
            assert len(upper["conversion"]) == 12
            assert len(upper["legacy"]) == (6 if arm == "refit_full" else 0)
            for group in ["conversion", "legacy"]:
                for key, fit in upper[group].items():
                    assert pd.Timestamp(fit["last"]) <= pd.Timestamp(
                        key
                    ) - pd.Timedelta(days=8)
        checked = 0
        for key, fit in models.items():
            cutoff = pd.Timestamp(key) - pd.Timedelta(days=8)
            if arm != "refit32":
                assert pd.Timestamp(fit["last"]) <= cutoff
                assert fit["races"] == fit["podium"]["races"]
            if key >= "2024":
                pair = fit["specialists"]
                assert pd.Timestamp(pair["last"]) <= cutoff
                for k in ["second", "third"]:
                    assert not any("odds" in f or f in Y for f in pair[k]["features"])
                checked += 1
        assert checked == 6
        saved[arm] = checked
    return saved


def controls(z, source):
    """Rebuild the exploratory end-stage 5% from raw logits and distinct triples."""
    from .dirt_win33_audit import DIRECT, enumerate_orders

    path = DOC.with_name("dirt-joint-controls.csv")
    proof = c.sealed(c.read(ROOT / "diagnosis.json"), "diag_sha")
    assert proof["scores"] == c.file_sha(path)
    for d in [PREVIOUS, DIRECT]:
        stage = c.sealed(c.read(d / "stage.json"), "stage_sha")
        assert (
            stage["sha"] == c.file_sha(d / "stage.parquet") and stage["odds_invariant"]
        )
        data = pd.read_parquet(
            d / "stage.parquet",
            columns=KEY + (["logit1"] if d == PREVIOUS else ["logit2", "logit3"]),
        )
        z = z.merge(data, on=KEY, validate="one_to_one")
    for i, name in enumerate(["control", "ablation/predictions"]):
        file = ROOT / (name + ".parquet")
        card = c.sealed(c.read(file.with_suffix(".json")), "control_sha")
        assert (
            card["control_sha"] == proof["controls"][i]
            and card["sha"] == c.file_sha(file)
            and card["odds_invariant"]
        )
        z = z.merge(pd.read_parquet(file), on=KEY, validate="one_to_one")
    win = np.exp(z.logit1)
    first = win / win.groupby(z.race_id).transform("sum")
    mixed = z[cols("zero")].to_numpy(float)
    active = z.field_size.ge(8).to_numpy(bool)
    p = mixed.copy()
    p[active, 0] = first.to_numpy()[active]
    joint = enumerate_orders(z, p)
    expected = mixed.copy()
    expected[active] = 0.95 * mixed[active] + 0.05 * joint[active]
    other = z[cols("v33_joint5")].to_numpy(float) + 0.95 * (
        mixed - z[cols("v33")].to_numpy(float)
    )
    error = float(np.max(abs(expected - other)))
    assert error < 1e-12
    z[cols("end5")] = expected
    arms = verify_predictions(z, source)
    controls = pd.read_csv(path)
    trial = controls.loc[controls.arm.eq("end5")]
    assert len(trial) == 26
    good = trial[[m + "_delta" for m in METRICS[:4]]].lt(0).all(axis=1)
    assert good[trial.period.eq("all")].all()
    return dict(
        order_error=error,
        metrics=verify_metrics(z, arms, controls),
        scores=proof["scores"],
        failed={
            ref: trial.loc[
                (~good) & trial.reference.eq(ref) & trial.period.isin(REQUIRED),
                "period",
            ].tolist()
            for ref in REF
        },
    )


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--bands-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    source = anchor()
    direction(source)
    table = pd.DataFrame(bands(source))
    table.to_csv(OUT / "bands.csv", index=False)
    if args.bands_only:
        print(table.to_string(index=False))
        return
    path = ROOT / "predictions.parquet"
    z = pd.read_parquet(path)
    arms = verify_predictions(z, source)
    score = c.sealed(c.read(ROOT / "scores.json"), "score_sha")
    for k, p in {
        "scores": DOC,
        "decisions": DEC,
        "pred": ROOT / "predictions.json",
        "code": Path(__file__).with_name("dirt_joint_score.py"),
        "bands": DOC.with_name("dirt-joint-bands.csv"),
    }.items():
        assert score[k] == c.file_sha(p)
    frame = pd.read_csv(DOC)
    results = dict(
        controls=controls(z, source),
        fits=verify_fits(z),
        refit=verify_refit(z),
        direction=c.file_sha(OUT / "direction.csv"),
        metrics=verify_metrics(z, arms, frame),
        eligible=verify_decisions(frame, arms),
        code=c.file_sha(Path(__file__)),
        scores=c.file_sha(DOC),
        decisions=c.file_sha(DEC),
        predictions=c.file_sha(path),
        bands=c.file_sha(OUT / "bands.csv"),
    )
    assert results["eligible"] == score["eligible"]
    print(results)
    c.write(OUT / "audit.json", c.seal(results, "audit_sha"))


if __name__ == "__main__":
    main()
