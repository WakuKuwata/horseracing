"""Freeze all forecasts before joining group diagnostics and paired scores."""

from pathlib import Path
import numpy as np
import pandas as pd
from . import dirt_second_score as score, dirt_top2_score as old
from .dirt_joint import OUT, LIVE, REF, EVENTS, c, cols, K, CONTRACT, read

DOC = c.ROOT / "docs/research/dirt-joint.csv"
TABLE = DOC.with_name("dirt-joint-decisions.csv")
BANDS = DOC.with_name("dirt-joint-bands.csv")
REFS = [LIVE, REF]


def collect():
    source, hashes = read()
    plan = c.sealed(c.read(OUT / "plan.json"), "plan_sha")
    assert plan["contract"] == CONTRACT and plan["sources"] == hashes
    assert plan["code"] == c.file_sha(Path(__file__).with_name("dirt_joint.py"))
    fit = c.sealed(c.read(OUT / "fits.json"), "fit_sha")
    assert fit["plan"] == plan["plan_sha"] and fit["odds_invariant"]
    path = OUT / "candidate.parquet"
    assert fit["sha"] == c.file_sha(path)
    base = K + EVENTS + ["field_size"] + cols(LIVE) + cols(REF)
    z = pd.read_parquet(path, columns=base + sum(map(cols, fit["arms"]), []))
    pd.testing.assert_frame_equal(
        z[base],
        source.loc[source.race_date.ge("2024"), base].reset_index(drop=True),
        check_exact=True,
    )
    extra = OUT / "refit/predictions.parquet"
    proof = c.sealed(c.read(extra.with_suffix(".json")), "pred_sha")
    assert proof["sha"] == c.file_sha(extra) and proof["odds_invariant"]
    assert set(proof["arms"]) == {"refit32", "refit30", "refit_root", "refit_full"}
    new = pd.read_parquet(extra, columns=K + sum(map(cols, proof["arms"]), []))
    assert len(new) == len(z)
    full = z.merge(new, on=K, validate="one_to_one")
    np.testing.assert_array_equal(full[K], z[K])
    tags = REFS + fit["arms"] + list(proof["arms"])
    small = full.field_size.lt(8)
    starts = np.flatnonzero(~full.race_id.duplicated())
    totals = np.add.reduceat(full[EVENTS].to_numpy(float), starts, axis=0)
    for tag in tags:
        pred = full[cols(tag)].to_numpy(float)
        assert pred.min() > 0 and pred.max() < 1 and np.diff(pred, axis=1).min() >= 0, (
            tag
        )
        np.testing.assert_allclose(
            np.add.reduceat(pred, starts, axis=0), totals, atol=1e-10, rtol=0
        )
        np.testing.assert_array_equal(
            pred[small], full.loc[small, cols(LIVE)].to_numpy(float)
        )
    path = OUT / "predictions.parquet"
    full.to_parquet(path, index=False)
    c.write(
        OUT / "predictions.json",
        c.seal(
            dict(
                sha=c.file_sha(path),
                arms=tags,
                odds_invariant=True,
                refit=proof["pred_sha"],
                fit=fit["fit_sha"],
            ),
            "pred_sha",
        ),
    )
    return tags


def compare(z, tags):
    dates = z.race_date.drop_duplicates()
    values = {k: z[cols(k)].to_numpy(float) for k in tags}
    day = {k: score.daily(z, p) for k, p in values.items()}
    intervals = list(score.common.periods(dates))
    intervals.append(("late", dates.ge("2025-07-01")))
    rows = []
    for key, mask in intervals:
        sel = z.race_date.isin(dates[mask]).to_numpy()
        q = z.loc[sel, K + ["group"]]
        n = int(mask.sum())
        weights = np.vstack(
            [
                np.ones(n),
                np.random.default_rng(45821).multinomial(
                    n, np.full(n, 1 / n), size=score.common.DRAWS
                ),
            ]
        )
        metrics = {
            k: score.metrics(weights @ a[mask.to_numpy()]) for k, a in day.items()
        }
        info = dict(
            period=key,
            cohort="v33",
            days=n,
            races=q.race_id.nunique(),
            rows=len(q),
            market_races=q[q.group.ne(2)].race_id.nunique(),
            higher=q.group.eq(1).sum(),
            lower=q.group.eq(-1).sum(),
        )
        for ref in REFS:
            for tag in tags:
                if tag in REFS:
                    continue
                diff = metrics[tag] - metrics[ref]
                assert np.isfinite(diff).all()
                lo, hi = np.quantile(diff[1:], [0.025, 0.975], axis=0)
                move = np.abs(values[tag][sel] - values[ref][sel])
                changed = (move > 1e-13).any(1)
                rec = dict(
                    **info,
                    arm=tag,
                    reference=ref,
                    changed_rows=int(changed.sum()),
                    changed_races=q[changed].race_id.nunique(),
                    max_win_change=move[:, 0].max(),
                )
                for k, vals in zip(
                    score.METRICS,
                    zip(metrics[ref][0], metrics[tag][0], diff[0], lo, hi, strict=True),
                    strict=True,
                ):
                    for label, v in zip(
                        ("base", "new", "delta", "lo", "hi"), vals, strict=True
                    ):
                        rec[k + "_" + label] = v
                rows.append(rec)
    return pd.DataFrame(rows)


def decision(df):
    for (ref, tag), x in df[df.period.isin(score.REQUIRED)].groupby(
        ["reference", "arm"], sort=False
    ):
        q = x.set_index("period")
        assert set(q.index) == set(score.REQUIRED)
        win = q.win_nll_delta
        ok = (
            win.lt(0)
            & q.top2_brier_delta.lt(0)
            & q.place_brier_delta.lt(0)
            & q.market_pp_delta.lt(0)
        )
        exact = q.loc["late", "exact2_market_pp_delta"]
        rec = dict(
            reference=ref,
            arm=tag,
            passed=int(ok.sum()),
            failed=",".join(q.index[~ok]),
            strict_three=(
                win.lt(0) & q.top2_brier_delta.lt(0) & q.place_brier_delta.lt(0)
            ).all(),
            eligible=bool(ok.all() and exact < 0),
        )
        for period in ["all", "late"]:
            for m in score.METRICS:
                rec[f"{period}_{m}"] = q.loc[period, m + "_delta"]
        yield rec


def bands(z, tags):
    q = z[z.v33_win.between(0.05, 0.1, inclusive="right")]
    for name, frame in [("all", q), *q.groupby(q.race_date.str[:4])]:
        for direction, sel in [
            ("all", frame),
            ("raised", frame[frame.v33_joint5_win > frame.v33_win]),
            ("lowered", frame[frame.v33_joint5_win < frame.v33_win]),
            ("equal", frame[frame.v33_joint5_win == frame.v33_win]),
        ]:
            if sel.empty:
                continue
            y = sel.win.to_numpy(float)
            for tag in tags:
                p = sel[tag + "_win"].to_numpy(float)
                yield dict(
                    period=name,
                    direction=direction,
                    arm=tag,
                    rows=len(sel),
                    races=sel.race_id.nunique(),
                    wins=int(y.sum()),
                    expected=p.sum(),
                    rate=y.mean(),
                    prob=p.mean(),
                    actual_minus_pred_pp=100 * (y - p).mean(),
                    brier=((p - y) ** 2).mean(),
                    winner_nll_sum=-np.log(p) @ y,
                )


def run():
    tags = collect()
    prices, _, sha = score.prior.tables()
    z = pd.read_parquet(OUT / "predictions.parquet")
    z[cols("cap")] = z[cols(LIVE)].to_numpy(float)
    z = old.market(z, LIVE, prices)
    df = compare(z, tags)
    assert len(df) == (len(tags) - 2) * 2 * 13
    df.to_csv(DOC, index=False)
    dec = pd.DataFrame(decision(df))
    dec.to_csv(TABLE, index=False)
    pd.DataFrame(bands(z, tags)).to_csv(BANDS, index=False)
    passed = dec.groupby("arm").eligible.all()
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(
                prices=sha,
                code=c.file_sha(Path(__file__)),
                pred=c.file_sha(OUT / "predictions.json"),
                scores=c.file_sha(DOC),
                bands=c.file_sha(BANDS),
                decisions=c.file_sha(TABLE),
                eligible=passed[passed].index.tolist(),
            ),
            "score_sha",
        ),
    )
    print(len(df), "rows", passed[passed].index.tolist())


if __name__ == "__main__":
    run()
