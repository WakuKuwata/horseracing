"""Post-prediction paired assessment of the v33 follow-up variants."""

from pathlib import Path
import numpy as np
import pandas as pd
from . import dirt_second_score as score, dirt_top2_score as old
from .dirt_win33 import K, cols, c, OUT, PLAN

DOC = c.ROOT / "docs/research/dirt-win33.csv"
CONF = DOC.with_name("dirt-win33-confirm.csv")
TABLE = DOC.with_name("dirt-win33-decisions.csv")


def load(early):
    name = "confirm" if early else "predictions"
    proof = c.sealed(c.read(OUT / (name + ".json")), "pred_sha")
    assert (
        proof["sha"] == c.file_sha(OUT / (name + ".parquet"))
        and proof["odds_invariant"]
    )
    assert proof["stage"] == c.file_sha(OUT / "stage.json") and proof[
        "plan"
    ] == c.file_sha(OUT / "plan.json")
    assert PLAN == c.read(OUT / "plan.json")["plan"]
    z = pd.read_parquet(OUT / (name + ".parquet"))
    assert z.race_date.is_monotonic_increasing and not z.duplicated(K).any()
    prices, _, sha = score.prior.tables()
    z[cols("cap")] = z[cols("v33")].to_numpy(float)
    z = old.market(z, "v33", prices)
    return z, proof["arms"], sha


def compare(early):
    z, tags, sha = load(early)
    dates = z.race_date.drop_duplicates()
    values = {k: z[cols(k)].to_numpy(float) for k in tags}
    day = {k: score.daily(z, p) for k, p in values.items()}
    intervals = list(score.common.periods(dates))
    if early:
        intervals = [(k, sel) for k, sel in intervals if k.startswith("2023")]
    else:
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
        ref = "v33"
        for tag in tags:
            if tag == ref:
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
    return pd.DataFrame(rows), sha


def decision(df):
    for tag, x in df[df.period.isin(score.REQUIRED)].groupby("arm", sort=False):
        q = x.set_index("period")
        assert set(q.index) == set(score.REQUIRED)
        win = q.win_nll_delta
        unchanged = q.max_win_change.eq(0)
        ok = (
            (unchanged | win.lt(0))
            & q.top2_brier_delta.lt(0)
            & q.place_brier_delta.lt(0)
            & q.market_pp_delta.lt(0)
        )
        exact = q.loc["late", "exact2_market_pp_delta"]
        rec = dict(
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


def run():
    df, sha = compare(False)
    check, h = compare(True)
    assert h == sha and len(df) == 90 * 13 and len(check) == 69 * 3
    df.to_csv(DOC, index=False)
    check.to_csv(CONF, index=False)
    dec = pd.DataFrame(decision(df))
    dec.to_csv(TABLE, index=False)
    print(
        dec[
            dec.arm.str.startswith("v33_")
            | ~dec.arm.str.contains("_(?:win|up|joint)")
            | dec.passed.ge(5)
        ].to_string(index=False)
    )
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(
                source=c.file_sha(OUT / "predictions.json"),
                confirmation=c.file_sha(OUT / "confirm.json"),
                code=c.file_sha(Path(__file__)),
                prices=sha,
                metrics=c.file_sha(DOC),
                decisions=c.file_sha(TABLE),
                check=c.file_sha(CONF),
                eligible=dec.arm[dec.eligible].tolist(),
            ),
            "score_sha",
        ),
    )


if __name__ == "__main__":
    run()
