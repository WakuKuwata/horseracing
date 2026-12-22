"""Fixed v33 market cohorts in the 2022-23 chronological check."""

from pathlib import Path
import pandas as pd
import numpy as np
from .dirt_end5_history import OUT, c, cols, K
from .dirt_joint_score import old, score, REFS

DOC = c.ROOT / "docs/research/dirt-end5-history.csv"


def compare(z, tags):
    dates = z.race_date.drop_duplicates()
    values = {k: z[cols(k)].to_numpy(float) for k in tags}
    day = {k: score.daily(z, p) for k, p in values.items()}

    intervals = [("all", dates.ge("2022"))]
    intervals.extend(
        (key, v)
        for key, v in score.common.periods(dates)
        if key[:4] in ("2022", "2023")
    )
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


def run():
    info = c.sealed(c.read(OUT / "predictions.json"), "pred_sha")
    path = OUT / "predictions.parquet"
    assert info["sha"] == c.file_sha(path) and info["odds_invariant"]
    z = pd.read_parquet(path)
    assert not z.duplicated(K).any() and z.race_date.is_monotonic_increasing
    prices, _, sha = score.prior.tables()
    z[cols("cap")] = z[cols("v33")].to_numpy(float)
    z = old.market(z, "v33", prices)
    q = compare(z, info["arms"])
    assert len(q) == 7 * 4
    q.to_csv(DOC, index=False)
    print(
        q.loc[
            q.arm.eq("end5"),
            [
                "reference",
                "period",
                "days",
                "races",
                "rows",
                "market_races",
                "higher",
                "lower",
            ]
            + [s + "_delta" for s in score.METRICS],
        ].to_string(index=False, float_format="%.8f")
    )
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(
                sha=c.file_sha(DOC),
                prices=sha,
                pred=info["pred_sha"],
                code=c.file_sha(Path(__file__)),
            ),
            "score_sha",
        ),
    )


if __name__ == "__main__":
    run()
