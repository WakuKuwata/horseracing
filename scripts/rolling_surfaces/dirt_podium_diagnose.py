"""Decompose the recorded 2025 deterioration before designing any new weights."""

from pathlib import Path
import numpy as np
import pandas as pd

from . import flat_podium as old, flat_podium_score as scores

c, K, EVENTS, BASE = old.c, old.K, old.EVENTS, old.BASE
OUT = old.AR / "rolling-dirt-podium-v1"
DOC = c.ROOT / "docs/research/dirt-podium-diagnosis.csv"
TAG = "form_multi_48"
LOCK = TAG + "_b50"


def segments(z):
    yield "total", pd.Series("all", index=z.index)
    yield "age", pd.cut(z.age, [0, 3, 5, 100], labels=["2-3", "4-5", "6+"])
    yield (
        "distance",
        pd.cut(
            z.distance, [0, 1400, 1800, 5000], labels=["-1400", "1401-1800", "1801+"]
        ),
    )
    yield (
        "win",
        pd.cut(
            z.base_win,
            [0, 0.02, 0.05, 0.1, 0.2, 1],
            labels=["0-2", "2-5", "5-10", "10-20", "20+"],
        ),
    )
    rank = z.groupby("race_id").idm.rank(method="min", ascending=False)
    yield "idm_rank", pd.cut(rank, [0, 3, 7, 100], labels=["1-3", "4-7", "8+"])
    yield (
        "prior",
        pd.cut(z.previous_finish_order, [0, 3, 7, 100], labels=["1-3", "4-7", "8+"]),
    )
    yield (
        "days",
        pd.cut(z.previous_days_ago, [0, 28, 84, 9999], labels=["1-28", "29-84", "85+"]),
    )
    yield (
        "workout",
        pd.cut(
            z.workout_relative_index,
            [-np.inf, -0.5, 0.5, np.inf],
            labels=["low", "near", "high"],
        ),
    )


def main():
    OUT.mkdir(exist_ok=True)
    prior = c.sealed(c.read(old.OUT / "scores.json"), "score_sha")
    assert c.file_sha(scores.DOC) == prior["csv"]
    control = (
        pd.read_csv(scores.DOC)
        .query('surface=="dirt" and arm==@LOCK')
        .set_index("period")
    )
    z, _ = scores.prepared("dirt")
    rows = old.panel("dirt")
    attrs = [
        "age",
        "distance",
        "idm",
        "previous_finish_order",
        "previous_days_ago",
        "workout_relative_index",
    ]
    z = z.merge(rows[K + attrs], on=K, validate="one_to_one")
    b = z[BASE].to_numpy(float)
    p = (z[[TAG + "_" + k for k in EVENTS]].to_numpy(float) + b) / 2
    y = z[EVENTS].to_numpy(float)
    results = []
    for period, mask in scores.periods(z.race_date):
        for g in (1, -1):
            ix = mask & z.group.eq(g)
            n = int(ix.sum())
            before = (b[ix] - y[ix]).mean(0)
            after = (p[ix] - y[ix]).mean(0)
            assert (np.sign(before) == np.sign(after)).all()
            for label, series in segments(z):
                groups = series[ix].astype("string").fillna("unknown")
                for val, index in groups.groupby(groups).groups.items():
                    for j, event in enumerate(EVENTS):
                        change = p[index, j] - b[index, j]
                        effect = np.sign(before[j]) * change.sum() / n * 100 / 6
                        results.append(
                            dict(
                                period=period,
                                group="higher" if g == 1 else "lower",
                                feature=label,
                                level=val,
                                event=event,
                                rows=len(index),
                                races=z.race_id.loc[index].nunique(),
                                actual=y[index, j].mean(),
                                base=b[index, j].mean(),
                                fixed=p[index, j].mean(),
                                mean_change_pp=100 * change.mean(),
                                contribution_pp=effect,
                            )
                        )
    summary = pd.DataFrame(results)
    total = summary.groupby(["period", "feature"]).contribution_pp.sum().unstack()
    np.testing.assert_allclose(
        total,
        np.repeat(
            control.loc[total.index, ["market_pp_delta"]].to_numpy(),
            len(total.columns),
            axis=1,
        ),
        rtol=0,
        atol=1e-12,
    )
    summary.to_csv(DOC, index=False)
    c.write(
        OUT / "diagnosis.json",
        c.seal(
            dict(
                parent=prior["score_sha"],
                fixed=LOCK,
                code=c.file_sha(Path(__file__)),
                csv=c.file_sha(DOC),
            ),
            "diagnosis_sha",
        ),
    )
    table = (
        summary[summary.period.eq("2025")]
        .groupby(["feature", "level", "event"])
        .contribution_pp.sum()
        .unstack()
        .reindex(columns=EVENTS)
    )
    print(table.round(6).to_string())


if __name__ == "__main__":
    main()
