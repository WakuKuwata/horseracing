"""Rebuild PL marginals by enumeration and audit selected calendar-period scores."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from .dirt_end5_history import source, K, cols, EVENTS, c, OUT, up
from .dirt_end5_history_score import DOC, score


def run():
    meta = c.sealed(c.read(OUT / "predictions.json"), "pred_sha")
    assert meta["code"] == c.file_sha(Path(__file__).with_name("dirt_end5_history.py"))
    assert meta["sha"] == c.file_sha(OUT / "predictions.parquet")
    upper = c.sealed(c.read(OUT / "upper.json"), "up_sha")
    assert upper["up_sha"] == meta["upstream"]
    for book in [
        upper["fits"]["legacy"],
        upper["fits"]["conversion"],
        meta["basefits"],
        meta["common"],
        meta["refit"],
    ]:
        for stamp, event in book.items():
            assert event["last"] <= up.cuts(stamp)[1]
    z = pd.read_parquet(OUT / "predictions.parquet")
    source_data = source()
    prior = source_data[source_data.race_date.ge("2022")].reset_index(drop=True)
    np.testing.assert_array_equal(prior[K + EVENTS], z[K + EVENTS])
    data = prior[["logit1", "logit2", "logit3"]].to_numpy(float)
    q = z[cols("v33")].to_numpy(float, copy=True)
    for idx in z.groupby("race_id").indices.values():
        if len(idx) < 8:
            continue
        a, b, d = softmax(data[idx], axis=0).T
        mass = a[:, None, None] * b[None, :, None] * d[None, None, :]
        i, j, k = np.ogrid[: len(a), : len(a), : len(a)]
        mass[(i == j) | (j == k) | (i == k)] = 0
        den = (1 - b[:, None]) * (1 - d[:, None] - d[None, :])
        np.fill_diagonal(den, 1.0)
        mass /= den[:, :, None]
        q[idx] = np.stack(
            [mass.sum((1, 2)), mass.sum((0, 2)), mass.sum((0, 1))], axis=1
        ).cumsum(1)
    disparity = []
    for base, tag in [("v33", "v33_joint5"), ("zero", "end5")]:
        raw = 0.95 * z[cols(base)].to_numpy(float) + 0.05 * q
        delta = abs(raw - z[cols(tag)].to_numpy(float)).max()
        assert delta < 1e-13
        disparity.append(float(delta))
    loss = (z.end5_place - z.place.astype(float)) ** 2 - (
        z.v33_place - z.place.astype(float)
    ) ** 2
    frames = []
    for year in ["all", "2022", "2023"]:
        sel = (
            z.race_date.ge("2022")
            if year == "all"
            else z.race_date.str.startswith(year)
        )
        rows = z[sel]
        bands = pd.cut(rows.v33_place, bins=[0, 0.1, 0.2, 0.4, 0.6, 0.8, 1])
        for label, x in rows.groupby(bands, observed=True):
            frames.append(
                dict(
                    year=year,
                    bin=str(label),
                    rows=len(x),
                    real=x.place.mean(),
                    base=x.v33_place.mean(),
                    end5=x.end5_place.mean(),
                    contribution=loss[x.index].sum() / len(rows),
                )
            )
    report = pd.DataFrame(frames)
    path = DOC.with_name("dirt-end5-history-bands.csv")
    report.to_csv(path, index=False)
    print(report[report.year.eq("all")].to_string(index=False))
    prices, _, sha = score.prior.tables()
    merged = z.merge(prices, how="left", on=K, validate="one_to_one")
    complete = (
        merged.odds10_win.gt(0).fillna(False).groupby(merged.race_id).transform("all")
    )
    market = 1 / merged.odds10_win
    prob = market / market.groupby(merged.race_id).transform("sum")
    merged["high"] = complete & (merged.v33_win > 1.5 * prob)
    merged["low"] = complete & (merged.v33_win * 1.5 < prob)

    def measures(x, tag):
        p = x[cols(tag)].to_numpy(float)
        y = x[EVENTS].to_numpy(float)
        loss = ((p - y) ** 2).mean(axis=0)
        err = [(p - y)[x[k].to_numpy(bool)].mean(axis=0) for k in ("high", "low")]
        return np.array(
            [
                -np.log(p[y[:, 0] == 1, 0]).mean(),
                loss[1],
                loss[2],
                abs(np.array(err)).mean() * 100,
                np.mean(((p - y)[:, 1] - (p - y)[:, 0]) ** 2),
                np.mean(abs(np.diff(err, axis=1)[:, 0])) * 100,
            ]
        )

    table = pd.read_csv(DOC)
    diff = []
    for r in table.itertuples():
        sel = (
            merged.race_date.ge("2022")
            if r.period == "all"
            else merged.race_date.str.startswith(r.period[:4])
        )
        if "H" in r.period:
            sel &= merged.race_date.str[5:7].lt("07").eq(r.period[-1] == "1")
        t = merged[sel]
        assert r.higher == t.high.sum() and r.lower == t.low.sum()
        actual = measures(t, r.arm) - measures(t, r.reference)
        diff.append(
            float(
                abs(
                    actual - np.array([getattr(r, k + "_delta") for k in score.METRICS])
                ).max()
            )
        )
    assert max(diff) < 1e-12
    print("maximum deviations", max(disparity), max(diff))
    c.write(
        OUT / "audit.json",
        c.seal(
            dict(
                code=c.file_sha(Path(__file__)),
                pred=meta["pred_sha"],
                table=c.file_sha(DOC),
                prices=sha,
                bands=c.file_sha(path),
                max_p=max(disparity),
                max_score=max(diff),
            ),
            "audit_sha",
        ),
    )


if __name__ == "__main__":
    run()
