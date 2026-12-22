"""Diagnostic only: yearly logistic recalibration from prior-year JRDB out-of-year scores."""

from pathlib import Path

import numpy as np
import pandas as pd
from bend_analysis import masks
from bend_raw import KEY, OUT, check, save
from rider_score import ci
from scipy.special import expit, logit


def main():
    check(OUT / "analysis.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    labels = pd.read_parquet(OUT / "panel.parquet", columns=KEY + ["available"])
    v = x.merge(labels, on=KEY, validate="1:1")
    assert x[KEY].equals(v[KEY])
    m = masks(x)
    panel = v.target & v.source.eq("JRDB")
    fits = []
    yhat = x[KEY].copy()
    for key in ["reach", "convert", "behind"]:
        p = x["p_" + key].clip(1e-6, 1 - 1e-6)
        mat = np.column_stack([np.ones(len(x)), logit(p), x.d_rank - 5.5])
        truth = x[key].to_numpy(float)
        yhat[key + "_cal"] = np.nan
        for year in range(2024, 2027):
            tr = panel & v.available.le(pd.Timestamp(year, 1, 1)) & x[key].notna()
            te = x.target & x.year.eq(year)
            assert v.loc[tr, "year"].max() < year
            a = mat[tr]
            b = truth[tr]
            prior = np.array([0.0, 1.0, 0.0])
            beta = prior.copy()
            for _ in range(15):
                prob = expit(a @ beta)
                h = a.T @ (a * (prob * (1 - prob))[:, None]) + np.eye(3)
                beta -= np.linalg.solve(h, a.T @ (prob - b) + beta - prior)
            yhat.loc[te, key + "_cal"] = expit(mat[te] @ beta)
            fits.append(
                dict(
                    label=key,
                    year=year,
                    n=len(a),
                    through=v.loc[tr, "race_date"].max(),
                    coefs=beta.tolist(),
                )
            )
    yhat["joint_cal"] = yhat.reach_cal * yhat.convert_cal
    yhat["total_cal"] = yhat.joint_cal + (1 - yhat.reach_cal) * yhat.behind_cal
    rows = []
    for tag, flag in dict(
        target=x.target,
        A=m["A"],
        ABC=m["ABC"],
        r45=x.target & x.d_rank.le(5),
        r67=x.target & x.d_rank.ge(6),
    ).items():
        for key in ["reach", "convert", "behind", "joint", "total"]:
            t = "win" if key == "total" else key
            z = x[flag & panel & x.year.ge(2024) & x[t].notna()]
            p = z["p_" + key]
            q = yhat.loc[z.index, key + "_cal"]
            assert q.notna().all()
            g = z[t].astype(float)
            diff = (p - g) ** 2 - (q - g) ** 2
            lo, hi = ci(z, diff)
            rows.append(
                dict(
                    scope=tag,
                    label=key,
                    n=len(z),
                    actual=g.mean(),
                    raw=p.mean(),
                    adjusted=q.mean(),
                    brier=((p - g) ** 2).mean(),
                    new_brier=((q - g) ** 2).mean(),
                    gain=diff.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "calibration.csv", index=False)
    yhat.to_parquet(OUT / "recalibrated.parquet", index=False)
    save(
        "calibration",
        [
            Path(__file__),
            OUT / "analysis.json",
            OUT / "calibration.csv",
            OUT / "recalibrated.parquet",
        ],
        fits=fits,
    )


if __name__ == "__main__":
    main()
