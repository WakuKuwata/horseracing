"""Which leader wins? Prior-year conditional softmax, retaining 'neither' as an outcome."""

from pathlib import Path

import numpy as np
import pandas as pd
from rider_inputs import KEY, OUT, PREV, SIM, check, save
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def original(x):
    for k, label in [("combined", "310"), ("old", "389")]:
        b = pd.read_csv(
            SIM / (k + "-favorite-ja.csv"),
            dtype={"レースID": str, "馬ID": str},
            usecols=["レースID", "馬番", "馬ID", "単勝", "判断時刻", "出典"],
        )
        b = b.rename(
            columns={
                "レースID": "race_id",
                "馬番": "horse_number",
                "馬ID": "horse_id",
                "単勝": "low",
                "出典": "source",
            }
        )
        q = (
            x[["race_id", "horse_number", "horse_id", "low", "source", "decision"]]
            .reset_index()
            .merge(b, validate="1:1")
        )
        assert (
            len(q) == len(b)
            and pd.to_timedelta(q.decision, unit="m")
            .dt.floor("s")
            .eq(pd.to_timedelta(q.判断時刻))
            .all()
        )
        x["old" + label] = x.index.isin(q["index"])
    return x


def inputs():
    check(OUT / "fit.json")
    inputs = pd.read_parquet(OUT / "forecast.parquet")
    x = pd.read_parquet(SIM / "forecasts.parquet")
    x = x.merge(
        inputs[KEY + list(inputs.columns.difference(x.columns))], on=KEY, validate="1:1"
    )
    x = original(x)
    x["day"] = pd.to_datetime(x.race_date)
    x["lead_diff"] = x.chance_led - x.chance_held
    x["led_shortfall"] = x.lead_rate - x.escape_full
    x["need"] = x.dependence.gt(0.05) & x.count0.ge(1) & x.trail_count.ge(2)
    x["flexible"] = (
        x.count0.gt(0)
        & x.trail_count.ge(2)
        & x.trail_top.ge(1 / 3)
        & x.dependence.le(0.05)
    )
    x["trap"] = x.need & x.led_shortfall.ge(0.10)
    x["early_change"] = x.front_full - x.front_base
    x["risk_change"] = x.trouble_full - x.trouble_base
    x["win_change"] = x.p_full - x.p_base
    x["protect"] = x.front_full - x.trouble_full
    x["joint_form"] = np.sqrt(x.p_full * x.p_mix)
    x["blend"] = x.joint_form / x.joint_form.groupby(x.race_id).transform("sum")
    x["severe"] = x.start_delay.ge(25) | x.cold_full.ge(0.35)
    return x


def three(d, m):
    return np.column_stack([d, m, 1 - d - m])


def design(a, arm):
    # Rider variables enter only in the full arm. No raw identities.
    x = pd.DataFrame(
        dict(
            side=a.dtop.astype(float),
            D_signal=np.log(a.d_p / a.market),
            market=np.log(a.market),
        )
    )
    if arm == "odds":
        return x
    x["base"] = np.log(a.p_base / a.market)
    x["lead"] = a.front_base
    x["bad"] = a.trouble_base
    x["slow"] = a.cold_base
    x["contest"] = a.fatigue
    x["advantage"] = a.change
    if arm == "base":
        return x
    x["power"] = np.log(a.p_full / a.p_base)
    x["conditional"] = np.log(a.p_mix / a.p_full)
    for k in "push changed push_diff start_delay start_idx gap_sd early_change risk_change dependence led_shortfall".split():
        x[k] = a[k]
    x["penalty"] = a.dependence * a.led_shortfall
    x["flexible"] = a.flexible.astype(float)
    x["start_x_lead"] = a.cold_full * a.habit
    return x


def estimate(tr, te, X, offset, y):
    means = np.nanmean(X[tr], axis=(0, 1))
    sd = np.nanstd(X[tr], axis=(0, 1))
    B = np.nan_to_num((X - means) / np.maximum(sd, 1.0e-5)).clip(-3, 3)
    B = np.concatenate([np.ones(B.shape[:-1] + (1,)), B], axis=2)
    penalty = np.full(B.shape[-1], 70.0)
    penalty[:4] = [15, 35, 40, 40]

    def calc(w, b):
        return offset[b] + np.c_[B[b] @ w, np.zeros(b.sum())]

    def objective(w):
        z = calc(w, tr)
        proba = softmax(z, axis=1)
        loss = (logsumexp(z, axis=1) - (z * y[tr]).sum(1)).sum()
        grad = np.einsum("ijk,ij->k", B[tr], (proba - y[tr])[:, :2])
        return loss + 0.5 * (penalty * w * w).sum(), grad + penalty * w

    r = minimize(objective, np.zeros(B.shape[-1]), method="L-BFGS-B", jac=True)
    assert r.success
    return softmax(calc(r.x, te), axis=1), r.x


def main():
    x = inputs()
    z = x[x.strict].copy()
    d = z[z.dtop].sort_values("race_id").reset_index(drop=True)
    m = z[z.fav].sort_values("race_id").reset_index(drop=True)
    assert d.race_id.equals(m.race_id) and len(d) == 1019

    # Outcomes are read solely for annual training rows, never for the choice year itself.
    def arr(k):
        return three(d[k], m[k])

    prior = arr("market")
    assert (prior > 0).all()
    coefficients = []
    out = {}
    folds = []
    for arm in ["odds", "base", "full"]:
        a = design(d, arm)
        X = np.stack([a, design(m, arm)], axis=1).astype(float)
        own = (
            arr("blend" if arm == "full" else "p_base") if arm != "odds" else arr("d_p")
        )
        fallback = 0.6 * prior + 0.2 * (arr("d_p") + own)
        scores = np.empty_like(prior)
        for yr in range(2021, 2027):
            end = (pd.Timestamp(yr, 1, 1) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
            tr = (d.source.eq("JRDB") & d.race_date.le(end)).to_numpy()
            te = d.year.eq(yr).to_numpy()
            if arm == "full":
                folds.append(
                    dict(year=yr, n=int(tr.sum()), n_test=int(te.sum()), end=end)
                )
            if tr.sum() < 150:
                scores[te] = fallback[te]
                continue
            labels = pd.read_parquet(
                PREV / "replay.parquet",
                columns=["race_id", "horse_id", "win"],
                filters=[("source", "=", "JRDB"), ("race_date", "<=", end)],
            )
            y = np.zeros_like(prior)
            wins = labels[labels.win].set_index("race_id").horse_id
            horses = d.loc[tr, "race_id"].map(wins)
            assert horses.notna().all()
            y[tr] = three(
                horses.eq(d.loc[tr, "horse_id"]).astype(int),
                horses.eq(m.loc[tr, "horse_id"]).astype(int),
            )
            scores[te], coef = estimate(tr, te, X, np.log(prior), y)
            coefficients.extend(
                dict(year=yr, arm=arm, feature=k, beta=b)
                for k, b in zip(["intercept"] + list(a.columns), coef, strict=True)
            )
        out[arm] = scores
    for arm, v in out.items():
        assert np.allclose(v.sum(1), 1) and (v > 0).all()
        for num, side in enumerate(["D", "M", "other"]):
            z[arm + "_" + side] = z.race_id.map(pd.Series(v[:, num], index=d.race_id))
        z["prob_" + arm] = np.select(
            [z.dtop, z.fav], [z[arm + "_D"], z[arm + "_M"]], default=np.nan
        )
    z["stronger"] = np.where(z.full_D.gt(z.full_M), "D", "M")
    z["margin"] = abs(z.full_D - z.full_M)
    z["chosen"] = (z.stronger.eq("D") & z.dtop) | (z.stronger.eq("M") & z.fav)
    z["lift"] = z.prob_full - z.prob_base
    z["ev"] = z.prob_full * z.low
    z["pair_share"] = z.prob_full / (z.full_D + z.full_M)
    z["confidence"] = z.full_D + z.full_M
    assert z.groupby("race_id").chosen.sum().eq(1).all()
    print(folds)
    print(z[z.chosen].groupby(["source", "stronger"]).margin.describe())
    z.to_parquet(OUT / "trust.parquet", index=False)
    x.to_parquet(OUT / "horses.parquet", index=False)
    pd.DataFrame(coefficients).to_csv(OUT / "coefficients.csv", index=False)
    save(
        "trust",
        [
            Path(__file__),
            OUT / "fit.json",
            OUT / "trust.parquet",
            OUT / "horses.parquet",
            OUT / "coefficients.csv",
            SIM / "old-favorite-ja.csv",
            SIM / "combined-favorite-ja.csv",
        ],
        folds=folds,
    )


if __name__ == "__main__":
    main()
