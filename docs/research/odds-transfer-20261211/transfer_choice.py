"""Within-race conditional choice, ridge-shrunk interactions for two adverse favorite states."""

from pathlib import Path

import numpy as np
import pandas as pd
import transfer_fit as a
from scipy.optimize import minimize
from transfer_fit import OUT, check, key, save


def matrix(x):
    late = x.form_last3f_frac_mean3
    pace = x.pace
    raw = dict(
        strength=x.ref_win,
        ability=x.relative_idm_rank,
        gap=x.idm_vs_field,
        time=x.form_time_gap_km_mean3.clip(-3, 5),
        age=x.age,
        rest=np.log1p(x.previous_days_ago),
        gain=x.past_gain,
        top=x.past_top,
        win=x.past_win,
        draw=x.draw,
        pace=pace,
        late=late,
        habit=x.habit,
        slow=x.slow_rate,
        press=x.press_late,
        near=x.shares_lane.astype(float),
        led=x.led_slow,
        inner=x.draw_diff.lt(0).astype(float),
        speed_edge=x.speed_diff.lt(-0.1).astype(float),
        similar=x.speed_diff.abs().lt(0.1).astype(float),
        closing=x.later.gt(0.18).astype(float),
        front=pace.le(1 / 3).astype(float),
        fast_finish=late.le(1 / 3).astype(float),
        inertia=x.form_finish_gain_frac_mean3,
        change=x.trip_change.clip(-600, 600),
        unknown=x.recent_pos.isna().astype(float),
    )
    for k in ["pace", "late", "slow", "strength", "ability", "front", "habit", "draw"]:
        for j, h in dict(
            dirt=x.track_code.eq(2),
            short=x.short,
            fwd=x.f_leading.eq(1),
            pressure=x.f_rival_fast.ge(4),
            outside=x.f_draw.gt(0.65),
        ).items():
            raw[k + "_" + j] = raw[k] * h
    return pd.DataFrame(raw).astype(float)


def softmax(v, idx):
    offsets = np.r_[0, np.flatnonzero(np.diff(idx)) + 1]
    u = np.exp(v - np.maximum.reduceat(v, offsets)[idx])
    return u / np.bincount(idx, u)[idx]


def model(x, y, idx, penalty):
    def objective(b):
        p = softmax(x @ b, idx)
        return -np.log(p[y == 1]).sum() + 0.5 * penalty @ (b * b), x.T @ (
            p - y
        ) + penalty * b

    res = minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-11, maxiter=400),
    )
    assert res.success, res.message
    return res.x


def main():
    check(OUT / "fit.json")
    x, _ = a.panel()
    x = x[x.usable & ~x.isfav].reset_index(drop=True)
    base = matrix(x)
    inter = "strength ability draw pace late habit slow near inner speed_edge similar closing front fast_finish".split()
    preds = []
    coef = []
    for yr in range(2021, 2027):
        tr = x.cut.le(pd.Timestamp(yr, 1, 1) - pd.Timedelta(days=7)) & x.f_state.gt(0)
        te = x.evaluate & x.year.eq(yr)
        z = base[tr]
        m = z.mean()
        sd = z.std().clip(lower=0.05)
        X = ((base - m) / sd).fillna(0).clip(-4, 4)
        g = x.loc[tr, "race_id"]
        ix = pd.factorize(g)[0]
        assert (np.diff(ix) >= 0).all()
        y = x.loc[tr, "won"].to_numpy(float)
        assert np.all(np.bincount(ix, y) == 1)
        b = X[tr].to_numpy()
        j = X.loc[tr, inter].to_numpy()
        state = x.loc[tr, "f_state"].to_numpy()
        hs = np.c_[b, j * (state == 1)[:, None], j * (state == 2)[:, None]]
        penalty = np.repeat([25.0, 120.0, 120.0], [b.shape[1], j.shape[1], j.shape[1]])
        pars = model(hs, y, ix, penalty)
        bi = pars[: b.shape[1]]
        u, v = np.split(pars[b.shape[1] :], 2)
        comp = model(b, y, ix, penalty[: len(bi)])
        q = x.loc[te, key].copy()
        gid = pd.factorize(q.race_id)[0]
        mat = X[te].to_numpy()
        xt = X.loc[te, inter].to_numpy()
        overall = mat @ bi
        for k, p in dict(
            plain=mat @ comp,
            normal=overall,
            behind=overall + xt @ u,
            duel=overall + xt @ v,
        ).items():
            q[k] = softmax(p, gid)
        preds.append(q)
        coef.extend(
            dict(year=yr, term=k, behind=c, duel=d)
            for k, c, d in zip(inter, u, v, strict=True)
        )
        print(yr, len(q), flush=True)
    z = pd.read_parquet(OUT / "predictions.parquet").merge(
        pd.concat(preds), how="left", on=key, validate="1:1"
    )
    for k in ["normal", "behind", "duel", "plain"]:
        assert z[k].isna().eq(z.isfav).all()
        z[k] = z[k].fillna(0)
    z["adverse"] = z.p_lost * z.behind + z.p_spent * z.duel
    z["conditional"] = z.adverse / z.risk
    z["delta"] = z.conditional - z.normal
    z["change"] = z.delta * z.risk
    z["combined"] = z.isfav * z.p_hold + z.adverse + z.p_other * z.normal
    z["baseline"] = z.isfav * z.p_hold + (1 - z.p_hold) * z.plain
    assert np.allclose(z.groupby("race_id").combined.sum(), 1)
    assert np.allclose(z.groupby("race_id").delta.sum(), 0)
    pd.DataFrame(coef).to_csv(OUT / "interaction.csv", index=False)
    z.to_parquet(OUT / "choice.parquet", index=False)
    save(
        "choice",
        [
            Path(__file__),
            OUT / "fit.json",
            OUT / "choice.parquet",
            OUT / "interaction.csv",
            OUT / "exclusions.csv",
        ],
    )


if __name__ == "__main__":
    main()
