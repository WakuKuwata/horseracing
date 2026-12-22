"""Use only historical decision-time favorites from JRDB. Unchanged evaluation odds and D."""

from pathlib import Path

import numpy as np
import pandas as pd
import transfer_fit as a
from transfer_choice import matrix, model, softmax
from transfer_fit import OUT, check, key, save
from transfer_score import load, stats
from transfer_select import pick


def rerun(x):
    base = matrix(x)
    inter = "strength ability draw pace late habit slow near inner speed_edge similar closing front fast_finish".split()
    preds = []
    for yr in range(2024, 2027):
        tr = (
            x.source.eq("JRDB")
            & x.cut.le(pd.Timestamp(yr, 1, 1) - pd.Timedelta(days=7))
            & x.f_state.gt(0)
        )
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
    return pd.concat(preds)


def main():
    check(OUT / "followup.json")
    z, flags = load()
    x, _ = a.panel()
    x = x[x.usable & x.evaluate].reset_index(drop=True)
    q = rerun(x[~x.isfav].reset_index(drop=True))
    cols = a.s.eh.read(OUT / "fit.json")["inputs"]
    f = x[x.isfav]
    r = []
    folds = []
    for yr in range(2024, 2027):
        tr = f[
            f.cut.le(pd.Timestamp(yr, 1, 1) - pd.Timedelta(days=7))
            & f.source.eq("JRDB")
            & f.state.ge(0)
        ]
        te = f[f.year.eq(yr)]
        assert tr.year.max() < yr and tr.real.eq(1).all()
        folds.append(
            dict(
                year=yr,
                end=tr.race_date.max(),
                n=len(tr),
                loss=int(tr.state.gt(0).sum()),
                spent=int(tr.state.eq(2).sum()),
            )
        )
        m = a.fit(tr, cols, "state", 4)
        r.append(
            pd.DataFrame(
                a.predict(m, te, cols),
                index=te.race_id,
                columns=["hold", "lost", "spent", "other"],
            )
        )
    data = pd.concat(r)
    base = z[z.year.ge(2024)]
    u = base.drop(columns=["normal", "behind", "duel", "plain"]).merge(
        q, on=key, how="left", validate="1:1"
    )
    for k in data.columns:
        u["p_" + k] = u.race_id.map(data[k])
    for k in ["normal", "behind", "duel", "plain"]:
        u[k] = u[k].fillna(0)
    u["risk"] = u.p_lost + u.p_spent
    u["conditional"] = (u.p_lost * u.behind + u.p_spent * u.duel) / u.risk
    u["delta"] = u.conditional - u.normal
    u["combined"] = u.p_hold * u.isfav + u.p_other * u.normal + u.risk * u.conditional
    assert np.allclose(u.groupby("race_id").combined.sum(), 1)
    results = []
    for label, w in dict(mixed=base, observed=u).items():
        for source, b in w.groupby("source"):
            h = b[b.isfav & b.f_state.ge(0)]
            for subset, mask in dict(all=h.isfav, front=h.f_leading.eq(1)).items():
                s = h[mask]
                y = s.event.astype(int)
                n = y.sum()
                auc = (s.risk.rank()[s.event].sum() - n * (n + 1) / 2) / (
                    n * (len(s) - n)
                )
                results.append(
                    dict(
                        model=label,
                        source=source,
                        task=subset,
                        n=len(s),
                        auc=auc,
                        high=s[s.risk.ge(0.15)].event.mean(),
                        low=s[s.risk.lt(0.15)].event.mean(),
                        brier=((s.risk - y) ** 2).mean(),
                    )
                )
            c = b[b.event & b.win]
            results.append(
                dict(
                    model=label,
                    source=source,
                    task="adverse",
                    n=len(c),
                    nll=-np.log(c.conditional).mean(),
                    plain=-np.log(c.plain).mean(),
                    market=-np.log(c.q_market).mean(),
                )
            )
            possible = (~b.isfav) & b.role_runs.gt(0) & b.delta.ge(0.005)
            p = possible & b.low.between(3, 20) & b.d_rank.le(7)
            b = b.copy()
            b["adjusted"] = b.low * (b.d_p + b.risk * b.delta)
            for tag, m in dict(
                primary=p & b.risk.ge(0.15),
                selected=p & b.p_spent.ge(0.025),
                extra=possible
                & b.risk.ge(0.15)
                & b.f_d_rank.gt(1)
                & b.d_ev.between(0.5, 1),
            ).items():
                g = b.loc[pick(b, m, "adjusted" if tag == "extra" else "conditional")]
                for k, d in dict(old=g[~g.fresh], fresh=g[g.fresh]).items():
                    results.append(
                        dict(model=label, source=source, task=tag + "_" + k, **stats(d))
                    )
    res = pd.DataFrame(results)
    print(folds)
    print(
        res[res.source == "JRDB"][
            "model task n auc high low brier nll plain market hits roi".split()
        ]
        .round(4)
        .to_string(index=False)
    )
    res.to_csv(OUT / "sensitivity.csv", index=False)
    save(
        "sensitivity",
        [Path(__file__), OUT / "followup.json", OUT / "sensitivity.csv"],
        folds=folds,
    )


if __name__ == "__main__":
    main()
