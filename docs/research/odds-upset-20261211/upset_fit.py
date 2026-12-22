"""Annual offset logistic models for a D upset and the conditional winner outside the top three."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from home_raw import KEY, check, s
from run_panel import OUT as PANEL
from scipy.optimize import minimize
from scipy.special import expit, logit
from upset_prior import OUT, SW, D, abc


def save(name, paths, **kwargs):
    s.eh.write(
        OUT / (name + ".json"),
        dict(**kwargs, hashes={str(p): s.eh.sha(p) for p in paths}),
    )


def panel():
    paths = [PANEL / "panel.json", SW / "selection.json", SW / "export.json"]
    for path in paths:
        check(path)
    cols = "age field_size cls distance track_code carried_weight draw previous_days_ago relative_idm_rank form_time_gap_km_mean3 prev_finish trip_change surface_pair past_top runs expected_pos rival_fast reach_avg late_fastest_avg hist_sustained_avg hist_burst_avg wet hill straight".split()
    spec = s.eh.read(paths[0])
    assert set(cols) <= set(spec["base"] + spec["extra"])
    q = pd.read_parquet(
        PANEL / "panel.parquet",
        columns=KEY + cols + ["real_finish", "year", "available", "evaluate"],
    )
    q = q[q.year.lt(2026) | q.evaluate].copy()
    tape = pd.read_parquet(SW / "decision.parquet", columns=KEY + ["d_p", "d_rank"])
    forecast = []
    for year in range(2020, 2026):
        folder = (OUT if year == 2020 else D) / str(year) / "D"
        rec = json.loads((folder / "run.json").read_text())
        pred = folder / "predictions.parquet"
        assert (
            abc.sha(pred) == rec["hashes"][pred.name]
            and rec["calibration_year"] == year - 1
            and rec["training_last_day"] < str(year - 1)
        )
        paths.extend([pred, folder / "run.json"])
        forecast.append(
            pd.read_parquet(pred, columns=KEY + ["p_win"]).rename(
                columns={"p_win": "d_p"}
            )
        )
    forecast.append(tape[tape.race_date.ge("2026")][KEY + ["d_p"]])
    q = (
        q.merge(pd.concat(forecast), on=KEY, validate="1:1", how="left")
        .sort_values(["race_id", "horse_number"])
        .reset_index(drop=True)
    )
    g = q.groupby("race_id")
    assert (
        q.d_p.gt(0).all()
        and np.allclose(g.d_p.sum(), 1)
        and (g.horse_id.transform("size") == q.field_size).all()
    )
    q["d_rank"] = g.d_p.rank(method="min", ascending=False)
    r = q[q.evaluate][KEY + ["d_rank", "d_p"]].merge(tape, on=KEY, validate="1:1")
    assert (
        len(r) == len(tape) == 59600
        and (r.d_rank_x == r.d_rank_y).all()
        and (r.d_p_x == r.d_p_y).all()
    )
    q["won"] = q.real_finish.eq(1).astype(float)
    assert g.won.sum().eq(1).all() and g.available.nunique().eq(1).all()
    q["outside"] = q.d_rank.gt(3)
    q["miss"] = (q.outside * q.won).groupby(q.race_id).transform("sum")
    q["base"] = q.d_p.where(q.outside, 0).groupby(q.race_id).transform("sum")
    assert (~q.outside).groupby(q.race_id).sum().eq(3).all()
    q["rest"] = q.d_p / q.base
    return q, paths


def features(q):
    head = q[~q.outside]
    tail = q[q.outside]
    hg = head.groupby("race_id")
    race = q.drop_duplicates("race_id").set_index("race_id")
    a = race[["field_size", "distance", "track_code", "wet", "straight", "hill"]].copy()
    a["debut"] = race.cls.eq(0)
    a["maiden"] = race.cls.eq(1)
    a["prior"] = logit(race.base)
    a["lead"] = hg.d_p.max()
    a["third_gap"] = hg.d_p.min() - tail.groupby("race_id").d_p.max()
    a["mid"] = q.d_p.where(q.d_rank.between(4, 7), 0).groupby(q.race_id).sum()
    for c in "runs past_top relative_idm_rank prev_finish previous_days_ago expected_pos rival_fast reach_avg late_fastest_avg form_time_gap_km_mean3".split():
        a["leader_" + c] = hg[c].mean()
    a["front_count"] = head.expected_pos.lt(0.35).groupby(head.race_id).sum()
    a["position_spread"] = hg.expected_pos.std()
    b = tail[
        "age carried_weight draw previous_days_ago relative_idm_rank form_time_gap_km_mean3 prev_finish trip_change surface_pair past_top runs expected_pos rival_fast reach_avg late_fastest_avg hist_sustained_avg hist_burst_avg".split()
    ].copy()
    b["prior"] = np.log(tail.rest)
    b["rank"] = tail.d_rank
    b["short_front"] = tail.distance.le(1400) * tail.reach_avg
    b["lead_competition"] = tail.reach_avg * tail.race_id.map(a.front_count)
    b["late_pressure"] = tail.late_fastest_avg * tail.race_id.map(a.front_count)
    b["similarity"] = abs(tail.expected_pos - tail.race_id.map(a.leader_expected_pos))
    b["weak_top"] = tail.base * np.log(tail.rest)
    b["new"] = tail.cls.eq(0) * np.log(tail.rest)
    return race, tail, a, b


def fit(data, z, train, test, conditional):
    x = z.astype(float)
    mu = x[train].mean().fillna(0)
    scale = x[train].std().replace(0, 1).fillna(1)
    x = ((x - mu) / scale).fillna(0).clip(-3, 3).to_numpy()
    x = np.column_stack([np.ones(len(x)), x])
    reg = 200 if conditional else 350
    if conditional:
        target = data.won.to_numpy()
        offset = np.log(data.rest.to_numpy())

        def prob(v, index):
            groups = pd.factorize(data.loc[index, "race_id"])[0]
            p = np.exp(v)
            return p / np.bincount(groups, weights=p)[groups]

        groups = pd.factorize(data.loc[train, "race_id"])[0]
    else:
        target = data.miss.to_numpy()
        offset = logit(data.base.to_numpy())
    X = x[train]
    y = target[train]
    off = offset[train]

    def loss(w):
        v = off + X @ w
        if conditional:
            e = np.exp(v)
            norm = np.bincount(groups, weights=e)
            p = e / norm[groups]
            value = np.log(norm).sum() - y @ v
        else:
            p = expit(v)
            value = np.logaddexp(0, v).sum() - y @ v
        return value + reg * w @ w / 2, X.T @ (p - y) + reg * w

    res = minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    assert res.success, res.message
    v = offset[test] + x[test] @ res.x
    result = prob(v, test) if conditional else expit(v)
    return result, dict(
        fields=list(z.columns),
        mean=mu.tolist(),
        scale=scale.tolist(),
        coef=res.x.tolist(),
        penalty=reg,
    )


def main():
    q, paths = panel()
    race, tail, a, b = features(q)
    folds = []
    out = []
    for year in range(2021, 2027):
        cutoff = pd.Timestamp(year, 1, 1)
        tr = race.available.lt(cutoff)
        te = race.evaluate & race.year.eq(year)
        rel = tail.available.lt(cutoff) & tail.miss.eq(1)
        use = tail.evaluate & tail.year.eq(year)
        assert race[tr].year.max() < year and tail[rel].year.max() < year
        assert tail.loc[rel, "won"].sum() == race.loc[tr, "miss"].sum()
        pred, ar = fit(race, a, tr, te, False)
        share, br = fit(tail, b, rel, use, True)
        t = tail.loc[use, KEY + ["d_rank", "d_p", "base", "rest"]].copy()
        t["upset"] = t.race_id.map(pd.Series(pred, index=race.index[te]))
        t["share"] = share
        t["joint"] = t.upset * t.share
        assert np.allclose(t.groupby("race_id").share.sum(), 1)
        assert np.allclose(
            t.groupby("race_id").joint.sum(), t.groupby("race_id").upset.first()
        )
        out.append(t)
        fold = dict(
            year=year,
            last=race.loc[tr, "race_date"].max(),
            available=str(race.loc[tr, "available"].max()),
            train=int(tr.sum()),
            upsets=int(race.loc[tr, "miss"].sum()),
            test=int(te.sum()),
            race=ar,
            horse=br,
        )
        folds.append(fold)
        print(
            year, fold["last"], fold["train"], fold["upsets"], fold["test"], flush=True
        )
    pred = pd.concat(out, ignore_index=True)
    assert pred.race_id.nunique() == 4030 and len(pred) == 59600 - 3 * 4030
    pred.to_parquet(OUT / "pred.parquet", index=False)
    save(
        "fit",
        [
            Path(__file__),
            Path(__file__).with_name("upset_prior.py"),
            *paths,
            OUT / "pred.parquet",
        ],
        folds=folds,
    )


if __name__ == "__main__":
    main()
