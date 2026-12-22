"""Pre-race features, chronological relative accuracy fits, and fixed ticket rules."""

from pathlib import Path

import numpy as np
import pandas as pd
import select_horse as h

OUT = h.OUT.with_name("odds-trust-20261211-v1")
ROOT = OUT.parent
FILES = [
    ROOT / "stable-refinement300-20261130-v1/features.parquet",
    ROOT / "stable-refinement300-20261130-v1/morning-replay/morning-features.parquet",
    ROOT / "odds-abc-20261211-v1/december.parquet",
]
CLASS = {
    "A1": "新馬",
    "A3": "未勝利",
    "05": "1勝",
    "10": "2勝",
    "16": "3勝",
    "OP": "オープン",
}
PLAN = [
    "Freeze 8 models, D151, T15; JRDB development through 2023 and later 2024+, JRA separate.",
    "One additional horse per race. Top disagreement duel excludes market ties and D on either side.",
    "Accuracy: ridge forecasts of model-minus-market winner log share (all races) and top hit "
    "difference (duels). Prior years only from 2023, fixed through 2023 fit as sensitivity.",
    "Main learned decision on duels: pick higher predicted hit rate if gap >5pp else abstain. "
    "Compare 0,10pp, log threshold .02. Compare order/gaps, add stability, then race context.",
    "Fixed historical hypotheses: two/changed and D1-3 gap>=3 120<EV<=200 pick best D rank; "
    "two/reversed and market lead>5pp pick favourite. Wide: prior233 one best D rank, market first on overlap.",
    "Compare 8-model-vs-market log accuracy in each group. Evaluate wide/focused restricted by learned "
    "agreement. Compare counterfactual buys within identical races, year, day interval, source.",
    "New beyond prior372: on remaining duels pick one side and one gate per side on 2021-23 only, "
    "min 30 bets, 5 wins, positive stressed net after removing largest payment. Skip conflicting signals.",
]
KEY = ["race_id", "race_date", "horse_id", "horse_number"]
CONTEXT = ["distance", "field_size", "venue_code", "track_code", "joken_code"]
SIDES = ["model", "market", "skip"]


def data():
    z, y = h.load()
    attrs = pd.concat(
        [pd.read_parquet(f, columns=KEY + CONTEXT) for f in FILES], ignore_index=True
    )
    u = z[KEY].merge(attrs, on=KEY, how="left", validate="1:1")
    assert u[KEY].equals(z[KEY]) or (u[KEY].to_numpy() == z[KEY].to_numpy()).all()
    assert not u[CONTEXT].isna().any().any()
    assert u.groupby("race_id")[CONTEXT].nunique().eq(1).all().all()
    assert u.field_size.eq(z.field_n).all()
    raw = pd.read_parquet(h.s.prev.SRC)
    assert raw[KEY].equals(z[KEY])
    z["first_votes"] = raw[[k + "_rank" for k in h.s.ARMS]].eq(1).sum(axis=1)
    z["fav5"] = (
        z.two & z.order.eq("reverse") & z.market_rank.eq(1) & (z.q1 - z.q2).gt(0.05)
    )
    z["changed"] = z.focus & ~z.tie & z.overlap2.lt(2)
    z["prior372"] = z.prior233 | z.fav5
    assert (z.loc[z.changed, "prior233"]).all() and not (z.D & z.prior372).any()
    r = (
        z.drop_duplicates("race_id")
        .set_index("race_id")[
            [
                "race_date",
                "source",
                "decision",
                "two",
                "model",
                "market_shape",
                "order",
                "tie",
                "avg1",
                "avg2",
                "avg3",
                "q1",
                "q2",
                "q3",
                "overlap2",
                "shape_votes",
                "pair_agree",
                "model_lead",
                "swing",
                "pair_diff",
                "D_race",
            ]
        ]
        .join(u.drop_duplicates("race_id").set_index("race_id")[CONTEXT])
    )
    r["surface"] = r.track_code.astype(int).map({1: "芝", 2: "ダート"})
    r["class_name"] = r.joken_code.map(CLASS)
    r["band"] = pd.cut(
        r.distance.astype(int),
        [0, 1400, 1800, 10000],
        labels=["〜1400m", "1401〜1800m", "1801m〜"],
    )
    r["size_band"] = pd.cut(
        r.field_size.astype(int),
        [0, 12, 15, 25],
        labels=["〜12頭", "13〜15頭", "16頭〜"],
    )
    assert r[["class_name", "surface", "band", "size_band"]].notna().all().all()
    r["market_lead"] = r.q1 - r.q2
    r["gap23"] = r.avg2 - r.avg3
    r["qgap23"] = r.q2 - r.q3
    r["total_variation"] = z["diff"].abs().groupby(z.race_id).sum() / 2
    r["same_shape"] = r.model.eq(r.market_shape)
    r["top3_overlap"] = (
        (z.avg_rank.le(3) & z.market_rank.le(3)).groupby(z.race_id).sum()
    )
    r["mean_cv3"] = z.cv.where(z.avg_rank.le(3)).groupby(z.race_id).mean()
    for side, flag in [("model", z.avg_rank.eq(1)), ("market", z.market_rank.eq(1))]:
        pick = (
            z[flag]
            .sort_values("horse_number")
            .drop_duplicates("race_id")
            .set_index("race_id")
        )
        for col in [
            "first_votes",
            "cv",
            "rank_span",
            "avg_rank",
            "market_rank",
            "mean",
            "market",
            "D",
            "horse_number",
        ]:
            r[side + "_" + col] = pick[col]
    r["duel"] = (
        ~r.tie
        & r.model_horse_number.ne(r.market_horse_number)
        & ~r.model_D
        & ~r.market_D
    )
    r["prior_race"] = r.index.isin(z.loc[z.prior372, "race_id"])
    r["year"] = r.race_date.str[:4].astype(int)
    # Winner labels are isolated from decision features.
    assert y.win.groupby(z.race_id).sum().eq(1).all()
    w = z[y.win].set_index("race_id").reindex(r.index)
    targets = pd.DataFrame(
        {
            "log": np.log(w["mean"] / w.market),
            "hit": w.avg_rank.eq(1).astype(float) - w.market_rank.eq(1).astype(float),
        }
    )
    return z, y, r, targets


def features(r):
    base = [
        "avg1",
        "q1",
        "model_lead",
        "market_lead",
        "gap23",
        "qgap23",
        "swing",
        "pair_diff",
        "total_variation",
        "overlap2",
        "top3_overlap",
        "same_shape",
        "model_market",
        "market_mean",
    ]
    stable = [
        "mean_cv3",
        "shape_votes",
        "pair_agree",
        "model_first_votes",
        "market_first_votes",
        "model_cv",
        "market_cv",
        "model_rank_span",
        "market_rank_span",
    ]

    def cat(names):
        return pd.get_dummies(r[names].astype(str), dtype=float)

    x = pd.concat([r[base], cat(["order", "model", "market_shape"])], axis=1).astype(
        float
    )
    x["two_rev"] = (r.two & r.order.eq("reverse")).astype(float)
    x["two_rev_gap"] = x.two_rev * r.market_lead
    x["two_change"] = (r.two & ~r.tie & r.overlap2.lt(2)).astype(float)
    s = pd.concat([x, r[stable]], axis=1).astype(float)
    full = pd.concat(
        [
            s,
            r[["field_size", "distance"]],
            cat(["surface", "band", "class_name", "venue_code"]),
        ],
        axis=1,
    ).astype(float)
    assert np.isfinite(full.to_numpy()).all()
    return dict(base=x, stable=s, full=full)


def forecast(r, targets):
    res = pd.DataFrame(index=r.index)
    fits = {}
    for block, xx in features(r).items():
        for kind in ["log", "hit"]:
            name = block + "_" + kind
            res[name] = np.nan
            for year in range(2023, 2027):
                train = r.source.eq("JRDB") & r.year.lt(year)
                if kind == "hit":
                    train &= r.duel
                xx0 = xx.loc[train]
                center = xx0.mean()
                scale = xx0.std(ddof=0).replace(0, 1)
                x = ((xx0 - center) / scale).to_numpy()
                target = targets.loc[train, kind].to_numpy()
                beta = np.linalg.solve(
                    x.T @ x + len(x) * np.eye(x.shape[1]),
                    x.T @ (target - target.mean()),
                )
                pred = target.mean() + ((xx - center) / scale).to_numpy() @ beta
                eligible = r.year.eq(year)
                if kind == "hit":
                    eligible &= r.duel
                res.loc[eligible, name] = pred[eligible]
                if year == 2024 and block == "full":
                    res["fixed_" + kind] = np.where(
                        r.year.ge(2024) & (r.duel if kind == "hit" else True),
                        pred,
                        np.nan,
                    )
                fits[f"{name}_{year}"] = dict(
                    n=int(train.sum()),
                    last=r.loc[train, "race_date"].max(),
                    cols=xx.columns.tolist(),
                    center=center.tolist(),
                    scale=scale.tolist(),
                    coef=beta.tolist(),
                    intercept=float(target.mean()),
                )
                assert fits[f"{name}_{year}"]["last"] < str(year)
    return res, fits


def rules(r):
    return {
        "all": r.duel,
        "two": r.two,
        "other": ~r.two,
        "reverse": r.order.eq("reverse"),
        "changed": r.overlap2.lt(2),
        "fav5": r.market_lead.gt(0.05),
        "tight_market": r.market_lead.le(0.05),
        "model5": r.model_lead.gt(0.05),
        "tight_model": r.model_lead.le(0.05),
        "stable": r.shape_votes.ge(6),
        "split": r.shape_votes.lt(6),
        "cv_low": r.mean_cv3.le(0.06),
        "cv_high": r.mean_cv3.gt(0.06),
        "turf": r.surface.eq("芝"),
        "dirt": r.surface.eq("ダート"),
        "short": r.distance.le(1400),
        "middle": r.distance.between(1401, 1800),
        "long": r.distance.gt(1800),
        "debut": r.joken_code.eq("A1"),
        "maiden": r.joken_code.eq("A3"),
        "won": ~r.joken_code.isin(["A1", "A3"]),
        "small": r.field_size.le(12),
        "large": r.field_size.ge(16),
    }


def choose(z, y, r):
    early = r.source.eq("JRDB") & r.year.lt(2024) & r.duel & ~r.prior_race
    stats = {}
    picks = {}
    for side, col in [("model", "avg_rank"), ("market", "market_rank")]:
        idx = z[col].eq(1) & z.race_id.isin(r.index[early])
        t = y[idx].set_axis(z.loc[idx, "race_id"])
        assert t.index.is_unique and len(t) == early.sum()
        scores = stats[side] = {}
        for k, flag in rules(r).items():
            b = t[flag.reindex(t.index)]
            net = int(b.paid.sum() - len(b) * 100)
            scores[k] = dict(
                n=len(b),
                wins=int(b.win.sum()),
                net=net,
                stress=net - (int(b.paid.max()) if len(b) else 0),
            )
        eligible = [
            k
            for k, v in scores.items()
            if v["n"] >= 30 and v["wins"] >= 5 and v["stress"] > 0
        ]
        picks[side] = max(
            eligible,
            key=lambda k: (scores[k]["stress"], scores[k]["net"]),
            default=None,
        )
    return dict(stats=stats, picks=picks)


if __name__ == "__main__":
    z, y, r, targets = data()
    scores, fits = forecast(r, targets)
    selection = choose(z, y, r)
    OUT.mkdir(exist_ok=False)
    scores.to_csv(OUT / "predictions.csv", float_format="%.16g")
    paths = [
        Path(__file__),
        h.s.prev.SRC,
        *FILES,
        OUT / "predictions.csv",
        *[Path(module.__file__) for module in (h, h.c, h.s, h.s.prev, h.s.top)],
    ]
    h.s.prev.write(
        OUT / "plan.json",
        dict(
            plan=PLAN,
            selection=selection,
            fits=fits,
            hashes={str(p): h.c.a.sha(p) for p in paths},
        ),
    )
    print(selection["picks"], r.groupby(["source", "year"]).duel.agg(["size", "sum"]))
