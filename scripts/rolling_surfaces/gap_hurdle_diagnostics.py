"""Retrospective contrasts on adopted hurdle forecasts, isolated from inference."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import false_discovery_control

from .gap_hurdle import ROOT, OUT, PREFIX, K
from .market_progress import groups, c

SRC = ROOT / "market-progress-v1"
EVENTS = ["win", "top2", "place"]
BANDS = [0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 1]


def data():
    receipt = c.sealed(c.read(SRC / "report.json"), "report_sha")
    assert c.file_sha(SRC / "adopted.parquet") == receipt["predictions"]
    assert c.file_sha(SRC / "prices.parquet") == receipt["prices"]
    inputs = pd.read_parquet(OUT / "hurdle.parquet")
    # Treat floating point noise around cutoffs (e.g. differences of means) as ties.
    fields = inputs.columns[inputs.columns.str.startswith(PREFIX)]
    inputs[fields] = inputs[fields].round(10)
    z = pd.read_parquet(SRC / "adopted.parquet", filters=[("surface", "=", "obstacle")])
    z = z.merge(inputs, on=K, validate="one_to_one")
    assert len(z) == len(inputs) == 3777
    prices = pd.read_parquet(SRC / "prices.parquet", columns=K + ["odds10_win"])
    z = z.merge(prices, on=K, how="left", validate="one_to_one")
    z = z.rename(columns=lambda k: k.removeprefix(PREFIX))
    z["priced"] = z.odds10_win.notna()
    assert z.groupby("race_id").priced.nunique().max() == 1
    assert z.priced.sum() == 1337 and z[z.priced].odds10_win.min() >= 1
    inv = 1 / z.odds10_win
    z["market"] = inv / inv.groupby(z.race_id).transform("sum")
    z["side"] = groups(z.new_win, z.market)
    z["band"] = pd.cut(z.new_win, BANDS, labels=False)
    z["year"] = z.race_date.str[:4]
    z["gap"] = 100 * (z.market - z.new_win)
    for k in EVENTS:
        z[k + "_error"] = 100 * (z[k] - z["new_" + k])
    return z


def rules(z):
    # Every threshold has a denominator. Missing histories do not form a reference group.
    limits = {
        "jump_starts": [1, 2, 3, 4, 8, 12],
        "idm_rank": [2, 4, 8],
        "idm_tie_size": [2, 5],
        "idm_gap": [0, 0.5],
        "idm_change": [0, 1],
        "promoted": [1],
        "last_merit": [0.5, 0.8],
        "mean_merit": [0.5, 0.8],
        "last_clock": [0, 0.5],
        "mean_clock": [0, 0.5],
        "last_late": [0.75],
        "closing": [0.1],
        "completion": [1],
        "clock_change": [0, 0.5],
        "rank_change": [0, 0.2],
        "log_rest": [0, round(np.log(3), 10)],
        "opp_step": [0, 0.5],
        "best_step": [0.5],
        "form_step": [0],
        "proven_step": [0.03],
        "last_margin": [-0.25],
        "open_form": [0.3],
        "rider_last": [1],
        "venue_last": [1],
        "near_last": [1],
        "distance_delta": [-100, 100, 300],
        "last_par": [0, 0.5],
        "par_mean": [0, 0.5],
        "early": [0.75],
        "advance": [0.1],
        "late_avg": [0],
        "past_top3_rate": [0.33, 0.50],
        "clock_scatter": [0.5],
        "form_scatter": [0.25],
        "clock_peak": [0.7],
        "form_peak": [0.9],
        "clock_peak_gap": [0.5],
        "form_peak_gap": [0.25],
        "clock_edge_vs_rivals": [0],
        "debut_share": [0.33],
        "senior_share": [0.5],
        "rider_n": [2, 4],
        "venue_n": [1, 2],
        "near_n": [2],
        "rider_form": [0.65],
        "venue_form": [0.65],
        "near_form": [0.65],
        "rider_hist_n": [100, 175],
        "rider_hist_rank_value": [0.55],
        "rider_hist_done": [0.96],
        "rider_hist_top3": [0.3, 0.4],
        "rider_home_n": [15, 30],
        "rider_home_top3": [0.3, 0.4],
        "rider_home_done": [0.95],
        "rider_class_n": [50],
        "rider_class_top3": [0.3, 0.4],
        "rider_class_done": [0.96],
    }
    for feature, cuts in limits.items():
        a = z[feature]
        ok = a.notna()
        if feature in {"rider_n", "venue_n", "near_n"}:
            ok &= z.jump_starts.gt(0)
        if feature.startswith("rider_home_") and not feature.endswith("_n"):
            ok &= z.rider_home_n.ge(10)
        if feature.startswith("rider_class_") and not feature.endswith("_n"):
            ok &= z.rider_class_n.ge(25)
        for threshold in cuts:
            yield f"{feature}>={threshold:.4g}", a.ge(threshold), ok
    for group, ok in {
        "debut": z.jump_starts.eq(0),
        "one_two": z.jump_starts.between(1, 2),
        "senior": z.jump_starts.ge(3),
        "idr1_3": z.idm_rank.le(3),
        "idr4plus": z.idm_rank.ge(4),
        "rider_switch": z.rider_last.eq(0),
        "rider_stay": z.rider_last.eq(1),
        "venue_change": z.venue_last.eq(0),
        "rest84": z.log_rest.ge(round(np.log(3), 10)),
    }.items():
        for k, t in [
            ("rider_hist_top3", 0.3),
            ("rider_class_top3", 0.3),
            ("rider_hist_done", 0.96),
            ("mean_clock", 0),
            ("last_par", 0),
            ("log_rest", round(np.log(3), 10)),
            ("last_late", 0.75),
            ("closing", 0.1),
            ("idm_tie_size", 2),
            ("opp_step", 0),
        ]:
            if group == "rest84" and k == "log_rest":
                continue
            mask = ok & z[k].notna()
            if k == "rider_class_top3":
                mask &= z.rider_class_n.ge(25)
            if mask.any():
                yield f"{group}/{k}>={t:.4g}", z[k].ge(t), mask


def compare(z, on, use, columns, fine=False):
    # Stratified contrast with overlap weights. Within a stratum every positive
    # gets weight n0 / n, every negative -n1 / n. Center scores per arm before
    # forming fixed-weight day-cluster standard errors.
    q = z.loc[use]
    band = np.ceil(q.new_win * 100) if fine else q.band
    g = (band + 101 * q.op).to_numpy(int)
    level_count = 2 * 202
    a = on[use].to_numpy(int)
    counts = np.bincount(2 * g + a, minlength=level_count).reshape(-1, 2)
    overlap = np.minimum(*counts.T) >= 5
    valid = overlap[g]
    if np.bincount(a[valid], minlength=2).min() < 15:
        return {}
    y = q[columns].to_numpy(float)
    c = 2 * g + a
    pooled = np.maximum(1, counts.sum(1))
    w = valid * (a - counts[g, 1] / pooled[g])
    w /= w[a == 1].sum()
    assert abs(w.sum()) < 1e-10
    d = w @ y
    stats = np.zeros((level_count, len(columns)))
    np.add.at(stats, c, y)
    size = counts[g, a, None]
    residuals = (y - stats[c] / size) / np.sqrt(1 - 1 / np.maximum(size, 5))
    idx, dates = pd.factorize(q.race_date)
    influence = np.zeros((len(dates), len(columns)))
    np.add.at(influence, idx, w[:, None] * residuals)
    s = np.linalg.norm(influence, axis=0)
    n = np.bincount(a[valid], minlength=2)
    out = {
        "a": int(n[1]),
        "b": int(n[0]),
        "a_races": int(q.race_id[valid & (a == 1)].nunique()),
        "b_races": int(q.race_id[valid & (a == 0)].nunique()),
        "days": int(q.race_date[valid].nunique()),
        "races": int(q.race_id[valid].nunique()),
    }
    for name, delta, se in zip(columns, d, s, strict=True):
        out[name] = float(delta)
        out[name + "_se"] = float(se)
        out[name + "_p"] = float(2 * ndtr(-abs(delta) / se)) if se > 0 else 1.0
    return out


def summarize(z, by):
    rows = []
    for keys, q in z.groupby(by, observed=True):
        row = dict(zip(by, keys, strict=True))
        row.update(
            n=len(q),
            races=q.race_id.nunique(),
            days=q.race_date.nunique(),
            market=q.market.mean(),
        )
        for k in EVENTS:
            row["p_" + k] = q["new_" + k].mean()
            row["obs_" + k] = q[k].mean()
            row["count_" + k] = int(q[k].sum())
        rows.append(row)
    return json.loads(pd.DataFrame(rows).to_json(orient="records"))


def run():
    z = data()
    priced = z.priced
    records = []
    columns = ["gap", *[k + "_error" for k in EVENTS]]
    for name, flag, eligible in rules(z):
        for span, bands in [
            ("p05_10", z.band.eq(2)),
            ("p05_15", z.band.isin([2, 3])),
            ("full", z.band.notna()),
        ]:
            use = eligible & bands
            primary = compare(z, flag, use & priced, columns)
            if min(primary.get("a", 0), primary.get("b", 0)) < 30:
                continue
            row = dict(rule=name, span=span, **primary)
            for prefix, scope in [
                ("before", priced & z.year.lt("2026")),
                ("last", priced & z.year.eq("2026")),
                ("op", priced & z.op.eq(1)),
                ("a3", priced & z.op.eq(0)),
                ("without", ~priced),
                ("all", z.race_id.notna()),
                ("fine", priced),
            ]:
                part = compare(
                    z,
                    flag,
                    use & scope,
                    columns if prefix not in {"without", "all"} else columns[1:],
                    fine=prefix == "fine",
                )
                row.update({prefix + "_" + k: v for k, v in part.items()})
            records.append(row)
    df = pd.DataFrame(records)
    df["aligned"] = np.logical_and.reduce([df.gap * df[k] > 0 for k in columns[1:]])
    df["aligned_unpriced"] = df["aligned"] & np.logical_and.reduce(
        [df.gap * df["without_" + k] > 0 for k in columns[1:]]
    )
    # Exploratory stability check only. These slices overlap.
    keep = df["aligned_unpriced"].copy()
    for part in ("fine", "before", "last", "a3", "op"):
        keep &= np.logical_and.reduce(
            [df.gap * df[part + "_" + k] > 0 for k in columns]
        )
        df["through_" + part] = keep.copy()
    p = df[[c + "_p" for c in columns]].to_numpy().ravel()
    df[[c + "_bh" for c in columns]] = false_discovery_control(p, method="bh").reshape(
        len(df), -1
    )
    detail = z[z.priced & z.band.isin([2, 3])]
    focus = z[z.band.isin([2, 3]) & z.opp_step.notna()].copy()
    focus["strong"] = focus.opp_step.ge(0)
    focus["stay"] = focus.rider_last.eq(1)
    focus["experienced"] = focus.jump_starts.ge(3)
    followup = {}
    for label, sel in (
        ("stay", focus.stay),
        ("experienced", focus.experienced),
        ("both", focus.stay & focus.experienced),
    ):
        followup[label] = summarize(focus[sel], ["priced", "strong"])
        for key, scope in (
            ("not_promoted", z.promoted.eq(0)),
            ("no_idm_ties", z.idm_tie_size.eq(1)),
            ("large", z.opp_step.abs().ge(0.5)),
            ("small", z.opp_step.abs().lt(0.5)),
        ):
            use = z.index.isin(focus.index[sel]) & z.priced & scope
            followup[label + "_" + key] = compare(z, z.opp_step.ge(0), use, columns)
    result = dict(
        followup=followup,
        bands=BANDS,
        coverage=summarize(z, ["year", "priced", "op"]),
        bands_by_side=summarize(z[z.priced], ["band", "side"]),
        yearly_core=summarize(detail, ["year", "band", "side"]),
        class_core=summarize(detail, ["op", "band", "side"]),
        rules=json.loads(df.to_json(orient="records")),
    )
    (OUT / "hurdle-diagnostics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    short = [
        "rule",
        "span",
        "a",
        "b",
        "a_races",
        "b_races",
        "days",
        "races",
        *columns,
        *[k + "_bh" for k in columns],
        "aligned",
        "aligned_unpriced",
        *[k for k in df if k.startswith("through_")],
    ]
    for prefix in ("before", "last", "op", "a3", "all", "without", "fine"):
        short += [
            prefix + "_" + k for k in ["a", "b", *columns] if prefix + "_" + k in df
        ]
    df[short].round(6).to_csv(Path("docs/research/gap-hurdle-rules.csv"), index=False)
    print(
        df.groupby("span").agg(
            tests=("rule", "size"),
            matches=("aligned", "sum"),
            checks=("aligned_unpriced", "sum"),
        )
    )


if __name__ == "__main__":
    run()
