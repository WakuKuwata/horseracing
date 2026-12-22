"""Reproduce the exploratory decomposition from the repository root. No model fitting in production."""

import hashlib
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

D = Path("artifacts/jrdb-morning-dataset")
V = D / "purchase-volume-replay-20261205-v1"
R = D / "single-win-expansion100-round2-20261211-v1"
A = D / "single-win-expansion100-five-year-20261205-v1"
K = ["day", "race_id"]
H = K + ["horse_id", "horse_number"]
START = "2021-12-12"
hashes = {}


def read(path, columns=None, sha=None):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha is not None:
        assert digest == sha
    hashes[str(path)] = digest
    return pd.read_parquet(path, columns=columns)


def rank_fields(x):
    x = x.copy()
    assert not x.duplicated(H).any()
    g = x.groupby(K)
    assert g.decision.nunique().eq(1).all() and g.source.nunique().eq(1).all()
    x["mr"] = g.p_win.rank(method="min", ascending=False)
    x["pr"] = g.low.rank(method="min")
    x["gap"] = x.pr - x.mr
    x["size_n"] = g.low.transform("size")
    x["q"] = (1 / x.low) / (1 / x.low).groupby([x.day, x.race_id]).transform("sum")
    x["win"] = x.paid.gt(0) & ~x.refund
    x["quote_paid"] = x.win * x.low * 100
    x["conversion"] = x.p_win / x.p_top3
    x["ev"] = [float(Decimal(str(p)) * Decimal(str(o))) for p, o in zip(x.p_win, x.low)]
    assert x.baseline.eq(x.ev > 1.2).all()
    x["chosen"] = (x.ev > 1.2) & (x.mr <= 3) & (x.gap >= 3)
    x["band"] = np.select([x.ev > 2, x.ev > 1.5], ["H", "M"], default="L")
    x["year"] = x.day.str[:4]
    x["venue"] = x.race_id.str[4:6]
    x["round_no"] = x.race_id.str[-2:].astype(int)
    return x


a = read(
    V / "extension-runner-fields.parquet",
    sha=json.loads((V / "report.json").read_text())["checksums"][
        "extension-runner-fields.parquet"
    ],
)
a = a[(a.slot == "t15") & (a.day < START)].copy()
obs = [read(V / f"obstacle-{y}.parquet", ["race_id"]) for y in range(2018, 2021)]
obs.append(
    read(D / "five-year-purchase-replay-20261205-v1/obstacle.parquet", ["race_id"])
)
a = a[~a.race_id.isin(pd.concat(obs).race_id)]
b = read(
    R / "paired-runner-evidence.parquet",
    sha="1c3a5b0ca0072fc11004635af97910fa371e53860980a6f3e1ddf5dd719e19cf",
)
x = rank_fields(
    pd.concat([a, b.query("surface=='flat' and slot=='t15'")], ignore_index=True)
)
jra = x.query("source=='JRA'").copy()
x = x.query("source=='JRDB'").copy()
assert not x.refund.any()
f = read(
    Path("artifacts/source-exclusive180/dataset-base/features77.parquet"),
    [
        "race_date",
        "race_id",
        "horse_number",
        "horse_id",
        "track_type",
        "distance",
        "race_class_canon",
        "going",
        "odds",
        "weight_diff",
        "finish_order",
        "prev_finish",
        "days_since_last",
        "age",
        "dist_change",
        "jockey_change",
        "career_starts",
        "frame",
        "prev_odds",
        "prev_track_type",
    ],
)
f["day"] = f.race_date.dt.strftime("%Y-%m-%d")
f = f[f.day >= "2018-01-01"]
out = D / "win-gap-attribution-20261211-v1"
supplement = pd.read_csv(out / "late.csv", dtype={"race_id": str, "horse_id": str})
hashes["late.csv"] = hashlib.sha256((out / "late.csv").read_bytes()).hexdigest()
f = pd.concat(
    [
        f.drop(columns="race_date"),
        supplement[
            H
            + [
                "track_type",
                "distance",
                "race_class_canon",
                "going",
                "odds",
                "finish_order",
            ]
        ],
    ],
    ignore_index=True,
)
x = x.merge(f, on=H, how="left", validate="1:1")
ref = pd.concat(
    [
        read(
            D / f"long-2007-20261108-v1/year={y}/comparison.parquet",
            [
                "race_date",
                "race_id",
                "horse_number",
                "horse_id",
                "kijun_odds",
                "chokyo_index",
                "info_index",
            ],
        )
        for y in range(2018, 2027)
    ]
)
ref["day"] = ref.race_date.astype(str)
x = x.merge(ref.drop(columns="race_date"), on=H, how="left", validate="1:1")
x["ref_rank"] = x.groupby(K).kijun_odds.rank(method="min")
x["settle_ratio"] = x.odds / x.low
x["in2"] = x.finish_order.between(1, 2)
x["in3"] = x.finish_order.between(1, 3)
x["pre_ratio"] = x.low / x.kijun_odds
main = x[x.day >= START].copy()
older = x[x.day < START].copy()
first = read(
    A / "paired-runner-evidence.parquet",
    sha=json.loads((A / "report.json").read_text())["paired_runner_evidence_sha256"],
)
t30 = rank_fields(
    first.query("slot=='t30' and source=='JRDB' and surface=='flat' and day>=@START")
)
t30 = t30[~t30.race_id.isin(b.race_id)].copy()
t30 = t30.merge(ref[H + ["kijun_odds"]], on=H, how="left", validate="1:1")
t30["ref_rank"] = t30.groupby(K).kijun_odds.rank(method="min")
for panel in (main, older, t30):
    count = panel.groupby(K).kijun_odds.transform("count")
    panel.loc[count.ne(panel.size_n), "ref_rank"] = np.nan
assert not t30.refund.any()


def target(s):
    return s[s.chosen & (s.band != "L")].copy()


F = D / "five-year-purchase-replay-20261205-v1"
pe = read(F / "jrdb-price-evidence.parquet").rename(
    columns={
        "race_date": "day",
        "post_minute": "post_min",
        "decision_minute": "decision",
        "quote_minute": "quote_min",
    }
)
pe = pe[pe.slot.eq("t15")].copy()
pe["day"] = pe.day.astype(str)
clocks = pe[pe.market.eq("win")].copy()
oldclocks = pd.concat(
    [
        read(folder / "older-price-evidence.parquet")
        for folder in [V, A / "raw-archive-supplement"]
    ],
    ignore_index=True,
)
oldclocks["decision"] = oldclocks.quote_min
clocks = pd.concat([clocks, oldclocks.query("slot=='t15'")])
ck = K + ["decision"]
clocks = clocks.drop_duplicates(ck + ["post_min", "quote_min"])
assert not clocks.duplicated(ck).any()
clocks["minutes"] = clocks.post_min - clocks.quote_min
place = (
    read(F / "jrdb-prices.parquet")
    .query("slot=='t15' and market=='place'")
    .rename(
        columns={
            "race_date": "day",
            "price_low": "place_price",
            "payout_yen": "place_paid",
        }
    )
)
place["day"] = place.day.astype(str)
same = pe.pivot(
    index=K, columns="market", values=["quote_min", "decision", "member_sha"]
)
ok = np.logical_and.reduce(
    [
        same[v]["win"].eq(same[v]["place"]).to_numpy()
        for v in ("quote_min", "decision", "member_sha")
    ]
)
same = same.loc[ok].reset_index()
pairs = pd.DataFrame(
    dict(
        day=same["day"].to_numpy(),
        race_id=same["race_id"].to_numpy(),
        decision=same["decision"]["win"].to_numpy(),
    )
)
place = place.merge(pairs, on=K, validate="m:1")
place["place_n"] = place.groupby(K).horse_number.transform("size")
main = main.merge(
    clocks[ck + ["minutes", "quote_min"]], on=ck, how="left", validate="m:1"
)
main = main.merge(
    place[H + ["decision", "place_price", "place_paid", "place_n"]],
    on=H + ["decision"],
    how="left",
    validate="1:1",
)
complete = main.groupby(K).place_price.transform("count").eq(
    main.size_n
) & main.place_n.eq(main.size_n)
main.loc[~complete, ["place_price", "place_paid"]] = np.nan
main["place_rank"] = main.groupby(K).place_price.rank(method="min")
main["rank_support"] = main.pr - main.place_rank
c = target(main)
# The ranking rule is unchanged. H and M only label the resulting tickets.
assert (len(c), c.paid.sum(), len(target(older))) == (441, 44290, 344)
assert (
    main.race_id.nunique(),
    main.chosen.sum(),
    main.loc[main.chosen, "paid"].sum(),
) == (3934, 663, 65580)
assert np.allclose(
    x.loc[x.win & x.odds.notna(), "odds"] * 100, x.loc[x.win & x.odds.notna(), "paid"]
)
assert (
    c[["minutes", "odds", "finish_order", "distance", "track_type", "race_class_canon"]]
    .notna()
    .all()
    .all()
)
assert (
    c.loc[c.finish_order.notna(), "finish_order"]
    .eq(1)
    .equals(c.loc[c.finish_order.notna(), "win"])
)
assert (
    c.loc[c.place_paid.notna() & c.finish_order.notna(), "place_paid"]
    .gt(0)
    .equals(c.loc[c.place_paid.notna() & c.finish_order.notna(), "in3"])
)
assert (c.loc[c.band.eq("M"), "paid"].sum(), c.loc[c.band.eq("H"), "paid"].sum()) == (
    16880,
    27410,
)


def ratio(a, b):
    return float(a / b) if b else None


def basic(t):
    n, w, paid = len(t), int(t.win.sum()), int(t.paid.sum())
    assert not t.refund.any()
    return dict(
        n=n,
        races=t.race_id.nunique(),
        days=t.day.nunique(),
        wins=w,
        hit_pct=ratio(w * 100, n),
        roi=ratio(paid, n),
        net=paid - 100 * n,
        paid=paid,
        p_wins=t.p_win.sum(),
        market_wins=t.q.sum(),
        ev_pct=100 * t.ev.mean(),
        mean_quote=t.low.mean(),
        quote_roi=t.quote_paid.mean(),
        avg_paid_multiplier=ratio(paid, 100 * w),
    )


def detailed(t):
    r = basic(t)
    net = t.groupby("day").paid.agg(["sum", "size"])
    net = net["sum"] - net["size"] * 100
    r.update(
        pct_p=t.p_win.mean() * 100,
        pct_market=t.q.mean() * 100,
        median_quote=t.low.median(),
        win_quote=t.loc[t.win, "low"].mean(),
        average_popularity=t.pr.mean(),
        avg_model_rank=t.mr.mean(),
        loss_days=int((net < 0).sum()),
        win_days=int((net > 0).sum()),
        median_day=net.median(),
        worst_day=net.min(),
        best_day=net.max(),
        daily_std_bought=net.std(),
        conversion_model=t.conversion.mean(),
        typical_place_p=t.p_top3.mean(),
        largest=t.paid.nlargest(5).tolist(),
        without_best_day_roi=(t[t.day != net.idxmax()].paid.mean()),
        lower_if_max_zero={
            str(k): (t.paid.sum() - t.paid.nlargest(k).sum()) / len(t)
            for k in (1, 3, 5, 6, 7)
        },
    )
    if "finish_order" in t:
        o = t[t.finish_order.notna()]
        r.update(
            known=len(o),
            first=int(o.win.sum()),
            second=int((o.finish_order == 2).sum()),
            third=int((o.finish_order == 3).sum()),
            top3=int(o.in3.sum()),
            top2=int(o.in2.sum()),
            p3_total=o.p_top3.sum(),
            p2_total=o.p_top2.sum(),
            conversion3=ratio(o.win.sum(), o.in3.sum()),
            conversion2=ratio(o.win.sum(), o.in2.sum()),
            ref=o.kijun_odds.mean(),
            ref_rank=o.ref_rank.mean(),
            closing_median_ratio=o.settle_ratio.median(),
            shortened=(o.odds < o.low).mean(),
            final_mean=o.odds.mean(),
            mean_pre_ratio=o.pre_ratio.mean(),
        )
    return r


def compare(s, extra=None, rich=False):
    u = target(s) if extra is None else s[extra & (s.band != "L")]
    return {k: (detailed(t) if rich else basic(t)) for k, t in u.groupby("band")}


def interval(v):
    return np.nanquantile(v, [0.025, 0.975]).tolist() if np.isfinite(v).sum() else None


def bootstrap(s, filter_=None):
    t = target(s)
    if filter_ is not None:
        t = t[filter_(t)]
    dates = np.sort(s.day.unique())
    # Both groups share the same sampled calendar, including no-purchase days.
    w = np.random.default_rng(11).multinomial(
        len(dates), np.full(len(dates), 1 / len(dates)), 20000
    )

    def divide(a, b):
        return np.divide(a, b, out=np.full(len(b), np.nan), where=b > 0)

    sims = {}
    for k, r in t.groupby("band"):
        z = (
            r.assign(n=1)
            .groupby("day")[["n", "win", "paid", "quote_paid"]]
            .sum()
            .reindex(dates, fill_value=0)
        )
        n, h, y, quote = (w @ z.to_numpy(dtype=float)).T
        sims[k] = dict(
            roi=divide(y, n),
            hit=divide(100 * h, n),
            net=y - 100 * n,
            paid_mult=divide(y, 100 * h),
            quote_roi=divide(quote, n),
            price_effect=divide(y - quote, n),
        )
        if "finish_order" in r:
            z = (
                r[r.finish_order.notna()]
                .assign(n=1)
                .groupby("day")[["n", "win", "in3", "in2"]]
                .sum()
                .reindex(dates, fill_value=0)
            )
            count, first, third, second = (w @ z.to_numpy(dtype=float)).T
            sims[k].update(
                top3=divide(100 * third, count),
                conversion=divide(100 * first, third),
                top2=divide(100 * second, count),
            )
    sims["H-M"] = {v: sims["H"][v] - sims["M"][v] for v in sims["H"]}
    return {k: {v: interval(a) for v, a in row.items()} for k, row in sims.items()}


def decomposition(s):
    r = compare(s)
    m, h = r["M"], r["H"]
    hit = (
        (h["hit_pct"] - m["hit_pct"])
        * (h["avg_paid_multiplier"] + m["avg_paid_multiplier"])
        / 2
    )
    price = (
        (h["hit_pct"] + m["hit_pct"])
        * (h["avg_paid_multiplier"] - m["avg_paid_multiplier"])
        / 2
    )
    assert np.isclose(hit + price, h["roi"] - m["roi"])
    return dict(
        hit_contribution_pt=hit,
        winning_payout_contribution_pt=price,
        quote_difference=h["quote_roi"] - m["quote_roi"],
        actual_difference=hit + price,
        change_after_quote=hit + price - h["quote_roi"] + m["quote_roi"],
    )


def strata(t, labels):
    return {
        str(k): {b: basic(u) for b, u in r.groupby("band")}
        for k, r in t.groupby(labels, observed=True, dropna=False)
    }


def cut(a, b):
    return pd.cut(a, [-np.inf, *b, np.inf], right=True)


def breakdown(t):
    labels = dict(
        year=t.year,
        venue=t.venue,
        number=cut(t.round_no, [4, 8]),
        rank=t.mr,
        popularity=t.pr,
        gap=t.gap,
        wide_gap=t.gap.ge(5),
        field=cut(t.size_n, [12, 15]),
        price=cut(t.low, [6, 10, 12, 16, 20, 24]),
        p=cut(t.p_win, [0.1, 0.125, 0.15, 0.2]),
        predicted_conversion=cut(t.conversion, [0.30, 0.40]),
        predicted_top3=cut(t.p_top3, [0.3, 0.4, 0.5]),
        ev=cut(t.ev, [1.6, 1.8, 1.9, 2, 2.1, 2.2, 2.5, 3]),
    )
    if "finish_order" in t:
        labels.update(
            surface=t.track_type,
            distance=cut(t.distance, [1400, 1800]),
            going=t.going,
            race_class=t.race_class_canon,
            age=cut(t.age, [2, 3, 4]),
            frame=cut(t.frame, [3, 5]),
            starts=cut(t.career_starts, [0, 3, 10]),
            previous=cut(t.prev_finish, [3, 5, 9]),
            rest=cut(t.days_since_last, [28, 56, 90]),
            jockey_change=t.jockey_change,
            distance_change=cut(t.dist_change, [-1, 0]),
            reference_rank=cut(t.ref_rank, [1, 3, 5]),
            price_vs_KYI=cut(t.pre_ratio, [1.5, 2, 3]),
            closing_vs_quote=cut(t.settle_ratio, [0.8, 1]),
            workout=cut(t.chokyo_index, [-1, 0, 5]),
            info=cut(t.info_index, [-1, 0, 5]),
        )
    if "tyb_weight_kg" in t:
        labels.update(
            weight=cut(t.tyb_weight_kg, [449, 479, 499]),
            change=cut(t.tyb_weight_diff_kg, [-10, -5, 4, 9]),
            abs_change=cut(t.tyb_weight_diff_kg.abs(), [4, 9]),
            paddock=cut(t.tyb_paddock_index, [-1, 0, 2]),
            paddock_mark=t.tyb_paddock_mark,
            kehai=t.tyb_kehai_code,
        )
    if "minutes" in t:
        labels.update(
            quoted_minutes=cut(t.minutes, [12, 14, 15]),
            place_support=cut(t.rank_support, [-0.5, 0.5]),
        )
    return {name: strata(t, by) for name, by in labels.items()}


def standardize(t, columns):
    # Common support only. Each cell receives weight proportional to the smaller arm.
    rows = []
    for _, s in t.groupby(columns, observed=True):
        m, h = (s[s.band == k] for k in ("M", "H"))
        n = min(len(m), len(h))
        if n:
            rows.append(
                [
                    n,
                    len(m),
                    len(h),
                    m.paid.mean(),
                    h.paid.mean(),
                    100 * m.win.mean(),
                    100 * h.win.mean(),
                    m.low.mean(),
                    h.low.mean(),
                    100 * m.p_win.mean(),
                    100 * h.p_win.mean(),
                ]
            )
    a = np.asarray(rows)
    return dict(
        cells=len(a),
        weight=a[:, 0].sum(),
        m_overlap=a[:, 1].sum(),
        h_overlap=a[:, 2].sum(),
        **dict(
            zip(
                ["M_roi", "H_roi", "M_hit", "H_hit", "M_odds", "H_odds", "M_p", "H_p"],
                np.average(a[:, 3:], axis=0, weights=a[:, 0]),
            )
        ),
    )


def common(t):
    t = t.assign(
        odds_cell=np.floor(t.low / 2),
        prob_cell=np.floor(t.p_win * 100),
        class_group=t.race_class_canon.replace({"C2": "C2+", "C3": "C2+", "OP": "C2+"}),
    )
    return {
        "+".join(cols): standardize(t, cols)
        for cols in [
            ["odds_cell"],
            ["prob_cell"],
            ["mr", "pr"],
            ["track_type", "class_group", "mr"],
            ["track_type", "class_group", "mr", "odds_cell"],
        ]
    }


def sensitivities(t):
    return {
        str(k): basic(t[t.ev > k]) for k in (1.5, 1.7, 1.8, 1.9, 2, 2.1, 2.2, 2.5, 3)
    }


tyb = pd.read_csv(out / "tyb.csv", dtype={"race_id": str, "horse_id": str})
hashes["tyb.csv"] = hashlib.sha256((out / "tyb.csv").read_bytes()).hexdigest()
assert len(tyb) == 785


def add_tyb(t):
    z = t.merge(tyb, on=H, how="left", validate="1:1")
    h = target(z)
    assert (
        h.tyb_weight_kg.notna().all()
        and h.decision.eq(h.decision_minute).all()
        and h.low.eq(h.tyb_win_odds).all()
    )
    return z


main, older = map(add_tyb, (main, older))
cohorts = {
    "five": main,
    "before": older,
    "early": main[main.day < "2024"],
    "late": main[main.day >= "2024"],
    "other_t30": t30,
    "official": jra,
}
results = {}
for name, s in cohorts.items():
    t = target(s)
    data = dict(
        eligible=s.race_id.nunique(),
        dates=s.day.nunique(),
        same_races=int(t.groupby("race_id").band.nunique().eq(2).sum()),
        groups=compare(s, rich=True),
        strata=breakdown(t),
        thresholds=sensitivities(t),
    )
    if name != "official":
        data.update(
            ci=bootstrap(s),
            decomposition=decomposition(s),
            gap5_ci=bootstrap(s, lambda z: z.gap >= 5),
            all_horses=compare(s, s.ev > 1.5),
            top_three=compare(s, s.mr <= 3),
            gap5=compare(s, s.chosen & (s.gap >= 5), rich=True),
        )
    if name != "official":
        data["KYI_top3"] = strata(t, t.ref_rank.gt(3).where(t.ref_rank.notna()))
        data["ref_gap"] = strata(
            t, [t.ref_rank.gt(3).where(t.ref_rank.notna()), t.gap.ge(5)]
        )
        data["common_day"] = compare(
            s,
            s.chosen
            & s.day.isin(t.groupby("day").band.nunique().loc[lambda z: z == 2].index),
        )
    if name in ["five", "before", "late"]:
        data["grouped_ref_ci"] = bootstrap(s, lambda z: z.ref_rank.gt(3).fillna(False))
        data["high_price"] = strata(t, t.low.gt(16))
        data["class_gap"] = strata(t, [t.race_class_canon, t.gap.ge(5)])
        data["breakpoint"] = strata(t, cut(t.ev, [1.9, 2, 2.2]))
        data["gap_and_year"] = strata(t, [t.year, t.gap.ge(5)])
        data["standardized"] = common(t)
        data["exclude_debut"] = compare(
            s, s.chosen & s.race_class_canon.notna() & (s.race_class_canon != "debut")
        )
        data["by_year_left_out"] = {
            y: compare(s[s.year != y]) for y in sorted(t.year.unique())
        }
        data["exclude_big_odds"] = compare(s, s.chosen & s.low.le(20))
        data["ten_to_twenty"] = compare(s, s.chosen & s.low.between(10, 20))
    results[name] = data

pairs = main[main.place_paid.notna()]
results["place"] = dict(
    n_races=pairs.race_id.nunique(),
    groups=compare(pairs),
    place_ticket={
        k: dict(
            n=len(t),
            payout=t.place_paid.sum(),
            roi=t.place_paid.mean(),
            hits=int(t.place_paid.gt(0).sum()),
        )
        for k, t in target(pairs).groupby("band")
    },
)
results["fresh"] = dict(
    races=main[main.minutes.between(6, 15)].race_id.nunique(),
    groups=compare(main[main.minutes.between(6, 15)]),
)
# Fit a descriptive benchmark on the older block. No coefficient uses the evaluated outcomes.


def benchmark(train, test):
    def design(s):
        s = s.sort_values(H).copy()
        z = np.log(s[["q", "p_win"]].to_numpy())
        start = np.flatnonzero(~s.duplicated(K))
        idx = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(s)]))

        def prob(beta):
            a = z @ beta
            v = np.exp(a - np.maximum.reduceat(a, start)[idx])
            return v / np.add.reduceat(v, start)[idx]

        return s, z, prob

    train, z, train_prob = design(train)
    # Exclude joint winners or races without a single winning line when fitting.
    y = train.win.to_numpy()
    keep = train.groupby(K).win.transform("sum").eq(1).to_numpy()

    def score(w):
        v = train_prob(w)
        return -np.log(v[keep & y]).mean(), (v - y)[keep] @ z[keep] / (keep & y).sum()

    fit = minimize(score, [1.0, 0.2], jac=True, method="BFGS", tol=1e-8)
    assert max(abs(fit.jac)) < 1e-6
    frame, _, predict = design(test)
    frame["mix"] = predict(fit.x)
    return dict(
        train_races=int((keep & y).sum()),
        coefficients=fit.x.tolist(),
        forecasts={
            k: dict(
                expected_wins=s.mix.sum(),
                quote_roi=(100 * s.low * s.mix).mean(),
                realized=s.win.sum(),
            )
            for k, s in target(frame).groupby("band")
        },
    )


results["benchmark"] = benchmark(older, main)
results["equally_weighted_days"] = {
    k: {
        band: float(g.groupby("day").paid.mean().mean())
        for band, g in target(v).groupby("band")
    }
    for k, v in cohorts.items()
}
results["decision_checks"] = {
    "same_day": int(c.groupby("day").band.nunique().eq(2).sum()),
    "quote_outside_15": int((c.minutes > 15).sum()),
    "all_confirmed": int(x.odds.notna().sum()),
    "matched_winners": int((x.odds.notna() & x.win).sum()),
}
results["full_comparison"] = {
    name: dict(current=basic(s[s.chosen]), lower=basic(s[s.chosen & (s.ev <= 1.5)]))
    for name, s in cohorts.items()
}
results["exploratory"] = True
results["interval_method"] = (
    "Paired calendar-day resampling, 20000 draws per panel, seed 11. Unadjusted for search."
)
results["sources"] = hashes


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return clean(obj.item())
    if isinstance(obj, float):
        return round(obj, 7) if np.isfinite(obj) else None
    return obj


(out / "results.json").write_text(
    json.dumps(clean(results), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
)
fields = H + [
    "band",
    "mr",
    "pr",
    "gap",
    "p_win",
    "p_top2",
    "p_top3",
    "q",
    "low",
    "ev",
    "decision",
    "minutes",
    "track_type",
    "distance",
    "race_class_canon",
    "kijun_odds",
    "ref_rank",
    "tyb_weight_kg",
    "tyb_weight_diff_kg",
    "tyb_paddock_index",
    "place_price",
    "place_paid",
    "odds",
    "finish_order",
    "win",
    "paid",
]
target(main).sort_values(H)[fields].to_csv(out / "tickets.csv", index=False)
print(out, results["benchmark"])
