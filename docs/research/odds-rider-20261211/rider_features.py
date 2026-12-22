"""As-of horse histories and jockey residuals. No target odds, finish or rider in predictors."""

from pathlib import Path

import numpy as np
import pandas as pd
import position_fit as pf
from rider_inputs import KEY, OUT, PREV, check, save

basic = (
    pf.base
    + pf.pressure
    + pf.fatigue
    + ["ref_win", "habit", "count0", "count1", "led_score", "held_score"]
)
starts = "start_idx start_delay pos_sd gap_sd gap_best bad_break delay_mean delay_last idx_rel near_idx".split()
pilots = "push push_turf push_early push_win rider_n rider_lead same_pair partner_delta".split()
changes = "changed returning push_diff start_change push_impact new_push".split()
styles = "lead_rate trail_count trail_top trail_gain trail_fade lead_top lead_fade lead_perf trail_perf dependence pace_cost lead_push".split()


def avg(a):
    n = np.isfinite(a).sum(axis=1)
    return np.nansum(a, axis=1) / np.where(n > 0, n, np.nan)


def draw_history(x, h):
    # Obtain up to eight actually available SED starts, including non-priced races.
    h = h.sort_values(["horse_id", "date"]).reset_index(drop=True)
    h["ix"] = h.index
    h["known"] = h.known.astype("datetime64[ns]")
    h["horse_id"] = h.horse_id.astype("string")
    z = x[["horse_id", "day", "rider", "refprev", "recent", "previous_days_ago"]].copy()
    z["horse_id"] = z.horse_id.astype("string")
    z["order"] = z.index
    m = (
        pd.merge_asof(
            z.sort_values("day"),
            h[["horse_id", "known", "date", "ix"]].sort_values(["known", "date"]),
            by="horse_id",
            left_on="day",
            right_on="known",
        )
        .sort_values("order")
        .reset_index(drop=True)
    )
    assert (m.known.isna() | m.known.le(m.day)).all()
    assert (m.date.eq(z.recent) | (m.date.isna() & z.recent.isna())).all()
    ids = pd.factorize(pd.concat([h.horse_id, z.horse_id], ignore_index=True))[0]
    h["performance"] = (1 - (h.finish - 1) / (h.old_n - 1)).where(h.finish.gt(0))
    h["field_ref"] = np.exp(h.ref_win)
    h["ability"] = h.field_ref.groupby(h.race_id).rank(pct=True)
    h["resid"] = h.performance - 0.5 - 0.40 * (h.ability - 0.5)
    out = []
    for i in range(0, len(z), 30000):
        b = m.iloc[i : i + 30000]
        j = b.ix.fillna(-1).to_numpy(int)[:, None] - np.arange(8)
        ok = (j >= 0) & (ids[j] == ids[len(h) + i : len(h) + i + len(b), None])

        def val(k):
            return np.where(ok, h[k].to_numpy(float)[j], np.nan)

        rider = val("actual_rider")
        pos = val("pct")
        gap = val("gap")
        known = np.isfinite(pos)
        front = val("early") == 1
        held = known & ~front
        same = rider == b.rider.to_numpy()[:, None]
        starts = known.sum(1)

        def mean(k, mask):
            return avg(np.where(mask, val(k), np.nan))

        def sd(v):
            return np.where(
                np.isfinite(v).sum(1) >= 2,
                np.sqrt(avg((v - avg(v)[:, None]) ** 2)),
                np.nan,
            )

        def residual(mask):
            y = np.where(mask, val("resid"), np.nan)
            return np.nansum(y, 1) / (2 + np.isfinite(y).sum(1))

        other = residual(held)
        first = residual(front)
        delay = val("delay_code")
        # Use the card's reference jockey if a previous start isn't represented in the lagged SED.
        prev = b.refprev.to_numpy(float)
        exact = b.date.eq(
            b.day - pd.to_timedelta(b.previous_days_ago, unit="D")
        ).to_numpy()
        prev = np.where(exact, rider[:, 0], prev)
        switch = np.where(
            np.isfinite(prev), (prev != b.rider.to_numpy()).astype(float), np.nan
        )
        out.append(
            pd.DataFrame(
                dict(
                    role_n=starts,
                    prev_id=prev,
                    changed=switch,
                    same_pair=same.sum(1),
                    returning=(same.sum(1) > 0) * switch,
                    pos_sd=sd(pos),
                    gap_sd=sd(gap),
                    gap_best=np.where(
                        np.isfinite(gap).any(1),
                        np.nan_to_num(gap, nan=999).min(1),
                        np.nan,
                    ),
                    bad_break=avg(np.where(np.isfinite(gap), gap >= 0.8, np.nan)),
                    delay_mean=avg(delay),
                    delay_last=delay[:, 0],
                    lead_rate=front.sum(1) / np.maximum(1, starts),
                    trail_count=held.sum(1),
                    trail_top=mean("placed", held),
                    trail_gain=mean("gain", held),
                    trail_fade=mean("fade", held),
                    lead_top=mean("placed", front),
                    lead_fade=mean("fade", front),
                    lead_perf=first,
                    trail_perf=other,
                    dependence=np.where(
                        front.any(1) & held.any(1), first - other, np.nan
                    ),
                    partner_delta=residual(same),
                    pace_cost=mean("slow", front) - mean("slow", held),
                )
            )
        )
    return pd.concat(out, ignore_index=True)


def aggregate(x, h, by, prior=40):
    keys = ["actual_rider"] + by
    hist = h[h.valid & h.actual_rider.notna() & h.expected.notna()].copy()
    hist["moves"] = hist.front_truth - hist.expected
    hist["leads"] = hist.escape_truth - hist.expected_lead
    hist["wins"] = hist.won - hist.base_share
    hist["early_jump"] = hist.recent_pos - hist.pct
    hist["support"] = 1
    terms = ["moves", "leads", "wins", "early_jump", "support"]
    daily = (
        hist.groupby(keys + ["avail"])[terms].sum().reset_index().sort_values("avail")
    )
    daily[terms] = daily.groupby(keys)[terms].cumsum()
    assert (hist.avail > hist.day).all()

    def estimate(jockey):
        q = (
            x[["day"] + by]
            .assign(actual_rider=x[jockey].fillna(-1).astype(float), num=x.index)
            .sort_values("day")
        )

        def prev(offset):
            u = q.assign(cut=q.day - pd.Timedelta(days=offset))
            b = (
                pd.merge_asof(u, daily, by=keys, left_on="cut", right_on="avail")
                .sort_values("num")
                .reset_index(drop=True)
            )
            assert (b.avail.isna() | b.avail.le(b.cut)).all()
            return b[terms].fillna(0)

        v = prev(0) - prev(730)
        assert v.support.min() >= 0
        return v.div(v.support + prior, axis=0).assign(n=v.support)

    return estimate


def main():
    check(OUT / "inputs.json")
    card = pd.read_parquet(OUT / "cards.parquet")
    raw = pd.read_parquet(OUT / "history.parquet").merge(
        card[KEY + ["ref_win"]], on=KEY, how="left", validate="1:1"
    )
    x = (
        pd.read_parquet(PREV / "panel.parquet")
        .merge(card, on=KEY, validate="1:1")
        .reset_index(drop=True)
    )
    x["day"] = pd.to_datetime(x.race_date).astype("datetime64[ns]")
    x = pd.concat([x, draw_history(x, raw)], axis=1)
    assert x.role_n.eq(x.role_runs).all()
    x["led_score"] = (x.victory0 + 0.25) / (x.count0 + 3)
    x["held_score"] = (x.past_win * x.runs - x.victory0 + 0.25) / (x.trail_count + 3)
    x["habit"] = (x.count0 + x.count1) / x.role_runs.replace(0, np.nan)
    x["idx_rel"] = x.start_idx - x.start_idx.groupby(x.race_id).transform("median")
    x["near_idx"] = pd.concat(
        [x.start_idx.groupby(x.race_id).shift(i) for i in [-1, 1]], axis=1
    ).max(1)
    x["valid"] = x.early.notna()
    x["front_truth"] = x.early.le(3).astype(float)
    x["escape_truth"] = x.early.eq(1).astype(float)
    x["base_share"] = np.exp(x.ref_win) / np.exp(x.ref_win).groupby(
        x.race_id
    ).transform("sum")
    cols = basic + ["start_idx", "start_delay"]
    for yr in range(2019, 2027):
        train = x.valid & x.day.le(pd.Timestamp(yr, 1, 1) - pd.Timedelta(days=7))
        te = x.year.eq(yr)
        for y, k in [("front_truth", "expected"), ("escape_truth", "expected_lead")]:
            model = pf.model(x, cols, x[y], train, 28)
            x.loc[te, k] = pf.predict(model, x[te], cols)
        print(yr, flush=True)
    hist = x.merge(
        raw[KEY + ["actual_rider", "known", "pct"]].rename(columns={"known": "avail"}),
        on=KEY,
        how="left",
        validate="1:1",
    )
    hist["avail"] = hist.avail.astype("datetime64[ns]")
    hist["actual_rider"] = hist.actual_rider.astype(float)
    est = aggregate(x, hist, [])
    u = est("rider")
    prev = est("prev_id")
    x["push"] = u.moves
    x["push_win"] = u.wins
    x["rider_lead"] = u.leads
    x["rider_n"] = u.n
    x["push_early"] = u.early_jump
    x["push_turf"] = aggregate(x, hist, ["track_code"], 25)("rider").moves
    x["push_diff"] = (u.moves - prev.moves).where(x.changed.notna())
    x["push_impact"] = x.push_diff * x.habit
    x["new_push"] = x.changed * x.push
    x["start_change"] = x.push_diff * x.start_idx
    x["lead_push"] = x.push * x.lead_rate
    x = x[x.year.ge(2020)].copy()
    assert x.loc[x.evaluate, "rider"].notna().all() and x.evaluate.sum() == 60205
    print(
        x[x.evaluate][
            ["start_idx", "start_delay", "changed", "dependence", "push", "rider_n"]
        ].describe()
    )
    x.to_parquet(OUT / "features.parquet", index=False)
    save(
        "features",
        [Path(__file__), OUT / "inputs.json", OUT / "features.parquet"],
        personal=basic,
        riders=pilots,
        switch=changes,
        gates=starts,
        roles=styles,
    )


if __name__ == "__main__":
    main()
