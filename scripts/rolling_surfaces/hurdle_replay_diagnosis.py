"""Post hoc, never used for fitting: race attribution, historical matches, stale fits."""

from copy import deepcopy
import numpy as np
import pandas as pd
from . import hurdle_replay_scores as s

m, n, c, OUT = s.model, s.n, s.c, s.OUT
KEYS = s.KEYS
WINDOWS = {
    "2018-23": ("2018", "2024"),
    "2024-25": ("2024", "2026"),
    "2026H1": ("2026", "2026-07"),
    "through_h1": ("2024", "2026-07"),
    "2026H2": ("2026-07", "2027"),
}


def cards(z):
    root = m.m.inp.prior.market.LONG
    manifest = c.sealed(c.read(root / "manifest.json"), "manifest_sha")
    pieces = []
    for year in range(2018, 2027):
        spec = manifest["years"][str(year)]["files"]["features"]
        path = root / spec["path"]
        assert c.file_sha(path) == spec["sha256"]
        pieces.append(
            pd.read_parquet(
                path,
                columns=n.K + ["venue_code", "distance", "joken_code"],
                filters=[("track_code", "=", 3)],
            )
        )
    a = z.merge(
        pd.concat(pieces, ignore_index=True), on=n.K, how="left", validate="one_to_one"
    )
    assert a[["venue_code", "distance", "joken_code"]].notna().all().all()
    return a


def run():
    proof, prices, frozen = s.load()
    rows = pd.read_parquet(OUT / "fixed.parquet")
    panel = pd.read_parquet(m.tr.OUT / "panel.parquet")
    panel = panel[panel.race_date.ge("2018")].reset_index(drop=True)
    pd.testing.assert_frame_equal(rows[n.K], panel[n.K], check_exact=True)
    feed = panel[panel.race_date.ge("2026-07")][m.COLS].reset_index(drop=True)
    recent = rows[rows.race_date.ge("2026-07")].reset_index(drop=True)
    cf = {}
    for tag in ["current", "old", "no_course", "old_course", "old_field"]:
        now = proof["folds"]["2026-07-01"]["fits"]
        last = proof["folds"]["2026-01-01"]["fits"]
        fits = deepcopy(last if tag == "old" else now)
        if tag in ["no_course", "old_course", "old_field"]:
            for pop, models in fits.items():
                for j, fit in enumerate(models):
                    for i, key in enumerate(fit["features"]):
                        if key.startswith("par_") == (tag != "old_field"):
                            if tag == "no_course":
                                fit["beta"][i] = [0.0, 0.0, 0.0, 0.0]
                            else:
                                for k in ("beta", "center", "scale"):
                                    fit[k][i] = last[pop][j][k][i]
        pred = m.forecast(feed, fits)[1]["fixed"]
        z = recent.copy()
        z[["new_" + k for k in n.EVENTS]] = pred
        cf[tag] = z
    pd.testing.assert_frame_equal(cf["current"], recent, check_exact=True)
    _, market = s.rs.cohorts_for(rows, prices, frozen, True)

    def eval_rows(a):
        return s.measures(a, market[market.race_id.isin(a.race_id)])

    cases = []
    for tag, z in cf.items():
        _, q = s.rs.cohorts_for(z, prices, frozen, True)
        cases.append(dict(test=tag, **s.measures(z, q)))
    z = cards(rows.join(panel.drop(columns=n.K + n.EVENTS)))
    z["idm_rank"] = z.groupby("race_id").idm.rank(ascending=False, method="min")
    z["course"] = z.venue_code.astype(str) + "-" + z.distance.astype(str)
    z["active"] = z.jump_starts.eq(2) & (z.op.eq(0) | z.promoted.eq(1))
    z["low_maiden"] = z.active & z.op.eq(0) & z.idm_rank.gt(3)
    z["signal"] = z.low_maiden & z[
        ["speed_recent", "speed_trend", "par_recent", "par_trend"]
    ].gt(0).all(axis=1)
    z["nll"] = np.where(z.win, np.log(z.base_win / z.new_win), 0)
    for k in n.EVENTS[1:]:
        z[k + "_loss"] = (z["new_" + k] - z[k]) ** 2 - (z["base_" + k] - z[k]) ** 2
    h = z[z.race_date.ge("2026-07")]
    assert h.race_id.nunique() == 38
    winners = h[h.win.eq(1)].sort_values("nll")
    top = winners.head(3)
    losses = ["nll", "top2_loss", "place_loss"]
    sums = h.groupby("race_id")[losses].sum()
    table = winners[
        n.K
        + [
            "venue_code",
            "distance",
            "joken_code",
            "jump_starts",
            "idm_rank",
            "signal",
            "base_win",
            "new_win",
            "speed_recent",
            "speed_trend",
            "par_recent",
            "par_trend",
        ]
    ].join(sums, on="race_id")
    table["targets"] = table.race_id.map(h.groupby("race_id").active.sum())
    table["market_covered"] = table.race_id.isin(market.race_id)
    for k, denom in zip(losses, [38, len(h), len(h)], strict=True):
        table[k + "_contribution"] = table[k] / denom
    for key, group in [
        ("without_top3", top.race_id),
        ("only_top3", top.race_id),
        ("without_signal", h[h.signal].race_id),
    ]:
        mask = h.race_id.isin(group)
        a = h[mask if key == "only_top3" else ~mask]
        cases.append(dict(test=key, **eval_rows(a)))
    for rid in winners.race_id:
        cases.append(
            dict(test="without_" + str(rid), **eval_rows(h[h.race_id.ne(rid)]))
        )
    cohorts = []
    for period, (start, end) in WINDOWS.items():
        a = z[z.race_date.between(start, end, inclusive="left")]
        subsets = dict(
            eligible=a.active,
            maiden=a.active & a.op.eq(0),
            promotion=a.active & a.promoted.eq(1),
            low_maiden=a.low_maiden,
            signal=a.signal,
            other_low=a.low_maiden & ~a.signal,
            matched_trip=a.signal & a.course.isin(top.course),
            same_courses=a.low_maiden & a.course.isin(top.course),
        )
        for course in top.course:
            subsets[course] = a.signal & a.course.eq(course)
            subsets["low_" + course] = a.low_maiden & a.course.eq(course)
        for key, sel in subsets.items():
            selected = a[sel]
            races = a[a.race_id.isin(selected.race_id)]
            rec = dict(
                period=period,
                group=key,
                horses=len(selected),
                wins=selected.win.sum(),
                base_wins=selected.base_win.sum(),
                new_wins=selected.new_win.sum(),
                races=races.race_id.nunique(),
            )
            if len(races):
                rec.update(eval_rows(races))
            cohorts.append(rec)
    selection = pd.DataFrame(cohorts)
    print(
        selection.query("group in ['signal','matched_trip','eligible']")
        .round(6)
        .to_string(index=False)
    )
    print(pd.DataFrame(cases).head(8).to_string(index=False))
    print("Fractions", sums.loc[top.race_id].sum() / sums.sum())
    print("Directions", np.sign(sums.round(12)).apply(pd.Series.value_counts))
    attribution = []
    for tag, sel in dict(
        group=h.signal, others=h.active & ~h.signal, rivals=~h.active
    ).items():
        a = h[sel]
        attribution.append(
            dict(
                group=tag,
                rows=len(a),
                wins=a.win.sum(),
                win=a.nll.sum() / 38,
                top2=a.top2_loss.sum() / len(h),
                place=a.place_loss.sum() / len(h),
            )
        )
    hashes = {
        k: s.save(k, v)
        for k, v in dict(
            cases=cases, races=table, matches=selection, attribution=attribution
        ).items()
    }
    c.write(
        OUT / "diagnosis.json",
        c.seal(
            dict(files=hashes, report=proof["report_sha"], code=c.file_sha(__file__)),
            "diagnosis_sha",
        ),
    )


if __name__ == "__main__":
    run()
