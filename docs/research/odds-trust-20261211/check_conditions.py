"""Post hoc sensitivity of the one-per-race policy. No threshold fitting."""

from pathlib import Path

import compare_cross
import evaluate_trust as e
import pandas as pd

OUT = e.OUT


def main():
    for name, digest in e.p.h.s.prev.read(OUT / "manifest.json").items():
        assert e.p.h.c.a.sha(Path(name)) == digest
    t = pd.read_csv(OUT / "tickets.csv")
    r = pd.read_csv(OUT / "races.csv")
    assert not t.duplicated(["race_id", "horse_number"]).any()
    active = t.merge(
        r[
            [
                "race_id",
                "wide_horse",
                "wide_side",
                "surface",
                "band",
                "class_name",
                "distance",
                "full_hit_horse",
            ]
        ],
        validate="m:1",
        on="race_id",
    ).copy()
    active["chosen"] = active.horse_number.eq(active.wide_horse)
    assert active.loc[active.chosen, "prior372"].all()
    assert active[active.chosen].race_id.is_unique
    assert not (active.chosen & active.D).any()
    checks = []
    contrast = []
    for source, panel in r.groupby("source"):
        for period, x in e.periods(panel):
            if x.empty:
                continue
            days = sorted(x.race_date.unique())
            weight = (
                e.ev.weights(len(days)) if period in ("all", "early", "later") else None
            )
            subset = active[active.race_id.isin(x.race_id)]
            if weight is not None:
                contrast.append(
                    dict(
                        source=source,
                        period=period,
                        **compare_cross.compare(
                            subset, days, weight, "chosen", "prior372"
                        ),
                    )
                )
            m = subset.wide_side.eq("model")
            market = subset.wide_side.eq("market")
            buy = subset.chosen
            new = subset.horse_number.eq(subset.full_hit_horse)
            assert not (subset.D & new).any()
            valid_m = m & ~subset.tie
            test = buy & (market | subset.distance.le(1400))
            short = buy & m & subset.distance.le(1400)
            for key, mask in {
                "distance_rule": test,
                "distance_with_D": test | subset.D,
                "distance_d_free": test & ~subset.D_race,
                "short_turf": short & subset.surface.eq("芝"),
                "short_dirt": short & subset.surface.eq("ダート"),
                "short_split": short & subset.shape_votes.lt(6),
                "short_stable": short & subset.shape_votes.ge(6),
                "short_model_top": short & subset.avg_rank.eq(1),
                "short_model_rest": short & subset.avg_rank.gt(1),
                "short_model_same": short & ~subset.tie,
                "short_fav_same": valid_m
                & subset.distance.le(1400)
                & subset.market_rank.eq(1),
                "removed": subset.prior372 & ~buy,
                "model_pick": valid_m & buy,
                "fav_in_model": valid_m & subset.market_rank.eq(1),
                "top_in_market": market & subset.avg_rank.eq(1),
                "d_free": buy & ~subset.D_race,
                "new_learner": new & ~subset.prior372,
                "market_remainder": buy & market & subset.distance.gt(1400),
                "model_remainder": buy & m & subset.distance.gt(1400),
                "market_short": buy & market & subset.distance.le(1400),
                "model_short": buy & m & subset.distance.le(1400),
                "market_split": buy & market & subset.shape_votes.lt(6),
                "model_split": buy & m & subset.shape_votes.lt(6),
                "short": buy & subset.distance.le(1400),
                "other": buy & subset.distance.gt(1400),
                "short1200": buy & subset.distance.le(1200),
                "short1600": buy & subset.distance.le(1600),
                "split": buy & subset.shape_votes.lt(6),
                "only_first": buy & subset.order.eq("only_first"),
            }.items():
                part = subset[mask]
                checks.append(
                    dict(
                        source=source,
                        period=period,
                        rule=key,
                        **e.sc.metrics(part, days, weight),
                    )
                )
    dest = OUT / "checks"
    dest.mkdir(exist_ok=True)
    detail = pd.read_csv(OUT / "decisions.csv")
    skip = detail["条件判定"].eq("モデル優先") & detail["距離m"].gt(1400)
    detail["距離案の判定"] = detail["条件判定"].mask(skip, "見送り")
    detail["距離案の馬番"] = detail["条件案の馬番"].mask(skip)
    detail["距離案の収支"] = detail["条件案収支"].mask(skip, 0)
    detail.to_csv(dest / "decisions.csv", index=False, encoding="utf-8-sig")
    for name, rows in [("posthoc", checks), ("paired", contrast)]:
        pd.DataFrame(rows).to_csv(
            dest / (name + ".csv"), index=False, encoding="utf-8-sig"
        )
    e.p.h.s.prev.write(
        dest / "manifest.json",
        {
            str(f): e.p.h.c.a.sha(f)
            for f in [Path(__file__), Path(compare_cross.__file__), *dest.glob("*.csv")]
        },
    )


if __name__ == "__main__":
    main()
