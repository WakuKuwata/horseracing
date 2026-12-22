"""Score the frozen dirt pair on older archived quotes after matching official fields."""

from collections import Counter
from datetime import date
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_expanded_validation as baseline
from . import stable_slot_roi_archive as slots

c, flat = baseline.c, baseline.flat
KEYS, HEADS = baseline.KEYS, baseline.HEADS
OUT = baseline.OUT.with_name("stable-dirt-expanded-prior-quotes-20261203-v1")
FIRST, LAST = date(2018, 1, 1), date(2022, 12, 31)


def _eligible(labels, prices, payouts):
    rkeys = KEYS[:2]
    by_key = dict(tuple(prices.groupby(rkeys, sort=False)))
    ready = {}
    tenth = set()
    rejected = Counter()
    for key, race in labels.groupby(rkeys, sort=False):
        prices_for_race = by_key.get(key)
        official = payouts.get(key)
        if prices_for_race is None or official is None:
            rejected["missing_sed_or_hjc"] += 1
            continue
        active = set(race[KEYS[2:]].itertuples(index=False, name=None))
        from_sed = set(prices_for_race[KEYS[2:]].itertuples(index=False, name=None))
        posts = prices_for_race.post_minutes
        if (
            active != from_sed
            or prices_for_race.abnormal_code.isin((1, 2)).any()
            or posts.nunique() != 1
            or posts.iloc[0] < 0
        ):
            rejected["field_or_post"] += 1
            continue
        if slots._book(official[0], race.loc[race.win, "horse_number"]) is None:
            rejected["win_payout"] += 1
            continue
        place = slots._book(official[1], race.loc[race.place.eq(1), "horse_number"])
        if place is None or not race.place_training_eligible.all():
            rejected["place_payout"] += 1
            continue
        post = int(posts.iloc[0])
        ready[key] = (set(race.horse_number), post)
        clock = slots.odds_ablation
        if (
            clock.MIN_POST_MINUTES <= post <= clock.MAX_POST_MINUTES
            and prices_for_race.odds10_win.ge(1).all()
            and prices_for_race.odds10_place.ge(1).all()
        ):
            tenth.add(key)
    return ready, tenth, dict(rejected)


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    pins = {
        str(Path(f).resolve()): c.file_sha(f)
        for f in (__file__, slots.__file__, baseline.__file__)
    }
    proof = flat.production._doc(baseline.OUT / "report.json", "report_sha", pins)
    source = flat.production._table(
        baseline.OUT / "predictions.parquet", proof["prediction_sha"], pins
    )
    earlier = source.loc[source.race_date.between(str(FIRST), str(LAST))].copy()
    registration = c.seal(
        {
            "upstream_forecasts": proof["report_sha"],
            "chain_lock_sha": proof["fixed_lock_sha"],
            "source_files": pins,
            "role": "dated quotes define cohorts only; no target-day odds in probability forecasts",
            "years": sorted(earlier.race_date.str.slice(0, 4).unique()),
            "source_only_archive": True,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    catalog, origin = slots.long_dataset._inventory(c.ROOT, FIRST, LAST)
    prices, sed_origin = slots.odds_ablation._sed_prices(c.ROOT, FIRST, LAST)
    c.require(origin == sed_origin, "DIRT_PRIOR_QUOTES_SED_PROVENANCE")
    eligible, ten, failures = _eligible(earlier, prices, slots._payouts(catalog))
    quotes, ambiguous = slots._archived_quotes(eligible, FIRST, LAST)
    windows = {
        "ten_am": ten,
        **{slot: set() for slot in baseline.WINDOWS if slot != "ten_am"},
    }
    evidence = []
    for (key, slot), (_, receipt) in sorted(quotes.items()):
        windows[slot].add(key)
        evidence.append(
            {
                "date": key[0],
                "race_id": key[1],
                "slot": slot,
                "cutoff_minutes_before_post": eligible[key][1]
                - receipt["obtained_minute"],
                **receipt,
            }
        )
    quotes_path = store.write_json("tyb-evidence.json", evidence)
    challenger = earlier[[*KEYS, *[f"candidate_{h}" for h in HEADS]]].rename(
        columns={f"candidate_{h}": h for h in HEADS}
    )
    baseline_book = earlier.drop(columns=[f"candidate_{h}" for h in HEADS])
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "eligible_fields": len(eligible),
                "price_window_unique_races": len(set.union(*windows.values())),
                "scores": baseline._metrics_by_year(baseline_book, challenger, windows),
                "time_counts": {slot: len(races) for slot, races in windows.items()},
                "excluded": failures,
                "ambiguous_times": ambiguous,
                "tyb_evidence_sha": c.file_sha(quotes_path),
                "formal_sed_hjc_inventory": origin,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
