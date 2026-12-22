"""Score a locked hurdle candidate over matched historical JRDB quote windows."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_hurdle_locked_candidate_replay as fixed
from . import stable_slot_roi_archive as quotes

c, prior = fixed.c, fixed.experiment
BASE, CANDIDATE = fixed.CONTROL, fixed.CANDIDATE
KEYS = fixed.KEYS
PRICE_COLUMNS = [
    *KEYS,
    "slot",
    "win_quote",
    "place_quote",
    "win_payout",
    "place_payout",
]
NEW_YEARS = (2019, 2020)
WINDOWS = ("ten_am", "t90", "t60", "t30", "t15", "t5")
OUT = fixed.OUT.with_name("stable-hurdle-expanded-quote-replay-20261203-v1")


def _source(pins, store):
    original, selected, recent = fixed._locks(pins)
    read, parquet = (
        prior.baseline.risk.reference._read,
        prior.baseline.risk.reference._parquet,
    )
    older = read(fixed.OUT / "report.json", "report_sha", pins)
    old_setup = read(fixed.OUT / "registration.json", "registration_sha", pins)
    old_predictions = parquet(
        fixed.OUT / "historical-predictions.parquet",
        older["predictions"]["historical-predictions.parquet"],
        pins,
    )
    c.require(
        older["registration_sha"] == old_setup["registration_sha"]
        and old_setup["parent_round_sha"] == selected["report_sha"]
        and old_setup["settings"] == fixed.SETTINGS,
        "HURDLE_EXPANDED_RECIPE_CHAIN",
    )
    archive, _, recipe, design, _, _, _, _ = prior._source(pins)
    c.require(original["original_recipe"] == recipe, "HURDLE_EXPANDED_RECIPE_MODEL")
    with patch.object(fixed, "HISTORICAL", NEW_YEARS):
        new, new_scores, fits = fixed._older(
            archive, recipe, design["fixed_features"], store
        )
    history = pd.concat(
        [new, old_predictions, recent.loc[recent.cohort.ne("morning"), new.columns]],
        ignore_index=True,
    )
    c.require(
        not history.duplicated(KEYS).any()
        and set(history.race_date.str[:4]) == {str(y) for y in range(2019, 2027)},
        "HURDLE_EXPANDED_HISTORICAL_COVERAGE",
    )
    return (
        history,
        recent.loc[recent.cohort.eq("morning"), new.columns],
        new_scores,
        fits,
        selected,
        older,
    )


def _align_book(history):
    start, stop = map(
        date.fromisoformat, (history.race_date.min(), history.race_date.max())
    )
    sed, proof = quotes.odds_ablation._sed_prices(quotes.ROOT, start, stop)
    inventory, independent = quotes.long_dataset._inventory(quotes.ROOT, start, stop)
    c.require(proof == independent, "HURDLE_EXPANDED_ARCHIVE_SOURCE")
    keys = history[KEYS[:2]].drop_duplicates()
    sed = keys.merge(sed, on=KEYS[:2], how="inner", validate="one_to_many")
    sed_fields = dict(tuple(sed.groupby(KEYS[:2], sort=False)))
    payout_fields = quotes._payouts(
        {
            day: files
            for day, files in inventory.items()
            if day.isoformat() in set(keys.race_date)
        }
    )
    whole, morning, provenance, exclusions = {}, {}, {}, Counter()
    for key, field in history.groupby(KEYS[:2], sort=False):
        formal, paid = sed_fields.get(key), payout_fields.get(key)
        if formal is None or paid is None:
            exclusions["missing_formal_sed_or_hjc"] += 1
            continue
        official_keys = set(formal[KEYS[2:]].itertuples(index=False, name=None))
        if (
            set(field[KEYS[2:]].itertuples(index=False, name=None)) != official_keys
            or formal.abnormal_code.isin([1, 2]).any()
            or formal.post_minutes.nunique() != 1
            or int(formal.post_minutes.iloc[0]) < 0
        ):
            exclusions["formal_field_or_post_differs"] += 1
            continue
        win = quotes._book(paid[0], field.loc[field.win, "horse_number"])
        place = quotes._book(
            paid[1], field.loc[field.place.fillna(False), "horse_number"]
        )
        if win is None or place is None or not field.place_training_eligible.all():
            exclusions["win_or_place_payout_not_exactly_reconciled"] += 1
            continue
        post = int(formal.post_minutes.iloc[0])
        whole[key] = field, post, win, place
        source_day = date.fromisoformat(key[0])
        provenance[key] = {
            "post_minute_jst": post,
            "sed_sha": inventory[source_day]["SED"][0]["sha256"],
            "hjc_sha": paid[2],
            "place_payout_depth": len(place),
        }
        if (
            quotes.odds_ablation.MIN_POST_MINUTES
            <= post
            <= quotes.odds_ablation.MAX_POST_MINUTES
        ):
            prices = {
                n: (
                    quotes.roi.stable_slots._price(a),
                    quotes.roi.stable_slots._price(b),
                )
                for n, a, b in formal[
                    ["horse_number", "odds10_win", "odds10_place"]
                ].itertuples(index=False, name=None)
            }
            if all(win is not None for win, _ in prices.values()):
                morning[key] = prices
            else:
                exclusions["sed10_win_quote_incomplete"] += 1
        else:
            exclusions["sed10_outside_post_window"] += 1
    return whole, morning, provenance, exclusions, proof


def _price_tape(whole, morning, provenance):
    stamps = [date.fromisoformat(d) for d, _ in whole]
    eligible = {
        key: (set(info[0].horse_number), info[1]) for key, info in whole.items()
    }
    windows, ambiguous = quotes._archived_quotes(eligible, min(stamps), max(stamps))
    windows.update(
        {
            (key, "ten_am"): (
                price,
                {"source": "JRDB_SED_ODDS10", "taken_minute_jst": None},
            )
            for key, price in morning.items()
        }
    )
    origin, rows = [], []
    for (key, slot), (values, evidence) in sorted(windows.items()):
        field, post, win, place = whole[key]
        if not all(w is not None for w, _ in values.values()):
            continue
        if slot != "ten_am":
            c.require(
                quotes._offset_window(post, evidence["obtained_minute"]) == slot,
                "HURDLE_EXPANDED_TYB_WINDOW",
            )
        quote_markets = ["win"] + (
            ["place"] if all(p is not None for _, p in values.values()) else []
        )
        if "place" not in quote_markets:
            values = {n: (w, None) for n, (w, p) in values.items()}
        for record in field[KEYS].itertuples(index=False, name=None):
            n = record[-1]
            rows.append((*record, slot, *values[n], win.get(n, 0), place.get(n, 0)))
        origin.append(
            dict(zip(KEYS[:2], key, strict=True))
            | {"slot": slot, "complete_priced_markets": quote_markets}
            | provenance[key]
            | evidence
        )
    return pd.DataFrame(rows, columns=PRICE_COLUMNS), origin, ambiguous


def _score(frame):
    return fixed._score(
        frame, fixed._array(frame, CANDIDATE), fixed._array(frame, BASE)
    )


def _subsets(frame):
    by_year = {
        str(year): frame.loc[frame.race_date.str[:4].eq(str(year))]
        for year in range(2019, 2027)
    }
    by_year["2019-20"] = frame.loc[frame.race_date.str[:4].isin(map(str, NEW_YEARS))]
    by_year["all"] = frame
    return {period: _score(rows) for period, rows in by_year.items() if not rows.empty}


def _ev_diagnostic(rows):
    depth = (
        pd.Series(rows.place_payout.gt(0))
        .groupby(rows.race_id, sort=False)
        .transform("sum")
    )
    values = {}
    for ref in (BASE, CANDIDATE):
        p = fixed._array(rows, ref)
        calibrated = {
            "win": p[:, 0],
            "place": np.where(depth.to_numpy() == 2, p[:, 1], p[:, 2]),
        }
        values[ref] = {}
        for market, probabilities in calibrated.items():
            price = rows[f"{market}_quote"].to_numpy(float)
            payout = rows[f"{market}_payout"].to_numpy(int)
            purchase = np.isfinite(price) & (probabilities * price >= 1)
            values[ref][market] = {
                "tickets": int(purchase.sum()),
                "hits": int((purchase & (payout > 0)).sum()),
                "stake_yen": int(100 * purchase.sum()),
                "return_yen": int(payout[purchase].sum()),
            }
    return values


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (
            __file__,
            fixed.__file__,
            prior.__file__,
            quotes.__file__,
            quotes.odds_ablation.__file__,
            quotes.long_dataset.__file__,
        )
    }
    original, selected, _ = fixed._locks(pins)
    setup = c.seal(
        {
            "candidate": CANDIDATE,
            "control": BASE,
            "weights": fixed.SETTINGS,
            "blend_after_calibration": [0.5, 0.5],
            "previous_round_sha": selected["report_sha"],
            "previous_registration_sha": original["registration_sha"],
            "new_holdout_years": NEW_YEARS,
            "archive_period": [2019, 2026],
            "saved_morning_reused": True,
            "same_day_prices_in_predictions": False,
            "archive_scope": "Archived features and formal SED/HJC. SED10 has a nominal hour, TYB the original internal price minute, neither is proof of contemporaneous availability. No final odds substituted.",
            "ev_diagnostic_rule": "No fit/selection of betting rules. Nominal EV >= 1 at recorded prices; settlement per JPY 100 from HJC; single archived place quote.",
            "prediction_module_pins": pins.copy(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", setup)
    archive, morning, new, fits, _, older = _source(pins, store)
    all_predictions = store.write_parquet("historical-predictions.parquet", archive)
    whole, sed10, provenance, excluded, source = _align_book(archive)
    print(
        "Obstacle SED/HJC matched fields", len(whole), "SED10", len(sed10), flush=True
    )
    tape, quote_sources, ambiguous = _price_tape(whole, sed10, provenance)
    prices_path = store.write_parquet("price-coverage.parquet", tape)
    evidence_path = store.write_json("quote-evidence.json", quote_sources)
    expected = archive[KEYS[:2]].drop_duplicates()
    rows = archive.merge(
        pd.DataFrame(whole.keys(), columns=KEYS[:2]),
        on=KEYS[:2],
        validate="many_to_one",
    )
    blocks = {}
    for name in WINDOWS:
        prices = tape.loc[tape.slot.eq(name)]
        if prices.empty:
            blocks[name] = {"races": 0, "runners": 0, "complete_place_quote_races": 0}
            continue
        merged = prices.merge(rows, on=KEYS, how="inner", validate="one_to_one")
        c.require(len(merged) == len(prices), "HURDLE_EXPANDED_QUOTED_FIELD_CHANGED")
        merged = merged.sort_values([*KEYS[:2], "horse_number"], kind="stable")
        blocks[name] = {
            "races": merged.race_id.nunique(),
            "runners": len(merged),
            "complete_place_quote_races": int(
                merged.place_quote.notna().groupby(merged.race_id).all().sum()
            ),
            "metrics": _subsets(merged),
            "fixed_ev_diagnostic": _ev_diagnostic(merged),
        }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": setup["registration_sha"],
                "previous_fixed_replay_sha": older["report_sha"],
                "verified_archive_all": _subsets(archive),
                "verified_sed_hjc": _subsets(rows),
                "new_holdout": new,
                "archived_quote_windows": blocks,
                "verified_saved_morning_reused": _score(morning),
                "historical_races_total": len(expected),
                "settled_races": len(whole),
                "price_matched_unique_races": tape.race_id.nunique(),
                "archive_inventory": source,
                "inputs": pins,
                "exclusions": dict(excluded),
                "ambiguous_tyb_omitted": ambiguous,
                "new_refits": fits,
                "serving_activation": False,
                "outputs": {
                    p.name: c.file_sha(p)
                    for p in (all_predictions, prices_path, evidence_path)
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
