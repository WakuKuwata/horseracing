"""Recheck the frozen turf campaign across earlier races and archived slot rosters."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_v3_campaign as campaign

flat, c = campaign.flat, campaign.c
history, old = campaign.history, campaign.old
KEYS, HEADS, LABELS = campaign.KEYS, campaign.HEADS, campaign.LABELS
OUT = campaign.OUT.with_name("stable-turf-campaign-expanded-validation-20261203-v1")
PRICES = campaign.OUT.with_name("stable-v7-roi-prices-20261202-v1")
SLOTS = ("ten_am", "t90", "t60", "t30", "t15", "t5")
EXTRA_YEARS = ("2020", "2021")


def _locked(pins):
    read = flat.production._doc
    reg = read(campaign.OUT / "registration.json", "registration_sha", pins)
    chain = read(campaign.OUT / "locked-chain.json", "lock_sha", pins)
    result = read(campaign.OUT / "report.json", "report_sha", pins)
    c.require(
        reg["registration_sha"]
        == chain["registration_sha"]
        == result["registration_sha"]
        and result["lock_sha"] == chain["lock_sha"]
        and reg["target_day_jra_odds_in_predictors"] is False
        and result["same_day_odds_mutation_bitwise"]
        and len(chain["rounds"]) == result["rounds_completed"] == 100,
        "TURF_EXPANSION_LOCKED_CAMPAIGN",
    )
    parent, third = campaign._adopted(pins)
    c.require(
        parent["report_sha"] == result["adopted_v3_sha"],
        "TURF_EXPANSION_ACTIVE_TRAINING_REFERENCE",
    )
    layers, last, previous = [], None, parent["report_sha"]
    for item in chain["rounds"]:
        folder = campaign.OUT / f"round-{item['round']:03d}"
        report = read(folder / "report.json", "report_sha", pins)
        design = read(folder / "registration.json", "registration_sha", pins)
        choice = read(folder / "selection.json", "selection_sha", pins)
        c.require(
            item["report_sha"] == report["report_sha"]
            and report["selection_sha"] == choice["selection_sha"]
            and report["registration_sha"]
            == design["registration_sha"]
            == choice["registration_sha"]
            and design["previous_round_report_sha"] == previous
            and (design["signal"], design["method"]) == (item["signal"], item["method"])
            and item["working_adoption"] == report["working_adoption"],
            "TURF_EXPANSION_CAMPAIGN_ROUND_CHAIN",
        )
        previous = report["report_sha"]
        if report["working_adoption"]:
            model = flat._checked_file(folder / "model.json", report["model_sha"], pins)
            layers.append(
                (
                    item["signal"],
                    item["method"],
                    tuple(item["working_adoption"]),
                    c.read(model)["anchors"],
                )
            )
            last = flat._checked_file(
                folder / "adopted.parquet", report["output_sha"], pins
            )
    c.require(
        last is not None and len(layers) == result["working_adoptions"],
        "TURF_EXPANSION_CAMPAIGN_LAYER_COUNT",
    )
    final = pd.read_parquet(last)
    c.require(
        campaign._sha(final[list(HEADS)].to_numpy(float))
        == chain["final_probability_sha"],
        "TURF_EXPANSION_LOCKED_PREDICTION_IDENTITY",
    )
    for name, sha in result["files"].items():
        flat._checked_file(campaign.OUT / name, sha, pins)
    return result, third, final, layers


def _older_for_later(panel, third, pins, role):
    path = flat._checked_file(
        campaign.ROUND03 / "predictions.parquet", third["predictions_sha"], pins
    )
    headers = [f"baseline:{head}" for head in HEADS]
    raw = pd.read_parquet(
        path,
        columns=[*KEYS, *headers],
        filters=[("period", "==" if role == "morning" else "!=", "morning")],
    )
    return flat._join(panel.rows[KEYS], raw, headers)[headers].to_numpy(float)


def _scores(panel, revised, previous=None):
    current = {"frame": old.reference._observe(panel, revised, panel.p)}
    out = {"frozen_campaign_vs_v3": flat.comparison._summary(current, ("frame",))}
    if previous is not None:
        prior = {"frame": old.reference._observe(panel, panel.p, previous)}
        out["v3_vs_75_25"] = flat.comparison._summary(prior, ("frame",))
    return out


def _extra(pins, layers):
    first, _ = campaign._warm_sign(history.OUT, pins)
    later, _ = campaign._warm_sign(history.locked.OUT, pins)
    earliest = flat.production._table(
        history.OUT / "predictions.parquet", first["prediction_sha"], pins
    )
    received = flat.production._table(
        history.locked.OUT / "predictions.parquet", later["predictions_sha"], pins
    )
    labels = pd.concat(
        (earliest[[*KEYS, *LABELS]], received[[*KEYS, *LABELS]]), ignore_index=True
    )
    v3 = np.vstack(
        (
            earliest[[f"v3_{h}" for h in HEADS]].to_numpy(float),
            received[[f"candidate_{h}" for h in HEADS]].to_numpy(float),
        )
    )
    previous = np.vstack(
        (earliest[list(HEADS)].to_numpy(float), received[list(HEADS)].to_numpy(float))
    )
    vintage = campaign._panel(labels, v3)
    pd.testing.assert_frame_equal(vintage.rows[KEYS], labels[KEYS])
    cards = campaign._card("archive", labels[KEYS], pins)
    altered = cards.assign(**campaign.train.hurdle.baseline.deployed.PRICE_MUTATION)
    months = campaign._periods(vintage, ("2019", *EXTRA_YEARS))
    forecasts, fits = vintage, []
    for signal, method, selection, _ in layers:
        feature = campaign._signals(cards, forecasts, forecasts.p, signal, method)
        changed = campaign._signals(altered, forecasts, forecasts.p, signal, method)
        np.testing.assert_array_equal(feature, changed)
        result, coefficients = campaign._fit_step(
            forecasts, feature, method, (selection,), months
        )
        for half, coefficient in coefficients.items():
            cutoff = (date.fromisoformat(half) - timedelta(days=old.LAG)).isoformat()
            c.require(
                coefficient["through"] <= cutoff,
                "TURF_EXPANSION_INCLUDE_FUTURE_OUTCOME",
            )
        forecasts = campaign._panel(labels, result[selection])
        fits.append(
            {
                "signal": signal,
                "method": method,
                "selection": selection,
                "coefficients": coefficients,
            }
        )
    known = pd.read_parquet(campaign.OUT / "2019-locked.parquet")
    compare_19 = labels.race_date.str.startswith("2019")
    key_19 = labels.loc[compare_19, KEYS]
    expected = [f"candidate_{h}" for h in HEADS]
    np.testing.assert_array_equal(
        forecasts.p[compare_19],
        flat._join(key_19, known, expected)[expected].to_numpy(float),
    )
    reports = {}
    for role, years in (
        ("2020", ("2020",)),
        ("2021", ("2021",)),
        ("2020-21", EXTRA_YEARS),
    ):
        keep = labels.race_date.str[:4].isin(years).to_numpy()
        reports[role] = _scores(
            campaign._panel(labels.loc[keep], v3[keep]),
            forecasts.p[keep],
            previous[keep],
        )
    use = labels.race_date.ge("2020")
    tape = labels.loc[use].assign(
        **{
            **dict(zip(HEADS, v3[use].T, strict=True)),
            **{f"candidate_{h}": forecasts.p[use, i] for i, h in enumerate(HEADS)},
            **{f"prior75_{h}": previous[use, i] for i, h in enumerate(HEADS)},
        }
    )
    return reports, tape, fits


def _slot_scores(panel, revised, source):
    keys = panel.rows[KEYS]
    race_keys = KEYS[:2]
    sizes = keys.groupby(race_keys, observed=True).size()
    union = set()
    results, schedule = {}, []
    for slot in SLOTS:
        quoted = source.loc[source.slot.eq(slot), KEYS].drop_duplicates()
        if quoted.empty:
            results[slot] = {"races": 0, "status": "no eligible archived roster"}
            continue
        quoted_n = quoted.groupby(race_keys, observed=True).size()
        overlap = keys.merge(quoted, how="inner", on=KEYS, validate="one_to_one")
        coverage = overlap.groupby(race_keys, observed=True).size().to_frame("matched")
        coverage["roster"] = quoted_n.reindex(coverage.index)
        coverage["predicted"] = sizes.reindex(coverage.index)
        same = coverage.loc[
            coverage.matched.eq(coverage.roster)
            & coverage.matched.eq(coverage.predicted)
        ]
        selected = set(same.index)
        mask = pd.MultiIndex.from_frame(keys[race_keys]).isin(selected)
        if mask.any():
            subset = campaign._panel(
                panel.rows.loc[mask, [*KEYS, *LABELS]], panel.p[mask]
            )
            delta = _scores(subset, revised[mask])["frozen_campaign_vs_v3"]
            counts = {
                y: len([d for d, _ in selected if d.startswith(y)])
                for y in campaign.YEARS
            }
            results[slot] = {
                "races": len(selected),
                "year_races": counts,
                "metrics": delta,
                "overlap_with_roster_difference": int(len(coverage) - len(same)),
            }
            union.update(selected)
            schedule.extend((*key, slot) for key in sorted(selected))
        else:
            results[slot] = {"races": 0, "status": "no full-field turf overlap"}
    common = pd.MultiIndex.from_frame(keys[race_keys]).isin(union)
    selected = campaign._panel(
        panel.rows.loc[common, [*KEYS, *LABELS]], panel.p[common]
    )
    return (
        results,
        _scores(selected, revised[common]),
        pd.DataFrame(schedule, columns=[*race_keys, "slot"]),
    )


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (
            __file__,
            campaign.__file__,
            history.__file__,
            history.locked.__file__,
        )
    }
    campaign_report, third, stored, layers = _locked(pins)
    panel, _, _ = campaign._source(pins, third, "archive")
    start = panel.rows.race_date.ge(campaign.START).to_numpy()
    revised = flat._join(panel.rows[KEYS], stored, HEADS)[list(HEADS)].to_numpy(float)
    target = campaign._panel(panel.rows.loc[start, [*KEYS, *LABELS]], panel.p[start])
    prior = _older_for_later(target, third, pins, "archive")
    linked = flat.production._doc(PRICES / "report.json", "report_sha", pins)
    prices = flat._checked_file(
        PRICES / "prices.parquet", linked["outputs"]["prices.parquet"], pins
    )
    flat._checked_file(
        PRICES / "price-evidence.json", linked["outputs"]["price-evidence.json"], pins
    )
    # Do not load any price or payout values. Timing categories determine only which complete fields can be identified.
    rosters = pd.read_parquet(
        prices,
        columns=[*KEYS, "slot", "source_book"],
        filters=[("source_book", "==", "archive_proxy")],
    )
    morning, _, _ = campaign._source(pins, third, "morning")
    am_path = campaign.OUT / "morning-locked.parquet"
    names = [f"candidate_{h}" for h in HEADS]
    locked_am = flat._join(morning.rows[KEYS], pd.read_parquet(am_path), names)[
        names
    ].to_numpy(float)
    inventory = history.locked._morning_inventory(pins, sorted(set(morning.days)))
    registration = c.seal(
        {
            "sources": pins,
            "locked_chain_report_sha": campaign_report["report_sha"],
            "working_layers": [(g, m, p) for g, m, p, _ in layers],
            "additional_archive_only_years": EXTRA_YEARS,
            "saved_original_morning_reused": True,
            "price_values_read": False,
            "same_day_jra_odds_in_predictors": False,
            "archived_rows_for_timing_are_coverage_subsets_only": True,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    extra, extra_tape, fits = _extra(pins, layers)
    slot, union, slot_tape = _slot_scores(target, revised[start], rosters)
    all_archive = _scores(target, revised[start], prior)
    am = _scores(morning, locked_am, _older_for_later(morning, third, pins, "morning"))
    for metric in ("delta", "paired_day95"):
        assert (
            am["frozen_campaign_vs_v3"][metric]
            == campaign_report["reused_saved_morning_vs_adopted"][metric]
        )
    files = {
        name: c.file_sha(store.write_parquet(name, rows))
        for name, rows in (
            ("extra-archive.parquet", extra_tape),
            ("archive-slot-rosters.parquet", slot_tape),
        )
    }
    files["extra-fits.json"] = c.file_sha(
        store.write_json("extra-fits.json", {"layers": fits})
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "additional_archive": extra,
                "all_2023_26_archive": all_archive,
                "archive_slot": slot,
                "deduplicated_archive_slot_union": union,
                "saved_original_morning": am,
                "morning_inventory": inventory,
                "files": files,
                "additional_input_sources": pins,
                "archived_slots_evidence": "SED10 has no actual capture clock. TYB supplies archive timestamps and whole verified rosters. The same clock-free forecasts are scored for every matched proxy subset.",
                "canonical_training_promotion": False,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
