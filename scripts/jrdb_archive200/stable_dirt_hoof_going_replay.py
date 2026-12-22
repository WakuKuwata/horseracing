"""Test JRDB hoof shape and past footing without present-race ground-state leakage."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.decode import split_records
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.layout import kyi, sed
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import long_dataset
from . import stable_v12_expanded_morning as morning
from . import stable_v12_v4_depth_calibration as base
from . import stable_v12_v4_joint_scores as scoring
from .stable_v7_residual_morning_parity import _morning_raw

p, c, audit = base.probe, base.common, base.audit
KEYS, HEADS, METRICS = p.KEYS, p.HEADS, p.METRICS
publisher = morning.publisher
LAG = 8
SPLIT = "2024-07-01"
FIRST = date(2020, 1, 1)
ARCHIVE_END = publisher.HISTORY_END
CODE_DOC = "https://api.jrdb.com/docs/codes"
HOOF_FIELD = next(f for f in kyi.LAYOUT.fields if f.name == "hoof_code")
HOOF = {
    f"{code:02}": (shape, size)
    for shape, start in enumerate((1, 5, 9, 17, 21))
    for size, code in enumerate(range(start, start + 4))
}
GOING = {
    n: g for g, start in enumerate((10, 20, 30, 40)) for n in range(start, start + 3)
}
FAMILIES = (
    "hoof_only",
    "horse_form_only",
    "hoof_x_wet",
    "hoof_x_heavy",
    "horse_form_x_wet",
    "hoof_and_horse_x_wet",
)
PENALTIES = (0.05, 0.20, 0.60)
SHARES = (0.20, 0.45, 0.75)
MATCHES = p.ROOT / "stable-morning-matched-diagnostics-20261202-v2"
SED_FIELDS = {
    field.name: field
    for field in sed.LAYOUT.fields
    if field.name
    in ("track_code", "going_code", "abnormal_code", "finish_order", "distance")
}


def _key(raw, stamp, rid):
    return (
        stamp.isoformat(),
        rid,
        horse_id_from_blood_no(raw[10:18].decode("ascii"), race_year=stamp.year),
        int(raw[8:10]),
    )


def _hoof(member, keys):
    observations = []
    records, rejected, _ = split_records(member.raw, kyi.LAYOUT.data_length)
    c.require(not rejected, "HOOF_KYI_FRAMING")
    for row, _, raw in records:
        rid = race_id_from_key(raw[:8].decode("ascii"), file_year=member.day.year)
        if rid is not None and rid in keys:
            token = publisher.decode_field(raw, HOOF_FIELD, row)
            code = None if token is None else f"{int(token):02d}"
            observations.append((*_key(raw, member.day, rid), code))
    return observations


def _result(member):
    observations = []
    records, rejected, _ = split_records(member.raw, sed.LAYOUT.data_length)
    c.require(not rejected, "HOOF_SED_FRAMING")
    for row, _, raw in records:
        if raw[SED_FIELDS["track_code"].slice] != b"2":
            continue
        rid = race_id_from_key(raw[:8].decode("ascii"), file_year=member.day.year)
        if rid is None:
            continue
        c.require(raw[18:26] == member.day.strftime("%Y%m%d").encode(), "HOOF_SED_DAY")
        values = {
            field: publisher.decode_field(raw, SED_FIELDS[field], row)
            for field in ("going_code", "abnormal_code", "finish_order", "distance")
        }
        status, order = values["abnormal_code"], values["finish_order"]
        if status not in (0, 3, 4, 5, 6) and not (status is None and (order or 0) > 0):
            continue
        going = GOING.get(values["going_code"])
        if going is not None and values["distance"] is not None:
            observations.append(
                (
                    *_key(raw, member.day, rid),
                    going,
                    values["distance"],
                    order if (order or 0) > 0 and status not in (3, 4) else None,
                )
            )
    return observations


def _finish_frame(records):
    frame = pd.DataFrame(records, columns=[*KEYS, "ground", "distance", "order"])
    c.require(not frame.duplicated(KEYS).any(), "HOOF_SED_DUPLICATE")
    if frame.empty:
        return frame.assign(quality=pd.Series(dtype=float))
    groups = frame.groupby(["race_date", "race_id"], sort=False)
    count = groups.ground.transform("size").to_numpy()
    distinct = groups.ground.nunique()
    c.require(distinct.eq(1).all(), "HOOF_SED_GROUND_CONFLICT")
    order = frame.order.fillna(count.max()).to_numpy(float)
    quality = 1 - 2 * (np.minimum(order, count) - 1) / np.maximum(count - 1, 1)
    return frame.assign(quality=quality)


def _raw_inputs(panels, pins):
    target = {
        span: {
            stamp: set(group.race_id)
            for stamp, group in panel.rows.groupby("race_date", sort=False)
        }
        for span, panel in panels.items()
    }
    archive_day = {
        day: races
        for span in ("2024", "2025", "2026")
        for day, races in target[span].items()
    }
    inventory, proof = long_dataset._inventory(base.ROOT, FIRST, ARCHIVE_END)
    path = base.ROOT / proof["path"]
    pins[str(path)] = proof["sha256"]
    pins[str(path.with_name("qualification.final.json"))] = proof[
        "qualification_sha256"
    ]
    codes, records = [], []
    for stamp, bundle in sorted(inventory.items()):
        historical = long_dataset._single(bundle, "SED")
        if historical is not None:
            records.extend(_result(long_dataset._member(base.ROOT, historical, stamp)))
        keys = archive_day.get(stamp.isoformat())
        if keys:
            card = long_dataset._single(bundle, "KYI")
            c.require(card is not None, "HOOF_HISTORICAL_KYI_MISSING")
            codes.extend(_hoof(long_dataset._member(base.ROOT, card, stamp), keys))
    known = pd.DataFrame(codes, columns=[*KEYS, "hoof_code"])
    paths = p.forecast.c.MORNING
    manifest = publisher.rank._manifest(paths, "jrdb-morning-dataset-v1")
    days = sorted(target["morning"])
    sources = _morning_raw(manifest, days)
    receipts, saved, extensions = {}, [], {}
    for stamp in days:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        card = sources[stamp]["KYI"]
        c.require(publisher.morning.available(card) <= cutoff, "HOOF_KYI_AFTER_MORNING")
        previous = publisher._recent(day - timedelta(days=LAG), cutoff)
        c.require(
            all(
                ARCHIVE_END < member.day <= day - timedelta(days=LAG)
                for member in previous
            ),
            "HOOF_FORMAL_SED_FUTURE",
        )
        extensions[stamp] = [entry for source in previous for entry in _result(source)]
        receipts[stamp] = {
            "cutoff": cutoff.isoformat(),
            "kyi": publisher.morning.reference(card),
            "formal_sed": [publisher.morning.reference(source) for source in previous],
            "available_morning_source_kinds": sorted(sources[stamp]),
            "current_race_going_used": False,
        }
        saved.extend(_hoof(card, target["morning"][stamp]))
    morning_codes = pd.DataFrame(saved, columns=[*KEYS, "hoof_code"])
    history = _finish_frame(records)
    return known, morning_codes, history, extensions, receipts


def _times(dates):
    dt = pd.to_datetime(dates)
    return dt.to_numpy(dtype="datetime64[D]").astype(
        "int64"
    ), dt.dt.dayofyear.to_numpy()


def _attach(panel, source):
    rows = panel.rows[KEYS].merge(
        source,
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    c.require(rows["_merge"].eq("both").all(), "HOOF_KYI_FULL_ROSTER")
    return rows.hoof_code


def _inputs(panel, card, hoof, history):
    date_num, day_of_year = _times(card.race_date)
    races = history[[*KEYS[:2], "ground"]].drop_duplicates()
    archived_num, archived_year_day = _times(races.race_date)
    venue = races.race_id.str[4:6].to_numpy()
    target_venue = card.race_id.str[4:6].to_numpy()[panel.starts]
    ground = races.ground.to_numpy()
    field_prior = np.zeros((len(panel.sizes), 2))
    for i, (day, year_day, course) in enumerate(
        zip(
            date_num[panel.starts], day_of_year[panel.starts], target_venue, strict=True
        )
    ):
        age = day - archived_num
        past = age >= LAG
        cycle = np.abs(year_day - archived_year_day)
        seasonal = np.exp(-0.5 * (np.minimum(cycle, 366 - cycle) / 51) ** 2)
        global_weight = np.exp2(-np.clip(age, 0, None) / 1000) * seasonal * past
        local_weight = global_weight * (venue == course)
        for j, cut in enumerate((1, 2)):
            combined = np.dot(global_weight, ground >= cut) / global_weight.sum()
            field_prior[i, j] = (
                np.dot(local_weight, ground >= cut) + 30 * combined
            ) / (local_weight.sum() + 30)
    track = history.sort_values(["horse_id", "race_date"], kind="stable")
    dates, _ = _times(track.race_date)
    grouped = track.groupby("horse_id", sort=False).indices
    weather = track.ground.to_numpy() >= 1
    rank = track.quality.to_numpy(float)
    trip = track.distance.to_numpy(float)
    distances = card.distance.to_numpy(float)
    performance = np.zeros((len(card), 4))
    for i, (horse, day, distance) in enumerate(
        zip(card.horse_id, date_num, distances, strict=True)
    ):
        index = grouped.get(horse)
        if index is None:
            continue
        end = np.searchsorted(dates[index], day - LAG, side="right")
        prior = index[max(0, end - 24) : end]
        if not len(prior):
            continue
        w = np.exp2(-(day - dates[prior]) / 200) * np.exp(
            -np.abs(distance - trip[prior]) / 650
        )
        wet = w * weather[prior]
        dry = w * ~weather[prior]
        mean = np.dot(w, rank[prior]) / (w.sum() + 2.0)
        residual = rank[prior] - mean
        performance[i] = (
            mean,
            np.dot(dry, residual) / (dry.sum() + 2.0),
            np.dot(wet, residual) / (wet.sum() + 2.0),
            wet.sum(),
        )

    def nominal(j, n):
        numbers = (
            hoof.map({code: key[j] for code, key in HOOF.items()})
            .fillna(-1)
            .to_numpy(int)
        )
        return (numbers[:, None] == np.arange(n)).astype(float)

    conformation = np.column_stack([nominal(0, 5), nominal(1, 4)])
    return conformation, performance, field_prior


def _design(panel, data, wet, heavy, centers):
    hoof, form, _ = data
    form_mean, dry_value, wet_value, _ = form.T
    typical = form_mean[:, None]
    wet_x = (wet[panel.races] - centers[0])[:, None]
    heavy_x = (heavy[panel.races] - centers[1])[:, None]
    footing = np.column_stack([dry_value, wet_value]) * wet_x
    groups = {
        "hoof_only": hoof,
        "horse_form_only": typical,
        "hoof_x_wet": np.column_stack([hoof, hoof * wet_x]),
        "hoof_x_heavy": np.column_stack([hoof, hoof * heavy_x]),
        "horse_form_x_wet": np.column_stack([typical, footing]),
        "hoof_and_horse_x_wet": np.column_stack([hoof, typical, hoof * wet_x, footing]),
    }
    return {
        key: value
        - (np.add.reduceat(value, panel.starts, axis=0) / panel.sizes[:, None])[
            panel.races
        ]
        for key, value in groups.items()
    }


def _trial(panel, data, centers, rules, coefficients):
    _, _, prior = data
    ones, zero = np.ones(len(prior)), np.zeros(len(prior))
    dry = _design(panel, data, zero, zero, centers)
    moist = _design(panel, data, ones, zero, centers)
    heavy = _design(panel, data, ones, ones, centers)
    fractions = (1 - prior[:, 0], prior[:, 0] - prior[:, 1], prior[:, 1])
    cache = {}
    for name, option in rules.items():
        family, penalty, share = option["family"], option["penalty"], option["share"]
        group = family, penalty
        if group not in cache:
            changes = sum(
                weight[panel.races, None]
                * panel._balanced(designs[family] @ coefficients[group])
                for weight, designs in zip(fractions, (dry, moist, heavy), strict=True)
            )
            cache[group] = changes - panel.p
        candidate = panel.p + share * cache[group]
        panel.check(candidate)
        yield name, candidate


def _read_card(panel, raw):
    card = panel.rows[KEYS].merge(raw, on=KEYS, how="left", validate="one_to_one")
    c.require(card.distance.notna().all(), "HOOF_CARD_DISTANCE")
    return card


def _collect(panel, card, hoof, history, extensions=None):
    if extensions is None:
        return _inputs(panel, card, hoof, history)
    parts = []
    for stamp, cohort in card.groupby("race_date", sort=False):
        mask = panel.rows.race_date.eq(stamp)
        local_panel = base._panel(panel.rows.loc[mask], panel.p[mask])
        form = pd.concat([history, _finish_frame(extensions[stamp])], ignore_index=True)
        parts.append(_inputs(local_panel, cohort, hoof.loc[mask], form))
    return tuple(np.concatenate(items) for items in zip(*parts, strict=True))


def _score_masks(span, panel, extra, matching):
    masks = {span: np.ones(len(panel.sizes), bool)}
    if span == "morning":
        return masks | {"morning_original": ~extra, "morning_additional": extra}
    selected = matching.loc[matching.historical_date.str.startswith(span)]
    hit = (
        panel.rows.race_id.iloc[panel.starts]
        .isin(selected.historical_race_id)
        .to_numpy(bool)
    )
    c.require(
        int(hit.sum()) == selected.historical_race_id.nunique(), "HOOF_MATCH_FIELDS"
    )
    return masks | {f"{span}_matched": hit}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f)): c.file_sha(Path(f))
        for f in (__file__, base.__file__, scoring.__file__)
    }
    flat, _, everything = base._baselines(pins)
    panels = everything["dirt"]
    panel, saved_card, added, expected_receipts = morning.load("dirt", pins)
    panels["morning"] = panel
    archived, live, history, extensions, receipts = _raw_inputs(panels, pins)
    for stamp in receipts:
        admitted = (date.fromisoformat(stamp) - timedelta(days=LAG)).isoformat()
        expected = [
            member
            for member in expected_receipts[stamp]["formal_sed"]
            if member["data_date"] <= admitted
        ]
        c.require(
            receipts[stamp]["formal_sed"] == expected,
            "HOOF_FORMAL_SED_RECEIPT_CHANGED",
        )
    archive_cards = pd.read_parquet(
        p.forecast.dirt.t.HISTORY,
        columns=[*KEYS, "distance"],
        filters=[("race_date", ">=", "2024-01-01"), ("track_code", "==", 2)],
    )
    matched = audit._sealed(MATCHES / "report.json", "report_sha", pins)
    table = audit._table(
        MATCHES / "matched-fields.parquet", matched["match_pairs_sha"], pins
    )
    matching = table.loc[table.stage.eq("input_coverage") & table.surface.eq("dirt")]
    options = {
        c.digest(recipe): recipe
        for recipe in (
            dict(family=family, penalty=penalty, share=share)
            for family, penalty, share in product(FAMILIES, PENALTIES, SHARES)
        )
    }
    register = c.seal(
        {
            "same_day_odds_used": False,
            "current_race_going_used": False,
            "v12_release_sha": flat["release_sha"],
            "source_sha": pins,
            "hoof_code_book": CODE_DOC,
            "accepted_hoof_codes": HOOF,
            "prior": "JRDB dirt SED before D-8; Gaussian calendar weighting and venue shrinkage, no current going or weather inputs.",
            "fit": "H1 2024, actual going trains the conditional relationship but does not appear in predictions. H2 2024 selects one setting per family on marginalized losses.",
            "selection": options,
            "morning_receipts": receipts,
            "place": "Use official paid 2/3 slots as in current model evaluation.",
            "limits": "Retrospective archives reproduce inputs but do not prove exact original publish time. Morning KYI has original receipt and availability proof. Ground condition is marginalized for all periods.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", register)
    target = panels["2024"]
    mask = target.days < SPLIT
    use = mask[target.races]
    learning = base._panel(target.rows.loc[use], target.p[use])
    fit_card = _read_card(learning, archive_cards)
    fit_hoof = _attach(learning, archived)
    fitted_input = _collect(learning, fit_card, fit_hoof, history)
    outcomes = history[[*KEYS[:2], "ground"]].drop_duplicates()
    outcomes = learning.rows.iloc[learning.starts][KEYS[:2]].merge(
        outcomes, on=KEYS[:2], validate="one_to_one"
    )
    c.require(len(outcomes) == len(learning.sizes), "HOOF_TRAINING_LABEL_MISSING")
    actual_wet = outcomes.ground.to_numpy() >= 1
    actual_heavy = outcomes.ground.to_numpy() >= 2
    centers = [float(actual_wet.mean()), float(actual_heavy.mean())]
    fit_design = _design(learning, fitted_input, actual_wet, actual_heavy, centers)
    coefficients = {
        (group, option): scoring._fit(
            learning, fit_design[group], "runner_calibrated", option
        )
        for group, option in product(FAMILIES, PENALTIES)
    }
    infer_card = _read_card(target, archive_cards)
    infer_hoof = _attach(target, archived)
    infer_input = _collect(target, infer_card, infer_hoof, history)
    development = {
        key: scoring._score(target, guess, ~mask)
        for key, guess in _trial(target, infer_input, centers, options, coefficients)
    }
    picked = {
        min(
            (key for key, recipe in options.items() if recipe["family"] == group),
            key=lambda key: (development[key]["worst_relative"], key),
        )
        for group in FAMILIES
    }
    fixed = {key: options[key] for key in sorted(picked)}
    selection = c.seal(
        {
            "registration_sha": register["registration_sha"],
            "fixed": fixed,
            "model": {
                key: coefficients[(rule["family"], rule["penalty"])].tolist()
                for key, rule in fixed.items()
            },
            "weather_centers_from_fit": centers,
            "development": development,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    scores, coverage = {}, {}
    for span in ("2025", "2026", "morning"):
        panel = panels[span]
        card = saved_card if span == "morning" else _read_card(panel, archive_cards)
        hoof = _attach(panel, live if span == "morning" else archived)
        extra = extensions if span == "morning" else None
        data = _collect(panel, card, hoof, history, extra)
        prior = data[-1]
        coverage[span] = {
            "races": len(panel.sizes),
            "runners": len(card),
            "valid_hoof": int(hoof.isin(HOOF).sum()),
            "unknown_hoof": int((~hoof.isin(HOOF)).sum()),
            "observed_codes": hoof.fillna("blank")
            .value_counts()
            .sort_index()
            .to_dict(),
            "wet_prior_range": [float(prior[:, 0].min()), float(prior[:, 0].max())],
            "heavy_prior_range": [float(prior[:, 1].min()), float(prior[:, 1].max())],
        }
        if span != "morning":
            source = panel.rows.iloc[panel.starts][KEYS[:2]]
            actual = source.merge(
                history[[*KEYS[:2], "ground"]].drop_duplicates(),
                on=KEYS[:2],
                how="left",
                validate="one_to_one",
            ).ground
            yes = actual.notna()
            observed = actual.to_numpy(float)[yes]
            coverage[span]["ground_only_diagnostic"] = {
                "observed": int(yes.sum()),
                "wet_rate": float((observed >= 1).mean()),
                "wet_brier": float(np.square(prior[yes, 0] - (observed >= 1)).mean()),
                "heavy_brier": float(np.square(prior[yes, 1] - (observed >= 2)).mean()),
            }
        masks = _score_masks(span, panel, added, matching)
        forecast = dict(_trial(panel, data, centers, fixed, coefficients))
        scores.update(
            {
                scope: {
                    key: scoring._score(panel, values, mask, detail=True)
                    for key, values in forecast.items()
                }
                for scope, mask in masks.items()
            }
        )
        if span == "morning":
            poisoned = card.assign(
                going_code=40,
                official_going="不良",
                weather_code=7,
                win_odds=999.0,
                place_low=1.01,
                place_high=999.0,
            )
            perturbed = _collect(panel, poisoned, hoof, history, extra)
            for state, test in zip(data, perturbed, strict=True):
                np.testing.assert_array_equal(state, test)
            for key, values in _trial(panel, perturbed, centers, fixed, coefficients):
                np.testing.assert_array_equal(values, forecast[key])
            vectors = panel.rows[[*KEYS, *p.forecast.LABELS]].assign(
                hoof_known=hoof.isin(HOOF),
                wet_prior=prior[panel.races, 0],
                heavy_prior=prior[panel.races, 1],
            )
            for key, values in (("v12", panel.p), *forecast.items()):
                for j, head in enumerate(HEADS):
                    vectors[f"{key}_{head}"] = values[:, j]
            vector_path = store.write_parquet("morning-vectors.parquet", vectors)
    passed = [
        key
        for key in fixed
        if all(max(group[key]["delta"].values()) < 0 for group in scores.values())
    ]
    return store.write_json(
        "report.json",
        c.seal(
            {
                "candidate_families": list(FAMILIES),
                "screened": len(options),
                "fixed": fixed,
                "coverage": coverage,
                "scores": scores,
                "passing_all_three_every_cohort": passed,
                "v12_release_sha": flat["release_sha"],
                "same_day_odds_used": False,
                "current_race_going_used": False,
                "same_day_quote_and_going_mutation_invariant": True,
                "production_changed": False,
                "registration_sha": register["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "morning_vectors_sha": c.file_sha(vector_path),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    print(run(cli.parse_args().output), flush=True)
