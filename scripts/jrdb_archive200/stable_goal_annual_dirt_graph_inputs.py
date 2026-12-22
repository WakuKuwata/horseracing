"""Verify archive-only inputs for the annual dirt correction backcast."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import stable_dirt_frozen_candidate_recheck as frozen
from . import stable_dirt_seasonal_update_gates as season
from . import stable_goal_flat_long_window_train as modern
from . import stable_v13_dirt_vintage_vectors as original

p, c, audit, recent = original.p, original.c, original.audit, original.recent
LABELS, KEYS, HEADS = p.forecast.LABELS, p.KEYS, p.HEADS
REFERENCES = p.ROOT / "stable-v13-dirt-vintage-vectors-20261202-v1"
V16 = p.ROOT / "stable-v16-research-baseline-20261202-v1"


def code_pins(entry):
    middle = recent.VINTAGE
    modules = (
        original, recent, middle, middle.dirt, middle.dirt.parents,
        middle.pooling.residual, middle.pooling.base.v11.research,
        original.incident, original.incident.increment, original.incident.prior,
        modern.training, modern.parent.earlier, frozen,
    )
    files = (entry.resolve(), Path(__file__).resolve(), *(Path(m.__file__).resolve() for m in modules))
    return {str(path): c.file_sha(path) for path in files}


def _archive(path, digest, pins, **kwargs):
    c.require(c.file_sha(path) == digest, "ANNUAL_DIRT_SIGNED_SOURCE_HASH")
    pins[str(path)] = digest
    return pd.read_parquet(path, **kwargs)


def align(panel, tape, columns):
    c.require(not tape.duplicated(KEYS).any(), "ANNUAL_DIRT_FORECAST_DUPLICATE")
    rows = panel.rows[KEYS].merge(tape[[*KEYS, *columns]], on=KEYS, how="left", validate="one_to_one")
    pd.testing.assert_frame_equal(panel.rows[KEYS], rows[KEYS], check_dtype=False)
    values = rows[columns].to_numpy(float)
    panel.check(values)
    return values


def match_whole_fields(panel, replacements, columns):
    left_sizes = panel.rows.groupby(KEYS[:2]).size()
    right_sizes = replacements.groupby(KEYS[:2]).size()
    joined = panel.rows[KEYS].merge(replacements[KEYS], on=KEYS, validate="one_to_one")
    observed = joined.groupby(KEYS[:2]).size()
    complete = observed.index[(observed.eq(left_sizes.reindex(observed.index))) & (
        observed.eq(right_sizes.reindex(observed.index))
    )]
    c.require(len(complete) > 0, "ANNUAL_DIRT_NO_WHOLE_FIELDS")
    ordered = panel.rows.merge(complete.to_frame(index=False), on=KEYS[:2], validate="many_to_one")
    return p.Panel(ordered[[*KEYS, *LABELS, *columns]])


def anchors(pins, years, stop):
    history = p.forecast.dirt.t.HISTORY
    signed = audit._sealed(p.INPUT / "report.json", "report_sha", pins)
    policy = audit._sealed(p.INPUT / "registration.json", "registration_sha", pins)
    c.require(
        signed["registration_sha"] == policy["registration_sha"]
        and policy["market_prices_at_target_used"] is False,
        "ANNUAL_DIRT_V7_INPUT_POLICY",
    )
    raw_columns = list(dict.fromkeys([*KEYS, *LABELS, "track_code", "distance", *recent.base.v11.research.pace.RAW_FEATURES]))
    card_all = _archive(
        history, signed["sources"][str(history)], pins, columns=raw_columns,
        filters=[("race_date", ">=", "2021-01-01"), ("race_date", "<=", stop), ("track_code", "=", 2)],
    )
    cards = card_all.drop(columns=LABELS)
    reference_22 = audit._sealed(recent.PREVIOUS.VINTAGE / "report.json", "report_sha", pins)
    name = "dirt/forecasts.parquet"
    panels = {"2022": p.Panel(_archive(recent.PREVIOUS.VINTAGE / name, reference_22["outputs"][name], pins))}
    old = recent.VINTAGE.dirt.parents.vintage
    directory, prefix = old.older.SOURCES["dirt"]
    previous = audit._sealed(directory / "report.json", "report_sha", pins)
    name = "2021/predictions.parquet"
    cols = [f"{prefix}_{col}" for col in p.forecast.NATIVE]
    previous_tape = _archive(directory / name, previous["outputs"][name], pins, columns=[*KEYS, *cols])
    prior = card_all.loc[card_all.race_date.str.startswith("2021"), [*KEYS, *LABELS]].merge(
        previous_tape.rename(columns=dict(zip(cols, HEADS, strict=True))), on=KEYS, how="left", validate="one_to_one",
    )
    c.require(len(prior) == len(previous_tape), "ANNUAL_DIRT_2021_ANCHOR_SCOPE")
    panels["2021"] = p.Panel(prior)
    for year in years[1:]:
        name = f"{year}/forecasts.parquet"
        data = _archive(p.INPUT / name, signed["outputs"][name], pins, filters=[("race_date", "<=", stop)])
        data = data.merge(cards[KEYS], on=KEYS, how="inner", validate="one_to_one")
        if year != years[-1]:
            c.require(data.race_id.nunique() == signed["periods"][year]["dirt_races"], "ANNUAL_DIRT_V7_ANCHOR_SCOPE")
        panels[year] = p.Panel(data)
    return panels, cards, {"2021": previous["report_sha"], "2022": reference_22["report_sha"], "2023 onward": signed["report_sha"]}


def references(pins, stop):
    vintage = audit._sealed(REFERENCES / "report.json", "report_sha", pins)
    research = audit._sealed(V16 / "report.json", "report_sha", pins)
    c.require(
        vintage["same_day_odds_used"] is False and research["same_day_odds_probability_input"] is False,
        "ANNUAL_DIRT_HISTORICAL_QUOTE_INPUT",
    )
    v13 = _archive(REFERENCES / "predictions.parquet", vintage["output_file_sha"]["predictions.parquet"], pins, filters=[("race_date", "<=", stop)])
    v16 = _archive(V16 / "dirt-archive.parquet", research["output_file_sha"]["dirt-archive.parquet"], pins, filters=[("race_date", "<=", stop)])
    aliases = {f"candidate_{col}": col for col in HEADS}
    pd.testing.assert_frame_equal(v13.rename(columns=aliases)[list(v16)], v16, check_exact=True)
    return v13, {"v13": vintage["report_sha"], "v16": research["report_sha"], "v13_v16_bitwise_equal": True}


def globals_(panels, pins, years):
    result = {}
    for year in years:
        if year == "2022":
            folder = recent.PREVIOUS.VINTAGE
            signed = audit._sealed(folder / "report.json", "report_sha", pins)
            name = "global/predictions.parquet"
            data = _archive(folder / name, signed["outputs"][name], pins)
            selected = p.forecast.NATIVE
        elif year == "2023":
            folder = season.cal.context.check_2023.audit.LONG
            signed = audit._sealed(folder / "report.json", "report_sha", pins)
            name = "model-refit/2023/result.json"
            path = folder / name
            c.require(c.file_sha(path) == signed["outputs"][name], "ANNUAL_DIRT_GLOBAL_2023_SOURCE")
            pins[str(path)] = signed["outputs"][name]
            fit = c.read(path)
            c.require(fit["calibration_year"] == 2022 and fit["training_last_day"].startswith("2021"), "ANNUAL_DIRT_GLOBAL_2023_TIME")
            data = _archive(path.with_name("predictions.parquet"), fit["files"]["predictions.parquet"], pins)
            selected = p.forecast.NATIVE
        elif year == "2024":
            folder = season.cal.STUDY
            signed = audit._sealed(folder / "report.json", "report_sha", pins)
            name = "2024/predictions.parquet"
            data = _archive(folder / name, signed["outputs"][name], pins)
            selected = [f"base_{head}" for head in p.forecast.NATIVE]
        else:
            core = season.c
            path = core.serving.refined_release_path(c.ROOT)
            release = audit._sealed(path, "release_sha", pins)
            # The first historical batch uses the actual dated 2025 booster,
            # refits nothing and verifies its saved probability-value hash.
            selected_year, batch = next(core.historic_batches(path, release, pins))
            c.require(str(selected_year) == year, "ANNUAL_DIRT_GLOBAL_2025_VINTAGE")
            selected = HEADS
            data = batch.rows[KEYS].assign(**dict(zip(HEADS, batch.base.T, strict=True)))
        result[year] = data[[*KEYS, *selected]].rename(columns=dict(zip(selected, HEADS, strict=True)))
        align(panels[year], result[year], HEADS)
    return result


def _frozen_22(pins):
    folder = frozen.OUT
    signed = audit._sealed(folder / "report.json", "report_sha", pins)
    plan = audit._sealed(folder / "registration.json", "registration_sha", pins)
    c.require(plan["registration_sha"] == signed["registration_sha"] and signed["same_day_odds_mutation_passed"] is True, "ANNUAL_DIRT_FROZEN_2022_SOURCE")
    arms = {}
    for name in (frozen.SMALL, frozen.CURRENT):
        archive = f"archive/{name}.parquet"
        arms[name] = _archive(folder / archive, signed["files"][archive], pins).rename(columns={h: f"{name}_{h}" for h in HEADS})
    tape = arms[frozen.SMALL].merge(arms[frozen.CURRENT], on=KEYS, validate="one_to_one")
    c.require(len(tape) == len(arms[frozen.SMALL]) == len(arms[frozen.CURRENT]), "ANNUAL_DIRT_FROZEN_2022_KEYS")
    return tape, signed["report_sha"]


def replacements(pins, years, stop):
    early, early_sha = _frozen_22(pins)
    folder, input_folder = modern.OUT, modern.origin.recent.OUT
    signed = audit._sealed(folder / "raw-report.json", "report_sha", pins)
    plan = audit._sealed(folder / "fit-registration.json", "registration_sha", pins)
    input_doc = audit._sealed(input_folder / "inputs.json", "inputs_sha", pins)
    c.require(
        signed["registration_sha"] == plan["registration_sha"]
        and plan["evaluation_projection"] == input_doc["inputs_sha"]
        and plan["same_day_jra_odds"] is False,
        "ANNUAL_DIRT_RECENT_SOURCE",
    )
    name = "dirt_archive_full.parquet"
    archive = _archive(input_folder / name, input_doc["files"][name], pins, filters=[("race_date", "<=", stop)])
    label_and_heads = [*KEYS, *LABELS, *(f"{modern.CURRENT}_{head}" for head in HEADS)]
    witness = _archive(folder / name, signed["files"][name], pins, columns=label_and_heads, filters=[("race_date", "<=", stop)])
    models = modern.parent.earlier._models(pins)
    result = {"2022": early}
    for rules in plan["folds"]:
        if rules["anchor"] > stop:
            continue
        year = rules["anchor"][:4]
        c.require(year in years and rules["results_through"] < rules["anchor"], "ANNUAL_DIRT_RECENT_FOLD_TIME")
        rows = modern.training._rows_for_fold(archive, rules)
        if rows.empty:
            continue
        model, spec = models[rules["anchor"]][modern.parent.adopted.CONTROL]
        selected = witness.loc[witness.race_id.isin(rows.race_id)]
        pred = modern.flat._predict(model, rows, spec)
        mixed = modern.training._predict(rows, models[rules["anchor"]], "dirt")
        compared = rows[[*KEYS, *LABELS]].merge(selected, on=[*KEYS, *LABELS], validate="one_to_one")
        pd.testing.assert_frame_equal(rows[KEYS], compared[KEYS], check_dtype=False)
        np.testing.assert_array_equal(compared[label_and_heads[-3:]].to_numpy(float), mixed[HEADS].to_numpy(float))
        mutated = rows.assign(**modern.parent.ODDS_PROBES)
        np.testing.assert_array_equal(pred[HEADS].to_numpy(float), modern.flat._predict(model, mutated, spec)[HEADS].to_numpy(float))
        np.testing.assert_array_equal(mixed[HEADS].to_numpy(float), modern.training._predict(mutated, models[rules["anchor"]], "dirt")[HEADS].to_numpy(float))
        table = pred[KEYS].assign(**{
            **{f"{frozen.SMALL}_{h}": pred[h].to_numpy(float) for h in HEADS},
            **{f"{frozen.CURRENT}_{h}": mixed[h].to_numpy(float) for h in HEADS},
        })
        result[year] = pd.concat([result[year], table], ignore_index=True) if year in result else table
    return result, {"2022": early_sha, "2023 onward": signed["report_sha"], "projection": input_doc["inputs_sha"]}


def corrections(pins):
    product = recent.VINTAGE.pooling.base.v11
    release_root = recent.VINTAGE.pooling.base.ROOT
    release = audit._sealed(product.release_path(release_root), "release_sha", pins)
    _, _, ledger_path, _ = product.verify_release(release_root, release)
    opponent = _archive(ledger_path, release["files"][ledger_path.name], pins)
    incident = original.incident
    _, _, _, registration = incident._screen_binding(pins)
    prior = incident.prior
    publisher = prior.publisher
    inventory, proof = publisher.long_dataset._inventory(publisher.ROOT, publisher.HISTORY_START, publisher.HISTORY_END)
    pins[str(publisher.ROOT / proof["path"])] = proof["sha256"]
    path = publisher.serving.artifact_root(publisher.ROOT) / "release/manifest.json"
    archive = audit._sealed(path, "release_sha", pins)
    c.require(archive["archive"] == proof, "ANNUAL_DIRT_FORMAL_ARCHIVE_RECEIPT")
    cutoff = date(2025, 12, 5) - timedelta(days=incident.HISTORY_LAG)
    records, raw = [], {}
    for day, files in sorted(inventory.items()):
        if day > cutoff:
            break
        (ref,) = files["SED"]
        member = publisher.long_dataset._member(publisher.ROOT, ref, day)
        if publisher.morning.has_formal_details(member):
            c.require(registration["raw_formal_sed"].get(day.isoformat()) == ref["sha256"], "ANNUAL_DIRT_FORMAL_ARCHIVE_BYTES")
            raw[day.isoformat()] = ref["sha256"]
            records.extend(prior._parse_sed(member))
    c.require(bool(raw) and bool(records), "ANNUAL_DIRT_FORMAL_EMPTY")
    return opponent, prior._ledger(prior._table(records)), {
        "opponent_release": release["release_sha"], "formal_archive": archive["release_sha"],
        "formal_registration": registration["registration_sha"], "formal_sed_days": len(raw),
        "formal_last_day": max(raw), "formal_sed_hashes_sha": c.digest(raw),
    }
