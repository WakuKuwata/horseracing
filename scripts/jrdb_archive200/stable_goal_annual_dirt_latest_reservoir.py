"""Audit the latest completed JRDB archive year without scoring candidates."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_graph as graph
from . import stable_goal_dirt_new_peer_composition as cohorts


p, c, audit = graph.p, graph.c, graph.audit
sources = graph.sources
flat, train = cohorts.flat, cohorts.parent.train
KEYS, LABELS, HEADS = sources.KEYS, sources.LABELS, sources.HEADS
START, STOP = "2025-11-02", "2026-11-02"
OUT = cohorts.OUT.with_name("stable-goal-annual-dirt-latest-reservoir-20261205-v1")
YEARS = (2025, 2026)


def _in_scope(table):
    return table.race_date.ge(START) & table.race_date.lt(STOP)


def _counts(table, full_days=False):
    summary = {
        "races": int(table.race_id.nunique()),
        "runners": len(table),
        "days": int(table.race_date.nunique()),
        "first": table.race_date.min(),
        "last": table.race_date.max(),
    }
    if full_days:
        summary["racing_dates"] = sorted(set(table.race_date))
    return summary


def official_scope(pins):
    read, table = flat.production._doc, flat.production._table
    verified = read(cohorts.fitting.OUT / "inputs.json", "inputs_sha", pins)
    data = cohorts.fitting.OUT / "training_full.parquet"
    archived = flat._order(table(data, verified["files"][data.name], pins))
    with patch.object(cohorts, "HOLDOUT_YEARS", YEARS):
        matching, annual = cohorts._holdout_rosters(archived, pins)
    matched = flat._order(matching.loc[_in_scope(matching)])
    manifest = read(cohorts.LONG / "manifest.json", "manifest_sha", pins)
    starters = []
    for year in YEARS:
        source = manifest["years"][str(year)]["files"]
        rows = pd.read_parquet(
            cohorts._file(cohorts.LONG, source, "features", pins),
            columns=[*KEYS, "track_code", "entry_status"],
        )
        starters.append(
            rows.loc[
                _in_scope(rows)
                & rows.track_code.eq(2)
                & rows.entry_status.eq("started"),
                KEYS,
            ]
        )
    population = flat._order(pd.concat(starters, ignore_index=True))
    c.require(
        len(set(matched.race_id) - set(population.race_id)) == 0,
        "DIRT_LATEST_CONFIRMED_KEYS",
    )
    return matched, population, annual, str(archived.race_date.max())


def archived_stock(pins):
    """Load only registered v7/legacy v16 stock vectors and their graph cards."""
    read = flat.production._doc
    v7 = read(p.INPUT / "report.json", "report_sha", pins)
    v7_policy = read(p.INPUT / "registration.json", "registration_sha", pins)
    witness, refs = sources.references(
        pins, (date.fromisoformat(STOP) - timedelta(days=1)).isoformat()
    )
    c.require(
        v7["registration_sha"] == v7_policy["registration_sha"]
        and not v7_policy["market_prices_at_target_used"],
        "DIRT_LATEST_V7_REGISTRY",
    )
    card_source = p.forecast.dirt.t.HISTORY
    fields = list(
        dict.fromkeys(
            [
                *KEYS,
                "track_code",
                "distance",
                *sources.recent.base.v11.research.pace.RAW_FEATURES,
            ]
        )
    )
    cards = sources._archive(
        card_source,
        v7["sources"][str(card_source)],
        pins,
        columns=fields,
        filters=[
            ("track_code", "=", 2),
            ("race_date", ">=", "2025-01-01"),
            ("race_date", "<", STOP),
        ],
    )
    indexed = discard_label_columns(cards)
    roots = {}
    for year in YEARS:
        name = f"{year}/forecasts.parquet"
        values = sources._archive(
            p.INPUT / name,
            v7["outputs"][name],
            pins,
            columns=[*KEYS, *HEADS],
            filters=[("race_date", "<", STOP)],
        )
        roots[str(year)] = flat._order(
            values.merge(cards[KEYS], on=KEYS, validate="one_to_one")
        )
        need = witness.loc[witness.race_date.str.startswith(str(year)), KEYS]
        pd.testing.assert_frame_equal(
            roots[str(year)][KEYS],
            need.reset_index(drop=True),
            check_exact=True,
            check_dtype=False,
        )
    return roots, indexed, witness, {"v7_stock_sha": v7["report_sha"], **refs}


def discard_label_columns(fields):
    """Keep graph cards and fail closed if outcome columns were projected."""
    c.require(
        set(LABELS).isdisjoint(fields) and not fields.duplicated(KEYS).any(),
        "DIRT_LATEST_CARD_INPUTS",
    )
    return fields


def archived_global(roots, pins):
    """Yield the 2025 and 2026 signed LightGBM output without any fit or score."""
    core = sources.season.c
    path = core.serving.refined_release_path(c.ROOT)
    release = audit._sealed(path, "release_sha", pins)
    output = {}
    data = core.PRIOR / "report.json"
    registered = audit._sealed(data, "report_sha", pins)
    old = registered["selected"]["winner_nll"]
    for year, batch in core.historic_batches(path, release, pins):
        if year not in YEARS:
            continue
        raw = batch.rows[KEYS].assign(**dict(zip(HEADS, batch.base.T, strict=True)))
        candidate = roots[str(year)][KEYS].merge(raw, on=KEYS, validate="one_to_one")
        pd.testing.assert_frame_equal(
            roots[str(year)][KEYS], candidate[KEYS], check_exact=True, check_dtype=False
        )
        template = (
            old
            if year == 2025
            else registered["historical_replays"][str(year)]["candidates"][old["id"]]
        )
        output[str(year)] = {
            "data": flat._order(candidate),
            "official_global_values_sha": template["prediction_values_sha256"],
            "calibration_year": template["calibration_year"],
            "training_last_day": template["training_last_day"],
        }
    c.require(set(output) == {str(y) for y in YEARS}, "DIRT_LATEST_GLOBAL_VINTAGES")
    return output, release["release_sha"]


class StockPanel:
    """Probability geometry only. Never construct labels, losses or outcomes."""

    check = p.Panel.check
    _balanced = p.Panel._balanced

    def __init__(self, rows, values):
        self.rows = rows[KEYS]
        self.p = values
        ids = rows.race_id.to_numpy()
        self.starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        self.sizes = np.diff(np.r_[self.starts, len(ids)])
        self.races = np.repeat(np.arange(len(self.sizes)), self.sizes)
        self.rows_by_size = {
            k: self.starts[self.sizes == k, None] + np.arange(k)
            for k in np.unique(self.sizes)
        }
        self.mass = np.diff(
            np.column_stack([np.zeros(len(values)), values, np.ones(len(values))]),
            axis=1,
        )
        self.check(values)


def _prior_inputs(pins):
    # Extend the earlier archive-only loader's 2025-11-28 ceiling; no fit is
    # permitted by this diagnostic. Cutoff is the last reservoir race minus the
    # inherited history lag, while each card/runner is independently D−7.
    product = graph.product
    root = graph.pooling.base.ROOT
    release_path = product.release_path(root)
    release = audit._sealed(release_path, "release_sha", pins)
    opponent_path = release_path.with_name("rating-ledger.parquet")
    predecessor = graph.incident.prior
    pub = predecessor.publisher
    last = date.fromisoformat(STOP) - timedelta(days=1 + graph.incident.HISTORY_LAG)
    opponent = sources._archive(
        opponent_path,
        release["files"][opponent_path.name],
        pins,
        filters=[("race_date", "<=", last.isoformat())],
    )
    manifest_source = pub.serving.artifact_root(pub.ROOT) / "release/manifest.json"
    release_history = audit._sealed(manifest_source, "release_sha", pins)
    inv, origin = pub.long_dataset._inventory(pub.ROOT, pub.HISTORY_START, last)
    c.require(
        origin == release_history["archive"], "DIRT_LATEST_FORMAL_ARCHIVE_SIGNED_INDEX"
    )
    index = pub.ROOT / origin["path"]
    flat._checked_file(index, origin["sha256"], pins)
    flat._checked_file(
        index.with_name("qualification.final.json"),
        origin["qualification_sha256"],
        pins,
    )
    incident_reg = audit._sealed(
        graph.incident.SOURCE / "registration.json", "registration_sha", pins
    )
    c.require(
        not incident_reg["same_day_odds_used"], "DIRT_LATEST_FORMAL_INCIDENT_POLICY"
    )
    for mod in (graph.incident.increment, predecessor):
        path = str(Path(mod.__file__))
        flat._checked_file(Path(path), incident_reg["source_sha"][path], pins)
    samples, checked = [], {}
    for day, paths in sorted(inv.items()):
        (record,) = paths["SED"]
        member = pub.long_dataset._member(pub.ROOT, record, day)
        if pub.morning.has_formal_details(member):
            c.require(
                incident_reg["raw_formal_sed"].get(day.isoformat()) == record["sha256"],
                "DIRT_LATEST_FORMAL_SIGNED_SOURCES",
            )
            samples.extend(predecessor._parse_sed(member))
            checked[day.isoformat()] = record["sha256"]
    c.require(
        bool(checked) and bool(samples) and max(checked) <= last.isoformat(),
        "DIRT_LATEST_FORMAL_EMPTY",
    )
    ledger = predecessor._ledger(predecessor._table(samples))
    return (
        opponent,
        ledger,
        {
            "formal_date_ceiling": last.isoformat(),
            "latest_formal_date_used": max(checked),
            "formal_sed_dates": len(checked),
            "formal_sed_dates_sha": c.digest(checked),
            "opponent_release_sha": release["release_sha"],
            "formal_archive_sha": release_history["release_sha"],
        },
    )


def _load_2025(pins):
    read = flat.production._doc
    record = read(graph.OUT / "report.json", "report_sha", pins)
    registration = read(graph.OUT / "registration.json", "registration_sha", pins)
    c.require(
        record["registration_sha"] == registration["registration_sha"]
        and not record["saved_morning_used"]
        and registration["chronology"]["2025"]["learn_last"] == "2024-12-28",
        "DIRT_LATEST_2025_COEFFICIENTS",
    )
    path = flat._checked_file(
        graph.OUT / "coefficients.json", record["files"]["coefficients.json"], pins
    )
    prior = c.read(path)
    selected = prior["2025"]
    rule = graph.incident.EXPECTED_RULE
    key = tuple(rule[n] for n in ("family", "penalty", "mode"))
    weight = graph.Correction(
        *[
            np.asarray(selected[key], dtype=float)
            for key in ("draw", "pace", "opponent")
        ],
        {key: np.asarray(selected["incident"], dtype=float)},
    )
    return weight, {
        "available_signed_annual_years": sorted(prior),
        "fixed_2025_prior_training": registration["chronology"]["2025"],
        "2025_coefficients_file_sha": record["files"][path.name],
    }


def _verify_2025(roots, cards, signed, contexts, weight):
    population = roots["2025"]
    raw = population[HEADS].to_numpy()
    panel = StockPanel(population, raw)
    opponent, formal, _ = contexts

    def make(old, values):
        return StockPanel(old.rows, values)

    # Use the published math but not its research constructors, which also
    # calculate label-dependent scores. This scope is replay only.
    with patch.object(graph.dirt.parents, "_panel", make):
        vectors = graph.apply(panel, cards, opponent, formal, weight)
    native = signed.loc[signed.race_date.str.startswith("2025")].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        population[KEYS], native[KEYS], check_dtype=False, check_exact=True
    )
    season = _in_scope(population).to_numpy()
    records = {}
    for stage, prefix in (("v12", "baseline"), ("v13_v16", "candidate")):
        keyed = "v12" if stage == "v12" else "v13"
        shadow = native[[f"{prefix}_{head}" for head in HEADS]].to_numpy(float)
        np.testing.assert_array_equal(vectors[keyed], shadow)
        records[stage] = {
            "entire_2025_exact": True,
            "reservoir_subset_exact": True,
            "absolute_numeric_delta": float(
                np.max(np.abs(vectors[keyed][season] - shadow[season]))
            ),
        }
    return records


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = sources.code_pins(Path(__file__))
    matched, population, annual, archival_end = official_scope(pins)
    roots, cards, signed, recipe = archived_stock(pins)
    global_, global_recipe = archived_global(roots, pins)
    contexts = _prior_inputs(pins)
    coefficients, matrix = _load_2025(pins)
    exact_25 = _verify_2025(roots, cards, signed, contexts, coefficients)
    label_scaffold = matched[[*KEYS, *LABELS]]
    checked = label_scaffold.merge(
        signed[[*KEYS, *LABELS]], on=[*KEYS, *LABELS], validate="one_to_one"
    )
    pd.testing.assert_frame_equal(
        label_scaffold, checked, check_exact=True, check_dtype=False
    )
    windows = [
        train.period(date.fromisoformat(anchor), train.policy())
        for anchor in ("2025-07-01", "2026-01-01", "2026-07-01")
    ]
    annual_scope = {
        str(y): {
            "official": _counts(
                population.loc[population.race_date.str.startswith(str(y))]
            ),
            "eligible": _counts(
                matched.loc[matched.race_date.str.startswith(str(y))], True
            ),
        }
        for y in YEARS
    }
    per_window = {
        x["anchor"]: {
            "bounds": x,
            "matched": _counts(
                matched.loc[
                    matched.race_date.between(
                        x["anchor"], x["next_anchor"], inclusive="left"
                    )
                ]
            ),
        }
        for x in windows
    }
    paths = {
        name: store.write_parquet(name, frame)
        for name, frame in (
            ("official-population-keys.parquet", population[KEYS]),
            ("immutable-matched-evaluation-keys.parquet", matched[KEYS]),
        )
    }
    files = {name: c.file_sha(path) for name, path in paths.items()}
    receipt = c.seal(
        {
            "locked_interval_end_exclusive": [START, STOP],
            "official_population": _counts(population),
            "matched_complete_fields": _counts(matched, True),
            "complete_signed_v16_v13_archived_witness": _counts(checked),
            "chronological_projection_through": archival_end,
            "annual_base_census": annual,
            "yearly_requested_scope": annual_scope,
            "semesters": per_window,
            "archive_stock_sources": recipe,
            "archived_global_release_sha": global_recipe,
            "global_stock_replayed_without_fit": {
                y: {key: val for key, val in item.items() if key != "data"}
                for y, item in global_.items()
            },
            "formal_history_inputs": contexts[2],
            "numerical_2025_coefficients": matrix,
            "read_only_2025_full_calendar_bitwise_of_2025_v12_v13": exact_25,
            "2026_fold_coefficients": {
                "numerical_previous_year_file_found": False,
                "archived_stock_witness_available": True,
                "proper_refit_uses": "2025-01-05 to 2025-12-28 signed v7 fields; verify whole-year 2026 V12 and v13 vectors against archived witnesses before any new-graph scores",
                "why_current_runtime_coefficients_are_not_a_substitute": "The published coefficients use a different fit and deployment window. This annual archive freezes the previous-year curve; substitution would change the comparator.",
            },
            "reuse_order": "Use official_scope and archived_stock to require identical keys. Load both dated raw globals via archived_global, then read frozen annual coefficient sets. Recreate and certify 2026 once in separately authorized stock-only work. Use probability-only geometry for parity; only afterward fit the three pre-anchor v21/candidate halfyear pairs where checkpoints are absent.",
            "history_materialization": "Same original legacy v16 dirt mathematics and documented annual prior periods. Archive point-in-time publication receipt is not proved by this package.",
            "lock_use_limit": "Reserve these settled dates from this point forward for explicit confirmation of new fixed candidates. Existing archives and earlier studies saw parts of this interval; it is not globally outcome-unseen. Do not use this interval to choose features, rules, thresholds, or implementation variants. A future candidate fitted through a later anchor may use earlier settled dates only as time-valid training data; any candidate-level training contamination must be disclosed.",
            "candidate_scores_calculated_or_read": False,
            "new_models_or_correction_fits": False,
            "saved_morning_used": False,
            "source_pins": pins,
            "files": files,
        },
        "report_sha",
    )
    return store.write_json("report.json", receipt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(run(args.output), flush=True)
