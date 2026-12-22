"""Freeze a flat-race experiment on missing formal JRDB history."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import refine_stable_features as context
from . import stable_dirt_repaired_retrain as parent
from . import stable_flat_foundation_serving_replay as native
from . import stable_recent_card_backfill as backfill

c, flat, publisher = parent.c, parent.flat, native.publisher
ability, odds = publisher.ability, publisher.odds
KEYS, HEADS, LABELS = parent.KEYS, parent.HEADS, flat.production.LABELS
OUT = parent.OUT.with_name("stable-goal-morning-availability-cycle01-20261204-v1")
ORIGIN = parent.OUT / "inputs"
LEDGER = OUT.parent / "stable-three-year-official-races-20261204-v1"
ARMS = ("current", "rank_only_train", "mixed_train")
FIRST_SAVED = "2026-11-21"
MASK_PERIOD_WEEKS = 8
MIX_PERIOD_WEEKS = 2
EPOCH = pd.Timestamp("2007-01-01")


def _week(days):
    return (pd.to_datetime(days) - EPOCH).dt.days // 7


def _checked(store, name, digest, pins):
    return flat.production._table(store / name, digest, pins)


def _sources(pins):
    read = flat.production._doc
    source = read(ORIGIN / "report.json", "report_sha", pins)
    ledger = read(LEDGER / "report.json", "report_sha", pins)
    release_path = backfill.RELEASE
    release = read(release_path, "release_sha", pins)
    manifest = publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    active, controls = flat.production.load(pins)
    now = pd.Timestamp.now(tz="UTC").to_pydatetime()
    holder = native.serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        holder["release_sha"] == active["turf_connection_release_sha"],
        "GOAL_AVAILABILITY_PUBLIC_PARENT",
    )
    return source, ledger, release, manifest, active, controls


def _registration(store, source, ledger, active, controls, pins):
    config = parent.train.policy()
    candidate = {
        "campaign": "jrdb-as-of-availability-model-improvement",
        "cycle": 1,
        "hypothesis": (
            "Training on coherent rank-only prior meeting history may preserve probability "
            "accuracy when detailed SED misses a meeting block. The scheduled withdrawal "
            "is a deliberately simulated disturbance, with no estimated historical rate."
        ),
        "comparison_arms": list(ARMS),
        "training": {
            "current": "existing half-year fits, trained on signed archived inputs",
            "rank_only_train": "same training recipe using reprojected rank-only blocks",
            "mixed_train": "use reprojected rows in alternate target weeks, whole-field",
            "folds": [parent.train.period(day, config) for day in parent.ANCHORS],
            "turf": "flat half-year foundation, with separately scored public v16 and v4",
            "dirt": "canonical control and finish-margin fits with fixed equal weight",
        },
        "rank_only_simulation": {
            "formal_sed_mask": "All complete meeting-day formal detail/price records in week block 0 modulo 8, measured from 2007-01-01.",
            "kept": "Previous confirmed starter outcome/rank, actual current JRDB reference fields, current card and workout, official evaluation labels.",
            "recalculated": "Formal-derived horse summaries, past odds summaries, clock profile and within-field relative features.",
        },
        "source_report_sha": source["report_sha"],
        "ledger_sha": ledger["report_sha"],
        "serving_release_sha": active["release_sha"],
        "evaluation": {
            "archive": "same complete starter fields under full and simulated input views; revised archive, already used in earlier studies",
            "candidate_selection": "both alternatives fixed; no tuning on archive outcomes, saved mornings, or final cohorts",
            "saved_morning": {
                surface: sorted(rows.race_id.unique())
                for surface, (_, rows) in controls.items()
            },
            "final_approval": "only dates proven unused in selection after independent inventory; no promotion based on the reused cohorts",
        },
        "same_day_jra_odds_in_predictors": False,
        "sources": pins,
    }
    doc = c.seal(candidate, "registration_sha")
    path = store.root / "registration.json"
    if path.exists():
        c.require(c.read(path) == doc, "GOAL_AVAILABILITY_REGISTRATION_CHANGED")
    else:
        store.write_json(path.name, doc)
    return doc


def _formal(rows, form, prices, numeric):
    """Replace every feature derived from formal history using the same projections."""
    columns = [
        *ability.PERFORMANCE,
        *odds.GROUPS["H"],
        *flat.CLOCK,
        *publisher.loop.PEERS,
    ]
    base = rows.drop(columns=columns, errors="ignore")
    overall, surface = ability.form_history(form)
    attached = ability.attach_form(base, overall, surface)
    attached = odds._join_history(attached, odds._past_odds(prices))
    for name, column in publisher.loop.PEERS.items():
        attached[name] = attached[column] - attached.groupby("race_id", sort=False)[
            column
        ].transform("median")
    attached = context._field_context(attached)
    attached = attached.assign(
        **dict(zip(flat.CLOCK, flat._clock_history(attached, form).T, strict=True))
    )
    c.require(
        set(numeric) <= set(attached)
        and attached.previous_days_ago.dropna().ge(ability.LAG).all(),
        "GOAL_AVAILABILITY_PREDICTOR_MISSING",
    )
    return attached


def _previous(rows, archive, later):
    old = archive.previous
    entrants = set(rows.horse_id)
    extra = [
        (member.day.isoformat(), *key, *result)
        for member in later
        for key, result in publisher._previous_rows(member, entrants).items()
    ]
    if extra:
        old = pd.concat(
            [old, pd.DataFrame(extra, columns=old.columns)], ignore_index=True
        )
    old = old.loc[old.horse_id.isin(rows.horse_id)].sort_values(KEYS, kind="stable")
    old = old.loc[old.status.isin(("finished", "stopped", "disqualified"))]
    top3 = (
        old.finish_order.le(3)
        .fillna(False)
        .astype(float)
        .groupby(old.horse_id, sort=False)
        .rolling(3, min_periods=1)
        .mean()
        .droplevel(0)
    )
    dates = pd.to_datetime(old.race_date)
    facts = old[["horse_id"]].assign(
        effective_on=dates + pd.Timedelta(days=ability.LAG),
        observed=dates,
        previous_finish_order=old.finish_order,
        previous_top3_rate_last3_observed=top3.reindex(old.index),
    )
    days = pd.to_datetime(rows.race_date)
    lag = ability._asof(rows, facts, ["horse_id"], days)
    lag["previous_days_ago"] = (days - lag.pop("observed")).dt.days
    return rows.assign(**lag)


def _raw_turf(archive, truth, training, predictors, numeric):
    # Use the signed complete archival inputs where available. Rebuild missing fields
    # from date-qualified revised card bytes, with the entire field included.
    joined = truth[KEYS].merge(training[KEYS], on=KEYS, validate="one_to_one")
    actual = truth.groupby("race_id").size()
    matched = joined.groupby("race_id").size()
    covered = matched.index[matched.eq(actual.reindex(matched.index))]
    keep = truth.race_id.isin(covered)
    original = flat._join(truth.loc[keep], training, predictors)
    late, receipts = [], {}
    for stamp, expected in truth.loc[~keep].groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        card = archive._retrospective_cards(day)
        selected = flat._join(expected, card, card.columns.difference([*KEYS, *LABELS]))
        selected["field_size"] = selected.groupby("race_id").horse_id.transform("size")
        late.append(selected)
        receipts[stamp] = sorted(expected.race_id.unique())
        if len(receipts) % 20 == 0:
            print("turf revised field dates loaded", len(receipts), flush=True)
    cards = flat._order(pd.concat(late, ignore_index=True))
    (form, prices), later = archive.official_history(
        date.fromisoformat(cards.race_date.max())
    )
    cards = _previous(cards, archive, later)
    for name, col in zip(("ref_win", "ref_place"), publisher.REF_FIELDS, strict=True):
        cards[name] = odds._log_share(cards[col], cards.race_id)
    target = _formal(cards, form, prices, numeric)[[*KEYS, *LABELS, *predictors]]
    return flat._order(pd.concat([original, target], ignore_index=True)), receipts


def _exact_turf(controls, manifest, release, predictors):
    wanted = flat._order(controls["turf"][1][[*KEYS, *LABELS]])
    bundles = native.replay._morning_raw(manifest, sorted(wanted.race_date.unique()))
    chunks, receipts = [], {}
    for stamp, expected in wanted.groupby("race_date", sort=False):
        day = date.fromisoformat(stamp)
        cutoff = pd.Timestamp(manifest["days"][stamp]["cutoff"]).to_pydatetime()
        members = bundles[stamp]
        card = publisher.morning.build_features(day, members, cutoff)
        card = card.loc[card.entry_status.eq("started") & card.track_code.eq(1)]
        picked = flat._join(expected, card, card.columns.difference([*KEYS, *LABELS]))
        picked["field_size"] = picked.groupby("race_id").horse_id.transform("size")
        picked = flat._order(picked)
        enriched, refs, _, form = publisher._history_with_form(
            release, backfill.RELEASE, picked, day, cutoff, recover=True
        )
        c.require(
            all(
                not ref.get("available_at")
                or pd.Timestamp(ref["available_at"]) <= pd.Timestamp(cutoff)
                for ref in refs
            ),
            "GOAL_AVAILABILITY_SAVED_CUTOFF",
        )
        sizes = enriched.groupby("race_id", sort=False).size().to_numpy()
        result = native._clock_rows(enriched, sizes, form, day)
        chunks.append(result[[*KEYS, *LABELS, *predictors]])
        receipts[stamp] = {
            "cutoff": cutoff.isoformat(),
            "races": int(expected.race_id.nunique()),
            "card": {
                name: publisher.morning.reference(member)
                for name, member in members.items()
            },
            "history": refs,
        }
    return flat._order(pd.concat(chunks, ignore_index=True)), receipts


def _assert_same_card(old, new, predictors):
    pd.testing.assert_frame_equal(old[KEYS], new[KEYS], check_dtype=False)
    card = [
        column
        for column in predictors
        if column in flat.refinement.CATEGORIES
        or column.startswith(("previous_", "cyb_", "cha_", "ref_"))
        or column in ("age", "distance", "field_size", "frame", "carried_weight", "idm")
    ]
    pd.testing.assert_frame_equal(old[card], new[card], check_dtype=False)
    c.require(not new.duplicated(KEYS).any(), "GOAL_AVAILABILITY_DUPLICATE_FIELD")


@threadpool_limits.wrap(limits=1)
def build(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (sys.modules[__name__], parent, native, backfill)
    }
    source, ledger, release, manifest, active, controls = _sources(pins)
    parent_models = parent.earlier._models(pins)
    c.require(
        set(parent_models) == {day.isoformat() for day in parent.ANCHORS},
        "GOAL_AVAILABILITY_FOLD_CONTROL",
    )
    registration = _registration(store, source, ledger, active, controls, dict(pins))
    predictors = source["predictors"]
    c.require(
        not set(predictors).intersection(parent.ODDS_PROBES),
        "GOAL_AVAILABILITY_SAME_DAY_PRICE_FEATURE",
    )
    training, dirt, morning_dirt = [
        flat._order(_checked(ORIGIN, name, source["files"][name], pins))
        for name in ("training.parquet", "archive.parquet", "morning.parquet")
    ]
    target = _checked(
        LEDGER, "runners.parquet", ledger["files"]["runners.parquet"], pins
    )
    turf_truth = flat._order(
        target.loc[
            target.track_code.eq(1)
            & target.win.notna()
            & target.race_date.lt(FIRST_SAVED),
            [*KEYS, *LABELS],
        ]
    )
    archive = backfill.Archive(
        pins, start=date.fromisoformat(turf_truth.race_date.min())
    )
    turf, late_turf = _raw_turf(
        archive, turf_truth, training, predictors, source["numeric"]
    )
    morning_turf, saved_receipts = _exact_turf(controls, manifest, release, predictors)
    del parent_models, controls
    form, prices = archive.official_history(
        date.fromisoformat(max(turf.race_date.max(), dirt.race_date.max()))
    )[0]
    form_day = form.race_date.loc[_week(form.race_date).mod(MASK_PERIOD_WEEKS).eq(0)]
    masked = sorted(set(form_day))
    masked_form = form.loc[~form.race_date.isin(masked)]
    masked_prices = prices.loc[~prices.race_date.isin(masked)]
    c.require(
        len(masked) > 100
        and set(masked).isdisjoint(masked_form.race_date)
        and set(masked).isdisjoint(masked_prices.race_date),
        "GOAL_AVAILABILITY_SAME_DAY_SOURCE_BUNDLE",
    )
    outputs = {"training_full": training}
    print(
        "projecting rank-only training",
        len(training),
        "removed formal days",
        len(masked),
        flush=True,
    )
    outputs["training_rank_only"] = _formal(
        training, masked_form, masked_prices, source["numeric"]
    )[training.columns]
    _assert_same_card(training, outputs["training_rank_only"], predictors)
    for surface, rows, saved in (
        ("turf", turf, morning_turf),
        ("dirt", dirt, morning_dirt),
    ):
        rows = rows.loc[rows.race_date.lt(FIRST_SAVED)].reset_index(drop=True)
        changed = _formal(rows, masked_form, masked_prices, source["numeric"])[
            rows.columns
        ]
        _assert_same_card(rows, changed, predictors)
        outputs.update(
            {
                f"{surface}_archive_full": rows,
                f"{surface}_archive_rank_only": changed,
                f"{surface}_original_morning": saved,
            }
        )
    files = {
        f"{name}.parquet": c.file_sha(store.write_parquet(f"{name}.parquet", rows))
        for name, rows in outputs.items()
    }
    return store.write_json(
        "inputs.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "source_pins": pins,
                "files": files,
                "counts": {
                    name: {"races": int(rows.race_id.nunique()), "runners": len(rows)}
                    for name, rows in outputs.items()
                },
                "masked_formal_history_days": masked,
                "source_states": "Archived complete target view, simulated rank-only target view, and actual original morning receipts evaluated separately.",
                "turf_rebuilt_archive_races": late_turf,
                "turf_original_morning_receipts": saved_receipts,
                "dirt_original_morning_receipts": source["history_repair_receipts"],
            },
            "inputs_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(build(parser.parse_args().output), flush=True)
