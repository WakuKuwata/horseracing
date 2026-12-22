"""Prove which signed historical connection inputs are available to the dirt publisher."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_foundation_serving_replay as native
from . import stable_forecast as publisher
from . import stable_goal_annual_flat_rollout as spread
from . import stable_goal_dirt_new_connection_history as experiment
from . import stable_goal_hurdle_halfyear_shadow as collector


c, flat, peer = experiment.c, experiment.flat, experiment.peer
KEYS, ROLES = experiment.KEYS, experiment.ROLES
OUT = experiment.OUT.with_name(
    "stable-goal-dirt-new-connection-history-native-20261205-v1"
)
START_DATE = date(2026, 12, 5)
CARD_KINDS = {"BAC", "KYI"}
PARTS = experiment.FEATURES.values()


def _formal_people(member):
    layout = {f.name: f for f in publisher.LAYOUT.fields}
    extract = tuple((role, layout[role.replace("_id", "_code")]) for role in ROLES)
    records, issues, _ = publisher.split_records(
        member.raw, publisher.LAYOUT.data_length
    )
    c.require(not issues and records, "DIRT_CONN_NATIVE_SED_FRAMING")
    result = []
    for line, _, raw in records:
        rid = publisher.race_id_from_key(
            raw[:8].decode("ascii"), file_year=member.day.year
        )
        if rid is None:
            continue
        c.require(
            raw[18:26] == member.day.strftime("%Y%m%d").encode(),
            "DIRT_CONN_NATIVE_SED_DAY",
        )
        horse = publisher.horse_id_from_blood_no(
            raw[10:18].decode("ascii"), race_year=member.day.year
        )
        ids = [
            publisher.ability.native_person_id(
                role.removesuffix("_id"), publisher.decode_field(raw, field, line)
            )
            for role, field in extract
        ]
        status = publisher.decode_field(raw, layout["abnormal_code"], line)
        result.append(
            (member.day.isoformat(), rid, horse, int(raw[8:10]), *ids, status)
        )
    people = pd.DataFrame(result, columns=[*KEYS, *ROLES, "abnormal_code"])
    c.require(not people.duplicated(KEYS).any(), "DIRT_CONN_NATIVE_SED_KEYS")
    return people


def _edition_days(day, cutoff, old_cutoff):
    until = day - timedelta(days=experiment.LAG)
    sources = defaultdict(lambda: defaultdict(list))
    for member in publisher.candidate_sources.morning_members(
        c.ROOT, CARD_KINDS, lambda _: False
    ):
        if (
            old_cutoff < member.day <= until
            and publisher.morning.available(member) <= cutoff
        ):
            sources[member.day][member.kind].append(member)

    def between(receipt):
        stamp = receipt.get("day")
        return (
            receipt["variant"] == "daily"
            and receipt["kind"] in CARD_KINDS
            and stamp is not None
            and old_cutoff.isoformat() < stamp <= until.isoformat()
        )

    for _, editions in publisher.candidate_sources.archive_members(
        c.ROOT, CARD_KINDS, lambda _: False, include=between
    ):
        for member in editions:
            if publisher.morning.available(member) <= cutoff:
                sources[member.day][member.kind].append(member)
    settled = {x.day: x for x in publisher._recent(until, cutoff, after=old_cutoff)}
    return {d: sources[d] for d in sorted(set(sources) | set(settled))}, settled


def _ready(source, available):
    return {
        kind: picked
        for kind, items in source.items()
        if (picked := publisher.morning.latest_before(items, available)) is not None
    }


def _edition_ledger(day, previous, formal):
    features, compares, mismatched, rejected = publisher.long_dataset._entries(
        day, {k: [v] for k, v in previous.items()}
    )
    c.require(bool(features) and not rejected, "DIRT_CONN_NATIVE_OLD_PROGRAM_KEYS")
    features = pd.DataFrame(features)
    prices = pd.DataFrame(compares)
    labelled = publisher.long_dataset._labels(
        features, publisher.morning.result_rows(formal), {}, mismatched
    )
    people = _formal_people(formal)
    card = features.loc[
        features.track_code.eq(2) & features.entry_status.eq("started"), KEYS
    ]
    labels = [*KEYS, "training_eligible", "finish_order"]
    all_rows = flat._join(
        flat._join(card, labelled[labels], labels[len(KEYS) :]), prices, ["kijun_odds"]
    )
    all_rows = all_rows.merge(
        people, on=KEYS, how="left", validate="one_to_one", indicator=True
    )
    k = all_rows.race_id
    size = all_rows.horse_id.groupby(k, observed=True).transform("size")
    references = all_rows.kijun_odds.to_numpy(float, na_value=np.nan)
    valid = (
        all_rows["_merge"].eq("both")
        & all_rows.training_eligible
        & all_rows.finish_order.ge(1)
        & all_rows.finish_order.le(size)
        & ~all_rows.abnormal_code.isin((1, 2, 3, 4, 5, 6))
        & size.ge(3)
        & np.isfinite(references)
        & (references >= 1)
    )
    available = valid.fillna(False).groupby(k, observed=True).transform("all")
    selected = all_rows.loc[available].copy()
    race = selected.groupby("race_id", observed=True)
    delta = (
        race.kijun_odds.rank(method="average")
        - race.finish_order.rank(method="average")
    ).div(size.loc[available] - 1)
    c.require(
        delta.between(-1, 1).all()
        and np.allclose(
            delta.groupby(selected.race_id, observed=True).sum(), 0, atol=1e-12, rtol=0
        ),
        "DIRT_CONN_NATIVE_FIELD_RANK",
    )
    authority = {
        name: publisher.morning.reference(member)
        for name, member in {**previous, "SED": formal}.items()
    }
    return flat._order(
        selected[[*KEYS, *ROLES]].assign(residual=delta.astype(float))
    ), {
        "dirt_card_races": int(card.race_id.nunique()),
        "dirt_card_runners": len(card),
        "admitted_races": int(selected.race_id.nunique()),
        "admitted_runners": len(selected),
        "originals": authority,
    }


def _archived_rows(day, cutoff, complete_path, pins):
    read = flat.production._doc
    original = read(peer.LONG / "manifest.json", "manifest_sha", pins)
    release = read(complete_path, "release_sha", pins)
    c.require(
        release["archive"] == original["source_inventory"]
        and datetime.fromisoformat(release["archive_ready_at"]) <= cutoff,
        "DIRT_CONN_NATIVE_SIGNED_ARCHIVE_PROVENANCE",
    )
    source = complete_path.with_name("form.parquet")
    until = date.fromisoformat(release["archive_end"])
    begin = day - timedelta(days=experiment.WIDTH + experiment.LAG - 1)
    frame = pd.read_parquet(
        flat._checked_file(source, release["files"][source.name], pins),
        columns=[*KEYS, *ROLES, "track_code", "finish_order", "abnormal_code"],
        filters=[
            ("race_date", ">=", begin.isoformat()),
            ("race_date", "<=", until.isoformat()),
            ("track_code", "=", 2),
        ],
    )
    with (
        patch.object(experiment, "FIRST_HISTORY", begin.year),
        patch.object(experiment, "LAST_HISTORY", until.year),
    ):
        old, _ = experiment._archive(frame, original, pins)
    report = {
        "requested_begin": begin.isoformat(),
        "archive_advertised_end": until.isoformat(),
        "formal_actual_end": frame.race_date.max(),
        "complete_retrospective_races": int(old.race_id.nunique()),
        "retrospective_runners": len(old),
        "number_of_available_dates": int(old.race_date.nunique()),
        "archive_release_sha": release["release_sha"],
    }
    return old, report, release, until


def _real_card(day, cutoff, release, path):
    originals = collector._members(day, cutoff)
    _races, posts, _tracks = spread._technical_card(publisher, day, cutoff, originals)
    card, _declared = publisher._forecast_rows(
        day, originals, cutoff, posts, cutoff, (2,)
    )
    card = flat._order(card)
    c.require(
        not card.empty
        and set(card.track_code) == {2}
        and not set(experiment.LABELS).intersection(card.columns),
        "DIRT_CONN_NATIVE_UNLABELED_CARD",
    )
    enriched, known, _previous, complete_form = publisher._history_with_form(
        release, path, card, day, cutoff
    )
    odds = flat.refinement.odds
    sizes = odds.sizes_from_ids(enriched.race_id.to_numpy())
    fields = native._clock_rows(enriched, sizes, complete_form, day)
    proof = [publisher.morning.reference(x) for x in originals.values()]
    return fields, known, proof


def _effects(cards, close, reconstructed):
    exact = experiment.project(cards, close, support=True)
    retro = experiment.project(cards, reconstructed, support=True)
    pd.testing.assert_frame_equal(exact[KEYS], retro[KEYS], check_exact=True)
    change = {}
    for feature in PARTS:
        delta = (exact[feature] - retro[feature]).abs()
        support = f"{feature}_count"
        change[feature] = {
            "nonzero_changes": int(delta.gt(0).sum()),
            "max_absolute_change": float(delta.max()),
            "mean_absolute_change": float(delta.mean()),
            "strictly_available_prior_start_support": int(exact[support].gt(0).sum()),
            "median_strict_prior_starts": float(exact[support].median()),
            "median_reconstructed_prior_starts": float(retro[support].median()),
        }
    return exact, retro, change


@threadpool_limits.wrap(limits=1)
def audit(output, day):
    store = ArtifactStore(output.resolve())
    cutoff = publisher.morning_cutoff(day)
    release_path = publisher.serving.artifact_root(c.ROOT) / "release/manifest.json"
    pins = {
        str(Path(m.__file__).resolve()): c.file_sha(m.__file__)
        for m in (experiment, publisher, native, collector, publisher.long_dataset)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    old, coverage, release, prior_through = _archived_rows(
        day, cutoff, release_path, pins
    )
    sources, formal = _edition_days(day, cutoff, prior_through)
    data, optional, days = [old], [old], {}
    for result_day, card_sources in sources.items():
        previous = _ready(card_sources, publisher.morning_cutoff(result_day))
        retrospective = _ready(card_sources, cutoff)
        observed = formal.get(result_day)
        item = {
            "historical_pre_race_card_sources": sorted(previous),
            "forecast_day_available_card_sources": sorted(retrospective),
            "formal_sed_exists_before_target_cutoff": observed is not None,
        }
        if observed is not None and CARD_KINDS <= retrospective.keys():
            auxiliary, after = _edition_ledger(result_day, retrospective, observed)
            optional.append(auxiliary)
            item["daily_archived_edition"] = after
            if CARD_KINDS <= previous.keys():
                supplied, before = _edition_ledger(result_day, previous, observed)
                data.append(supplied)
                item["pre_race_edition"] = before
                labels = supplied.merge(
                    auxiliary,
                    on=KEYS,
                    validate="one_to_one",
                    suffixes=("_before", "_archived"),
                )
                item["edition_overlap"] = {
                    "shared_rows": len(labels),
                    "archived_only_rows": len(auxiliary) - len(labels),
                    "pre_race_only_rows": len(supplied) - len(labels),
                    "reference_residual_changed": int(
                        labels.residual_before.ne(labels.residual_archived).sum()
                    ),
                }
        days[result_day.isoformat()] = item
    strict = flat._order(pd.concat(data, ignore_index=True))
    reconstruction = flat._order(pd.concat(optional, ignore_index=True))
    card, normal_history_proof, inputs = _real_card(day, cutoff, release, release_path)
    exact, possible, change = _effects(card, strict, reconstruction)
    needed = [*KEYS, *PARTS]
    mutated = experiment.project(
        card.assign(**peer.parent.ODDS_PROBES, kijun_odds=999), strict
    )
    pd.testing.assert_frame_equal(exact[needed], mutated[needed], check_exact=True)
    c.require(
        len(exact) == len(card)
        and not set(experiment.LABELS).intersection(exact.columns),
        "DIRT_CONN_NATIVE_SCORES_NOT_UNLABELED",
    )
    files = {}
    for name, tape in (
        ("labeled-prior-history-pre-race-kernel.parquet", strict),
        ("labeled-prior-history-reconstruction-kernel.parquet", reconstruction),
        ("unlabeled-native-dirt-cards.parquet", exact),
        ("unlabeled-native-dirt-archived-alternative.parquet", possible),
    ):
        out = store.write_parquet(name, tape)
        files[name] = c.file_sha(out)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "forecast_day": day.isoformat(),
                "forecast_cutoff": cutoff.isoformat(),
                "lag_days": experiment.LAG,
                "window_days": experiment.WIDTH,
                "archive": coverage,
                "daily_receipts_after_signed_archive": days,
                "currently_available_population": {
                    "pre_race_reference_rows": len(strict),
                    "pre_race_reference_races": int(strict.race_id.nunique()),
                    "retrospective_reference_rows": len(reconstruction),
                    "retrospective_reference_races": int(
                        reconstruction.race_id.nunique()
                    ),
                },
                "same_day_odds_do_not_change_features": True,
                "native_forecast_clock_projection_races": int(card.race_id.nunique()),
                "native_forecast_clock_projection_runners": len(card),
                "projection_difference_strict_vs_retrospective": change,
                "target_card_originals": inputs,
                "serving_history_proof": normal_history_proof,
                "target_results_read": False,
                "stored_forecast_scores_read": False,
                "files": files,
                "pinned_archive_sources": pins,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--date", type=date.fromisoformat, default=START_DATE)
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(audit(args.output, args.date), flush=True)
