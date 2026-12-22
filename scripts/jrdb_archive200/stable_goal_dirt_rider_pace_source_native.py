"""Check fixed rider/late-clock input on the untouched current dirt card."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_new_connection_history_native as editions
from . import stable_goal_dirt_rider_pace_source_audit as archival


c, flat, publisher = archival.c, archival.flat, archival.publisher
KEYS, OUT = archival.KEYS, archival.OUT
DAY = date(2026, 12, 5)
ARCHIVE_SHA = "7001709349cdaea5516b3b974f75be7bed6c5561a6c3d8d6c11b37139aaed812"


def _roles(member):
    coded = []
    for runner in publisher.long_dataset._decode(member):
        race = publisher.race_id_from_key(runner.key, file_year=member.day.year)
        if race is None:
            continue
        identity = publisher.horse_id_from_blood_no(
            runner.blood_reg_no, race_year=member.day.year
        )
        rider = publisher.ability.native_person_id("jockey", runner.jockey_code)
        coded.append(
            (member.day.isoformat(), race, identity, runner.horse_number, rider)
        )
    fact = pd.DataFrame(coded, columns=[*KEYS, "kyi_jockey_id"])
    c.require(not fact.duplicated(KEYS).any(), "NATIVE_DIRT_RIDER_CLOCK_KYI_KEY")
    return fact


def _prior(form, references, release, cutoff, pins):
    source_end = date.fromisoformat(release["archive_end"])
    early = form.loc[form.race_date.le(source_end.isoformat())]
    archival_people, archive_proof, absent = archival._program_riders(
        early, release, pins
    )
    sources, formal = editions._edition_days(DAY, cutoff, source_end)
    recent = form.loc[form.race_date.gt(source_end.isoformat())]
    signed = {
        source["data_date"]: source
        for source in references
        if source.get("kind") == "SED"
        and not source.get("history_role", "").endswith("rank_only")
    }
    parts, proof, missing = [archival_people], {}, []
    for stamp in sorted(recent.race_date.unique()):
        day = date.fromisoformat(stamp)
        pre_start = publisher.morning_cutoff(day)
        call = editions._ready(sources.get(day, {}), pre_start).get("KYI")
        official = formal.get(day)
        c.require(
            official is not None
            and stamp in signed
            and signed[stamp]["member_sha256"]
            == publisher.morning.reference(official)["member_sha256"]
            and datetime.fromisoformat(signed[stamp]["available_at"]) <= cutoff,
            "NATIVE_DIRT_RIDER_CLOCK_EXACT_FORMAL_RECEIPT",
        )
        if call is None:
            missing.append(stamp)
            continue
        c.require(
            publisher.morning.available(call) <= pre_start,
            "NATIVE_DIRT_RIDER_CLOCK_FORMER_DECLARATION_CUTOFF",
        )
        parts.append(_roles(call))
        proof[stamp] = {"KYI": publisher.morning.reference(call), "SED": signed[stamp]}
    ledger, census = archival._clock(form, pd.concat(parts, ignore_index=True))
    return ledger, census, archive_proof, absent, proof, missing


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    cutoff = publisher.morning_cutoff(DAY)
    file = flat.refinement.RELEASE / "manifest.json"
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (archival, editions, publisher)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    release = flat.production._doc(file, "release_sha", pins)
    audited = flat.production._doc(archival.OUT / "report.json", "audit_sha", pins)
    c.require(
        audited["audit_sha"] == ARCHIVE_SHA
        and audited["official_form_sha"] == release["release_sha"]
        and audited["source_pins"][str(Path(archival.__file__).resolve())]
        == pins[str(Path(archival.__file__).resolve())],
        "NATIVE_DIRT_RIDER_CLOCK_FIXED_ARCHIVAL_SOURCE",
    )
    actual = editions.collector._members(DAY, cutoff)
    _, posts, _ = editions.spread._technical_card(publisher, DAY, cutoff, actual)
    card, _ = publisher._forecast_rows(DAY, actual, cutoff, posts, cutoff, (2,))
    rows, prior_refs, _, ledger = publisher._history_with_form(
        release, file, card, DAY, cutoff
    )
    member = actual["KYI"]
    c.require(
        member.kind == "KYI"
        and member.day == DAY
        and member.variant == "morning"
        and publisher.morning.available(member) <= cutoff
        and not set(archival.connections.LABELS).intersection(rows),
        "NATIVE_DIRT_RIDER_CLOCK_GENUINE_MORNING",
    )
    card = flat._order(
        rows.merge(_roles(member), on=KEYS, how="left", validate="one_to_one")
    )
    c.require(
        card.kyi_jockey_id.notna().all()
        and card.kyi_jockey_id.eq(card.jockey_id).all(),
        "NATIVE_DIRT_RIDER_CLOCK_SAME_DECLARED_ROLE",
    )
    start, end = (
        DAY - timedelta(days=interval) for interval in (archival.WINDOW, archival.LAG)
    )
    form = ledger.loc[
        ledger.track_code.eq(2)
        & ledger.race_date.between(start.isoformat(), end.isoformat()),
        [*KEYS, "distance", "jockey_id", "last_3f", "abnormal_code"],
    ]
    history, counts, old, absent, new, missing = _prior(
        form, prior_refs, release, cutoff, pins
    )
    proof, support = archival._contrast(card, history)
    poisoned, _ = archival._contrast(
        card.assign(
            **archival.connections.parent.ODDS_PROBES, **{archival.FEATURE: 999999.0}
        ),
        history,
    )
    pd.testing.assert_frame_equal(proof, poisoned, check_exact=True)
    tape = store.write_parquet("native-source-inputs.parquet", proof)
    return store.write_json(
        "native-source-audit.json",
        c.seal(
            {
                "archival_source_audit": audited["audit_sha"],
                "actual_current_KYI": publisher.morning.reference(member),
                "source_pins": pins,
                "prior_form_max_inclusive": end.isoformat(),
                "archival_KYI_days": old,
                "missing_archival_KYI_days": absent,
                "post_archive_prior_KYI_and_SED": new,
                "missing_authentic_pre_race_recent_KYI_days": missing,
                "historical_clock_source_counts": counts,
                "actual_dirt_races": card.race_id.nunique(),
                "actual_dirt_runners": len(card),
                "support": support,
                "feature_tape_sha": c.file_sha(tape),
                "quote_and_fake_projection_mutations_bitwise": True,
                "same_day_outcomes_or_saved_scores_opened": False,
                "actual_model_fits": 0,
                "public_changed": False,
            },
            "native_audit_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
