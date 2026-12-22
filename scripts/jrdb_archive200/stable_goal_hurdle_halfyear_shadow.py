"""Freeze and privately observe July hurdle predictions under the installed v7 corrections."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_halfyear_archived as historical
from . import stable_goal_hurdle_halfyear_native as native
from . import stable_slot_search as official
from . import stable_three_year_race_ledger as jrdb_results


c, src, study, deploy = native.c, native.src, native.study, native.deploy
prior = native.prior
publisher = native.gap.old.deploy.v6.v5.risk.study.adoption.publisher
KEYS, LABELS = prior.KEYS, prior.LABELS
OUT = study.OUT.with_name("stable-goal-hurdle-halfyear-shadow-20261205-v1")
STOCK, SHADOW = "installed_v7", "july_halfyear_v7"


def _verify_registry(store):
    identity = c.sealed(c.read(store.path("registry.json")), "registry_sha")
    c.require(
        all(c.file_sha(Path(p)) == h for p, h in identity["immutable_files"].items()),
        "HURDLE_SHADOW_FROZEN_SOURCE_DRIFT",
    )
    return identity


def prepare(output, now):
    store = ArtifactStore(output.resolve())
    if store.path("registry.json").exists():
        _verify_registry(store)
        return store.path("registry.json")
    pins = {
        str(Path(m.__file__).resolve()): c.file_sha(m.__file__)
        for m in (native, historical, publisher, official, jrdb_results, src)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    _, training, registration = native._pipeline(pins)
    _, _, _, release, pointer = native._live(pins)
    saved = prior._read(native.OUT / "report.json", "report_sha", pins)
    old = prior._read(historical.OUT / "report.json", "report_sha", pins)
    c.require(
        saved["comparisons"]["july_exact_v7__vs__installed_v7"]["all_three_improved"]
        and saved["authentic_morning_races"] == 6
        and old["comparisons"]["primary_2019_2020"][
            "halfyear_full_canonical__vs__annual_native_v1"
        ]["all_three_improved"]
        and old["raw_only"],
        "HURDLE_SHADOW_BASE_EVIDENCE",
    )
    evidence = native.OUT / "native-predictions.parquet"
    c.require(
        c.file_sha(evidence) == saved["artifacts"][evidence.name],
        "HURDLE_SHADOW_REHEARSAL_WITNESS",
    )
    pins[str(evidence)] = saved["artifacts"][evidence.name]
    data_path = study.prior.baseline.ref.DATA / "manifest.json"
    source = prior._read(data_path, "manifest_sha", pins)
    history = native.study.training._manifest_file(
        data_path.parent, source, "history.parquet"
    )
    pins[str(history)] = source["files"][history.name]["sha256"]
    # The active pointer can change after an observation. It is an admission check,
    # while retrospective scoring remains bound to the committed observation.
    pointer_path = deploy.serving.obstacle_collateral_activation_path(deploy.ROOT)
    pins.pop(str(pointer_path))
    day = now.astimezone(src.morning.JST).date()
    first = max(
        day + timedelta(days=now >= publisher.morning_cutoff(day)),
        date.fromisoformat(pointer["effective_date"]),
        date.fromisoformat(registration["period"]["anchor"]),
    )
    identity = c.seal(
        {
            "frozen_at": now.isoformat(),
            "earliest_observation_day": first.isoformat(),
            "observation_end_exclusive": registration["period"]["next_anchor"],
            "active_v7_pointer_sha_for_capture": pointer["active_sha"],
            "v7_release_sha": release["release_sha"],
            "foundation_training_sha": training["report_sha"],
            "foundation_model_files": training["models"]["obstacle"]["files"],
            "obstacle_source_manifest_sha": source["manifest_sha"],
            "private_native_replay_sha": saved["report_sha"],
            "archived_raw_2x2_sha": old["report_sha"],
            "rehearsal_days": sorted(saved["morning_evidence"]),
            "surface": "obstacle",
            "prospective_only_requires_prepost_persistence": True,
            "same_day_odds_predictors": False,
            "public_release_changed": False,
            "immutable_files": pins,
        },
        "registry_sha",
    )
    return store.write_json("registry.json", identity)


def _members(day, cutoff):
    collector = (
        src.ROOT
        / "artifacts/jrdb-morning184/runs"
        / day.isoformat()
        / "morning/collector"
    )
    chosen = {}
    for member in publisher.candidate_sources.morning_members(
        src.ROOT, publisher.KINDS, lambda _: False, collector=collector
    ):
        if member.day == day and member.variant == "morning":
            chosen.setdefault(member.kind, []).append(member)
    approved = {
        kind: src.morning.latest_before(items, cutoff)
        for kind, items in sorted(chosen.items())
    }
    approved = {kind: item for kind, item in approved.items() if item is not None}
    c.require(
        src.morning.KINDS <= approved.keys(), "HURDLE_SHADOW_ORIGINAL_09_FILES_PENDING"
    )
    return approved


def _card(day, cutoff, members, target=None):
    raw = tuple(
        publisher.ApprovedRaw(
            kind,
            f"{kind}{day:%y%m%d}.txt",
            members[kind].raw,
            src.morning.reference(members[kind])["member_sha256"],
        )
        for kind in sorted(src.morning.KINDS)
    )
    programs = publisher._prepare(publisher.NativeEntryBundle(day, raw), day)
    posts = {
        rid: datetime.combine(day, plan.post_time, src.morning.JST)
        for rid, (plan, _) in programs.items()
    }
    rows, _ = publisher._forecast_rows(day, members, cutoff, posts, cutoff, (3,))
    if target is not None:
        rows = rows.loc[rows.race_id.isin(target)].reset_index(drop=True)
    c.require(
        not rows.empty
        and rows.track_code.eq(3).all()
        and set(rows.race_id)
        == (
            target
            if target is not None
            else {rid for rid, (plan, _) in programs.items() if plan.track_code == 3}
        )
        and rows.groupby("race_id").race_id.transform("size").eq(rows.field_size).all(),
        "HURDLE_SHADOW_NO_COMPLETE_OBSTACLE_FIELDS",
    )
    return rows, posts


def _prediction(card, day, cutoff, registry):
    model, _, _ = native._pipeline({})
    args, base, archive_clock, release, pointer = native._live({})
    c.require(
        release["release_sha"] == registry["v7_release_sha"]
        and pointer["active_sha"] == registry["active_v7_pointer_sha_for_capture"],
        "HURDLE_SHADOW_ACTIVE_RELEASE_CHANGED",
    )
    directory = study.prior.baseline.ref.DATA
    source = prior._read(directory / "manifest.json", "manifest_sha", {})
    path = native.study.training._manifest_file(directory, source, "history.parquet")
    history = prior._table(path, source["files"][path.name]["sha256"], {}, src.HISTORY)
    rows, base_raw, proof = deploy.v2._base_prediction(args[0], base, card, day, cutoff)
    known, clocks, refs = native._known_history(
        card, day, cutoff, history, archive_clock, source
    )
    c.require(refs == proof["recent_formal_sed"], "HURDLE_SHADOW_HISTORY_RECEIPT_DRIFT")
    feature_rows = native._project(card, known, clocks)
    study.prior.baseline._align(card, feature_rows)
    proposed = study._predict(model[0], feature_rows, model[1])
    stock = native._run_stages(args, card, day, cutoff)
    shadow = native._candidate_stages(
        args, base, card, day, cutoff, rows, proposed, proof
    )
    np.testing.assert_array_equal(stock["1"][0], base_raw)
    missing = native._same_fallbacks(stock, shadow)
    perturbed = card.assign(**deploy.PRICE_MUTATION)
    rerun = study._predict(
        model[0], native._project(perturbed, known, clocks), model[1]
    )
    np.testing.assert_array_equal(proposed, rerun)
    changed = native._candidate_stages(
        args, base, perturbed, day, cutoff, rows, rerun, proof
    )
    old_changed = native._run_stages(args, perturbed, day, cutoff)
    for version in changed:
        np.testing.assert_array_equal(stock[version][0], old_changed[version][0])
        np.testing.assert_array_equal(shadow[version][0], changed[version][0])
    tape = card[KEYS].assign(
        **{
            f"{name}_{h}": prediction[:, i]
            for name, prediction in {
                "installed_raw": base_raw,
                "july_halfyear_raw": proposed,
                STOCK: stock["7"][0],
                SHADOW: shadow["7"][0],
            }.items()
            for i, h in enumerate(prior.HEADS)
        }
    )
    return tape, refs, missing


@threadpool_limits.wrap(limits=1)
def capture(day, output, clock, *, rehearse):
    store = ArtifactStore(output.resolve())
    registry = _verify_registry(store)
    slot = f"{'rehearsal' if rehearse else 'observations'}/{day.isoformat()}"
    receipt = store.path(f"{slot}/receipt.json")
    if receipt.exists():
        earlier = c.sealed(c.read(receipt), "receipt_sha")
        c.require(
            earlier["registry_sha"] == registry["registry_sha"]
            and earlier["rehearsal"] is rehearse
            and c.file_sha(receipt.with_name("probabilities.parquet"))
            == earlier["tape_sha"],
            "HURDLE_SHADOW_COMMITTED_TAPE_CHANGED",
        )
        return receipt
    cutoff = publisher.morning_cutoff(day)
    now = clock()
    witness = None
    if rehearse:
        c.require(
            day.isoformat() in registry["rehearsal_days"],
            "HURDLE_SHADOW_REHEARSAL_DATE",
        )
        earlier = pd.read_parquet(native.OUT / "native-predictions.parquet")
        witness = earlier.loc[earlier.race_date.eq(day.isoformat())].reset_index(
            drop=True
        )
    else:
        c.require(
            day == now.astimezone(src.morning.JST).date()
            and registry["earliest_observation_day"]
            <= day.isoformat()
            < registry["observation_end_exclusive"]
            and datetime.fromisoformat(registry["frozen_at"]) < cutoff <= now
            and day.isoformat() not in registry["rehearsal_days"],
            "HURDLE_SHADOW_PROSPECTIVE_DATE",
        )
        serving = deploy.serving.obstacle_release_for(src.ROOT, day, now=now)
        c.require(
            serving and serving["release_sha"] == registry["v7_release_sha"],
            "HURDLE_SHADOW_ACTIVE_RELEASE_CHANGED",
        )
    members = _members(day, cutoff)
    targets = set(witness.race_id) if witness is not None else None
    card, posts = _card(day, cutoff, members, targets)
    first_post = min(posts[rid] for rid in card.race_id.unique())
    c.require(rehearse or now < first_post, "HURDLE_SHADOW_STARTED_ALREADY")
    observations, native_history, fallback = _prediction(card, day, cutoff, registry)
    if witness is not None:
        study.prior.baseline._align(witness, observations)
        for left, right in ((STOCK, "installed_v7"), (SHADOW, "july_exact_v7")):
            np.testing.assert_array_equal(
                prior.replay.old._array(observations, left),
                prior.replay.old._array(witness, right),
            )
    observations["post_at"] = observations.race_id.map(posts).map(datetime.isoformat)
    observed_at = clock()
    c.require(
        rehearse or cutoff <= observed_at < first_post, "HURDLE_SHADOW_CAPTURE_LATE"
    )
    tape = store.write_parquet(f"{slot}/probabilities.parquet", observations)
    committed = clock()
    c.require(
        rehearse or observed_at <= committed < first_post, "HURDLE_SHADOW_COMMIT_LATE"
    )
    return store.write_json(
        f"{slot}/receipt.json",
        c.seal(
            {
                "registry_sha": registry["registry_sha"],
                "day": day.isoformat(),
                "rehearsal": rehearse,
                "cutoff": cutoff.isoformat(),
                "prediction_completed_at": observed_at.isoformat(),
                "committed_before_post_at": committed.isoformat(),
                "earliest_post": first_post.isoformat(),
                "races": len(set(observations.race_id)),
                "race_ids": sorted(set(observations.race_id)),
                "morning_members": {
                    k: src.morning.reference(v) for k, v in members.items()
                },
                "formal_history_members": native_history,
                "fallback": fallback,
                "quote_mutation_bitwise_all_stages": True,
                "tape_sha": c.file_sha(tape),
            },
            "receipt_sha",
        ),
    )


def _jrdb_labels(day, cutoff, sha, now):
    members = _members(day, cutoff)
    c.require(
        all(src.morning.reference(item) == sha[kind] for kind, item in members.items())
        and set(members) == sha.keys(),
        "HURDLE_SHADOW_SETTLEMENT_CARD_DRIFT",
    )
    candidates = jrdb_results._recent_members(src.ROOT, day, day).get(day, {})
    results = [
        m
        for m in candidates.get("SED", ())
        if src.morning.has_formal_details(m) and src.morning.available(m) <= now
    ]
    payouts = [m for m in candidates.get("HJC", ()) if src.morning.available(m) <= now]
    if not results or not payouts:
        return {}, {}
    sed = src.morning.latest_before(results, now)
    hjc = src.morning.latest_before(payouts, now)
    races, runners = jrdb_results._day_rows(
        day,
        {"BAC": [members["BAC"]], "KYI": [members["KYI"]], "SED": [sed], "HJC": [hjc]},
    )
    admitted = {
        r["race_id"]
        for r in races
        if r["track_code"] == 3
        and r["settlement_status"] == "SETTLED"
        and r["saved_morning_field_matches_result"]
        and not r["dead_heat"]
    }
    frame = pd.DataFrame(runners)
    by_field = {
        race_id: rows[[*KEYS, *LABELS]]
        for race_id, rows in frame.loc[
            frame.race_id.isin(admitted) & frame.place_training_eligible
        ].groupby("race_id")
        if all(rows.finish_order.eq(rank).sum() == 1 for rank in (1, 2, 3))
    }
    return by_field, {
        "SED": src.morning.reference(sed),
        "HJC": src.morning.reference(hjc),
    }


def score(output, now):
    store = ArtifactStore(output.resolve())
    registry = _verify_registry(store)
    combined, receipts, unresolved = [], {}, {}
    for receipt in sorted(store.root.glob("observations/*/receipt.json")):
        entry = c.sealed(c.read(receipt), "receipt_sha")
        day = date.fromisoformat(entry["day"])
        recorded = datetime.fromisoformat(entry["committed_before_post_at"])
        cutoff = datetime.fromisoformat(entry["cutoff"])
        first_post = datetime.fromisoformat(entry["earliest_post"])
        c.require(
            not entry["rehearsal"]
            and entry["registry_sha"] == registry["registry_sha"]
            and datetime.fromisoformat(registry["frozen_at"])
            < cutoff
            <= datetime.fromisoformat(entry["prediction_completed_at"])
            <= recorded
            < first_post
            and registry["earliest_observation_day"]
            <= day.isoformat()
            < registry["observation_end_exclusive"],
            "HURDLE_SHADOW_SETTLEMENT_OBSERVATION",
        )
        tape = prior._table(
            receipt.with_name("probabilities.parquet"), entry["tape_sha"], {}
        )
        c.require(
            tape.race_date.eq(day.isoformat()).all()
            and set(tape.race_id) == set(entry["race_ids"]),
            "HURDLE_SHADOW_SETTLEMENT_TAPE",
        )
        jrdb, jrdb_sha = _jrdb_labels(day, cutoff, entry["morning_members"], now)
        for race_id, field in tape.groupby("race_id", sort=False):
            post = datetime.fromisoformat(field.post_at.iloc[0])
            c.require(
                field.post_at.nunique() == 1 and recorded < post,
                "HURDLE_SHADOW_SETTLEMENT_POST",
            )
            if post >= now:
                unresolved[race_id] = "pre_post"
                continue
            keys = set(field[KEYS[2:]].itertuples(index=False, name=None))
            result, reason = official._settled_field(
                day.isoformat(), race_id, post, keys, now, None
            )
            if reason not in (None, "no_settlement"):
                unresolved[race_id] = reason
                continue
            jrd = jrdb.get(race_id)
            if jrd is not None and any(
                datetime.fromisoformat(ref["available_at"]) <= post
                for ref in jrdb_sha.values()
            ):
                jrd = None
            verified, official_sha = result if result else (None, None)
            if verified is None and jrd is None:
                unresolved[race_id] = "signed_results_pending"
                continue
            if verified is not None and jrd is not None:
                match = verified[[*KEYS, *LABELS]].merge(
                    jrd, on=KEYS, validate="one_to_one", suffixes=("_jra", "_jrdb")
                )
                if len(match) != len(field) or any(
                    not np.array_equal(
                        match[f"{label}_jra"].to_numpy(),
                        match[f"{label}_jrdb"].to_numpy(),
                    )
                    for label in LABELS
                ):
                    unresolved[race_id] = "official_jrdb_label_disagreement"
                    continue
            labelled = verified if verified is not None else jrd
            merged = field.merge(
                labelled[[*KEYS, *LABELS]], on=KEYS, validate="one_to_one"
            )
            if len(merged) != len(field) or not merged.place_training_eligible.all():
                unresolved[race_id] = "labelled_field_incomplete"
                continue
            combined.append(merged)
            receipts[race_id] = {
                "observation_sha": entry["receipt_sha"],
                "official_settlement_sha": official_sha,
                "jrdb_members": jrdb_sha if jrd is not None else None,
            }
    summary = None
    if combined:
        cohort = pd.concat(combined, ignore_index=True)
        summary = study._score(
            cohort,
            prior.replay.old._array(cohort, SHADOW),
            prior.replay.old._array(cohort, STOCK),
        )
    report = c.seal(
        {
            "registry_sha": registry["registry_sha"],
            "prospective_scored_races": len(receipts),
            "paired_losses": summary,
            "signed_results": receipts,
            "unresolved_observations": unresolved,
            "rehearsals_excluded_by_path": True,
            "public_release_changed": False,
        },
        "report_sha",
    )
    return store.write_json(f"scores/{report['report_sha']}.json", report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "rehearse", "capture", "score"))
    cli.add_argument("--date", type=date.fromisoformat)
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()

    def clock():
        return datetime.now(UTC)

    if args.action == "prepare":
        path = prepare(args.output, clock())
    elif args.action == "score":
        path = score(args.output, clock())
    else:
        if args.date is None:
            cli.error("--date is required for capture and rehearse")
        path = capture(
            args.date, args.output, clock, rehearse=args.action == "rehearse"
        )
    print(path, flush=True)


if __name__ == "__main__":
    main()
