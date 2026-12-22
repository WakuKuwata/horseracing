"""Rehearse the fixed dirt foundation updates with the annual flat release."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_flat_rollout as flat

c, ROOT, SETTINGS = flat.c, flat.ROOT, flat.SETTINGS


def _select(
    routes, root, child, parent, stock, effective, now, *, connections, history, ukc_age,
    turn_specialist, exposure_specialist,
):
    folder = routes.artifact_root(root)
    folder.mkdir(parents=True)
    if exposure_specialist:
        parent_path = routes.flat_turn_specialist_activation_path(root)
        marker_path = routes.flat_exposure_specialist_activation_path(root)
        parent_link = "flat_turn_specialist_release_sha"
        parent_error = "STABLE_FLAT_EXPOSURE_SPECIALIST_PARENT_RELEASE_CHANGED"
    elif turn_specialist:
        parent_path = routes.flat_ukc_age_activation_path(root)
        marker_path = routes.flat_turn_specialist_activation_path(root)
        parent_link = "flat_ukc_age_release_sha"
        parent_error = "STABLE_FLAT_TURN_SPECIALIST_PARENT_RELEASE_CHANGED"
    elif ukc_age:
        parent_path = routes.flat_connection_history_activation_path(root)
        marker_path = routes.flat_ukc_age_activation_path(root)
        parent_link = "flat_connection_history_release_sha"
        parent_error = "STABLE_FLAT_UKC_AGE_PARENT_RELEASE_CHANGED"
    elif history:
        parent_path = routes.flat_connection_activation_path(root)
        marker_path = routes.flat_connection_history_activation_path(root)
        parent_link = "flat_connection_release_sha"
        parent_error = "STABLE_FLAT_CONNECTION_HISTORY_PARENT_RELEASE_CHANGED"
    elif connections:
        parent_path = routes.flat_peer_activation_path(root)
        marker_path = routes.flat_connection_activation_path(root)
        parent_link = "flat_peer_release_sha"
        parent_error = "STABLE_FLAT_CONNECTION_PARENT_RELEASE_CHANGED"
    else:
        parent_path = routes.flat_annual_activation_path(root)
        marker_path = routes.flat_peer_activation_path(root)
        parent_link = "flat_annual_release_sha"
        parent_error = "STABLE_FLAT_PEER_PARENT_RELEASE_CHANGED"
    for path in routes.artifact_root(ROOT).glob("*active.json"):
        if path.name not in (parent_path.name, marker_path.name):
            copyfile(path, folder / path.name)
    c.write(parent_path, parent)
    c.write(marker_path, child)
    c.require(
        routes.release_for(root, effective - timedelta(days=1), now=now) == stock
        and routes.release_for(root, effective, now=now) == child
        and routes.release_for(root, date.fromisoformat(child["valid_until"]), now=now) == stock
        and routes.obstacle_release_for(root, effective, now=now)
        == routes.obstacle_release_for(ROOT, effective, now=now),
        "STABLE_FLAT_PEER_SELECTOR_SCOPE",
    )
    c.write(marker_path, c.seal({**child, parent_link: "0" * 64}, "active_sha"))
    try:
        routes.release_for(root, effective, now=now)
    except ValueError as error:
        c.require(str(error) == parent_error, "STABLE_FLAT_PEER_WRONG_REJECTION")
    else:
        raise ValueError("STABLE_FLAT_PEER_BAD_PARENT_ACCEPTED")
    marker_path.unlink()
    c.require(
        routes.release_for(root, effective, now=now) == parent,
        "STABLE_FLAT_PEER_SELECTOR_ROLLBACK",
    )


@threadpool_limits.wrap(limits=1)
def preflight(
    output, operating_day, effective, *, connections=False, history=False, ukc_age=False,
    turn_specialist=False, exposure_specialist=False,
):
    routes, publisher, _ = flat.common_rollout._modules(output / "staged-code")
    if exposure_specialist:
        from . import stable_flat_exposure_specialist_release as engine
    elif turn_specialist:
        from . import stable_flat_turn_specialist_release as engine
    elif ukc_age:
        from . import stable_flat_ukc_age_release as engine
    elif history:
        from . import stable_flat_connection_history_release as engine
    elif connections:
        from . import stable_flat_connection_release as engine
    else:
        from . import stable_flat_peer_release as engine
    from . import stable_goal_hurdle_halfyear_shadow as technical
    from . import stable_recent_teacher_deploy as replay

    store = ArtifactStore(output)
    _, _, policy = c.load_settings(SETTINGS)
    now = datetime.now(UTC)
    c.require(
        operating_day == now.astimezone(routes.JST).date()
        and effective.isoformat() in policy["capture_only_dates"],
        "STABLE_FLAT_PEER_TECHNICAL_DATE",
    )
    stock = routes.turf_clock_profile_activation(ROOT, now=now)
    annual = c.sealed(c.read(routes.flat_annual_release_path(ROOT)), "release_sha")
    annual_parent = routes.flat_annual_activation(ROOT, now=now) or flat.marker(
        routes, annual, stock, effective, now
    )
    if exposure_specialist:
        parent = routes.flat_turn_specialist_activation(ROOT, now=now)
        earlier = routes.flat_ukc_age_activation(ROOT, now=now)
        runtime = flat.EXPOSURE_SPECIALIST_RUNTIME_FILES
    elif turn_specialist:
        parent = routes.flat_ukc_age_activation(ROOT, now=now)
        earlier = routes.flat_connection_history_activation(ROOT, now=now)
        runtime = flat.TURN_SPECIALIST_RUNTIME_FILES
    elif ukc_age:
        parent = routes.flat_connection_history_activation(ROOT, now=now)
        earlier = routes.flat_connection_activation(ROOT, now=now)
        runtime = flat.UKC_AGE_RUNTIME_FILES
    elif history:
        peer_parent = routes.flat_peer_activation(ROOT, now=now)
        parent = routes.flat_connection_activation(ROOT, now=now)
        earlier = peer_parent
        runtime = flat.HISTORY_RUNTIME_FILES
    elif connections:
        parent = routes.flat_peer_activation(ROOT, now=now)
        earlier = annual_parent
        runtime = flat.CONNECTION_RUNTIME_FILES
    else:
        parent = annual_parent
        earlier = stock
        runtime = flat.PEER_RUNTIME_FILES
    c.require(parent is not None, "STABLE_FLAT_PEER_PARENT_MISSING")
    cutoff = publisher.morning_cutoff(operating_day)
    members = technical._members(operating_day, cutoff)
    wanted, posts, tracks = flat._technical_card(publisher, operating_day, cutoff, members)
    with c.lock(routes.artifact_root(ROOT) / "activation.lock"):
        release = engine.prepare(ROOT, parent)
    child = flat.marker(routes, release, parent, effective, now)
    if ukc_age or turn_specialist or exposure_specialist:
        engine.load(ROOT, child, parent, now=now)
    elif history:
        engine.load(ROOT, child, parent, peer_parent, annual_parent, stock)
    elif connections:
        engine.load(ROOT, child, parent, annual_parent, stock)
    else:
        engine.load(ROOT, child, parent, stock)
    staged = output / "staged-code"
    files = {
        str(path.relative_to(staged)): {
            "before": c.file_sha(output / "original-code" / path.relative_to(staged)),
            "after": c.file_sha(path),
        }
        for path in sorted(staged.rglob("*.py"))
    }
    with TemporaryDirectory(prefix="flat-peer-publisher-") as temp:
        scratch = Path(temp).resolve()
        _select(
            routes, scratch / "routes", child, parent, stock, effective, now,
            connections=connections, history=history, ukc_age=ukc_age, turn_specialist=turn_specialist,
            exposure_specialist=exposure_specialist,
        )
        with patch.object(routes, "flat_annual_activation", return_value=annual_parent):
            start = monotonic()
            candidate, prior = replay._replay_day(
                "flat", scratch / "publish", members, operating_day, wanted, cutoff, now, child, parent,
            )
            elapsed = monotonic() - start
            mutated, mutated_prior = replay._replay_day(
                "flat", scratch / "mutated", members, operating_day, wanted, cutoff, now,
                child, parent, mutate=True,
            )
            prior_alone, _ = replay._replay_day(
                "flat", scratch / "prior-only", members, operating_day, wanted, cutoff, now,
                parent, earlier,
            )
        for actual, reference in ((candidate, mutated), (prior, mutated_prior), (prior, prior_alone)):
            pd.testing.assert_frame_equal(actual, reference, check_exact=True)
        turf = candidate.race_id.map(tracks).eq(1)
        pd.testing.assert_frame_equal(candidate.loc[turf], prior.loc[turf], check_exact=True)
        names = list(routes.PROBABILITIES)
        difference = np.abs(candidate.loc[~turf, names].to_numpy() - prior.loc[~turf, names].to_numpy())
        c.require(np.any(difference > 0), "STABLE_FLAT_PEER_DID_NOT_AFFECT_DIRT")
        if exposure_specialist:
            changed = set(candidate.loc[~turf].loc[np.any(difference > 0, axis=1), "race_id"])
            unchanged = set(tracks) - changed
            gated = set(release["dirt_foundation"]["verified_native_gated_fields"])
            c.require(changed == gated and bool(gated), "STABLE_FLAT_EXPOSURE_PUBLISHER_GATE_MISMATCH")
            gate_proof = c.seal({
                "candidate_release_sha": release["release_sha"], "parent_release_sha": parent["release_sha"],
                "operating_day": operating_day.isoformat(), "changed_dirt_fields": sorted(changed),
                "bitwise_unchanged_fields": sorted(unchanged), "fields": len(tracks),
                "independent_native_sha": release["dirt_foundation"]["native_technical_sha"],
            }, "gate_proof_sha")
            store.write_json("publisher-gate-identity.json", gate_proof)
        count = flat._api_check(routes, scratch / "publish", operating_day, posts, tracks, child, candidate)
    return store.write_json(
        "publisher-preflight.json",
        c.seal(
            {
                "candidate_release_sha": release["release_sha"],
                "parent_release_sha": parent["release_sha"],
                "effective_date": effective.isoformat(),
                "operating_entry_day": operating_day.isoformat(),
                "technical_cutoff": cutoff.isoformat(),
                "race_ids_by_surface": {
                    name: sorted(race for race, track in tracks.items() if track == code)
                    for code, name in ((1, "turf"), (2, "dirt"))
                },
                "runners": len(wanted),
                "dirt_raw_update_changed_corrected_pairs": int(np.count_nonzero(difference)),
                "turf_vectors_identical": True,
                "technical_pub_and_parent_wall_seconds": elapsed,
                "api_and_timing_slot_verified_races": count,
                "odds_invariance_verified": True,
                "stock_parent_vectors_identical": True,
                "selector_today_effective_expiry_rollback_verified": True,
                "historical_outcomes_read": False,
                "staged_code": files,
                "runtime_code": {path: c.file_sha(ROOT / path) for path in runtime},
            },
            "preflight_sha",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--operating-day", type=date.fromisoformat, required=True)
    parser.add_argument("--effective-date", type=date.fromisoformat, required=True)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--connections", action="store_true")
    variants.add_argument("--history", action="store_true")
    variants.add_argument("--ukc-age", action="store_true")
    variants.add_argument("--turn-specialist", action="store_true")
    variants.add_argument("--exposure-specialist", action="store_true")
    arguments = parser.parse_args()
    directory = flat.PEER_OUT
    if arguments.connections:
        directory = flat.CONNECTION_OUT
    elif arguments.history:
        directory = flat.HISTORY_OUT
    elif arguments.ukc_age:
        directory = flat.UKC_AGE_OUT
    elif arguments.turn_specialist:
        directory = flat.TURN_SPECIALIST_OUT
    elif arguments.exposure_specialist:
        directory = flat.EXPOSURE_SPECIALIST_OUT
    print(preflight(
        (arguments.output or directory).resolve(), arguments.operating_day, arguments.effective_date,
        connections=arguments.connections,
        history=arguments.history,
        ukc_age=arguments.ukc_age,
        turn_specialist=arguments.turn_specialist,
        exposure_specialist=arguments.exposure_specialist,
    ), flush=True)


if __name__ == "__main__":
    main()
