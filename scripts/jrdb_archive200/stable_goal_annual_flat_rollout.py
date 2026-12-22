"""Replay the flat annual release on real unlabeled JRDB entries in isolation."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_hurdle_rollout as common_rollout

c, ROOT, SETTINGS = common_rollout.c, common_rollout.ROOT, common_rollout.SETTINGS
OUT = common_rollout.OUT.with_name("flat-deploy")
PEER_OUT = common_rollout.OUT.with_name("dirt-peer-deploy")
CONNECTION_OUT = common_rollout.OUT.with_name("dirt-connection-deploy")
HISTORY_OUT = common_rollout.OUT.with_name("dirt-connection-history-deploy")
UKC_AGE_OUT = common_rollout.OUT.with_name("dirt-ukc-age-deploy")
TURN_SPECIALIST_OUT = common_rollout.OUT.with_name("dirt-turn-specialist-deploy")
EXPOSURE_SPECIALIST_OUT = common_rollout.OUT.with_name("dirt-exposure-specialist-deploy")
RUNTIME_FILES = (
    "scripts/jrdb_archive200/stable_flat_annual_release.py",
    "scripts/jrdb_archive200/stable_turf_annual_adopted_runtime.py",
    "scripts/jrdb_archive200/stable_dirt_annual_adopted_runtime.py",
)
PEER_RUNTIME_FILES = (
    "scripts/jrdb_archive200/stable_flat_peer_release.py",
    "scripts/jrdb_archive200/stable_goal_dirt_new_peer_july.py",
    "scripts/jrdb_archive200/stable_goal_dirt_new_peer_composition.py",
)
CONNECTION_RUNTIME_FILES = (
    "scripts/jrdb_archive200/stable_flat_connection_release.py",
    "scripts/jrdb_archive200/stable_goal_dirt_new_peer_noids_july.py",
)
HISTORY_RUNTIME_FILES = (
    "scripts/jrdb_archive200/stable_flat_connection_history_release.py",
    "scripts/jrdb_archive200/stable_goal_dirt_new_connection_history_july.py",
    "scripts/jrdb_archive200/stable_goal_dirt_new_connection_history.py",
    "scripts/jrdb_archive200/stable_goal_dirt_new_connection_history_native.py",
)
UKC_AGE_RUNTIME_FILES = (
    "scripts/jrdb_archive200/stable_flat_ukc_age_release.py",
    "scripts/jrdb_archive200/stable_goal_dirt_new_ukc_age_july.py",
    "scripts/jrdb_archive200/stable_goal_turf_ukc_birth_age.py",
)
TURN_SPECIALIST_RUNTIME_FILES = (
    "scripts/jrdb_archive200/stable_flat_turn_specialist_release.py",
    "scripts/jrdb_archive200/stable_goal_dirt_new_turn_specialist_july.py",
    "scripts/jrdb_archive200/stable_goal_dirt_new_bac_turn_july.py",
    "scripts/jrdb_archive200/stable_goal_annual_dirt_v21_turn_specialist_2021.py",
    "scripts/jrdb_archive200/stable_goal_annual_dirt_v20_bac_turn_2023.py",
)
EXPOSURE_SPECIALIST_RUNTIME_FILES = (
    "scripts/jrdb_archive200/stable_flat_exposure_specialist_release.py",
    "scripts/jrdb_archive200/stable_dirt_documented_exposure_runtime.py",
    "scripts/jrdb_archive200/stable_goal_annual_dirt_v23_documented_exposure.py",
)


def marker(routes, release, parent, effective, now):
    c.require(
        effective > now.astimezone(routes.JST).date()
        and date.fromisoformat(release["period"]["anchor"])
        <= effective
        < date.fromisoformat(release["period"]["next_anchor"])
        and parent["release_sha"] == release["parent_release_sha"]
        and parent["base_release_sha"] == release["base_release_sha"],
        "STABLE_FLAT_ANNUAL_EFFECTIVE_DATE",
    )
    link = {
        "jrdb-stable-pl-flat-annual-turn-specialist-v23": "flat_turn_specialist_release_sha",
        "jrdb-stable-pl-flat-annual-ukc-age-v21": "flat_ukc_age_release_sha",
        "jrdb-stable-pl-flat-annual-connection-history-v20": "flat_connection_history_release_sha",
        "jrdb-stable-pl-flat-annual-connections-v19": "flat_connection_release_sha",
        "jrdb-stable-pl-flat-annual-peer-v18": "flat_peer_release_sha",
        "jrdb-stable-pl-flat-annual-adopted-v17": "flat_annual_release_sha",
        routes.TURF_CLOCK_PROFILE_MODEL: "turf_clock_profile_release_sha",
    }[parent["model_version"]]
    return c.seal(
        {
            "model_version": release["model"],
            "release_sha": release["release_sha"],
            "base_release_sha": release["base_release_sha"],
            link: parent["release_sha"],
            "activated_at": now.isoformat(),
            "effective_date": effective.isoformat(),
            "valid_until": release["period"]["next_anchor"],
        },
        "active_sha",
    )


def _check_routes(routes, root, child, parent, effective, now):
    folder = routes.artifact_root(root)
    folder.mkdir(parents=True)
    selected = routes.flat_annual_activation_path(root)
    for active in routes.artifact_root(ROOT).glob("*active.json"):
        if active.name != selected.name:
            copyfile(active, folder / active.name)
    c.write(selected, child)
    c.require(
        routes.release_for(root, effective - timedelta(days=1), now=now) == parent
        and routes.release_for(root, effective, now=now) == child
        and routes.release_for(root, date.fromisoformat(child["valid_until"]), now=now) == parent
        and routes.obstacle_release_for(root, effective, now=now)
        == routes.obstacle_release_for(ROOT, effective, now=now),
        "STABLE_FLAT_ANNUAL_SELECTOR_SCOPE",
    )
    c.write(
        selected,
        c.seal({**child, "turf_clock_profile_release_sha": "0" * 64}, "active_sha"),
    )
    try:
        routes.release_for(root, effective, now=now)
    except ValueError as error:
        c.require(
            str(error) == "STABLE_FLAT_ANNUAL_PARENT_RELEASE_CHANGED",
            "STABLE_FLAT_ANNUAL_WRONG_REJECTION",
        )
    else:
        raise ValueError("STABLE_FLAT_ANNUAL_BAD_PARENT_ACCEPTED")
    selected.unlink()
    c.require(
        routes.release_for(root, effective, now=now) == parent,
        "STABLE_FLAT_ANNUAL_SELECTOR_ROLLBACK",
    )


def _technical_card(publisher, day, cutoff, members):
    raw = tuple(
        publisher.ApprovedRaw(
            kind, f"{kind}{day:%y%m%d}.txt", entry.raw,
            publisher.morning.reference(entry)["member_sha256"],
        )
        for kind, entry in members.items()
        if kind in publisher.morning.KINDS
    )
    entries = publisher._prepare(publisher.NativeEntryBundle(day, raw), day)
    posts = {
        key: datetime.combine(day, plan.post_time, publisher.serving.JST)
        for key, (plan, _) in entries.items()
    }
    rows, _ = publisher._forecast_rows(day, members, cutoff, posts, cutoff, (1, 2))
    c.require(set(rows.track_code) == {1, 2}, "STABLE_FLAT_ANNUAL_REAL_CARD_TRACKS")
    tracks = rows.groupby("race_id").track_code.first().to_dict()
    return rows[publisher.rank.KEYS], posts, tracks


def _api_check(routes, snapshots, day, posts, tracks, child, expected):
    from horseracing_eval import stable_slots

    from horseracing_api.routers import stable_forecast as api

    now = datetime.now(UTC)
    count = 0
    for race, rows in expected.groupby("race_id"):
        keys = set(rows[["horse_id", "horse_number"]].itertuples(index=False, name=None))
        track = "芝" if tracks[race] == 1 else "ダート"
        with (
            patch.object(api, "ROOT", snapshots),
            patch.object(api, "get_race", return_value=SimpleNamespace(
                race_date=day, post_time=posts[race], track_type=track,
            )),
            patch.object(api, "current_entry_keys", return_value=keys),
            patch.object(routes, "release_for", return_value=child),
        ):
            forecasts = []
            for win, lo, hi in ((4.0, 1.5, 2.0), (9.0, 2.1, 3.7)):
                quote = SimpleNamespace(
                    prices={
                        key: SimpleNamespace(win=win, place_low=lo, place_high=hi)
                        for key in keys
                    },
                    official_at=now - timedelta(minutes=2),
                    observed_at=now - timedelta(minutes=1),
                )
                with patch.object(api, "latest_quote", return_value=quote):
                    forecast = api.stable_forecast(race, session=None)
                c.require(
                    forecast.status == "ready" and forecast.model_version == child["model_version"],
                    "STABLE_FLAT_ANNUAL_API_UNAVAILABLE",
                )
                forecasts.append(forecast)
                for horse in forecast.horses:
                    c.require(
                        horse.win_expected_return == horse.win_probability * win
                        and (
                            horse.place_probability is None
                            or (
                                horse.place_expected_return_low == horse.place_probability * lo
                                and horse.place_expected_return_high == horse.place_probability * hi
                            )
                        ),
                        "STABLE_FLAT_ANNUAL_API_EV_DRIFT",
                    )
            slot = stable_slots.read_probability(snapshots, day, race, now=now, post=posts[race])
        expected_values = {
            r.horse_number: tuple(getattr(r, name) for name in routes.PROBABILITIES)
            for r in rows.itertuples(index=False)
        }
        for forecast in forecasts:
            c.require(
                expected_values == {
                    h.horse_number: tuple(getattr(h, name) for name in routes.PROBABILITIES)
                    for h in forecast.horses
                },
                "STABLE_FLAT_ANNUAL_API_PROBABILITY_DRIFT",
            )
        c.require(
            expected_values == {
                h["horse_number"]: tuple(h[name] for name in routes.PROBABILITIES)
                for h in slot["horses"]
            },
            "STABLE_FLAT_ANNUAL_TIMING_SLOT_PROBABILITY_DRIFT",
        )
        count += 1
    return count


@threadpool_limits.wrap(limits=1)
def preflight(output, operating_day, effective):
    routes, publisher, _ = common_rollout._modules(output / "staged-code")
    from . import stable_flat_annual_release as engine
    from . import stable_goal_hurdle_halfyear_shadow as technical
    from . import stable_recent_teacher_deploy as replay

    store = ArtifactStore(output)
    settings, _, policy = c.load_settings(SETTINGS)
    now = datetime.now(UTC)
    c.require(
        operating_day == now.astimezone(routes.JST).date()
        and effective.isoformat() in policy["capture_only_dates"],
        "STABLE_FLAT_ANNUAL_TECHNICAL_DATE",
    )
    parent = routes.turf_clock_profile_activation(ROOT, now=now)
    cutoff = publisher.morning_cutoff(operating_day)
    members = technical._members(operating_day, cutoff)
    wanted, posts, tracks = _technical_card(publisher, operating_day, cutoff, members)
    with c.lock(routes.artifact_root(ROOT) / "activation.lock"):
        release = engine.prepare(ROOT, parent)
    child = marker(routes, release, parent, effective, now)
    files = {
        str(path.relative_to(output / "staged-code")): {
            "before": c.file_sha(output / "original-code" / path.relative_to(output / "staged-code")),
            "after": c.file_sha(path),
        }
        for path in sorted((output / "staged-code").rglob("*.py"))
    }
    c.require(len(files) == 2, "STABLE_FLAT_ANNUAL_STAGED_FILES")
    with TemporaryDirectory(prefix="flat-annual-publisher-") as temp:
        scratch = Path(temp).resolve()
        _check_routes(routes, scratch / "routes", child, parent, effective, now)
        start = monotonic()
        candidate, stock = replay._replay_day(
            "flat", scratch / "publish", members, operating_day, wanted, cutoff, now, child, parent
        )
        elapsed = monotonic() - start
        mutated, mutated_stock = replay._replay_day(
            "flat", scratch / "mutated", members, operating_day, wanted, cutoff, now,
            child, parent, mutate=True,
        )
        historical_structure, _ = replay._replay_day(
            "flat", scratch / "stock-only", members, operating_day, wanted, cutoff, now, parent, parent
        )
        for actual, reference in ((candidate, mutated), (stock, mutated_stock), (stock, historical_structure)):
            pd.testing.assert_frame_equal(actual, reference, check_exact=True)
        checker = _api_check(routes, scratch / "publish", operating_day, posts, tracks, child, candidate)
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
                "technical_pub_and_parent_wall_seconds": elapsed,
                "api_and_timing_slot_verified_races": checker,
                "odds_invariance_verified": True,
                "stock_parent_vectors_identical": True,
                "selector_today_effective_expiry_rollback_verified": True,
                "historical_outcomes_read": False,
                "staged_code": files,
                "runtime_code": {path: c.file_sha(ROOT / path) for path in RUNTIME_FILES},
                "initial_scheduler_settings_sha": settings["settings_sha"],
            },
            "preflight_sha",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--operating-day", type=date.fromisoformat, required=True)
    parser.add_argument("--effective-date", type=date.fromisoformat, required=True)
    arguments = parser.parse_args()
    print(preflight(arguments.output.resolve(), arguments.operating_day, arguments.effective_date), flush=True)


if __name__ == "__main__":
    main()
