"""Stage and check the frozen hurdle release against the existing public routes."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts.jrdb_morning184 import common as c

ROOT = c.ROOT
OUT = (
    ROOT
    / "artifacts/jrdb-morning-dataset/stable-goal-annual-campaign-20261205-v1/hurdle-deploy"
)
SETTINGS = ROOT / "config/jrdb-morning184-20261128.json"


def _modules(stage=None):
    if stage is not None:
        import horseracing_eval
        import scripts.jrdb_archive200 as archive

        horseracing_eval.__path__ = [
            str(stage / "eval/src/horseracing_eval"),
            *horseracing_eval.__path__,
        ]
        archive.__path__ = [str(stage / "scripts/jrdb_archive200"), *archive.__path__]
    from horseracing_eval import stable_forecast as routes

    from . import stable_forecast as publisher
    from . import stable_obstacle_halfyear_release as engine

    if stage is not None:
        c.require(
            all(
                Path(m.__file__).resolve().is_relative_to(stage)
                for m in (routes, publisher)
            ),
            "HALFYEAR_PREFLIGHT_STAGED_IMPORT_NOT_SELECTED",
        )
    return routes, publisher, engine


def _marker(routes, release, parent, effective, now):
    c.require(
        parent["release_sha"] == release["parent_release_sha"]
        and parent["base_release_sha"] == release["base_release_sha"]
        and effective > now.astimezone(routes.JST).date()
        and date.fromisoformat(release["period"]["anchor"])
        <= effective
        < date.fromisoformat(release["period"]["next_anchor"]),
        "HALFYEAR_ACTIVATION_SCOPE",
    )
    return c.seal(
        {
            "model_version": release["model"],
            "release_sha": release["release_sha"],
            "base_release_sha": release["base_release_sha"],
            "obstacle_collateral_release_sha": parent["release_sha"],
            "track_code": 3,
            "activated_at": now.isoformat(),
            "effective_date": effective.isoformat(),
            "valid_until": release["period"]["next_anchor"],
        },
        "active_sha",
    )


def _stage_release(engine, store):
    folder = store.root / "release"
    path = engine.prepare(folder, root=ROOT)
    release = c.sealed(c.read(path), "release_sha")
    installed = ArtifactStore(engine.release_path(ROOT).parent)
    with c.lock(installed.root.parent.parent / "activation.lock"):
        for name, expected in release["files"].items():
            file = folder / name
            c.require(c.file_sha(file) == expected, "HALFYEAR_STAGE_FILE_CHANGED")
            installed.write_bytes(name, file.read_bytes())
        installed.write_json("manifest.json", release)
        engine.verify_release(ROOT, release)
    return release


def _isolated_routes(routes, root, effective, child, parent, now):
    copy = routes.artifact_root(root)
    copy.mkdir(parents=True)
    for marker in routes.artifact_root(ROOT).glob("*active.json"):
        if marker != routes.obstacle_halfyear_activation_path(ROOT):
            copyfile(marker, copy / marker.name)
    marker = routes.obstacle_halfyear_activation_path(root)
    c.write(marker, child)
    assert routes.obstacle_release_for(root, effective, now=now) == child
    assert (
        routes.obstacle_release_for(root, effective - timedelta(days=1), now=now)
        == parent
    )
    expiry = date.fromisoformat(child["valid_until"])
    assert routes.obstacle_release_for(root, expiry, now=now) == parent
    assert routes.release_for(root, effective, now=now) == routes.release_for(
        ROOT, effective, now=now
    )
    saved = c.read(marker)
    corrupt = c.seal(
        {**saved, "obstacle_collateral_release_sha": "0" * 64}, "active_sha"
    )
    c.write(marker, corrupt)
    try:
        routes.obstacle_release_for(root, effective, now=now)
    except ValueError as error:
        c.require(
            str(error) == "STABLE_OBSTACLE_HALFYEAR_PARENT_RELEASE_CHANGED",
            "HALFYEAR_TEST_WRONG_FAILURE",
        )
    else:
        raise ValueError("HALFYEAR_BROKEN_PARENT_ACCEPTED")
    marker.unlink()
    assert routes.obstacle_release_for(root, effective, now=now) == parent


def _probe_endpoint(routes, snapshots, day, posts, ids, child, expected):
    from horseracing_api.routers import stable_forecast as api

    result = []
    for race in ids:
        rows = expected.loc[expected.race_id.eq(race)]
        keys = set(
            rows[["horse_id", "horse_number"]].itertuples(index=False, name=None)
        )
        observed = datetime.now(UTC) - timedelta(minutes=1)
        quote = SimpleNamespace(
            prices={
                key: SimpleNamespace(win=4.0, place_low=1.5, place_high=2.0)
                for key in keys
            },
            official_at=observed - timedelta(seconds=10),
            observed_at=observed,
        )
        with (
            patch.object(api, "ROOT", snapshots),
            patch.object(
                api,
                "get_race",
                return_value=SimpleNamespace(
                    race_date=day, post_time=posts[race], track_type="障害"
                ),
            ),
            patch.object(api, "current_entry_keys", return_value=keys),
            patch.object(api, "race_track_type", return_value="障害"),
            patch.object(api, "latest_quote", return_value=quote),
            patch.object(routes, "obstacle_release_for", return_value=child),
        ):
            published = api.stable_forecast(race, session=None)
        c.require(
            published.status == "ready"
            and published.model_version == child["model_version"],
            "HALFYEAR_API_MODEL_UNAVAILABLE",
        )
        actual = {x.horse_number: x for x in published.horses}
        for row in rows.itertuples(index=False):
            item = actual[row.horse_number]
            for name in routes.PROBABILITIES:
                c.require(
                    getattr(row, name) == getattr(item, name),
                    "HALFYEAR_API_PROBABILITY_DRIFT",
                )
            c.require(
                item.win_expected_return == item.win_probability * 4.0
                and (
                    item.place_probability is None
                    or (
                        item.place_expected_return_low == item.place_probability * 1.5
                        and item.place_expected_return_high
                        == item.place_probability * 2.0
                    )
                ),
                "HALFYEAR_API_EXPECTED_RETURN_DRIFT",
            )
        result.append(race)
    return result


@threadpool_limits.wrap(limits=1)
def preflight(output, operating_day, effective):
    from . import stable_goal_hurdle_halfyear_shadow as technical
    from . import stable_recent_teacher_deploy as replay
    from . import stable_obstacle_halfyear_release as engine

    store = ArtifactStore(output)
    routes, publisher = replay.serving, replay.publisher
    release = _stage_release(engine, store)
    now = datetime.now(UTC)
    settings, _, _ = c.load_settings(SETTINGS)
    c.require(
        operating_day == now.astimezone(routes.JST).date(),
        "HALFYEAR_TECHNICAL_OPERATING_DAY",
    )
    parent = routes.obstacle_collateral_activation(ROOT, now=now)
    child = _marker(routes, release, parent, effective, now)
    cutoff = publisher.morning_cutoff(operating_day)
    members = technical._members(operating_day, cutoff)
    card, posts = technical._card(operating_day, cutoff, members)
    direct, proof = engine.predict(ROOT, release, card, operating_day, cutoff)
    changed, changed_proof = engine.predict(
        ROOT,
        release,
        card.assign(**technical.deploy.PRICE_MUTATION),
        operating_day,
        cutoff,
    )
    np.testing.assert_array_equal(direct, changed)
    c.require(proof == changed_proof, "HALFYEAR_TECHNICAL_ODDS_PROOF_DRIFT")
    parity = engine.compare_stock(ROOT, release, card, operating_day, cutoff)
    forced = card.copy()
    forced.loc[forced.index[0], "idm"] = np.nan
    fallback, fallback_proof = engine.predict(
        ROOT, release, forced, operating_day, cutoff
    )
    c.require(
        str(card.race_id.iloc[0]) in fallback_proof["fallback_races"]
        and np.isfinite(fallback).all(),
        "HALFYEAR_TECHNICAL_MISSING_IDM_FALLBACK",
    )
    integration = c.read(store.path("integration-files.json"))
    for relative, hashes in integration.items():
        assert c.file_sha(store.root / "staged-code" / relative) == hashes["after"]
        assert c.file_sha(ROOT / relative) == hashes["before"]
    ids = card.race_id.unique()
    with TemporaryDirectory(prefix="hurdle-halfyear-publisher-") as temp:
        scratch = Path(temp).resolve()
        _isolated_routes(routes, scratch / "routes", effective, child, parent, now)
        normal, previous = replay._replay_day(
            "obstacle",
            scratch / "normal",
            members,
            operating_day,
            card[publisher.rank.KEYS],
            cutoff,
            now,
            child,
            parent,
        )
        modified, previous_modified = replay._replay_day(
            "obstacle",
            scratch / "modified",
            members,
            operating_day,
            card[publisher.rank.KEYS],
            cutoff,
            now,
            child,
            parent,
            mutate=True,
        )
        for actual, other in ((normal, modified), (previous, previous_modified)):
            pd.testing.assert_frame_equal(actual, other, check_exact=True)
        pd.testing.assert_frame_equal(
            normal[publisher.rank.KEYS], card[publisher.rank.KEYS], check_dtype=False
        )
        np.testing.assert_array_equal(
            normal[list(routes.PROBABILITIES)].to_numpy(), direct
        )
        api_fields = _probe_endpoint(
            routes, scratch / "normal", operating_day, posts, ids, child, normal
        )
    return store.write_json(
        "publisher-preflight.json",
        c.seal(
            {
                "candidate_release_sha": release["release_sha"],
                "parent_release_sha": parent["release_sha"],
                "effective_date": effective.isoformat(),
                "operating_entry_day": operating_day.isoformat(),
                "technical_cutoff": cutoff.isoformat(),
                "technical_race_ids": list(ids),
                "runners": len(card),
                "verified_api_fields": api_fields,
                "technical_stock_parity": parity,
                "selector_today_effective_expiry_rollback_verified": True,
                "odds_invariance_verified": True,
                "missing_idm_field_fallback_verified": True,
                "historical_performance_not_rescored": True,
                "staged_code": integration,
                "scheduler_settings_sha_before": settings["settings_sha"],
                "scheduler_settings_file_sha_before": c.file_sha(SETTINGS),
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
    output = arguments.output.resolve()
    _modules(output / "staged-code")
    print(
        preflight(output, arguments.operating_day, arguments.effective_date), flush=True
    )


if __name__ == "__main__":
    main()
