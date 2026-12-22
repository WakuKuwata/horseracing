"""Install and activate recent-teacher releases after a real publisher replay."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_draw_idm_deploy as deployment
from . import stable_forecast as publisher
from . import stable_pace_clock_deploy as transactions
from . import stable_recent_teacher_flat_release as flat
from . import stable_recent_teacher_obstacle as obstacle
from . import stable_v12_v4_depth_calibration as baseline
from .stable_v7_residual_morning_parity import _morning_raw

p, audit = baseline.probe, baseline.audit
ROOT, common, serving = publisher.ROOT, publisher.common, publisher.serving
KEYS, HEADS = p.KEYS, p.HEADS
ENGINES = {"flat": flat, "obstacle": obstacle}
SELECT = {"flat": serving.release_for, "obstacle": serving.obstacle_release_for}
ACTIVE = {
    "flat": serving.flat_recent_teacher_activation_path,
    "obstacle": serving.obstacle_support_activation_path,
}
PARENT = {
    "flat": serving.dirt_opponent_weight_activation,
    "obstacle": serving.obstacle_form_activation,
}
PARENT_LINK = {
    "flat": "dirt_opponent_weight_release_sha",
    "obstacle": "obstacle_form_release_sha",
}
PARENT_MODEL = {
    "flat": serving.DIRT_OPPONENT_WEIGHT_MODEL,
    "obstacle": serving.OBSTACLE_FORM_MODEL,
}
EXPECTED = {
    "turf": (
        "stable-turf-matchup-graph-20261202-v1",
        "morning-vectors.parquet",
        "candidate",
        "6966e969",
        "v12",
    ),
    "dirt": (
        "stable-trip-incident-increment-20261202-v1",
        "dirt-morning-vectors.parquet",
        "rule",
        "4f96dfbc",
        "base",
    ),
    "obstacle": (
        "stable-obstacle-v4-partial-transfer-20261202-v1",
        "morning-predictions.parquet",
        None,
        None,
        "v4",
    ),
}


def _install(kind, stage):
    engine = ENGINES[kind]
    release = common.sealed(common.read(stage / "manifest.json"), "release_sha")
    engine.verify_release(ROOT, release, directory=stage)
    target = ArtifactStore(engine.release_path(ROOT).parent)
    for name, digest in release["files"].items():
        source = stage / name
        common.require(common.file_sha(source) == digest, "RECENT_TEACHER_STAGE_BYTES")
        target.write_bytes(name, source.read_bytes())
    target.write_json("manifest.json", release)
    engine.verify_release(ROOT, release)
    return release


def _active_record(kind, release, effective, now):
    parent = PARENT[kind](ROOT, now=now)
    common.require(
        parent is not None
        and parent["model_version"] == PARENT_MODEL[kind]
        and release["model"] == ENGINES[kind].MODEL
        and parent["release_sha"] == release["parent_release_sha"]
        and parent["base_release_sha"] == release["base_release_sha"]
        and effective > now.astimezone(serving.JST).date()
        and effective >= date.fromisoformat(parent["effective_date"]),
        "RECENT_TEACHER_PARENT_OR_EFFECTIVE_DATE",
    )
    value = {
        "model_version": release["model"],
        "release_sha": release["release_sha"],
        "base_release_sha": release["base_release_sha"],
        PARENT_LINK[kind]: parent["release_sha"],
        "activated_at": now.isoformat(),
        "effective_date": effective.isoformat(),
    }
    if kind == "obstacle":
        value["track_code"] = serving.OBSTACLE_TRACK_CODE
    return value


def _expected(surface, pins):
    directory, filename, name, prefix, parent = EXPECTED[surface]
    folder = p.ROOT / directory
    study = audit._sealed(folder / "report.json", "report_sha", pins)
    if surface == "turf":
        sha = study["morning_vectors_sha"]
    elif surface == "dirt":
        sha = study["results"]["dirt"]["morning_vectors_sha"]
    else:
        sha = study["morning_predictions_sha"]
    rows = audit._table(folder / filename, sha, pins)
    result = "support_shrink" if surface == "obstacle" else "candidate"
    if name is not None:
        rows = rows.loc[rows[name].str.startswith(prefix)]
    return rows[
        [*KEYS, *[f"{label}_{head}" for label in (parent, result) for head in HEADS]]
    ].rename(
        columns={
            f"{name}_{head}": f"{label}_{head}"
            for name, label in ((parent, "parent"), (result, "candidate"))
            for head in HEADS
        }
    )


def _published(snapshots, day, ids, model, parent, cutoff):
    base = []
    for rid in ids:
        file = serving.forecast_path(snapshots, day, rid, model=model)
        value = serving.validate_forecast(common.read(file), day, rid, now=cutoff)
        proof_path = file.parent / "inputs" / f"{value['input_sha']}.json"
        proof = common.sealed(common.read(proof_path), "input_sha")
        common.require(
            proof["input_sha"] == value["input_sha"]
            and proof["as_of"] == cutoff.isoformat()
            and proof["release_sha"] == value["release_sha"]
            and proof["target_market_prices_used"] is False
            and value["model_version"] == model
            and value["release_sha"] == parent["release_sha"],
            "RECENT_TEACHER_SNAPSHOT_IDENTITY",
        )
        if model == serving.FLAT_RECENT_TEACHER_MODEL:
            common.require(
                proof["parent_release_sha"] == parent[PARENT_LINK["flat"]],
                "RECENT_TEACHER_FLAT_INPUT_PARENT",
            )
            common.require(
                not proof["recent_teacher_fallback"],
                "RECENT_TEACHER_FLAT_UNEXPECTED_MORNING_FALLBACK",
            )
        if model == serving.OBSTACLE_SUPPORT_MODEL:
            common.require(
                not proof["predictor"]["fallback_races"],
                "RECENT_TEACHER_OBSTACLE_UNEXPECTED_MORNING_FALLBACK",
            )
        base.extend(
            dict(horse, race_id=rid, race_date=day.isoformat())
            for horse in value["horses"]
        )
    return pd.DataFrame(base)


def _replay_day(
    kind, snapshots, members, day, wanted, cutoff, now, child, parent, *, mutate=False
):
    raw = tuple(
        publisher.ApprovedRaw(
            k,
            f"{k}{day:%y%m%d}.txt",
            member.raw,
            publisher.morning.reference(member)["member_sha256"],
        )
        for k, member in members.items()
        if k in publisher.morning.KINDS
    )
    entries = publisher._prepare(publisher.NativeEntryBundle(day, raw), day)
    posts = {
        rid: datetime.combine(day, info.post_time, serving.JST)
        for rid, (info, _) in entries.items()
    }
    kinds = (1, 2) if kind == "flat" else (3,)
    rows, declared = publisher._forecast_rows(
        day, members, cutoff, posts, cutoff, kinds
    )
    chosen = rows.loc[rows.race_id.isin(wanted.race_id)].reset_index(drop=True)
    pd.testing.assert_frame_equal(chosen[KEYS], wanted[KEYS], check_dtype=False)
    if mutate:
        chosen = chosen.assign(
            win_odds=842.0, place_odds=4.2, place_low=2.1, place_high=222.0
        )
    target = "release_for" if kind == "flat" else "obstacle_release_for"
    original = serving.forecast_path

    def local_path(_root, date_, race_id, *, model=serving.MODEL):
        return original(snapshots, date_, race_id, model=model)

    def shadow(*_args, **_kwargs):
        return SimpleNamespace(pending=lambda *_a: (None, set()))

    def compute_time():
        return cutoff

    with (
        patch.object(serving, target, return_value=child),
        patch.object(serving, "forecast_path", local_path),
        patch.object(publisher, "import_module", side_effect=shadow),
    ):
        if kind == "flat":
            status = publisher._publish_flat(
                day,
                chosen,
                posts,
                declared,
                members,
                cutoff,
                now,
                compute_time,
                stage_refined=False,
                runs=ROOT / "artifacts/jrdb-morning184/runs",
            )
        else:
            status = publisher._publish_obstacle(
                day, chosen, posts, declared, members, cutoff, now, compute_time
            )
    ids = wanted.race_id.unique()
    common.require(status["races_written"] == len(ids), "RECENT_TEACHER_PUBLISH_COUNT")
    return (
        _published(snapshots, day, ids, child["model_version"], child, cutoff),
        _published(snapshots, day, ids, parent["model_version"], parent, cutoff),
    )


@threadpool_limits.wrap(limits=1)
def preflight(kind, stage, output, effective):
    output = output.resolve()
    store = ArtifactStore(output)
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        release = _install(kind, stage.resolve())
    pins = {
        str(Path(module.__file__)): common.file_sha(Path(module.__file__))
        for module in (publisher, serving, ENGINES[kind])
    }
    now = datetime.now(UTC)
    child = common.seal(_active_record(kind, release, effective, now), "active_sha")
    parent = PARENT[kind](ROOT, now=now)
    surfaces = ("obstacle",) if kind == "obstacle" else ("turf", "dirt")
    desired = {surface: _expected(surface, pins) for surface in surfaces}
    source = p.forecast.c.MORNING
    pins[str(source)] = common.file_sha(source)
    manifest = publisher.rank._manifest(source, "jrdb-morning-dataset-v1")
    dates = sorted(set().union(*(set(t.race_date) for t in desired.values())))
    originals = _morning_raw(manifest, dates)
    comparisons = {surface: [] for surface in surfaces}
    altered = False
    timing = {}
    with TemporaryDirectory(prefix=f"recent-teacher-{kind}-") as sandbox:
        sandbox = Path(sandbox).resolve()
        for stamp in dates:
            day = date.fromisoformat(stamp)
            current = {
                surface: t.loc[t.race_date.eq(stamp)].reset_index(drop=True)
                for surface, t in desired.items()
            }
            wanted = (
                pd.concat(
                    [t[KEYS] for t in current.values() if not t.empty],
                    ignore_index=True,
                )
                .sort_values(KEYS[:2] + ["horse_number"], kind="stable")
                .reset_index(drop=True)
            )
            cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
            members = originals[stamp]
            if kind == "obstacle":
                members = {
                    k: v for k, v in members.items() if k in publisher.morning.KINDS
                }
            candidate, previous = _replay_day(
                kind,
                sandbox / "replay",
                members,
                day,
                wanted,
                cutoff,
                now,
                child,
                parent,
            )
            if not altered:
                alt = _replay_day(
                    kind,
                    sandbox / "market-altered",
                    members,
                    day,
                    wanted,
                    cutoff,
                    now,
                    child,
                    parent,
                    mutate=True,
                )
                for original, changed in zip((candidate, previous), alt, strict=True):
                    pd.testing.assert_frame_equal(original, changed, check_exact=True)
                altered = True
            for surface, ref in current.items():
                if ref.empty:
                    continue
                applied = (
                    kind == "obstacle"
                    or {"turf": 1, "dirt": 2}[surface] in release["enabled_tracks"]
                )
                values = ref[KEYS].merge(candidate, on=KEYS, validate="one_to_one")
                base = ref[KEYS].merge(previous, on=KEYS, validate="one_to_one")
                c = values[HEADS].to_numpy(float)
                original = base[HEADS].to_numpy(float)
                expected = (
                    ref[[f"candidate_{head}" for head in HEADS]].to_numpy(float)
                    if applied
                    else original
                )
                np.testing.assert_allclose(
                    original,
                    ref[[f"parent_{head}" for head in HEADS]].to_numpy(float),
                    rtol=0,
                    atol=2e-12,
                )
                np.testing.assert_allclose(c, expected, rtol=0, atol=1e-12)
                comparisons[surface].append(
                    {
                        "runners": len(ref),
                        "races": ref.race_id.nunique(),
                        "max_candidate_error": float(np.max(np.abs(c - expected))),
                    }
                )
            timing[stamp] = {
                "cutoff": cutoff.isoformat(),
                "races": len(wanted.race_id.unique()),
            }
            print(kind, stamp, timing[stamp]["races"], flush=True)
    report = common.seal(
        {
            "kind": kind,
            "release_sha": release["release_sha"],
            "parent_release_sha": parent["release_sha"],
            "scheduled_effective_date": effective.isoformat(),
            "whole_publisher_replay": True,
            "same_day_odds_invariant": altered,
            "eligible_counts": {
                name: {
                    "races": sum(r["races"] for r in rows),
                    "runners": sum(r["runners"] for r in rows),
                    "max_candidate_error": max(r["max_candidate_error"] for r in rows),
                }
                for name, rows in comparisons.items()
            },
            "days": timing,
            "source_sha": pins,
        },
        "preflight_sha",
    )
    return store.write_json(f"{kind}-publisher-preflight.json", report)


def activate(output, effective, preflights, *, clock=lambda: datetime.now(UTC)):
    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        now = clock()
        today = now.astimezone(serving.JST).date()
        before = {kind: fn(ROOT, today, now=now) for kind, fn in SELECT.items()}
        effective_before = {
            kind: fn(ROOT, effective, now=now) for kind, fn in SELECT.items()
        }
        releases, proofs, records = {}, {}, {}
        for kind, file in preflights.items():
            engine = ENGINES[kind]
            release = common.sealed(
                common.read(engine.release_path(ROOT)), "release_sha"
            )
            proof = common.sealed(common.read(file), "preflight_sha")
            engine.verify_release(ROOT, release)
            expected = (
                {"turf": (56, 831), "dirt": (60, 849)}
                if kind == "flat"
                else {"obstacle": (6, 65)}
            )
            common.require(
                proof["kind"] == kind
                and proof["release_sha"] == release["release_sha"]
                and proof["parent_release_sha"] == release["parent_release_sha"]
                and proof["scheduled_effective_date"] == effective.isoformat()
                and proof["whole_publisher_replay"] is True
                and proof["same_day_odds_invariant"] is True
                and set(proof["eligible_counts"]) == set(expected)
                and all(
                    common.file_sha(p) == sha for p, sha in proof["source_sha"].items()
                )
                and all(
                    (
                        proof["eligible_counts"][s]["races"],
                        proof["eligible_counts"][s]["runners"],
                    )
                    == counts
                    for s, counts in expected.items()
                ),
                "RECENT_TEACHER_PREFLIGHT_BINDING",
            )
            releases[kind], proofs[kind] = release, proof
            records[kind] = _active_record(kind, release, effective, now)
        required = sorted(
            set().union(*(set(release["code_sha"]) for release in releases.values()))
        )
        settings_sha = deployment.repin(store, added=tuple(required))
        scheduled, written = {}, []
        try:
            for kind, data in records.items():
                path = ACTIVE[kind](ROOT)
                scheduled[kind], created = transactions._commit(path, data, store)
                if created:
                    written.append(path)
            for kind, fn in SELECT.items():
                common.require(
                    fn(ROOT, today, now=now) == before[kind]
                    and fn(ROOT, effective, now=now)
                    == scheduled.get(kind, effective_before[kind]),
                    "RECENT_TEACHER_ACTIVATION_ROUTING",
                )
            return store.write_json(
                "receipt.json",
                common.seal(
                    {
                        "effective_date": effective.isoformat(),
                        "scheduled": scheduled,
                        "previous": effective_before,
                        "unchanged_today": before,
                        "preflight": {
                            kind: {
                                "path": str(preflights[kind].resolve()),
                                "file_sha": common.file_sha(preflights[kind]),
                                "preflight_sha": value["preflight_sha"],
                            }
                            for kind, value in proofs.items()
                        },
                        "including_same_day_odds_as_probability_input": False,
                        "scheduler_settings_file_sha": settings_sha,
                    },
                    "receipt_sha",
                ),
            )
        except BaseException:
            for path in written:
                path.unlink()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("preflight")
    check.add_argument("kind", choices=tuple(ENGINES))
    check.add_argument("--stage", type=Path, required=True)
    enable = actions.add_parser("activate")
    for kind in ENGINES:
        enable.add_argument(f"--{kind}-preflight", type=Path)
    for action in (check, enable):
        action.add_argument("--output", type=Path, required=True)
        action.add_argument("--effective-date", type=date.fromisoformat, required=True)
    opts = parser.parse_args()
    if opts.action == "preflight":
        print(preflight(opts.kind, opts.stage, opts.output, opts.effective_date))
    else:
        paths = {
            kind: getattr(opts, f"{kind}_preflight")
            for kind in ENGINES
            if getattr(opts, f"{kind}_preflight")
        }
        if not paths:
            enable.error("provide at least one publisher preflight")
        print(activate(opts.output, opts.effective_date, paths))
