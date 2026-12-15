"""Manual research commands. Help is inert; only capture can contact JRDB."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import os
from pathlib import Path

from .records import ContractError, canonical_frame_sha, canonical_json, identity_sha, sha256_bytes
from .store import ArtifactStore, canonical_owner_root

COMMANDS = (
    "inventory",
    "capture",
    "decode",
    "export",
    "prepare",
    "register",
    "register-shadow",
    "run",
    "score",
    "verify",
    "freeze-morning",
    "shadow-watch",
    "settle",
    "handoff",
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)

    def common(target, *, child=False):
        default = argparse.SUPPRESS if child else None
        target.add_argument("--artifact-root", default=default)
        target.add_argument("--policy", default=default)
        target.add_argument(
            "--json", action="store_true", default=argparse.SUPPRESS if child else False
        )
        target.add_argument(
            "--dry-run", action="store_true", default=argparse.SUPPRESS if child else False
        )

    common(p)
    subs = p.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        sub = subs.add_parser(name)
        common(sub, child=True)
        sub.add_argument("--out")
        if name == "inventory":
            sub.add_argument("--files-root", required=True)
            sub.add_argument("--through", default="2026-11-08")
        elif name == "capture":
            sub.add_argument("--kinds", nargs="+", default=["KYI", "CYB", "CHA", "SKB"])
            sub.add_argument("--from", dest="date_from", default="2007-01-01")
            sub.add_argument("--to", dest="date_to", default="2026-11-08")
            sub.add_argument("--plan")
            sub.add_argument("--files-root")
        elif name == "decode":
            sub.add_argument("--receipt-manifest", required=True)
            sub.add_argument("--catalog", required=True)
        elif name == "export":
            sub.add_argument("--database-url-env", required=True)
            sub.add_argument("--from", dest="date_from", default="2007-01-01")
            sub.add_argument("--through", default="2026-11-08")
        elif name == "prepare":
            sub.add_argument("--observations", required=True)
            sub.add_argument("--base-rows", required=True)
            sub.add_argument("--readiness")
            sub.add_argument(
                "--mode", choices=["historical_revised", "point_in_time"], required=True
            )
        elif name == "register":
            sub.add_argument("--dataset", required=True)
            sub.add_argument("--definition", required=True)
        elif name == "register-shadow":
            sub.add_argument("--registration", required=True)
            sub.add_argument("--definition", required=True)
        elif name in {"run", "score", "verify"}:
            sub.add_argument("--registration", required=True)
            if name != "verify":
                sub.add_argument("--stage", choices=["screen", "confirm", "union"], required=True)
            if name == "run":
                sub.add_argument("--resume", action="store_true")
        else:
            sub.add_argument("--candidate", required=True)
            if name in {"freeze-morning", "shadow-watch"}:
                sub.add_argument("--date", required=True)
            if name == "freeze-morning":
                sub.add_argument("--cutoff", default="09:00", choices=["09:00"])
            if name == "shadow-watch":
                sub.add_argument("--morning-freeze", required=True)
                sub.add_argument("--database-url-env", required=True)
            if name == "settle":
                sub.add_argument("--from", dest="date_from", required=True)
                sub.add_argument("--to", dest="date_to", required=True)
                sub.add_argument("--database-url-env")
            if name == "handoff":
                sub.add_argument("--settlement")
    return p


def _read_json(path):
    path = Path(path)
    if not path.is_absolute():
        raise ContractError("absolute input path required")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ContractError("duplicate JSON key")
            result[key] = value
        return result

    return json.loads(
        path.read_bytes(),
        object_pairs_hook=unique,
        parse_constant=lambda _: (_ for _ in ()).throw(ContractError("nonfinite JSON")),
    )


def _frame(path, store):
    from .store import read_parquet_bytes

    p = Path(path)
    if not p.is_absolute():
        p = store.path(p)
    if p.suffix == ".parquet":
        return read_parquet_bytes(p.read_bytes())
    manifest = _read_json(p)
    key = next(
        (
            k
            for k in ("rows_path", "observations_path", "base_rows_path", "frame_path")
            if k in manifest
        ),
        None,
    )
    if key is None:
        raise ContractError("frame manifest has no declared rows")
    frame_path = Path(manifest[key])
    frame_path = frame_path if frame_path.is_absolute() else store.path(frame_path)
    data = frame_path.read_bytes()
    if manifest.get("file_sha") and sha256_bytes(data) != manifest["file_sha"]:
        raise ContractError("frame bytes differ from manifest")
    frame = read_parquet_bytes(data)
    if manifest.get("rows_sha") and canonical_frame_sha(frame) != manifest["rows_sha"]:
        raise ContractError("frame semantic identity differs")
    frame.attrs.update(manifest.get("attrs", {}))
    return frame


def _runtime():
    import platform

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        **{
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "lightgbm", "pyarrow")
        },
    }


def _code_hashes(owner):
    roots = [
        owner / "training/src/horseracing_training/jrdb_feature_cycle179",
        owner / "scrape/src/horseracing_scrape/jrdb/research179",
    ]
    paths = [p for root in roots for p in root.glob("*.py")]
    paths += [
        owner / path
        for path in (
            "scrape/src/horseracing_scrape/jrdb/fetch.py",
            "scrape/src/horseracing_scrape/jrdb/request_gate.py",
            "live/src/horseracing_live/jrdb_feature_shadow179.py",
            "training/src/horseracing_training/market_ev.py",
            "eval/src/horseracing_eval/metrics.py",
            "eval/src/horseracing_eval/bootstrap.py",
        )
    ]
    return {str(p.relative_to(owner)): sha256_bytes(p.read_bytes()) for p in paths if p.exists()}


def _engine(env_name):
    from sqlalchemy import create_engine

    url = os.environ.get(env_name)
    if not url:
        raise ContractError("read-only database environment variable is missing")
    return create_engine(url)


def _inventory(args, store, owner, clock):
    from collections import Counter
    from itertools import islice

    from horseracing_scrape.jrdb.research179.catalog import build_catalog
    from horseracing_scrape.jrdb.research179.collector import member_identity
    from horseracing_scrape.jrdb.research179.decode import decode_research_bytes
    from horseracing_scrape.jrdb.research179.layouts import LAYOUTS

    source = Path(args.files_root)
    if not source.is_absolute() or not source.is_dir():
        raise ContractError("existing absolute raw root required")
    annual = {}
    count = failures = 0
    for path in sorted(source.rglob("*.txt")):
        try:
            kind, day = member_identity(path.name, 2026)
        except ValueError:
            continue
        if kind not in LAYOUTS or not dt.date(2007, 1, 1) <= day <= dt.date.fromisoformat(
            args.through
        ):
            continue
        bucket = annual.setdefault(
            f"{kind}/{day.year}",
            {"files": 0, "rows": 0, "rejected": 0, "nonblank": Counter(), "valid": Counter()},
        )
        bucket["files"] += 1
        count += 1
        with path.open("rb") as stream:
            while lines := list(islice(stream, 10000)):
                try:
                    decoded = decode_research_bytes(b"".join(lines), kind, data_date=day)
                except ValueError:
                    failures += 1
                    bucket["rejected"] += len(lines)
                    continue
                bucket["rejected"] += len(decoded.rejected_rows)
                for row in decoded.rows:
                    bucket["rows"] += 1
                    bucket["nonblank"].update(
                        k
                        for k, v in row["raw_field_codes"].items()
                        if v is not None and str(v).strip()
                    )
                    bucket["valid"].update(
                        k
                        for k, v in row["validated_values"].items()
                        if v is not None and row.get("field_permissions", {}).get(k) != "UNVERIFIED"
                    )
    return {
        "status": "PARTIAL" if failures else "COMPLETE",
        "invalid_chunks": failures,
        "files": count,
        "catalog_items": len(build_catalog()),
        "catalog": build_catalog(),
        "annual": annual,
        "observed_at": clock(),
        "limitations": [
            "nonblank is not semantic or historical availability proof",
            "unverified codes remain unknown",
            "no outcome scores computed",
        ],
    }


def _capture(args, store, owner, clock):
    from horseracing_scrape.jrdb.research179.collector import build_capture_plan, collect

    plan = (
        _read_json(args.plan)
        if args.plan
        else build_capture_plan(
            args.kinds,
            args.date_from,
            args.date_to,
            existing_files=list(Path(args.files_root).rglob("*.txt")) if args.files_root else (),
        )
    )
    if args.dry_run:
        return {"status": "DRY_RUN", **collect(plan, fetcher=None, store=store, dry_run=True)}
    if plan["targets"]:
        from horseracing_scrape.jrdb.fetch import JrdbFetcher
        from horseracing_scrape.jrdb.policy import validate_startup
        from horseracing_scrape.jrdb.request_gate import RequestGate

        rollout = store.read_json("operations/rollout.json")
        gate_file = owner / "scrape/src/horseracing_scrape/jrdb/request_gate.py"
        fetch_file = owner / "scrape/src/horseracing_scrape/jrdb/fetch.py"
        if (
            rollout.get("status") != "VERIFIED"
            or rollout.get("owner_root") != str(owner)
            or rollout.get("old_ungated_processes") != 0
            or rollout.get("request_gate_sha") != sha256_bytes(gate_file.read_bytes())
            or rollout.get("fetch_sha") != sha256_bytes(fetch_file.read_bytes())
        ):
            raise ContractError("ROLLOUT_NOT_VERIFIED")

        policy_path = Path(args.policy) if args.policy else owner / "config/source-operations.json"
        startup = validate_startup(
            policy_path=policy_path,
            needs_credentials=True,
            is_archive=any(t["variant"] == "archive" for t in plan["targets"]),
        )
        fetcher = JrdbFetcher(
            credentials=startup.credentials,
            min_interval_s=startup.interval_s,
            request_gate=RequestGate(
                owner / "artifacts/jrdb/control", policy_path, owner_root=owner, clock=clock
            ),
        )
    else:
        fetcher = None
    result = collect(plan, fetcher=fetcher, store=store, clock=clock)
    return {
        "status": "PARTIAL" if result["unresolved"] or result["errors"] else "COMPLETE",
        **result,
    }


def _decode(args, store, owner, clock):
    import pandas as pd
    from horseracing_scrape.jrdb.ids import horse_id_from_blood_no
    from horseracing_scrape.jrdb.research179.decode import decode_research_bytes
    from horseracing_scrape.jrdb.research179.receipts import make_binding, make_decoded_row_id

    receipt_manifest = _read_json(args.receipt_manifest)
    catalog = _read_json(args.catalog)
    books = {k: set(v) for k, v in catalog.get("codebooks", {}).items()}
    members = receipt_manifest.get("member_receipts", [])
    all_rows, kyi, rejected = [], [], 0
    for member in members:
        raw = store.get_blob(member["member_sha256"])
        try:
            decoded = decode_research_bytes(
                raw, member["kind"], data_date=member["filename_date"], codebooks=books
            )
        except ValueError:
            rejected += max(1, len(raw.splitlines()))
            continue
        rejected += len(decoded.rejected_rows)
        for row in decoded.rows:
            row = dict(row)
            row.update(
                kind=member["kind"],
                member_sha256=member["member_sha256"],
                layout_sha=decoded.layout_sha,
                race_date=member["filename_date"],
                decoded_row_id=make_decoded_row_id(
                    member["member_sha256"], row["record_number"], decoded.layout_sha
                ),
                decoded_at=clock(),
                member_receipt=member,
            )
            all_rows.append(row)
            if member["kind"] == "KYI":
                blood = row["validated_values"].get("blood_reg_no")
                if blood:
                    kyi.append(
                        {
                            "race_id": row["race_id"],
                            "horse_number": row["horse_number"],
                            "horse_id": horse_id_from_blood_no(
                                blood, race_year=int(row["race_id"][:4])
                            ),
                            "member_sha256": member["member_sha256"],
                            "ready_at": row["decoded_at"],
                        }
                    )
    keyed = {}
    for row in kyi:
        bucket = keyed.setdefault((row["race_id"], row["horse_number"]), {})
        signature = (row["horse_id"], row["member_sha256"])
        if signature not in bucket or row["ready_at"] < bucket[signature]["ready_at"]:
            bucket[signature] = row
    kyi = [row for bucket in keyed.values() for row in bucket.values()]
    keyed = {key: list(bucket.values()) for key, bucket in keyed.items()}
    observations, unresolved = [], 0
    for source in all_rows:
        row = dict(source)
        member = row.pop("member_receipt")
        candidates = keyed.get((row["race_id"], row["horse_number"]), [])
        if len(candidates) != 1:
            unresolved += 1
            continue
        mapping = candidates[0]
        from .records import aware_utc

        ready_at = max(aware_utc(row["decoded_at"]), aware_utc(mapping["ready_at"]))
        # Existing/imported and archive material is never silently promoted to original.
        from .availability import morning_cutoff

        original = (
            member.get("edition") == "daily"
            and member.get("requested_variant") == "daily"
            and member.get("source_stage") == "SINGLE_FILE"
            and member.get("target_match") is True
            and member.get("fetched_at")
            and aware_utc(member["fetched_at"]) <= morning_cutoff(row["race_date"])
        )
        mode = "ORIGINAL_OBSERVED" if original else "HISTORICAL_REVISED"
        day = dt.date.fromisoformat(row["race_date"])
        assumed = dt.datetime.combine(
            day - dt.timedelta(days=1), dt.time(23, 59, 59), dt.timezone(dt.timedelta(hours=9))
        )
        if row["kind"] == "SKB":
            days = (3 - day.weekday()) % 7 or 7
            assumed = dt.datetime.combine(
                day + dt.timedelta(days=days), dt.time(19), dt.timezone(dt.timedelta(hours=9))
            )
        binding = make_binding(
            member,
            row,
            selected_kyi_member_sha=mapping["member_sha256"],
            horse_id=mapping["horse_id"],
            evidence_class=mode,
            ready_at=ready_at,
            assumed_available_at=assumed if day.weekday() in (5, 6) else None,
        )
        observations.append(binding)
    frame = (
        pd.DataFrame(observations)
        if observations
        else pd.DataFrame(
            columns=["race_id", "horse_id", "horse_number", "race_date", "kind", "observation_id"]
        )
    )
    kyi_frame = (
        pd.DataFrame(kyi)
        if kyi
        else pd.DataFrame(
            columns=["race_id", "horse_id", "horse_number", "member_sha256", "ready_at"]
        )
    )
    digest = canonical_frame_sha(frame)
    path = f"observations/{digest}.parquet"
    kyi_path = f"observations/{digest}-kyi.parquet"
    store.write_parquet(path, frame)
    store.write_parquet(kyi_path, kyi_frame)
    return {
        "status": "PARTIAL" if rejected or unresolved else "COMPLETE",
        "observations_path": path,
        "kyi_path": kyi_path,
        "rows_sha": digest,
        "rows": len(frame),
        "rejected": rejected,
        "join_unresolved": unresolved,
        "catalog_sha": identity_sha(catalog),
    }


def _export(args, store, owner, clock):
    import inspect

    import pandas as pd

    from . import datasets
    from .datasets import export_rows, export_snapshot_rows

    started = clock()
    raw = export_rows(_engine(args.database_url_env), since=args.date_from, through=args.through)
    canonical_source = raw.copy()
    canonical_source["race_date"] = pd.to_datetime(canonical_source.race_date).dt.strftime(
        "%Y-%m-%d"
    )
    snapshot = export_snapshot_rows(raw, through=args.through)
    digest = identity_sha(snapshot.manifest)
    path, labels_path = f"snapshots/{digest}/base.parquet", f"snapshots/{digest}/labels.parquet"
    store.write_parquet(path, snapshot.rows)
    store.write_parquet(labels_path, snapshot.labels)
    return {
        **snapshot.manifest,
        "status": "SNAPSHOT",
        "base_rows_path": path,
        "labels_path": labels_path,
        "snapshot_at": clock(),
        "snapshot_started_at": started,
        "source_snapshot_sha": canonical_frame_sha(canonical_source),
        "source_schema_sha": identity_sha({c: str(t) for c, t in raw.dtypes.items()}),
        "query_definition_sha": sha256_bytes(inspect.getsource(export_rows).encode()),
        "export_source_sha": sha256_bytes(Path(datasets.__file__).read_bytes()),
        "from": args.date_from,
        "through": args.through,
        "attrs": snapshot.rows.attrs,
        "rows": len(snapshot.rows),
        "read_only": True,
    }


def _prepare(args, store, owner, clock):
    from .datasets import audit_readiness, build_baseline_rows, prepare_dataset
    from .features import build_features
    from .model import BASELINE_FEATURES

    observation_manifest = _read_json(args.observations)
    observations = _frame(args.observations, store)
    base = _frame(args.base_rows, store)
    base_path = Path(args.base_rows)
    if base_path.suffix != ".parquet":
        source_manifest = _read_json(base_path)
        if source_manifest.get("labels_path"):
            labels = store.read_parquet(source_manifest["labels_path"])
            if canonical_frame_sha(labels) != source_manifest.get("labels_sha"):
                raise ContractError("snapshot labels changed")
            attrs = dict(base.attrs)
            columns = [c for c in labels if c not in base or c in {"race_id", "horse_id"}]
            base = base.merge(labels[columns], on=["race_id", "horse_id"], validate="one_to_one")
            base.attrs = attrs
    if not set(BASELINE_FEATURES) <= set(base):
        base = build_baseline_rows(base, mode=args.mode)
    # Bind every source row before feature computation; no number-only identity joins.
    from .binding import bind_observations

    kyi = _frame(store.path(observation_manifest["kyi_path"]), store)
    bound = bind_observations(base, observations, kyi)
    annual = (
        _read_json(args.readiness)
        if args.readiness
        else observation_manifest.get("annual_by_group", {})
    )
    readiness = audit_readiness(annual.get("annual_by_group", annual))
    groups = readiness["ready_groups"]
    additions = (
        build_features(base, bound.observations, groups=groups, mode=args.mode).frame
        if groups
        else None
    )
    prepared = prepare_dataset(base, additions, readiness=readiness, mode=args.mode)
    digest = identity_sha(prepared.manifest)
    prefix = f"datasets/{digest}"
    rows_path, labels_path = f"{prefix}/rows.parquet", f"{prefix}/labels.parquet"
    store.write_parquet(rows_path, prepared.rows)
    store.write_parquet(labels_path, prepared.labels)
    return {
        **prepared.manifest,
        "rows_path": rows_path,
        "labels_path": labels_path,
        "attrs": prepared.rows.attrs,
        "readiness": readiness,
        "source_manifest_sha": identity_sha(observation_manifest),
        "base_source": {
            "path": str(Path(args.base_rows).resolve()),
            "file_sha": sha256_bytes(Path(args.base_rows).read_bytes()),
        },
    }


def _register(args, store, owner, clock):
    from .features import GROUP_FEATURES
    from .registration import DEFAULT_LIMITS, DEFAULT_PARAMS, freeze_registration

    dataset, definition = _read_json(args.dataset), _read_json(args.definition)
    if dataset.get("status") != "READY":
        return {"status": dataset.get("status", "DATA_NOT_READY"), "reason": "DATASET_NOT_READY"}
    defaults = {
        "schema_version": "179-v1",
        "mode": dataset["mode"],
        "years": dataset["years"],
        "ready_groups": dataset["ready_groups"],
        "feature_groups": {g: list(c) for g, c in GROUP_FEATURES.items()},
        "params": DEFAULT_PARAMS,
        "limits": DEFAULT_LIMITS,
        "dataset_path": str(Path(args.dataset).resolve()),
        "dataset_manifest_sha": sha256_bytes(Path(args.dataset).read_bytes()),
        "code_hashes": _code_hashes(owner),
        "runtime": _runtime(),
        "created_at": clock(),
        "read_exposure": "previously_read_development",
        "seeds_screen": [1, 2, 3],
        "metadata": {"baseline_feature_contract_sha": dataset["baseline_feature_contract_sha"]},
        "seeds_full": list(range(1, 16)),
        "train_from": 2007,
        "through": "2026-11-08",
    }
    payload = {**defaults, **definition}
    payload["metadata"] = {**definition.get("metadata", {}), **defaults["metadata"]}
    if any(
        payload[k] != defaults[k]
        for k in (
            "mode",
            "years",
            "ready_groups",
            "dataset_path",
            "dataset_manifest_sha",
            "code_hashes",
            "runtime",
            "feature_groups",
        )
    ):
        raise ContractError("definition cannot override audited source identities")
    path = args.out or f"batches/{identity_sha(payload)[:24]}/registration.json"
    return freeze_registration(payload, store, path)


def _registered_data(args, store, owner):
    from .registration import load_registration

    reg = load_registration(store, args.registration)
    if reg["code_hashes"] != _code_hashes(owner) or reg["runtime"] != _runtime():
        raise ContractError("registered source/runtime changed")
    manifest_bytes = Path(reg["dataset_path"]).read_bytes()
    if sha256_bytes(manifest_bytes) != reg["dataset_manifest_sha"]:
        raise ContractError("registered dataset manifest changed")
    manifest = json.loads(manifest_bytes)
    rows, labels = (
        store.read_parquet(manifest["rows_path"]),
        store.read_parquet(manifest["labels_path"]),
    )
    if (
        canonical_frame_sha(rows) != manifest["rows_sha"]
        or canonical_frame_sha(labels) != manifest["labels_sha"]
    ):
        raise ContractError("registered rows/labels changed")
    return reg, manifest, rows, labels


def _batch(reg):
    return f"batches/{reg['batch_id']}"


def _register_shadow(args, store, owner, clock):
    from horseracing_live.jrdb_feature_shadow179 import register_horizon

    from .features import GROUP_FEATURES, SCHEMA_SHA, _builder_sha
    from .model import BASELINE_FEATURES, load_model
    from .runner import plan_jobs, select_shadow

    reg, dataset, _, _ = _registered_data(args, store, owner)
    definition = _read_json(args.definition)
    allowed = {
        "horizon_dates",
        "v5_dir",
        "morning_base_rows",
        "observations_path",
        "compatibility_audit",
    }
    if set(definition) - allowed or allowed - set(definition):
        raise ContractError("explicit shadow paths, compatibility audit and horizon required")
    canonical_path = f"shadow/{reg['batch_id']}/candidate.json"
    if store.path(canonical_path).exists():
        existing = _load_candidate(store.path(canonical_path))
        if any(existing.get(k) != value for k, value in definition.items()):
            raise ContractError("candidate horizon or inputs cannot be replaced")
        _validate_candidate_code(existing, owner)
        _validate_candidate_models(existing)
        _compatibility_contract(existing, owner)
        return existing
    confirmed = _load_stage_report(store, reg, "confirm")
    union_path = store.path(f"{_batch(reg)}/reports/union.json")
    union = _load_stage_report(store, reg, "union") if union_path.exists() else None
    union_metric = next(iter(union["comparisons"].values()), None) if union else None
    selection = select_shadow(confirmed["comparisons"], union=union_metric)
    if selection["recipe"] is None:
        return {
            "status": "NO_SHADOW_CANDIDATE",
            "selection": selection,
            "formal_display_eligibility": False,
        }
    selected = _selected(store, reg)
    groups = selected if selection["kind"] == "union" else [selection["recipe"]]
    recipe = "union-" + "-".join(selected) if selection["kind"] == "union" else groups[0]
    audit = _read_json(definition["compatibility_audit"])
    baseline_sha = dataset["baseline_feature_contract_sha"]
    builder_sha = sha256_bytes(
        (owner / "training/src/horseracing_training/market_ev.py").read_bytes()
    )
    if (
        audit.get("verified") is not True
        or audit.get("baseline_feature_contract_sha") != baseline_sha
        or audit.get("market_ev_source_sha") != builder_sha
        or audit.get("columns") != list(BASELINE_FEATURES)
    ):
        raise ContractError("INCOMPATIBLE_BASE_FEATURES")
    from .records import require_sha

    require_sha(audit.get("same_input_parity_evidence_sha"))
    years = sorted({dt.date.fromisoformat(day).year for day in definition["horizon_dates"]})
    if set(years) - set(reg["years"]):
        raise ContractError("NO_MODEL: horizon requires unregistered year")
    dirs, hashes = {"B179": {}, recipe: {}}, {}
    stage = "union" if selection["kind"] == "union" else "confirm"
    jobs = plan_jobs(stage, years, reg["ready_groups"], selected=selected)
    if stage == "union":
        jobs += [
            j
            for j in plan_jobs("confirm", years, reg["ready_groups"], selected=selected)
            if j.recipe == "B179"
        ]
    for job in jobs:
        if job.recipe not in dirs:
            continue
        _, directory = _job_predictions(store, reg, job)
        model = load_model(directory, year=job.year)
        if model.manifest.get("baseline_feature_contract_sha") != baseline_sha:
            raise ContractError("model baseline contract differs")
        dirs[job.recipe].setdefault(str(job.year), []).append(str(directory))
        for name in ("manifest.json", "model.txt"):
            path = directory / name
            hashes[str(path)] = sha256_bytes(path.read_bytes())
    v5_dir = Path(definition["v5_dir"])
    if not v5_dir.is_absolute():
        raise ContractError("absolute V5 directory required")
    if any(not (v5_dir / f"ensemble_{year}.json").is_file() for year in years):
        raise ContractError("NO_MODEL")
    # Pin the existing manifests and every member/metadata file. The loader validates
    # individual V5 hashes again; registration never creates or retrains a V5 fit.
    for path in sorted(v5_dir.rglob("*")):
        if path.is_file() and path.suffix in {".json", ".txt"}:
            hashes[str(path)] = sha256_bytes(path.read_bytes())
    if not hashes or any(len(dirs[arm].get(str(y), [])) != 15 for arm in dirs for y in years):
        raise ContractError("full exact-year fifteen-seed models required")
    candidate = {
        **definition,
        "candidate_id": reg["batch_id"],
        "registration_sha": reg["registration_sha"],
        "recipe": recipe,
        "groups": groups,
        "exploratory": selection["kind"] == "union",
        "baseline_feature_contract_sha": baseline_sha,
        "compatibility_audit_sha": sha256_bytes(
            Path(definition["compatibility_audit"]).read_bytes()
        ),
        "schema_sha": identity_sha(
            {
                "base_schema": SCHEMA_SHA,
                "groups": tuple(groups),
                "feature_order": tuple(c for g in groups for c in GROUP_FEATURES[g]),
            }
        ),
        "b179_model_dirs": dirs["B179"],
        "candidate_model_dirs": dirs[recipe],
        "model_hashes": hashes,
        "baseline_version": "mev-ens15-jrdb-v5",
        "selection_reports_sha": {
            "confirm": identity_sha(confirmed),
            "union": identity_sha(union) if union else None,
        },
        "code_hashes": reg["code_hashes"],
        "runtime": reg["runtime"],
        "builder_sha": _builder_sha(),
        "formal_display_eligibility": False,
    }
    frozen = register_horizon(candidate, definition["horizon_dates"], registered_at=clock())
    _compatibility_contract(frozen, owner)
    _validate_candidate_models(frozen)
    store.write_json(canonical_path, frozen)
    return frozen


def _load_candidate(path):
    candidate = _read_json(path)
    if candidate.get("candidate_sha") != identity_sha(
        {k: v for k, v in candidate.items() if k != "candidate_sha"}
    ):
        raise ContractError("candidate identity changed")
    if candidate.get("formal_display_eligibility") is not False:
        raise ContractError("175 compatibility not established")
    return candidate


def _validate_candidate_models(candidate):
    if not candidate.get("model_hashes"):
        raise ContractError("candidate model hashes missing")
    for path, sha in candidate["model_hashes"].items():
        try:
            actual = sha256_bytes(Path(path).read_bytes())
        except FileNotFoundError as exc:
            raise ContractError("NO_MODEL") from exc
        if not Path(path).is_absolute() or actual != sha:
            raise ContractError("MODEL_BYTES_CHANGED")


def _validate_candidate_code(candidate, owner):
    if (
        candidate.get("code_hashes") != _code_hashes(owner)
        or candidate.get("runtime") != _runtime()
    ):
        raise ContractError("CANDIDATE_CODE_OR_RUNTIME_CHANGED")


def _compatibility_contract(candidate, owner):
    from .model import BASELINE_FEATURES
    from .records import require_sha

    path = Path(candidate["compatibility_audit"])
    if sha256_bytes(path.read_bytes()) != candidate["compatibility_audit_sha"]:
        raise ContractError("compatibility audit changed")
    audit = _read_json(path)
    source = owner / "training/src/horseracing_training"
    if (
        audit.get("verified") is not True
        or audit.get("baseline_feature_contract_sha") != candidate["baseline_feature_contract_sha"]
        or audit.get("columns") != list(BASELINE_FEATURES)
        or audit.get("market_ev_source_sha") != sha256_bytes((source / "market_ev.py").read_bytes())
        or audit.get("dataset_source_sha")
        != sha256_bytes((source / "jrdb_feature_cycle179/datasets.py").read_bytes())
        or audit.get("input_stage") != "174_morning_77_before_market_replacement"
        or audit.get("missing_rule") != "unknown_is_na"
    ):
        raise ContractError("INCOMPATIBLE_BASE_FEATURES")
    evidence_path = Path(audit["same_input_parity_evidence_path"])
    require_sha(audit["same_input_parity_evidence_sha"])
    if sha256_bytes(evidence_path.read_bytes()) != audit["same_input_parity_evidence_sha"]:
        raise ContractError("baseline parity evidence changed")
    evidence = _read_json(evidence_path)
    for name in ("input_sha", "production_rows_sha", "research_rows_sha"):
        require_sha(evidence.get(name))
    diff = evidence.get("numeric_max_abs_diff")
    if (
        type(evidence.get("rows")) is not int
        or evidence["rows"] <= 0
        or evidence.get("category_equal") is not True
        or evidence.get("missing_mask_equal") is not True
        or evidence["production_rows_sha"] != evidence["research_rows_sha"]
        or type(diff) not in (int, float)
        or not 0 <= diff <= 1e-12
    ):
        raise ContractError("INCOMPATIBLE_BASE_FEATURES")
    return audit["baseline_feature_contract_sha"]


def _selected(store, reg):
    from .runner import select_screen

    report = _load_stage_report(store, reg, "screen")
    if select_screen(report["comparisons"]) != report["selection"]:
        raise ContractError("SCREEN_SELECTION_CHANGED")
    return report["selection"]["selected"]


def _load_stage_report(store, reg, stage):
    from .registration import ExperimentLedger
    from .runner import select_screen, select_shadow

    report = store.read_json(f"{_batch(reg)}/reports/{stage}.json")
    if report.get("stage") != stage or report.get("status") != "COMPLETE":
        raise ContractError("INCOMPLETE_STAGE_REPORT")
    hashes = [
        e["payload"].get("report_sha")
        for e in ExperimentLedger(store, _batch(reg)).events()
        if e["reason"] == f"{stage.upper()}_SCORED"
    ]
    if not hashes or any(value != identity_sha(report) for value in hashes):
        raise ContractError("STAGE_REPORT_CHANGED")
    if stage == "screen":
        expected = select_screen(report["comparisons"])
        if report.get("selection") != expected:
            raise ContractError("SCREEN_SELECTION_CHANGED")
    elif stage == "confirm":
        if report.get("shadow_selection") != select_shadow(report["comparisons"]):
            raise ContractError("SHADOW_SELECTION_CHANGED")
    elif stage == "union":
        confirmed = _load_stage_report(store, reg, "confirm")
        union = next(iter(report["comparisons"].values()), None)
        if report.get("shadow_selection") != select_shadow(confirmed["comparisons"], union=union):
            raise ContractError("SHADOW_SELECTION_CHANGED")
    return report


def _run(args, store, owner, clock):
    from .registration import ExperimentLedger
    from .runner import run_stage

    reg, manifest, rows, labels = _registered_data(args, store, owner)
    selected = _selected(store, reg) if args.stage != "screen" else []
    if args.stage != "screen" and not selected:
        return {"status": "SCREEN_STOP", "reason": "NO_PASSING_GROUPS"}
    if args.stage == "union" and len(selected) != 2:
        return {"status": "SCREEN_STOP", "reason": "UNION_REQUIRES_TWO_GROUPS"}
    if args.stage == "union":
        confirmation = _load_stage_report(store, reg, "confirm")
        if confirmation.get("status") != "COMPLETE":
            raise ContractError("confirm must be scored before union")
    lifecycle = ExperimentLedger(store, _batch(reg))
    if lifecycle.state is None:
        lifecycle.append("REGISTERED", "FROZEN", {"registration_sha": reg["registration_sha"]})
    if lifecycle.state == "FAILED" and not args.resume:
        raise ContractError("failed batch requires explicit resume")
    lifecycle.append("RUNNING", "RESUME" if lifecycle.state == "FAILED" else args.stage)
    result = run_stage(
        reg,
        rows,
        labels,
        stage=args.stage,
        output=store.path(f"{_batch(reg)}/fits"),
        selected=selected,
    )
    if result["status"] == "FAILED":
        lifecycle.append("FAILED", result.get("reason", "FIT_FAILED"))
    return {"stage": args.stage, **result}


def _job_predictions(store, reg, job):
    prefix = store.path(f"{_batch(reg)}/fits")
    fit_store = ArtifactStore(prefix)
    receipt = fit_store.read_json(f"completed/{job.key}.json")
    if receipt.get("job_identity") != identity_sha(
        {
            "job": {
                "recipe": job.recipe,
                "year": job.year,
                "seed": job.seed,
                "groups": list(job.groups),
            },
            "outer": reg,
        }
    ):
        raise ContractError("fit completion identity changed")
    for artifact in receipt["artifacts"]:
        fit_store.read_bytes(artifact["path"], expected_sha=artifact["sha256"])
    manifests = [
        a["path"] for a in receipt["artifacts"] if a["path"].endswith("/fit/manifest.json")
    ]
    if len(manifests) != 1:
        raise ContractError("one successful model manifest required")
    directory = fit_store.path(manifests[0]).parent
    pred = ArtifactStore(directory).read_parquet("predictions.parquet")
    pred["seed"] = job.seed
    return pred, directory


def _score(args, store, owner, clock):
    import pandas as pd

    from .ledger import make_ledger, paired_economic_report
    from .metrics import ensemble_predictions, evaluate_predictions, paired_metrics
    from .runner import plan_jobs, select_screen, select_shadow

    reg, manifest, rows, labels = _registered_data(args, store, owner)
    selected = _selected(store, reg) if args.stage != "screen" else []
    jobs = plan_jobs(args.stage, reg["years"], reg["ready_groups"], selected=selected)
    if args.stage == "union":
        jobs += [
            job
            for job in plan_jobs("confirm", reg["years"], reg["ready_groups"], selected=selected)
            if job.recipe == "B179"
        ]
    grouped = {}
    missing = []
    for job in jobs:
        try:
            pred, _ = _job_predictions(store, reg, job)
        except FileNotFoundError:
            missing.append(job.key)
            continue
        grouped.setdefault(job.recipe, []).append(pred)
    if missing:
        return {
            "status": "PARTIAL",
            "reason": "INCOMPLETE_FITS",
            "missing_jobs": missing,
            "formal_display_eligibility": False,
        }
    seeds = [1, 2, 3] if args.stage == "screen" else list(range(1, 16))
    label_columns = [c for c in labels if c not in {"horse_number", "race_date", "year"}]
    ensembles, seed_frames = {}, {}
    for recipe, parts in grouped.items():
        seed_frames[recipe] = pd.concat(parts, ignore_index=True).merge(
            labels[label_columns], on=["race_id", "horse_id"], validate="many_to_one"
        )
        ensembles[recipe] = ensemble_predictions(seed_frames[recipe], seeds)
    context_columns = [
        c
        for c in (
            "race_id",
            "horse_id",
            "is_debut",
            "days_since_last",
            "track_type",
            "odds",
            "odds_rank",
            "popularity",
            "post_time",
        )
        if c in rows
    ]
    context = rows[context_columns]
    for recipe, frame in ensembles.items():
        ensembles[recipe] = frame.merge(
            context[[c for c in context if c not in frame or c in {"race_id", "horse_id"}]],
            on=["race_id", "horse_id"],
            validate="one_to_one",
        )
    control = ensembles["B179"]
    comparisons = {}
    for recipe, frame in ensembles.items():
        if recipe == "B179":
            continue
        comparison = paired_metrics(frame, control, bootstrap=args.stage != "union")
        if args.stage == "screen":
            comparison["seed_delta_nll"] = [
                evaluate_predictions(seed_frames[recipe].query("seed == @s"))["winner_nll"]
                - evaluate_predictions(seed_frames["B179"].query("seed == @s"))["winner_nll"]
                for s in seeds
            ]
        if args.stage == "union":
            comparison.update(
                support=False, interpretation="EXPLORATORY_ONLY", family_size=None, confidence=None
            )
        comparison["economic_proxy"] = paired_economic_report(
            make_ledger(frame, settlement="closing_proxy"),
            make_ledger(control, settlement="closing_proxy"),
        )
        comparison["economic_official"] = paired_economic_report(
            make_ledger(frame, settlement="official"), make_ledger(control, settlement="official")
        )
        comparison["evidence"] = (
            "HISTORICAL_PROXY_SUPPORT"
            if reg["mode"] == "historical_revised" and comparison["support"]
            else "NO_SUPPORT"
            if not comparison["support"]
            else "POINT_IN_TIME_SUPPORT"
        )
        comparisons[recipe] = comparison
    report = {
        "status": "COMPLETE",
        "stage": args.stage,
        "comparisons": comparisons,
        "control": evaluate_predictions(control),
        "formal_display_eligibility": False,
    }
    reference = _practical_v5(reg, rows, control, owner)
    report["practical_v5"] = reference["audit"]
    if reference.get("frame") is not None:
        v5 = reference["frame"]
        report["b179_minus_v5"] = paired_metrics(control, v5)
        for recipe, frame in ensembles.items():
            if recipe != "B179":
                comparisons[recipe]["candidate_minus_v5"] = paired_metrics(
                    frame, v5, bootstrap=False
                )
    if args.stage == "screen":
        report["selection"] = select_screen(comparisons)
    elif args.stage == "confirm":
        report["shadow_selection"] = select_shadow(comparisons)
    else:
        report["interpretation"] = "EXPLORATORY_ONLY"
        confirmed = _load_stage_report(store, reg, "confirm")
        union = next(iter(comparisons.values()), None)
        report["shadow_selection"] = select_shadow(confirmed["comparisons"], union=union)
    store.write_json(f"{_batch(reg)}/reports/{args.stage}.json", report)
    from .registration import ExperimentLedger

    lifecycle = ExperimentLedger(store, _batch(reg))
    target_state = report["selection"]["status"] if args.stage == "screen" else "CONFIRM"
    if lifecycle.state == "RUNNING":
        lifecycle.append(
            target_state, f"{args.stage.upper()}_SCORED", {"report_sha": identity_sha(report)}
        )
    return report


def _practical_v5(reg, rows, control, owner):
    import pandas as pd

    from .model import verify_v5

    spec = reg.get("metadata", {}).get("v5_reference")
    if not spec:
        return {
            "audit": {
                "status": "NOT_PROVIDED",
                "reason": "SAVED_V5_REFERENCE_REQUIRED",
                "new_fits": 0,
            }
        }
    for key in ("predictions", "base_rows"):
        path = Path(spec[key + "_path"])
        if not path.is_absolute() or sha256_bytes(path.read_bytes()) != spec[key + "_sha"]:
            raise ContractError("saved V5 source changed")
    if not spec.get("model_hashes"):
        raise ContractError("saved V5 model hashes required")
    _validate_candidate_models(spec)
    saved, source = [pd.read_parquet(spec[k + "_path"]) for k in ("predictions", "base_rows")]
    column = next((c for c in ("p_raw", "p_ens", "win_prob") if c in saved), None)
    if column is None:
        raise ContractError("saved V5 probabilities missing")
    keys = ["race_id", "horse_id"]
    wanted = control[keys]
    pred = wanted.merge(saved[keys + [column]], on=keys, how="left", validate="one_to_one")
    original = wanted.merge(source, on=keys, how="left", validate="one_to_one")
    if pred[column].isna().any() or original.race_date.isna().any():
        return {
            "audit": {
                "status": "INCOMPARABLE",
                "reason": "V5_REFERENCE_FIELD_MISSING",
                "new_fits": 0,
            }
        }
    audits = []
    years = pd.to_datetime(original.race_date).dt.year
    for year in reg["years"]:
        idx = years.eq(year)
        audits.append(
            verify_v5(
                original[idx].reset_index(drop=True),
                pred[idx].reset_index(drop=True),
                ensemble_dir=spec["ensemble_dir"],
                year=year,
            )
        )
    if not all(a["reproducible"] for a in audits):
        return {"audit": {"status": "REFUSED_REPLAY", "years": audits, "new_fits": 0}}
    frame = control.drop(columns=["p_raw", "p_normalized"], errors="ignore").copy()
    frame["p_raw"] = pred[column].to_numpy()
    return {"audit": {"status": "COMPLETE", "years": audits, "new_fits": 0}, "frame": frame}


def _verify(args, store, owner, clock):
    from .model import load_model

    reg, manifest, rows, labels = _registered_data(args, store, owner)
    completed = store.path(f"{_batch(reg)}/fits/completed")
    checked = 0
    for path in sorted(completed.rglob("*.json")):
        receipt = store.read_json(path)
        fit_root = ArtifactStore(store.path(f"{_batch(reg)}/fits"))
        for artifact in receipt["artifacts"]:
            fit_root.read_bytes(artifact["path"], expected_sha=artifact["sha256"])
        model_ref = next(
            a["path"] for a in receipt["artifacts"] if a["path"].endswith("/fit/manifest.json")
        )
        directory = fit_root.path(model_ref).parent
        model_manifest = ArtifactStore(directory).read_json("manifest.json")
        loaded = load_model(directory, year=model_manifest["year"])
        target = rows[rows.year == model_manifest["year"]].copy()
        good = labels.loc[labels.complete_results, ["race_id", "horse_id"]]
        target = target.merge(good, on=["race_id", "horse_id"], validate="one_to_one", sort=False)
        actual = loaded.predict(target)
        saved = ArtifactStore(directory).read_parquet("predictions.parquet")
        if (
            len(saved) != len(actual)
            or not target[["race_id", "horse_id"]]
            .reset_index(drop=True)
            .equals(saved[["race_id", "horse_id"]].reset_index(drop=True))
            or not __import__("numpy").allclose(actual, saved.p_raw, rtol=0, atol=1e-12)
        ):
            raise ContractError("saved model roundtrip differs")
        checked += 1
    return {
        "status": "COMPLETE" if checked else "PARTIAL",
        "verified_models": checked,
        "registration_sha": reg["registration_sha"],
        "formal_display_eligibility": False,
    }


def _freeze_morning(args, store, owner, clock):
    from dataclasses import replace

    from .features import make_morning_freeze, save_morning_freeze

    started = clock()
    candidate = _load_candidate(args.candidate)
    _validate_candidate_code(candidate, owner)
    base = _frame(candidate["morning_base_rows"].replace("{date}", args.date), store)
    from .binding import bind_observations

    observations_path = candidate["observations_path"].replace("{date}", args.date)
    manifest = _read_json(observations_path)
    obs = _frame(observations_path, store)
    kyi = _frame(store.path(manifest["kyi_path"]), store)
    obs = bind_observations(base, obs, kyi).observations
    freeze = make_morning_freeze(
        base,
        obs,
        day=args.date,
        groups=candidate["groups"],
        started_at=started,
        completed_at=clock(),
    )
    freeze = replace(freeze, completed_at=clock())
    path = save_morning_freeze(freeze, store)
    return {
        "status": "COMPLETE" if freeze.eligible else "PARTIAL",
        "morning_freeze": path,
        "schema_sha": freeze.schema_sha,
        "audit": freeze.audit,
    }


def _load_freeze_reference(store, path):
    from .features import load_morning_freeze

    manifest = store.read_json(path)
    return load_morning_freeze(store, manifest.get("morning_freeze", path))


def _shadow_watch(args, store, owner, clock):
    import numpy as np
    from horseracing_live import jrdb_feature_shadow179 as shadow
    from horseracing_live.near_post import load_day_features

    from horseracing_training.market_ev import EnsembleMarketEvModel

    from .model import load_model

    candidate = _load_candidate(args.candidate)
    _validate_candidate_code(candidate, owner)
    baseline_contract = _compatibility_contract(candidate, owner)
    try:
        freeze = _load_freeze_reference(store, args.morning_freeze)
    except FileNotFoundError:
        freeze = None
    year = dt.date.fromisoformat(args.date).year
    model_error = None
    try:
        _validate_candidate_models(candidate)
        v5 = EnsembleMarketEvModel.load(candidate["v5_dir"], "mev-ens15-jrdb-v5")
        manifest = Path(candidate["v5_dir"]) / f"ensemble_{year}.json"
        members, v5_manifest_sha = v5.load_members(manifest)
        b179 = [load_model(p, year=year) for p in candidate["b179_model_dirs"][str(year)]]
        models = [load_model(p, year=year) for p in candidate["candidate_model_dirs"][str(year)]]
        if len(b179) != 15 or len(models) != 15:
            raise ContractError("NO_MODEL")
    except FileNotFoundError:
        model_error = "NO_MODEL"
    except ContractError as exc:
        if str(exc) != "NO_MODEL":
            raise
        model_error = "NO_MODEL"

    def evaluate(quote):
        morning = load_day_features(dt.date.fromisoformat(args.date), quote["features_sha256"])
        reason = "NO_MORNING_INPUT" if morning is None else model_error
        if reason is None and quote.get("ensemble_manifest_sha256") != v5_manifest_sha:
            reason = "REFUSED_REPLAY"
        if reason:
            return {
                "candidate_id": candidate["candidate_id"],
                "race_id": quote["race_id"],
                "decision_quote_id": quote["decision_quote_id"],
                "eligible": False,
                "reason": reason,
                "status": "REFUSED",
                "formal_display_eligibility": False,
            }
        return shadow.evaluate_shadow_quote(
            quote=quote,
            base_rows=morning.frame,
            addition=freeze,
            candidate=candidate,
            baseline_feature_contract_sha=baseline_contract,
            predict_v5=lambda rows: np.mean(
                np.vstack([b.predict(v5.design_matrix(rows), num_threads=1) for b in members]),
                axis=0,
            ),
            predict_b179=lambda rows: np.mean(np.vstack([m.predict(rows) for m in b179]), axis=0),
            predict_candidate=lambda rows: np.mean(
                np.vstack([m.predict(rows) for m in models]), axis=0
            ),
            clock=clock,
        )

    return shadow.shadow_watch(
        engine=_engine(args.database_url_env),
        day=args.date,
        candidate=candidate,
        store=store,
        evaluate=evaluate,
        clock=clock,
    )


def _settle(args, store, owner, clock):
    from .shadow_io import settle_command

    return settle_command(args, store=store, clock=clock)


def _handoff(args, store, owner, clock):
    from horseracing_live.jrdb_feature_shadow179 import handoff_payload

    candidate = _load_candidate(args.candidate)
    paths = store.path(f"shadow/{candidate['candidate_id']}")
    records = [store.read_json(p) for p in paths.glob("*/*.json")]
    settlement = (
        _read_json(args.settlement)
        if args.settlement
        else {"status": "INSUFFICIENT", "reason": "EXPLICIT_SETTLEMENT_REQUIRED"}
    )
    if args.settlement:
        expected = f"settlements/{candidate['candidate_id']}/"
        if not settlement.get("ledger_prefix", "").startswith(expected):
            raise ContractError("settlement belongs to another candidate")
    return handoff_payload(candidate, records, settlement=settlement, now=clock())


def main(argv=None, *, owner_root=None, clock=None):
    args = parser().parse_args(argv)
    from horseracing_db.source_guard180 import cli_gate

    refused = cli_gate('training179', args, argv=argv)
    if refused is not None:
        return refused
    from sqlalchemy.exc import SQLAlchemyError

    clock = clock or (lambda: dt.datetime.now(dt.UTC))
    try:
        owner = Path(owner_root).resolve() if owner_root is not None else canonical_owner_root()
        root = (
            Path(args.artifact_root)
            if args.artifact_root
            else owner / "artifacts/jrdb-feature-cycle179"
        )
        if args.dry_run:
            if args.command == "capture":
                result = _capture(args, None, owner, clock)
            else:
                result = {
                    "status": "DRY_RUN",
                    "command": args.command,
                    "requests_sent": 0,
                    "writes": 0,
                }
            if args.out:
                ArtifactStore(root, owner_root=owner).write_json(args.out, result)
        else:
            store = ArtifactStore(root, owner_root=owner)
            result = globals()["_" + args.command.replace("-", "_")](args, store, owner, clock)
            if args.out:
                store.write_json(args.out, result)
        print(json.dumps(json.loads(canonical_json(result)), ensure_ascii=False, sort_keys=True))
        return (
            1
            if result.get("status")
            in {
                "PARTIAL",
                "DATA_NOT_READY",
                "INCOMPARABLE",
                "PENDING_HORIZON",
                "INSUFFICIENT",
                "BUDGET_EXHAUSTED",
                "FAILED",
            }
            else 0
        )
    except (ContractError, ValueError, OSError, KeyError, RuntimeError, SQLAlchemyError) as exc:
        # No exception text: database/provider errors may contain credentials or raw values.
        import re

        reason = (
            str(exc)
            if isinstance(exc, ContractError) and re.fullmatch(r"[A-Z][A-Z0-9_]{1,63}", str(exc))
            else type(exc).__name__
        )
        print(json.dumps({"status": "REFUSED", "reason": reason, "command": args.command}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
