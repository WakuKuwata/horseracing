"""Register available prior history and generate one previous-day forecast."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import uuid
from pathlib import Path

import pandas as pd
from horseracing_db.models import Horse, Race, RaceHorse
from horseracing_eval.eve_forecast import (
    JST,
    RACE_ID,
    SCHEMA,
    preview_path,
    validate_preview,
)
from sqlalchemy import select

from scripts.jrdb_10am_purchase_live import collector_session
from scripts.jrdb_morning184 import common as automation
from scripts.jrdb_morning184 import history

from . import manual, service
from .eve_odds import collect_eve_odds
from .eve_prediction import compute_eve_forecast
from .official import OfficialNotReady, _field


def _check_eve(day, clock):
    now = clock()
    service.require(
        now.utcoffset() is not None
        and day == now.astimezone(JST).date() + dt.timedelta(days=1),
        "EVE_DATE_REQUIRED",
    )
    return now


def _ensure_history(settings, day, policy_sha, clock):
    config_path = Path(settings["model_config_path"])
    policy_path = Path(settings["policy_path"])
    artifact_root = Path(settings["artifact_root"])
    with automation.lock(artifact_root / day.isoformat() / "history.lock"):
        before = config_path.read_bytes()
        owner, _, _, _, config, manifest, calendar, required, missing = (
            history._context(settings, day)
        )
        history.require(
            json.loads(before) == config, "HISTORY_CONFIG_CONCURRENTLY_CHANGED"
        )
        if not missing:
            return
        now = _check_eve(day, clock)
        entries = [history._entry(settings, config, prior) for prior in missing]
        history.require(
            all(
                dt.datetime.fromisoformat(row["post_time"]) < now
                for entry, _ in entries
                for row in entry["native_rows"]
            ),
            "EVE_PRIOR_RACES_IN_PROGRESS",
        )
        pages = history._pages(owner, missing)
        venues = {
            (d, v) for d in missing for v in calendar["venues_by_day"][d.isoformat()]
        }
        history.require(
            history._page_venues(pages) == venues, "EVE_PRIOR_RESULTS_UNAVAILABLE"
        )
        raw = pd.read_parquet(config["history_raw_path"])
        history.require(
            history.native_frame_sha(raw) == manifest["raw_rows_sha"],
            "HISTORY_BASE_SEMANTIC_SHA_CHANGED",
        )
        result = history.rolling.extend_rolling_history(
            raw,
            [bundle for _, bundle in entries],
            pages,
            required_days=missing,
            through=missing[-1],
            calendar=calendar,
            base_through=config["history_watermark"]["through"],
            build_features=False,
        )
        history.require(
            history.native_frame_sha(result.raw_rows.iloc[: len(raw)])
            == manifest["raw_rows_sha"],
            "HISTORY_ORIGINAL_ROWS_CHANGED",
        )
        watermark = history.merge_watermark(
            config["history_watermark"], result.audit, required
        )
        watermark.update(
            base_receipt_file_sha=config["history_manifest_file_sha"],
            calendar_receipt_file_sha=config["official_calendar_file_sha"],
        )
        store = history.ArtifactStore(
            artifact_root / day.isoformat() / "history" / uuid.uuid4().hex
        )
        changes = history._publish_history(
            store, result, watermark, config, result.audit
        )
        _check_eve(day, clock)
        history.require(
            manual.strict_policy(policy_path)[1] == policy_sha,
            "EVE_SOURCE_POLICY_CHANGED",
        )
        history._register(config_path, before, changes, day, policy_path)


def _names(profile, day, race_id, field):
    with service.bound_session(profile, read_only=True) as session:
        race = session.get(Race, race_id)
        service.require(
            race is not None and race.race_date == day, "EVE_RACE_ID_INVALID"
        )
        rows = session.execute(
            select(RaceHorse.horse_number, RaceHorse.horse_id, Horse.horse_name)
            .join(Horse, RaceHorse.horse_id == Horse.horse_id)
            .where(RaceHorse.race_id == race_id)
        ).all()
    service.require(
        len(rows) == len(field)
        and {row[0]: row[1] for row in rows}
        == {n: row["horse_id"] for n, row in field.items()}
        and all(isinstance(row[2], str) and row[2].strip() for row in rows),
        "EVE_ENTRY_FIELD_INVALID",
    )
    return {hid: name for _, hid, name in rows}


def run_forecast(
    day,
    race_id,
    *,
    database_profile,
    policy_path,
    model_config,
    output,
    clock=lambda: dt.datetime.now(dt.UTC),
):
    _check_eve(day, clock)
    service.require(RACE_ID.fullmatch(race_id), "EVE_RACE_ID_INVALID")
    policy, policy_sha = manual.strict_policy(policy_path)
    service.require(
        not policy["collection_paused"]
        and day.isoformat() in policy["capture_only_dates"],
        "EVE_SOURCE_DAY_UNAVAILABLE",
    )
    target = preview_path(manual.ROOT, day, race_id)
    settings = {
        "owner_root": str(manual.ROOT),
        "artifact_root": str(target.parents[1]),
        "policy_path": str(policy_path),
        "policy_file_sha": policy_sha,
        "database_profile": str(database_profile),
        "model_config_path": str(model_config),
    }

    def before_send():
        _check_eve(day, clock)
        service.require(
            manual.strict_policy(policy_path)[1] == policy_sha,
            "EVE_SOURCE_POLICY_CHANGED",
        )

    with automation.lock(target.with_suffix(".lock")):
        config = service._read(model_config)
        if day.isoformat() not in config.get("entry_receipts", {}):
            service.prepare_day_entries(
                service.RuntimeBackend(clock=clock),
                {},
                day=day,
                policy=policy,
                policy_path=policy_path,
                policy_sha=policy_sha,
                database_profile=database_profile,
                model_config=model_config,
                output=output / "entry-preparation",
                clock=clock,
            )
        _ensure_history(settings, day, policy_sha, clock)
        runtime = service.load_runtime(
            model_config, day=day, policy=policy, clock=clock
        )
        entry, entry_sha = runtime["entry"], runtime["entry_sha"]
        field = _field(entry, entry_sha, day, [race_id])[race_id]
        service.require(
            all(row["track_type"] not in {"障", "障害"} for row in field.values()),
            "EVE_OBSTACLE_UNSUPPORTED",
        )
        names = _names(manual.read_profile(database_profile), day, race_id, field)
        before_send()
        with collector_session(settings, clock, before_send=before_send) as collector:
            try:
                quote = collect_eve_odds(
                    collector,
                    entry_receipt=entry,
                    expected_entry_receipt_sha=entry_sha,
                    day=day,
                    race_id=race_id,
                )
            except OfficialNotReady as error:
                if str(error) != "OFFICIAL_EVE_QUOTE_NOT_PUBLISHED":
                    raise
                quote = None
        computed = compute_eve_forecast(
            runtime, quote, race_id=race_id, day=day, clock=clock
        )
        for row in computed["horses"]:
            row["horse_name"] = names[row["horse_id"]]
        data = automation.seal(
            {
                **computed,
                "schema_version": SCHEMA,
                "race_id": race_id,
                "race_date": day.isoformat(),
                "odds_official_at": quote.get("official_at") if quote else None,
                "odds_display_time": quote.get("official_time_label")
                if quote
                else None,
                "odds_source_url": quote.get("source_url") if quote else None,
                "odds_source_body_sha": quote.get("body_sha256") if quote else None,
                "preview_code_shas": {
                    name: manual.file_sha(Path(__file__).with_name(name))
                    for name in ("eve_service.py", "eve_odds.py", "eve_prediction.py")
                },
            },
            "forecast_sha",
        )
        before_send()
        service.require(
            manual.file_sha(model_config) == runtime["config_file_sha"],
            "EVE_ACTIVATION_CHANGED",
        )
        validate_preview(data, day, race_id, now=clock())
        automation.write(target, data)
    return {
        "status": "ready",
        "forecast_sha": data["forecast_sha"],
        "horse_count": len(data["horses"]),
        "market_used": data["market_used"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--race-id", required=True)
    parser.add_argument("--date", type=dt.date.fromisoformat, required=True)
    for arg in ("database-profile", "policy", "model-config", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        manual.require(
            args.out.is_absolute()
            and args.out.is_relative_to(manual.ROOT / "artifacts")
            and not any(p.is_symlink() for p in (args.out, *args.out.parents)),
            "EVE_OUTPUT_PATH_INVALID",
        )
        with service.runtime_deadline(send=True, day_scope=False):
            result = run_forecast(
                args.date,
                args.race_id,
                database_profile=args.database_profile,
                policy_path=args.policy,
                model_config=args.model_config,
                output=args.out,
            )
    except Exception as error:  # noqa: BLE001 — process boundary returns a scrubbed reason.
        reason = automation.safe_reason(error)
        result = {"status": "unavailable", "reason": reason}
    result.update(race_id=args.race_id, race_date=args.date.isoformat())
    manual.publish(args.out, "result.json", result)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
