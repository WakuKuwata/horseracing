"""Official-calendar morning capture and native pre/post-race events."""

from __future__ import annotations

import argparse
import datetime as dt
import re
from pathlib import Path

from . import common as C

JST = dt.timezone(dt.timedelta(hours=9))


def require(value, reason):
    C.require(value, reason)


def _now(clock):
    value = clock()
    require(
        isinstance(value, dt.datetime)
        and value.tzinfo is not None
        and value.utcoffset() is not None,
        "AUTOMATION_AWARE_CLOCK_REQUIRED",
    )
    return value.astimezone(JST)


def _time(day, text):
    return dt.datetime.combine(day, dt.time.fromisoformat(text), JST)


def registered_races(config, day):
    metadata = config.get("entry_receipts", {}).get(day.isoformat())
    if metadata is None:
        return {}
    require(C.file_sha(metadata["path"]) == metadata["file_sha"], "AUTOMATION_ENTRY_BYTES_CHANGED")
    entry = C.read(metadata["path"])
    require(
        C.digest(entry) == metadata["semantic_sha"]
        and entry.get("status") == "COMMITTED"
        and entry.get("decode_profile") == "jrdb_canonical"
        and entry.get("day") == day.isoformat()
        and entry.get("legacy_mapping_dependency") is False,
        "AUTOMATION_ENTRY_NOT_VERIFIED",
    )
    result = {}
    for row in entry.get("native_rows", []):
        rid = row["race_id"]
        require(
            isinstance(rid, str) and re.fullmatch(r"[0-9]{12}", rid), "AUTOMATION_RACE_ID_INVALID"
        )
        post = dt.datetime.fromisoformat(row["post_time"])
        require(
            post.tzinfo is not None and post.astimezone(JST).date() == day,
            "AUTOMATION_POST_TIME_INVALID",
        )
        require(rid not in result or result[rid] == post, "AUTOMATION_POST_TIME_CONFLICT")
        result[rid] = post
    require(len(result) == entry.get("races"), "AUTOMATION_ENTRY_RACE_SCOPE_CHANGED")
    return result


def _shadow_scope(settings, config, day, races):
    """Pin the registered field's race list before results arrive."""
    ref = settings.get("clr_shadow199")
    if not ref or not races or not dt.date(2026, 11, 21) <= day <= dt.date(2026, 12, 31):
        return None
    path = C.ROOT / "artifacts/jrdb-clr-shadow199" / day.isoformat() / "scope.json"
    try:
        require(C.file_sha(ref["config_path"]) == ref["config_file_sha"], "SHADOW199_CONFIG_CHANGED")
        entry = config["entry_receipts"][day.isoformat()]
        value = C.seal({
            "schema_version": "jrdb-clr-shadow199-scope-v1",
            "day": day.isoformat(),
            "scheduled_race_ids": sorted(races),
            "source_refs": {entry["path"]: entry["file_sha"]},
        }, "scope_sha")
        if path.exists():
            require(C.sealed(C.read(path), "scope_sha") == value, "SHADOW199_SCOPE_CHANGED")
        else:
            C.write(path, value, immutable=True)
    except Exception as error:
        return {"status": "SHADOW_SCOPE_UNAVAILABLE", "reason": C.safe_reason(error)}
    return {"status": "SCOPE_RECORDED", "path": str(path), "races": len(races)}


def _save_win_place_quote(quote, output, day, race_id, offset, clock):
    if quote is None:
        return {"status": "NO_PREPOST_OFFICIAL_QUOTE"}
    try:
        observed = dt.datetime.fromisoformat(quote["observed_at"])
        official_at = dt.datetime.fromisoformat(quote["official_at"])
        post = dt.datetime.fromisoformat(quote["scheduled_post_at"])
        require(
            quote["source"] == "jra_official"
            and quote["kind"] == "win_place_odds"
            and quote["race_id"] == race_id
            and quote["race_date"] == day.isoformat()
            and official_at <= observed < post
            and observed <= _now(clock),
            "AUTOMATION_WIN_PLACE_QUOTE_IDENTITY_DIFFERS",
        )
        active = [r["values"] for r in quote["rows"] if r["values"]["entry_status"] == "started"]
        require(bool(active), "AUTOMATION_WIN_PLACE_QUOTE_NO_ACTIVE_HORSES")
        coverage = {
            "active_horses": len(active),
            "win_quoted_horses": sum(r["win_odds"] is not None for r in active),
            "place_quoted_horses": sum(r["place_low"] is not None for r in active),
        }
        snapshot = C.seal(
            {
                **quote,
                "schema_version": "jra-official-win-place-snapshot-v1",
                "event_key": output.name,
                "nominal_offset_minutes": offset,
                "observed_seconds_to_post": (post - observed).total_seconds(),
                "coverage": coverage,
            },
            "quote_sha",
        )
        path = C.write(output / "official-win-place-odds.json", snapshot, immutable=True)
        available = _now(clock)
        from scripts.jrdb_stable_slot_publish import publish

        try:
            decision = publish(snapshot, output, day, race_id, offset, clock=clock)
        except (OSError, ValueError, TypeError, KeyError) as error:
            decision = {"status": "STABLE_SLOT_UNAVAILABLE", "reason": C.safe_reason(error)}
        return {
            "status": "CAPTURED",
            "path": str(path),
            "file_sha": C.file_sha(path),
            "quote_sha": snapshot["quote_sha"],
            "available_at": available.isoformat(),
            "coverage": coverage,
            **({"stable_slot": decision} if decision is not None else {}),
        }
    except Exception as error:
        return {"status": "ODDS_CAPTURE_UNAVAILABLE", "reason": C.safe_reason(error)}


class FiveMinuteCapture:
    """Apply the verified post boundary to every T5 quote request and hold wait."""

    def race_boundary(self, profile, runtime, day, race_id):
        self.quote_post_at = super().race_boundary(profile, runtime, day, race_id)
        return self.quote_post_at

    def collect(self, *args, **kwargs):
        from scripts.source_exclusive180.service import ServiceNotReady

        clock = self.clock
        deadline = self.quote_post_at - dt.timedelta(seconds=45)

        def before_deadline():
            observed = clock()
            if observed >= deadline:
                raise ServiceNotReady("NATIVE_PREDICTION_OUTSIDE_RACE_WINDOW")
            return observed

        # The native fetcher asks this clock in its guard before reserving a
        # shared slot, after reserving it, and while waiting through a hold.
        self.clock = before_deadline
        try:
            return super().collect(*args, **kwargs)
        finally:
            self.clock = clock


class NativeBackend:
    def morning(self, settings, day, *, clock):
        from .pipeline import run_morning

        result = run_morning(settings, day, clock=clock)
        from horseracing_eval import stable_forecast as serving

        if not ((serving.artifact_root(C.ROOT) / "release/previous-runs.json").is_file()
                or serving.obstacle_activation_path(C.ROOT).is_file()):
            return result
        from scripts.jrdb_archive200 import stable_forecast

        try:
            stable = stable_forecast.from_pipeline(settings, day, clock=clock)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            stable = {"status": "STABLE_FORECAST_UNAVAILABLE", "reason": C.safe_reason(error)}
        return {**result, "stable_forecast": stable}

    def posts(self, settings, day, races):
        """Use only current-day JRA-proven amendments to the original BAC post times."""
        from horseracing_db.models import Race, RaceFieldProvenance
        from sqlalchemy import and_, select

        from scripts.source_exclusive180.manual import read_profile
        from scripts.source_exclusive180.service import bound_session, runtime_deadline

        result = dict(races)
        if not races:
            return result
        with (
            runtime_deadline(send=True, day_scope=False),
            bound_session(read_profile(settings["database_profile"]), read_only=True) as session,
        ):
            rows = session.execute(
                select(Race.race_id, Race.post_time)
                .join(
                    RaceFieldProvenance,
                    and_(
                        RaceFieldProvenance.race_id == Race.race_id,
                        RaceFieldProvenance.field_group == "post_time",
                    ),
                )
                .where(
                    Race.race_date == day,
                    Race.race_id.in_(list(races)),
                    RaceFieldProvenance.source == "jra_official",
                )
            )
            for rid, post in rows:
                if (
                    post is not None
                    and post.tzinfo is not None
                    and post.astimezone(JST).date() == day
                ):
                    result[rid] = post
        return result

    def race(self, settings, day, race_id, *, action, event_key, clock):
        from .pipeline import run_service_native

        # The API intentionally permits compute/commit receipts only under this native root.
        output = (
            C.ROOT
            / "artifacts/source-exclusive180/service"
            / day.isoformat()
            / "automatic184"
            / event_key
        )
        shadow = settings.get("clr_shadow199")
        shadow_active = shadow is not None and dt.date(2026, 11, 21) <= day <= dt.date(2026, 12, 31)
        shadow_status = None
        runtime_backend = None
        capture = None
        capture_clr = False
        if shadow_active:
            try:
                require(C.file_sha(shadow["config_path"]) == shadow["config_file_sha"],
                        "SHADOW199_CONFIG_CHANGED")
                if action == "quote":
                    from scripts.jrdb_clr_shadow199 import capture

                    capture_clr = capture.select(day, race_id, output)
            except Exception as error:
                capture = None
                shadow_status = {"status": "SHADOW_UNAVAILABLE", "reason": C.safe_reason(error)}
        slot = re.fullmatch(rf"prediction-{re.escape(race_id)}-[a-f0-9]{{10}}-(90|60|30|15|5)", event_key)
        if action == "quote" and (slot or capture_clr):
            from scripts.source_exclusive180.service import RuntimeBackend
            from horseracing_eval import stable_slots

            offset = int(slot[1]) if slot else None
            backend_class = RuntimeBackend
            if offset == C.EARLY_PREDICTION_OFFSET:
                try:
                    from scripts import jrdb_market_floor_forward

                    if jrdb_market_floor_forward.registered_for(day):
                        backend_class = jrdb_market_floor_forward.ShadowRuntime
                except Exception as error:
                    try:
                        C.write(output / "market-floor-shadow-error.json", {
                            "race_id": race_id, "reason": C.safe_reason(error), "observed_at": clock().isoformat(),
                        })
                    except (OSError, ValueError):
                        pass
            shadow_options = {}
            if offset is not None:
                try:
                    from scripts import jrdb_expected_payout_forward as payout

                    if payout.registered_for(day):
                        backend_class = payout.PayoutRuntime if backend_class is RuntimeBackend else payout.EarlyPayoutRuntime
                        shadow_options["payout_offset"] = offset
                except Exception as error:
                    try:
                        C.write(output / "payout-shadow-error.json", {
                            "race_id": race_id, "offset_minutes": offset,
                            "reason": C.safe_reason(error), "observed_at": clock().isoformat(),
                        })
                    except (OSError, ValueError):
                        pass
            if offset == C.EARLY_PREDICTION_OFFSET:
                try:
                    from scripts import jrdb_annual15_forward as annual

                    if annual.registered_for(day):
                        runtimes = {
                            annual.floor.ShadowRuntime: annual.Annual15Runtime,
                            annual.EarlyPayoutRuntime: annual.Annual15PayoutRuntime,
                        }
                        require(backend_class in runtimes, "ANNUAL15_BASELINE_CAPTURE_UNAVAILABLE")
                        backend_class = runtimes[backend_class]
                except Exception as error:
                    try:
                        C.write(output / "annual15-shadow-error.json", {
                            "race_id": race_id, "reason": C.safe_reason(error), "observed_at": clock().isoformat(),
                        })
                    except (OSError, ValueError):
                        pass
                try:
                    from scripts import jrdb_clock_residual_forward as clock_shadow

                    backend_class = clock_shadow.clock_backend(backend_class, day)
                except Exception as error:
                    try:
                        C.write(output / "clock-residual-shadow-error.json", {
                            "race_id": race_id, "reason": C.safe_reason(error), "observed_at": clock().isoformat(),
                        })
                    except (OSError, ValueError):
                        pass
            if offset == 5:
                class FiveMinuteBackend(FiveMinuteCapture, backend_class):
                    pass

                backend_class = FiveMinuteBackend
            runtime_backend = backend_class(
                **shadow_options,
                clock=clock,
                capture_clr=capture_clr,
                require_early_sk=offset == C.EARLY_PREDICTION_OFFSET and stable_slots.active_from(C.ROOT, now=clock()) is None,
                # The dedicated decision-quote window often overlaps an in-flight T5
                # batch. Use the native client's bounded wait through that hold.
                wait_for_capture=offset == 5,
                quote_recorder=(
                    lambda quote: _save_win_place_quote(quote, output, day, race_id, offset, clock)
                ) if slot else None,
            )
        result = run_service_native(
            action, day, race_id, output, settings, clock=clock,
            **({"backend": runtime_backend} if runtime_backend is not None else {}),
        )
        safe = {
            k: result.get(k)
            for k in (
                "status",
                "reasons",
                "model_version",
                "receipt_path",
                "receipt_file_sha",
                "requests_sent",
                "business_rows_written",
            )
        }
        safe["verified_committed"] = False
        if runtime_backend is not None and runtime_backend.quote_recorder is not None:
            safe["official_win_place_snapshot"] = runtime_backend.odds_capture or {
                "status": "OFFICIAL_QUOTE_NOT_COLLECTED",
            }
        if result.get("status") == "NATIVE_REFRESH_COMMITTED":
            require(
                C.file_sha(result["receipt_path"]) == result["receipt_file_sha"],
                "AUTOMATION_PREDICTION_RECEIPT_CHANGED",
            )
            receipt = C.sealed(C.read(result["receipt_path"]), "receipt_sha")
            marker = C.sealed(
                C.read(Path(result["receipt_path"]).parent / "compute-receipt.committed.json"),
                "commit_sha",
            )
            require(
                receipt.get("race_id") == race_id
                and receipt.get("race_date") == day.isoformat()
                and receipt.get("model_version") == result["model_version"]
                and marker.get("status") == "COMMITTED"
                and marker.get("receipt_file_sha") == result["receipt_file_sha"]
                and marker.get("receipt_sha") == receipt["receipt_sha"]
                and marker.get("written") == len(receipt.get("predictions", [])) > 0,
                "AUTOMATION_NATIVE_COMMIT_NOT_VERIFIED",
            )
            from horseracing_eval.source_exclusive180 import MODEL_VERSIONS

            require(
                receipt["prediction_audit"]["head"] in MODEL_VERSIONS
                and MODEL_VERSIONS[receipt["prediction_audit"]["head"]] == result["model_version"],
                "AUTOMATION_NATIVE_MODEL_HEAD_DIFFERS",
            )
            safe.update(
                verified_committed=True,
                observed_head=receipt["prediction_audit"]["head"],
                additional_input=receipt["prediction_audit"]["additional_input"],
                horses=marker["written"],
            )
            if capture_clr:
                try:
                    shadow_status = capture.record(
                        day, race_id, output, receipt, Path(result["receipt_path"]),
                        Path(result["commit_marker_path"]), runtime_backend.committed_prediction, clock,
                    )
                except Exception as error:
                    shadow_status = {"status": "SHADOW_UNAVAILABLE", "reason": C.safe_reason(error)}
        elif capture_clr:
            shadow_status = {"status": "NO_COMMITTED_CLR_QUOTE"}
        if shadow_active and shadow_status is None and result.get("status") == "NATIVE_RESULTS_COMMITTED":
            try:
                from scripts.jrdb_clr_shadow199 import score

                shadow_status = score.settle(
                    day, race_id, output, output / "settlement-source.json",
                    Path(result["commit_marker_path"]), clock=clock,
                )
            except Exception as error:
                shadow_status = {"status": "SHADOW_SCORING_UNAVAILABLE", "reason": C.safe_reason(error)}
        if shadow_status is not None:
            safe["clr_shadow199"] = shadow_status
        return safe


def _event(root, state, key, kind, callback, clock, *, context=None):
    directory = root / "events" / key
    start_path, result_path = directory / "start.json", directory / "result.json"
    if start_path.exists():
        original = C.sealed(C.read(start_path), "start_sha")
        require(
            original.get("event_key") == key
            and original.get("kind") == kind
            and all(original.get(k) == v for k, v in (context or {}).items()),
            "AUTOMATION_EVENT_CONTEXT_CHANGED",
        )
        if result_path.exists():
            recovered = C.sealed(C.read(result_path), "event_sha")
            require(
                recovered.get("event_key") == key
                and recovered.get("kind") == kind
                and recovered.get("started_at") == original["started_at"]
                and recovered.get("start_file_sha") == C.file_sha(start_path)
                and all(recovered.get(k) == v for k, v in original.items() if k != "start_sha"),
                "AUTOMATION_EVENT_RESULT_CHANGED",
            )
            state["events"][key] = {k: v for k, v in recovered.items() if k != "event_sha"}
        else:
            state["events"][key] = {
                "status": "STARTED_REQUIRES_RECONCILIATION",
                **{k: v for k, v in original.items() if k != "start_sha"},
            }
        C.write(root / "scheduler-state.json", C.seal(state, "state_sha"))
        return state["events"][key]
    require(not result_path.exists(), "AUTOMATION_EVENT_START_MISSING")
    if key in state["events"]:
        return state["events"][key]
    started = {
        **(context or {}),
        "kind": kind,
        "event_key": key,
        "started_at": _now(clock).isoformat(),
    }
    C.write(start_path, C.seal(started, "start_sha"), immutable=True)
    # An interrupted irreversible operation is not dispatched again under the same key.
    state["events"][key] = {"status": "STARTED_REQUIRES_RECONCILIATION", **started}
    C.write(root / "scheduler-state.json", C.seal(state, "state_sha"))
    try:
        result = callback()
        require(isinstance(result, dict), "AUTOMATION_BACKEND_RESULT_INVALID")
    except Exception as error:
        result = {
            "status": "NOT_READY",
            "reason": C.safe_reason(error),
            "error_type": type(error).__name__,
        }
    result = {
        **result,
        **started,
        "completed_at": _now(clock).isoformat(),
        "start_file_sha": C.file_sha(start_path),
    }
    C.write(directory / "result.json", C.seal(result, "event_sha"), immutable=True)
    state["events"][key] = result
    C.write(root / "scheduler-state.json", C.seal(state, "state_sha"))
    return result


def _capture_terminal(result):
    """Authentication/configuration refusals are never retried by a later slot."""
    reasons = [result.get("reason", ""), *result.get("reasons", [])]
    return (
        bool(result.get("terminal_blocked"))
        or bool(result.get("terminal_refusal"))
        or result.get("retryable") is False
        or any(
            word in str(reason)
            for reason in reasons
            for word in (
                "FORBIDDEN",
                "AUTHENTICAT",
                "POLICY_CHANGED",
                "SOURCE_CHANGED",
                "THROTTLED",
                "OFFICIAL_SOURCE_REFUSED",
            )
        )
    )


def _stable_early_ready(race_id, post, now):
    from horseracing_eval import stable_slots

    day = post.astimezone(JST).date()
    try:
        active = stable_slots.active_from(C.ROOT, now=now)
        if stable_slots.enabled_for(day, post, C.EARLY_PREDICTION_OFFSET, active):
            stable_slots.read_probability(C.ROOT, day, race_id, now=now)
            return True
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return False


def due_events(settings, races, state, now):
    result = []
    for rid, post in races.items():
        # BAC posts arrive in JST, JRA-proven ones from the DB in UTC; one instant is one key.
        post = post.astimezone(JST)
        stamp = C.digest({"post": post.isoformat()})[:10]
        if now < post:
            seconds = (post - now).total_seconds()
            elapsed = [
                n
                for n in settings["prediction_offsets_minutes"]
                if seconds <= n * 60
                and (
                    n != C.EARLY_PREDICTION_OFFSET
                    or (seconds > 60 * 60 and (
                        state.get("morning_status") == "READY_SK" or _stable_early_ready(rid, post, now)
                    ))
                )
            ]
            if not elapsed or seconds < 90:
                continue
            offset, kind = min(elapsed), "prediction"
            early = offset == C.EARLY_PREDICTION_OFFSET
            count = sum(
                v.get("kind") == kind
                and v.get("race_id") == rid
                and (v.get("offset_minutes") == C.EARLY_PREDICTION_OFFSET) == early
                for v in state["events"].values()
            )
            if count >= (3 if early else 6):
                continue
        else:
            elapsed = [
                n
                for n in settings["results_offsets_minutes"]
                if post + dt.timedelta(minutes=n) <= now
            ]
            if not elapsed or any(
                v.get("race_id") == rid and v.get("status") == "NATIVE_RESULTS_COMMITTED"
                for v in state["events"].values()
            ):
                continue
            offset, kind = max(elapsed), "results"
        key = f"{kind}-{rid}-{stamp}-{offset}"
        # Before spec 206 the same instant could also be keyed by its UTC spelling.
        legacy = f"{kind}-{rid}-{C.digest({'post': post.astimezone(dt.UTC).isoformat()})[:10]}-{offset}"
        if key not in state["events"] and legacy not in state["events"]:
            result.append(
                {"key": key, "kind": kind, "race_id": rid, "post": post, "offset": offset}
            )
    return sorted(result, key=lambda x: (x["kind"] != "prediction", x["post"], x["race_id"]))


def _daily_summary(state, offsets=(15, 5)):
    committed = [v for v in state["events"].values() if v.get("verified_committed")]
    by_head = {
        head: sorted({v["race_id"] for v in committed if v.get("observed_head") == head})
        for head in ("winSK204", "winSK10", "winSK", "winCLR", "winB50", "win112", "win100", "win77")
    }
    return {
        "registered_input_status": state.get("morning_status", "NOT_RUN"),
        "committed_prediction_races_by_head": by_head,
        "committed_prediction_races_by_offset_minutes": {
            str(offset): sorted({v["race_id"] for v in committed if v.get("offset_minutes") == offset})
            for offset in offsets
        },
        "official_win_place_quote_races_by_offset_minutes": {
            str(offset): sorted({
                v["race_id"] for v in state["events"].values()
                if v.get("offset_minutes") == offset
                and v.get("official_win_place_snapshot", {}).get("status") == "CAPTURED"
            })
            for offset in offsets
        },
        "actual_live112_prediction_observed": bool(by_head["win112"]),
        "actual_liveB50_prediction_observed": bool(by_head["winB50"]),
        "actual_liveCLR_prediction_observed": bool(by_head["winCLR"]),
        "actual_liveSK_prediction_observed": bool(by_head["winSK"]),
        "actual_liveSK10_prediction_observed": bool(by_head["winSK10"]),
        "actual_liveSK204_prediction_observed": bool(by_head["winSK204"]),
        "events": len(state["events"]),
    }


def tick(settings_path, *, send=False, backend=None, clock=lambda: dt.datetime.now(dt.UTC)):
    settings, config, policy = C.load_settings(settings_path)
    now = _now(clock)
    day = now.date()
    calendar = config["official_calendar"]
    scheduled = sorted(
        dt.date.fromisoformat(d)
        for d in calendar["venues_by_day"]
        if dt.date.fromisoformat(d) >= day
    )
    summary = {
        "schema_version": C.VERSION,
        "day": day.isoformat(),
        "observed_at": now.isoformat(),
        "enabled": settings["enabled"],
        "next_meeting": scheduled[0].isoformat() if scheduled else None,
        "prediction_offsets_minutes": settings["prediction_offsets_minutes"],
        "requests_sent_by_tick": 0,
        "actual_live112_prediction_observed": False,
        "actual_liveB50_prediction_observed": False,
    }
    if not send:
        return {
            **summary,
            "status": "PLAN_ONLY",
            "capture_slots_jst": settings["capture_slots"],
            "capture_deadline_jst": settings["capture_deadline"],
        }
    root = Path(settings["artifact_root"])
    with C.lock(root / "scheduler.lock"):
        if not settings["enabled"] or policy.get("collection_paused"):
            summary["status"] = "DISABLED"
        elif day > dt.date.fromisoformat(settings["expires"]) or day > dt.date.fromisoformat(
            config["serving_through"]
        ):
            summary["status"] = "EXPIRED"
        elif not (
            dt.date.fromisoformat(calendar["coverage_from"])
            <= day
            <= dt.date.fromisoformat(calendar["coverage_through"])
        ):
            summary["status"] = "CALENDAR_OUTSIDE_VERIFIED_COVERAGE"
        elif day.isoformat() not in calendar["venues_by_day"]:
            summary["status"] = "WAITING_NEXT_MEETING"
        elif day.isoformat() not in policy.get("capture_only_dates", []):
            summary["status"] = "MEETING_NOT_APPROVED"
        else:
            backend = backend or NativeBackend()
            daily = root / day.isoformat()
            path = daily / "scheduler-state.json"
            state = (
                C.sealed(C.read(path), "state_sha")
                if path.exists()
                else {
                    "day": day.isoformat(),
                    "settings_sha": settings["settings_sha"],
                    "events": {},
                    "capture_blocked": False,
                }
            )
            state = {k: v for k, v in state.items() if k != "state_sha"}
            require(
                state["day"] == day.isoformat()
                and state["settings_sha"] == settings["settings_sha"],
                "AUTOMATION_DAILY_CONTEXT_CHANGED",
            )
            for event_key, previous in list(state["events"].items()):
                if previous.get("status") == "STARTED_REQUIRES_RECONCILIATION":
                    _event(
                        daily,
                        state,
                        event_key,
                        previous["kind"],
                        lambda: require(False, "AUTOMATION_UNCONFIRMED_DISPATCH"),
                        clock,
                    )
            slots = [slot for slot in settings["capture_slots"] if _time(day, slot) <= now]
            if (
                slots
                and now <= _time(day, settings["capture_deadline"])
                and not state["capture_blocked"]
            ):
                # Wake/resume executes only the latest elapsed slot, never a backlog at invented times.
                slot = slots[-1]
                key = "morning-" + slot.replace(":", "")
                preferred_ready = (
                    "READY_SK" if config.get("jrdb_sk_adoption") is not None
                    else "READY_CLR" if settings.get("clr_enabled")
                    else "READY_B50" if settings.get("b50_enabled")
                    else "READY_112"
                )
                if key not in state["events"] and state.get("morning_status") != preferred_ready:
                    result = _event(
                        daily,
                        state,
                        key,
                        "morning",
                        lambda: backend.morning(settings, day, clock=clock),
                        clock,
                    )
                    state["morning_status"] = result.get("status", "NOT_READY")
                    state["capture_blocked"] = _capture_terminal(result)
            now = _now(clock)
            if now >= _time(day, "09:00") and "morning-verify" not in state["events"]:
                # Pipeline's after-09 branch only replays registered proofs, without new GETs/seals.
                verified = _event(
                    daily,
                    state,
                    "morning-verify",
                    "verification",
                    lambda: backend.morning(settings, day, clock=clock),
                    clock,
                )
                state["morning_status"] = verified.get("status", "NOT_READY")
                if state["morning_status"] not in {
                    "READY_SK",
                    "READY_CLR",
                    "READY_B50",
                    "READY_112",
                    "READY_100",
                    "READY_77",
                }:
                    state["morning_reason"] = "MISSED_OR_UNAVAILABLE_MORNING_INPUT"
            config = C.sealed(C.read(settings["model_config_path"]), "activation_sha")
            races = registered_races(config, day)
            scope = _shadow_scope(settings, config, day, races)
            if scope is not None:
                summary["clr_shadow199_scope"] = scope
            races = backend.posts(settings, day, races) if races else races
            plans = due_events(settings, races, state, now)
            # Pre-race work wins over settlement recovery; two requests batches bound each tick.
            for item in plans[:2]:
                now = _now(clock)
                if item["kind"] == "prediction":
                    remaining = (item["post"] - now).total_seconds()
                    if remaining < 90 or (
                        item["offset"] == C.EARLY_PREDICTION_OFFSET and remaining <= 60 * 60
                    ):
                        continue
                rid, key = item["race_id"], item["key"]
                action = "quote" if item["kind"] == "prediction" else "results"
                _event(
                    daily,
                    state,
                    key,
                    item["kind"],
                    lambda key=key, rid=rid, action=action: backend.race(
                        settings, day, rid, action=action, event_key=key, clock=clock
                    ),
                    clock,
                    context={
                        "race_id": rid,
                        "reference_post": item["post"].isoformat(),
                        "offset_minutes": item["offset"],
                    },
                )
            summary.pop("requests_sent_by_tick", None)
            summary["source_request_counts_in_event_receipts"] = True
            C.write(path, C.seal(state, "state_sha"))
            summary.update(
                status="MEETING_AUTOMATION_ACTIVE",
                **_daily_summary(state, settings["prediction_offsets_minutes"]),
            )
            from . import t15_audit

            audit_path = daily / t15_audit.FILENAME
            try:
                audit = t15_audit.report(
                    day, races, state["events"], _now(clock), settings["results_offsets_minutes"],
                    service=C.ROOT / "artifacts/source-exclusive180/service" / day.isoformat() / "automatic184",
                )
                C.write(audit_path, C.seal(audit, "audit_sha"))
                summary["t15_save_audit"] = {
                    "status": audit["status"], "path": str(audit_path), "as_of": audit["as_of"],
                    "complete_races": audit["complete_races"], "planned_races": audit["planned_races"],
                }
            except (OSError, ValueError, TypeError, KeyError) as error:
                summary["t15_save_audit"] = {
                    "status": "AUDIT_NOT_READY", "reason": C.safe_reason(error),
                }
        C.write(root / "latest.json", C.seal(summary, "status_sha"))
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--send", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = tick(args.settings, send=args.send)
        print(C.canonical(result).decode())
        return 0
    except Exception as error:
        print(
            C.canonical(
                {
                    "status": "NOT_READY",
                    "reason": C.safe_reason(error),
                    "error_type": type(error).__name__,
                }
            ).decode()
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
