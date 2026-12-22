"""Read-only report of the first three meetings of the CLR shadow run."""

import json

from . import score

DAYS = ("2026-11-21", "2026-11-22", "2026-11-23")


def _on_time_publications(root, day):
    on_time = {}
    late = 0
    for path in sorted((root / "pair-publications").glob("*.json")):
        publication = score.read(path, "publication_sha")
        pair_path = (root / "pairs" / path.name).absolute()
        pair = score.read(pair_path, "pair_sha", expected=publication["pair_file_sha"])
        score.require(
            publication["day"] == pair["day"] == day
            and publication["race_id"] == pair["race_id"] == path.stem
            and publication["pair_path"] == str(pair_path)
            and publication["pair_sha"] == pair["pair_sha"]
            and publication["post_time"] == pair["post_time"]
            and pair["status"] == "CAPTURED"
            and publication["status"] in {"ON_TIME", "LATE"},
            "REPORT_PAIR_PUBLICATION_CHANGED",
        )
        if publication["status"] == "ON_TIME":
            score.require(
                score.aware(pair["capture_time"])
                <= score.aware(publication["published_at"])
                < score.aware(pair["post_time"]),
                "REPORT_PAIR_SAVED_AFTER_POST",
            )
            on_time[path.stem] = pair["pair_sha"]
        else:
            late += 1
    return on_time, late


def _day(day):
    root = score.BASE / day
    on_time, late = _on_time_publications(root, day)
    daily_path = root / "daily-score.json"
    daily = score.read(daily_path, "daily_sha") if daily_path.exists() else None
    events = []
    if daily is not None:
        score.require(daily["day"] == day, "REPORT_DAILY_SCOPE_CHANGED")
        for name, digest in daily["physical_references"].items():
            if not name.startswith(str(root / "settlements") + "/"):
                continue
            event = score.read(name, "score_sha", expected=digest)
            score.require(event["day"] == day, "REPORT_SETTLEMENT_DAY_CHANGED")
            if event["status"] == "SCORED":
                score.require(
                    event["race_id"] in on_time
                    and event["pair_sha"] == on_time[event["race_id"]],
                    "REPORT_SCORED_PAIR_CHANGED",
                )
                events.append(event)
        scored = {event["race_id"] for event in events}
        score.require(
            len(scored) == len(events) == daily["eligible_paired_races"],
            "REPORT_INVALID_SCORED_RACE_COUNTS",
        )
    return {
        "day": day,
        "pre_post_saved_races": len(on_time),
        "late_publications": late,
        "scored_races": len(events),
        "scheduled_races": daily["denominator_races"]
        if daily and daily["scheduled_denominator_proven"]
        else None,
        "status": daily["status"] if daily else "NO_DAILY_SCORE",
        "pending_races": daily["pending_races"] if daily else None,
        "excluded_by_reason": daily["excluded_by_reason"] if daily else None,
        "operational_error_count": daily["operational_error_count"] if daily else None,
        "metrics": _metrics(events),
    }, events


def _metrics(events):
    if not events:
        return None
    arms = {name: score.metrics(events, name) for name in score.ARMS}
    days = len({event["day"] for event in events})
    for arm in arms.values():
        arm["n_days"] = days
    shadow, control = arms["shadow"], arms["control"]
    return {
        "arms": arms,
        "delta_nll": shadow["winner_nll"] - control["winner_nll"],
        "raw_quality_vs_clr": score.raw_gate(shadow, control),
        "raw_quality_vs_old112": score.raw_gate(shadow, arms["old112"]),
    }


def report():
    daily = []
    pooled = []
    for day in DAYS:
        summary, events = _day(day)
        daily.append(summary)
        pooled.extend(events)
    complete = all(
        day["scheduled_races"] is not None
        and day["status"] == "OBSERVED_RESULTS_SETTLED"
        for day in daily
    )
    return {
        "status": "COMPLETE" if complete else "AWAITING_VERIFIED_RESULTS",
        "daily": daily,
        "overall": {
            "pre_post_saved_races": sum(day["pre_post_saved_races"] for day in daily),
            "scored_races": len(pooled),
            "metrics": _metrics(pooled),
        },
    }


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False, indent=2, allow_nan=False))
