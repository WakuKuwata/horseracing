"""Persist the issued slot decision immediately after its official odds arrive."""

from horseracing_eval import stable_slots

from scripts.jrdb_morning184 import common


def publish(quote, directory, day, race_id, offset, *, clock):
    now = clock()
    post = stable_slots.instant(quote["scheduled_post_at"])
    if not stable_slots.enabled_for(day, post, offset, stable_slots.active_from(common.ROOT, now=now)):
        return None
    path = directory / stable_slots.DECISION
    if path.is_file():
        receipt = stable_slots.read_decision(common.ROOT, path, day, race_id, offset, now=now)
    else:
        receipt = stable_slots.build(common.ROOT, day, race_id, offset, quote, decided=now)
        common.write(path, receipt, immutable=True)
    return {
        "status": "STABLE_SLOT_PUBLISHED", "decision_sha": receipt["decision_sha"],
        "decision_path": str(path), "model_version": receipt["model_version"],
        "selected_horse_numbers": [r["horse_number"] for r in receipt["rows"] if r["selected"]],
    }
