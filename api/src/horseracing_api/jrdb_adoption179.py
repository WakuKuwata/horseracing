"""Select the explicitly adopted 179 series only with valid complete-race lineage."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from horseracing_eval import jrdb_adoption179 as contract


def select_rows(
    candidate: Sequence, fallback: Sequence, current_started: Mapping, activation: dict | None
) -> tuple[list, dict | None]:
    if activation is None:
        return list(fallback), None
    candidate = list(candidate)
    field = {str(r.horse_id) for r in candidate}
    passed = field == set(current_started) and contract.validate_receipt(
        candidate, activation, list(fallback)
    )
    selected = candidate if passed else list(fallback)
    return selected, {
        "preferred_model_version": contract.VERSION,
        "effective_model_version": contract.VERSION if passed else contract.FALLBACK_VERSION,
        "status": "adopted" if passed else "fallback",
        "reason": None if passed else "qualified_input_unavailable",
        "basis": "user_exception",
        "prospective_validation": "pending",
    }
