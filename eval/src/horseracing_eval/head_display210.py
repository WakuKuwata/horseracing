"""One contract for showing a native place head: its quality gate, or a bound user authorization.

The quality verdict is never reinterpreted here. A head whose registered gate says ``PASS`` is
shown as before. The only other way to a value is a display authorization the user gave for one
head of one exact model: it names the head, the quality file that says ``FAIL``, the training
registration and the head's completed fits, and it is sealed inside the activation. Anything
missing, altered or aimed at something else leaves the head hidden. ``INSUFFICIENT`` is never
authorized. The authorization claims no quality pass and no return improvement.

Stdlib only: the API reads this module without the model libraries.
"""

from __future__ import annotations

import datetime as dt
import re

from .source_exclusive180 import SourceNotReady, digest, file_sha, require

KEY = "top2_display_authorization"
KIND = "NATIVE_HEAD_DISPLAY_AUTHORIZATION_V1"
HEAD = "top2"
HEADS = ("top2", "top3")
BASIS = "USER_CHOSE_DISPLAY_WHILE_REGISTERED_QUALITY_GATE_FAILS"
PURPOSE = "display_only"
#: Public reason codes of the API's independent-head record.
AUTHORIZED_REASON = "top2_quality_fail_user_authorized"
#: The authorized head broke 1st <= top2 <= top3 in this race and was withheld alone.
AUTHORIZED_ORDER_REASON = "top2_authorized_order_invalid"
ORDER_HIDDEN = "AUTHORIZED_HEAD_ORDER_INVALID"
NOT_PASS_SUFFIX = "_quality_not_pass"
HIDDEN = "QUALITY_NOT_PASS"
AUDIT_KEY = "head_display"
_SHA = re.compile(r"[0-9a-f]{64}")
_FIELDS = frozenset(
    {
        "kind",
        "head",
        "purpose",
        "basis",
        "authorized_by",
        "authorized_on",
        "effective_from",
        "quality_state",
        "quality_file_sha",
        "registration_sha",
        "head_receipt_shas",
        "quality_gate_changed",
        "roi_validation",
        "evidence",
        "authorization_sha",
    }
)


def _day(value):
    return dt.date.fromisoformat(value) if type(value) is str else None


def validate(activation, quality, *, check_evidence=False):
    """Return the activation's authorization, ``None`` when it has none; raise when it is not valid.

    ``check_evidence`` also re-hashes the evidence file (at release, not per request).
    """
    require(
        isinstance(activation, dict) and isinstance(quality, dict), "HEAD_DISPLAY_INPUT_INVALID"
    )
    value = activation.get(KEY)
    if value is None:
        return None
    require(isinstance(value, dict) and set(value) == _FIELDS, "HEAD_DISPLAY_AUTHORIZATION_INVALID")
    evidence = value["evidence"]
    receipts = activation.get("completed_receipt_shas", {}).get(HEAD)
    try:
        days = (_day(value["authorized_on"]), _day(value["effective_from"]))
    except ValueError:
        days = (None, None)
    require(
        value["authorization_sha"]
        == digest({k: v for k, v in value.items() if k != "authorization_sha"})
        and value["kind"] == KIND
        and value["head"] == HEAD
        and value["purpose"] == PURPOSE
        and value["basis"] == BASIS
        and value["authorized_by"] == "user"
        and None not in days
        and days[0] <= days[1]
        and value["quality_gate_changed"] is False
        and value["roi_validation"] == "not_confirmed"
        and isinstance(evidence, dict)
        and set(evidence) == {"path", "file_sha"}
        and type(evidence["path"]) is str
        and _SHA.fullmatch(str(evidence["file_sha"])) is not None,
        "HEAD_DISPLAY_AUTHORIZATION_INVALID",
    )
    require(
        value["quality_state"] == "FAIL"
        and quality.get("heads", {}).get(HEAD) == "FAIL"
        and _SHA.fullmatch(str(value["quality_file_sha"])) is not None
        and value["quality_file_sha"] == activation.get("quality_file_sha")
        and value["registration_sha"] == activation.get("registration_sha")
        and value["registration_sha"] == quality.get("registration_sha")
        and isinstance(receipts, list)
        and bool(receipts)
        and value["head_receipt_shas"] == receipts,
        "HEAD_DISPLAY_AUTHORIZATION_TARGET_DIFFERS",
    )
    if check_evidence:
        try:
            unchanged = file_sha(evidence["path"]) == evidence["file_sha"]
        except OSError:
            unchanged = False
        require(unchanged, "HEAD_DISPLAY_EVIDENCE_CHANGED")
    return value


def head_state(activation, quality, head, *, day):
    """``(shown, record)``: ``record`` is ``None`` for a gate pass, the basis when authorized."""
    require(head in HEADS and type(day) is dt.date, "HEAD_DISPLAY_INPUT_INVALID")
    require(isinstance(quality, dict), "HEAD_DISPLAY_INPUT_INVALID")
    if quality.get("heads", {}).get(head) == "PASS":
        return True, None
    if head != HEAD:
        return False, None
    try:
        value = validate(activation, quality)
    except SourceNotReady:
        return False, None
    if value is None or day < dt.date.fromisoformat(value["effective_from"]):
        return False, None
    return True, {"basis": BASIS, "authorization_sha": value["authorization_sha"]}


def receipt_head_states(receipt, activation, quality):
    """What a stored prediction may show, judged with the settings it was computed under.

    An authorized head is shown only if the computation itself recorded the same authorization:
    a value computed without one is never re-qualified by a later authorization.
    """
    day = dt.date.fromisoformat(receipt["race_date"])
    recorded = receipt.get("prediction_audit", {}).get(AUDIT_KEY, {})
    states = {}
    for head in HEADS:
        shown, record = head_state(activation, quality, head, day=day)
        if record is not None and recorded.get(head) != record:
            shown, record = False, None
        states[head] = (shown, record)
    return states


def reason(states):
    """The API's single public reason code for a race's independent heads."""
    missing = [head for head in HEADS if not states[head][0]]
    if missing:
        return "_and_".join(missing) + NOT_PASS_SUFFIX
    if any(record is not None for _, record in states.values()):
        return AUTHORIZED_REASON
    return None


def build(activation, quality, *, authorized_on, effective_from, evidence_path):
    """The sealed record for ``activation[KEY]``; the caller reseals the activation."""
    value = {
        "kind": KIND,
        "head": HEAD,
        "purpose": PURPOSE,
        "basis": BASIS,
        "authorized_by": "user",
        "authorized_on": authorized_on.isoformat(),
        "effective_from": effective_from.isoformat(),
        "quality_state": quality.get("heads", {}).get(HEAD),
        "quality_file_sha": activation.get("quality_file_sha"),
        "registration_sha": activation.get("registration_sha"),
        "head_receipt_shas": activation.get("completed_receipt_shas", {}).get(HEAD),
        "quality_gate_changed": False,
        "roi_validation": "not_confirmed",
        "evidence": {"path": str(evidence_path), "file_sha": file_sha(evidence_path)},
    }
    value["authorization_sha"] = digest(value)
    validate({**activation, KEY: value}, quality, check_evidence=True)
    return value
