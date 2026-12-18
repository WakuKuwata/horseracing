import copy

import pytest

from scripts import validation_ledger as vl


def _entry(id, recorded, role, start, until, *, surfaces=("dirt",), family="stable-flat", result=None):
    return {
        "id": id, "recorded": recorded, "family": family, "surfaces": list(surfaces), "role": role,
        "question": "q", "periods": [{"from": start, "until": until}], "comparisons": 1, "protocol": None,
        "frozen_before_scoring": True, "result": result, "decision": None, "source": "test",
        "approximate": False, "note": None,
    }


def _ledger(*entries, reservations=()):
    return {"schema": vl.SCHEMA, "entries": list(entries), "reservations": list(reservations)}


def test_halves_cover_half_open_period():
    assert vl.halves({"from": "2024-01-01", "until": "2024-07-01"}) == ["2024H1"]
    assert vl.halves({"from": "2024-06-30", "until": "2024-07-02"}) == ["2024H1", "2024H2"]
    assert vl.halves({"from": "2025-07-05", "until": "2026-11-02"}) == ["2025H2", "2026H1", "2026H2"]
    with pytest.raises(vl.LedgerError):
        vl.halves({"from": "2024-07-01", "until": "2024-07-01"})


def test_label_clean_seen_marginal():
    good = {"winner_nll": [-0.01, -0.02, -0.005]}
    thin = {"winner_nll": [-0.0026, -0.0052, -0.00001]}
    prior = _entry("a", "2026-12-01", "selection", "2025-01-01", "2026-01-01")
    fresh = _entry("b", "2026-12-02", "decision", "2022-01-01", "2023-01-01")
    reused = _entry("c", "2026-12-02", "decision", "2025-07-01", "2025-12-31")
    ledger = _ledger(prior, fresh, reused)
    assert vl.label(ledger, fresh, good) == "CLEAN"
    assert vl.label(ledger, fresh, thin) == "MARGINAL"
    assert vl.label(ledger, reused, good) == "SEEN"
    assert vl.label(ledger, reused, thin) == "SEEN+MARGINAL"


def test_label_ignores_later_entries_other_surface_and_family():
    later = _entry("a", "2026-12-03", "selection", "2025-01-01", "2026-01-01")
    turf = _entry("b", "2026-12-01", "selection", "2025-01-01", "2026-01-01", surfaces=("turf",))
    other = _entry("c", "2026-12-01", "selection", "2025-01-01", "2026-01-01",
                   family="native-place-heads", surfaces=("flat",))
    judged = _entry("d", "2026-12-02", "decision", "2025-01-01", "2026-01-01")
    assert vl.label(_ledger(later, turf, other, judged), judged, {"m": [-1.0, -2.0, -0.5]}) == "CLEAN"


def test_confirmation_and_diagnostic_do_not_make_a_period_seen():
    confirm = _entry("a", "2026-12-01", "confirmation", "2025-01-01", "2026-01-01")
    look = _entry("b", "2026-12-01", "diagnostic", "2025-01-01", "2026-01-01")
    judged = _entry("c", "2026-12-02", "decision", "2025-01-01", "2026-01-01")
    assert vl.label(_ledger(confirm, look, judged), judged, {"m": [-1.0, -2.0, -0.5]}) == "CLEAN"


def test_status_and_reservation_uses():
    reservation = {"id": "r", "family": "stable-flat", "surfaces": ["dirt"], "from": "2018-01-01",
                   "until": "2019-01-01", "reserved_on": "2026-12-17", "max_uses": 1, "reason": "x"}
    before = _entry("a", "2026-12-16", "confirmation", "2018-01-01", "2018-07-01")
    after = _entry("b", "2026-12-18", "confirmation", "2018-07-01", "2019-01-01")
    pick = _entry("c", "2026-12-18", "selection", "2018-01-01", "2018-07-01")
    ledger = _ledger(before, after, pick, reservations=[reservation])
    assert vl.reservation_uses(ledger, reservation) == ["b"]
    state = vl.status(ledger, "stable-flat", "dirt", "2018-01-01", "2019-01-01")
    assert state["reserved"] == [{"id": "r", "uses": ["b"], "max_uses": 1}]
    assert state["clean"] is False and state["halves"]["2018H1"]["selection"] == ["c"]


def test_reservation_counts_a_bundle_once():
    reservation = {"id": "r", "family": "stable-flat", "surfaces": ["turf", "dirt"], "from": "2013-01-01",
                   "until": "2016-01-01", "reserved_on": "2026-12-17", "max_uses": 1, "reason": "x"}
    bundle = [{**_entry(n, "2026-12-20", "decision", "2013-01-01", "2016-01-01"), "protocol": "p" * 64}
              for n in ("x", "y", "z")]
    ledger = _ledger(*bundle, reservations=[reservation])
    assert vl.reservation_uses(ledger, reservation) == ["p" * 64]


def test_validate_rejects_bad_entries():
    ok = _ledger(_entry("a", "2026-12-01", "selection", "2025-01-01", "2026-01-01"))
    assert vl.validate(ok)
    for change in (
        lambda e: e.update(role="peek"),
        lambda e: e.update(surfaces=["obstacle"]),
        lambda e: e.update(extra=1),
        lambda e: e.update(comparisons=0),
        lambda e: e["periods"][0].update(until="2024-01-01"),
        lambda e: e.update(recorded="2026-12-1"),
        lambda e: e.update(result={"verdict": "GREAT", "label": None, "metrics": None}),
    ):
        bad = copy.deepcopy(ok)
        change(bad["entries"][0])
        with pytest.raises(vl.LedgerError):
            vl.validate(bad)
    twice = _ledger(*ok["entries"], *ok["entries"])
    with pytest.raises(vl.LedgerError):
        vl.validate(twice)


def test_register_close_roundtrip_and_sha(tmp_path):
    path = tmp_path / "ledger.json"
    vl.write(_ledger(_entry("a", "2026-12-01", "selection", "2025-01-01", "2026-01-01")), path)
    new = _entry("b", "2026-12-17", "decision", "2025-07-01", "2026-01-01")
    vl.register(new, path)
    with pytest.raises(vl.LedgerError):
        vl.register({**new, "id": "c", "result": {"verdict": "IMPROVES", "label": None, "metrics": None}}, path)
    assert vl.close("b", "IMPROVES", {"m": [-1.0, -2.0, -0.5]}, "adopt", path) == "SEEN"
    with pytest.raises(vl.LedgerError):
        vl.close("b", "IMPROVES", {"m": [-1.0, -2.0, -0.5]}, "adopt", path)
    ledger = vl.read(path)
    assert vl.validate(ledger) and ledger["entries"][1]["result"]["label"] == "SEEN"
    text = path.read_text().replace('"adopt"', '"reject"')
    path.write_text(text)
    with pytest.raises(vl.LedgerError):
        vl.validate(vl.read(path))


def test_close_not_improves_has_no_label(tmp_path):
    path = tmp_path / "ledger.json"
    vl.write(_ledger(_entry("a", "2026-12-17", "decision", "2025-01-01", "2026-01-01")), path)
    ledger = vl.read(path)
    ledger["entries"][0]["result"] = None
    vl.write(ledger, path)
    assert vl.close("a", "NOT_CONFIRMED", {"m": [-1.0, -2.0, 0.5]}, "reject", path) is None


def test_backfill_builds_a_valid_ledger_with_reservations():
    from scripts import validation_ledger_backfill as backfill

    ledger = backfill.build()
    assert vl.validate(ledger)
    ids = {e["id"] for e in ledger["entries"]}
    assert {"campaign-20261205-043", "221-j4-c-minus-b", "pre-campaign-dirt-2025"} <= ids
    labels = {e["id"]: e["result"]["label"] for e in ledger["entries"] if e["result"] and e["result"]["label"]}
    assert labels["221-j4-c-minus-b"] == "SEEN+MARGINAL" and labels["221-h25-analogue"] == "SEEN+MARGINAL"
    for item in ledger["reservations"]:
        for surface in item["surfaces"]:
            state = vl.status(ledger, item["family"], surface, item["from"], item["until"])
            assert state["clean"] and not vl.reservation_uses(ledger, item)
