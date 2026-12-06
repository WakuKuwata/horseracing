import datetime as dt
import json
from types import SimpleNamespace

from horseracing_eval import source_exclusive180 as contract

from horseracing_api import stable_forecast_odds as odds


DAY = dt.date(2026, 11, 30)
RACE = "202605050905"
FIELD = {("2024100001", 1), ("2024100002", 2)}


def at(hour, minute):
    return dt.datetime.combine(DAY, dt.time(hour, minute), odds.JST)


def write_quote(root, event, official, observed, *, field=FIELD, win=4, low=2, high=5):
    rid = RACE
    directory = root / "artifacts/source-exclusive180/service" / DAY.isoformat() / "automatic184" / event
    directory.mkdir(parents=True)
    raw = {
        "race_id": rid, "race_date": DAY.isoformat(), "source": "jra_official", "kind": "win_place_odds",
        "source_contract_version": contract.VERSION, "source_contract_sha": contract.CONTRACT_SHA,
        "schema_version": "jra-official-win-place-snapshot-v1",
        "event_key": event, "nominal_offset_minutes": int(event.rsplit("-", 1)[1]),
        "official_at": official.isoformat(), "observed_at": observed.isoformat(),
        "scheduled_post_at": at(12, 30).isoformat(),
        "rows": [
            {"horse_id": horse, "horse_number": number, "values": {
                "entry_status": "started", "win_odds": win, "place_low": low, "place_high": high,
            }}
            for horse, number in sorted(field)
        ],
    }
    path = directory / "official-win-place-odds.json"
    path.write_text(json.dumps({**raw, "quote_sha": contract.digest(raw)}))


def test_latest_official_time_for_matching_field(tmp_path, monkeypatch):
    monkeypatch.setattr(odds, "read_snapshot", lambda *_, **__: SimpleNamespace(status="unavailable"))
    race = SimpleNamespace(race_id=RACE, race_date=DAY, post_time=at(12, 0))
    write_quote(tmp_path, f"prediction-{RACE}-1111111111-15", at(11, 46), at(11, 48), win=5, low=3, high=2)
    write_quote(tmp_path, f"prediction-{RACE}-2222222222-30", at(11, 35), at(11, 49))
    write_quote(tmp_path, f"prediction-{RACE}-3333333333-5", at(11, 50), at(11, 51),
                field={("2024100001", 1), ("2024100999", 2)})
    write_quote(tmp_path, f"prediction-{RACE}-4444444444-5", at(11, 57), at(12, 1))
    write_quote(tmp_path, f"prediction-{RACE}-5555555555-5", at(11, 54), at(11, 55))

    quote = odds.latest_quote(tmp_path, race, FIELD, now=at(11, 52))
    assert quote.official_at == at(11, 46)
    assert quote.prices["2024100001", 1] == odds.Prices(5, None, None)
    assert odds.latest_quote(tmp_path, race, FIELD, now=at(11, 33)) is None
    later = odds.latest_quote(tmp_path, race, FIELD, now=at(12, 5))
    assert later.official_at == at(11, 54)
    assert later.prices["2024100001", 1] == odds.Prices(4, 2, 5)
