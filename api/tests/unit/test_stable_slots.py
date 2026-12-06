import datetime as dt
import math
from types import SimpleNamespace

import pytest
from horseracing_eval import stable_forecast as forecast, stable_slots as slots

from horseracing_api import purchase_candidates as api


DAY = dt.date(2026, 11, 30)
RID = "202605050912"
POST = dt.datetime.combine(DAY, dt.time(13), forecast.JST)
FIELD = {("202410%04d" % number, number) for number in range(1, 11)}
RELEASE = "b" * 64


def at(hour, minute=0):
    return dt.datetime.combine(DAY, dt.time(hour, minute), forecast.JST)


def write(path, data, key):
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(slots.seal(data, key)))


def prepare(root, *, activated=at(9, 45), computed=at(9, 10), top3=None,
            model=forecast.REFINED_MODEL):
    write(slots.activation_path(root), {"schema_version": slots.SCHEMA,
          "activated_at": activated.isoformat()}, "activation_sha")
    write(forecast.artifact_root(root) / "active.json", {"model_version": forecast.REFINED_MODEL,
          "release_sha": RELEASE, "activated_at": at(9).isoformat()}, "active_sha")
    release = RELEASE
    if model in {forecast.TURF_MODEL, forecast.SURFACE_MODEL, forecast.DISTANCE_MODEL, forecast.SEASON_MODEL, forecast.TURF_IDENTITY_MODEL}:
        release = "c" * 64
        write(forecast.turf_activation_path(root), {
            "model_version": forecast.TURF_MODEL, "release_sha": release, "base_release_sha": RELEASE,
            "activated_at": (at(9) - dt.timedelta(days=1)).isoformat(),
            "effective_date": DAY.isoformat(),
        }, "active_sha")
    if model in {forecast.SURFACE_MODEL, forecast.DISTANCE_MODEL, forecast.SEASON_MODEL, forecast.TURF_IDENTITY_MODEL}:
        release = "d" * 64
        write(forecast.surface_activation_path(root), {
            "model_version": forecast.SURFACE_MODEL, "release_sha": release, "base_release_sha": RELEASE,
            "turf_release_sha": "c" * 64,
            "activated_at": (at(10) - dt.timedelta(days=1)).isoformat(),
            "effective_date": DAY.isoformat(),
        }, "active_sha")
    if model in {forecast.DISTANCE_MODEL, forecast.SEASON_MODEL, forecast.TURF_IDENTITY_MODEL}:
        release = "e" * 64
        write(forecast.distance_activation_path(root), {
            "model_version": forecast.DISTANCE_MODEL, "release_sha": release, "base_release_sha": RELEASE,
            "surface_release_sha": "d" * 64,
            "activated_at": (at(11) - dt.timedelta(days=1)).isoformat(),
            "effective_date": DAY.isoformat(),
        }, "active_sha")
    if model in {forecast.SEASON_MODEL, forecast.TURF_IDENTITY_MODEL}:
        release = "f" * 64
        write(forecast.season_activation_path(root), {
            "model_version": forecast.SEASON_MODEL, "release_sha": release, "base_release_sha": RELEASE,
            "distance_release_sha": "e" * 64,
            "activated_at": (at(11) - dt.timedelta(days=1)).isoformat(),
            "effective_date": DAY.isoformat(),
        }, "active_sha")
    if model == forecast.TURF_IDENTITY_MODEL:
        release = "e1" * 32
        write(forecast.turf_identity_activation_path(root), {
            "model_version": model, "release_sha": release, "base_release_sha": RELEASE,
            "season_release_sha": "f" * 64,
            "activated_at": (at(12) - dt.timedelta(days=1)).isoformat(),
            "effective_date": DAY.isoformat(),
        }, "active_sha")
    path = forecast.forecast_path(root, DAY, RID, model=model)
    inputs = {"as_of": at(9).isoformat(), "release_sha": release,
              "previous_runs_sha": "1"*64, "target_market_prices_used": False}
    input_sha = slots.seal(inputs, "input_sha")["input_sha"]
    write(path.parent / "inputs" / f"{input_sha}.json", inputs, "input_sha")
    write(path, {
        "schema_version": forecast.SCHEMA, "model_version": model,
        "release_sha": release, "input_sha": input_sha, "race_id": RID,
        "race_date": DAY.isoformat(), "input_as_of": at(9).isoformat(),
        "computed_at": computed.isoformat(), "post_at": POST.isoformat(),
        "place_depth": 3, "declared_count": 10,
        "horses": [{"horse_id": key, "horse_number": num, "win_probability": .10,
                    "top2_probability": .20, "top3_probability": .30 if top3 is None else top3[num]}
                   for key, num in FIELD],
    }, "forecast_sha")


def quote(offset, *, time=None, missing=False, shift=0):
    nominal = slots.nominal_time(DAY, POST, offset)
    observed = time or nominal + dt.timedelta(seconds=40)
    event = f"prediction-{RID}-1234567890-{offset}"
    return {
        "schema_version": "jra-official-win-place-snapshot-v1",
        "event_key": event, "nominal_offset_minutes": offset, "kind": "win_place_odds",
        "source": "jra_official", "source_contract_sha": slots.source.CONTRACT_SHA,
        "source_contract_version": slots.source.VERSION,
        "race_id": RID, "race_date": DAY.isoformat(), "official_at": (observed-dt.timedelta(seconds=20)).isoformat(),
        "observed_at": observed.isoformat(), "scheduled_post_at": POST.isoformat(),
        "rows": [{"horse_id": key, "horse_number": num,
                  "values": {"win_odds": None if missing and num == 2 else 5+num+shift,
                             "entry_status": "started", "place_low": 2.0, "place_high": 2.5}}
                 for key, num in FIELD],
    }


def publish(root, offset, raw):
    decision = slots.instant(raw["observed_at"]) + dt.timedelta(seconds=2)
    val = slots.build(root, DAY, RID, offset, raw, decided=decision)
    base = root / "artifacts/source-exclusive180/service" / DAY.isoformat()
    folder = base / "automatic1000/races" / RID if offset is None else base / "automatic184" / raw["event_key"]
    write(folder / slots.DECISION, {k: v for k, v in val.items() if k != "decision_sha"}, "decision_sha")
    return val


@pytest.mark.parametrize("model", [
    forecast.REFINED_MODEL, forecast.TURF_MODEL, forecast.SURFACE_MODEL, forecast.DISTANCE_MODEL, forecast.SEASON_MODEL, forecast.TURF_IDENTITY_MODEL,
])
def test_all_six_slots_use_the_same_probabilities_and_their_own_quotes(tmp_path, monkeypatch, model):
    monkeypatch.setattr(api, "ROOT", tmp_path)
    prepare(tmp_path, model=model)
    receipts = [publish(tmp_path, offset, quote(offset, shift=i))
                for i, offset in enumerate((None, *slots.OFFSETS))]
    monkeypatch.setattr(slots, "TEN_AM_POLICY", {"regular": 1.25, "longshot": 1.45, "longshot_rank": 9})
    race = SimpleNamespace(race_date=DAY, race_id=RID, track_type="芝",
                           post_time=POST, win_odds_observed_at=None)
    now = POST-dt.timedelta(minutes=1)
    panel = api.read_candidates(race, dict.fromkeys(FIELD), False, now=now)
    assert [slot.slot for slot in panel.slots] == ["ten_am", "t90", "t60", "t30", "t15", "t5"]
    for i, (slot, record) in enumerate(zip(panel.slots, receipts, strict=True)):
        assert slot.model_version == model and slot.status == "available"
        assert slot.decision_sha == record["decision_sha"]
        assert (slot.place_selection is not None) is (slot.slot == "t90")
        assert slot.observed_at == slots.instant(record["observed_at"])
        assert set(row.win_probability for row in slot.candidates) == {.1}
        assert all(math.isclose(row.score, row.win_probability * row.official_win_odds) for row in slot.candidates)
        assert all(row.place_expected_return_high == .75 for row in slot.candidates)
        assert next(row for row in slot.candidates if row.horse_number == 10).official_win_odds == 15+i
    assert [h.horse_number for h in panel.slots[0].candidates] == [8, 9, 10]
    assert panel.slots[0].candidates[-1].threshold == 1.4
    assert api.active_market_slot(race, now=now)[1]["slot"] == "t5"
    assert panel.market_ev.model_version == model
    assert panel.market_ev.logic_version == "jrdb-stable-slot-v1;t5;oddsobs=quote"
    assert panel.market_ev.horses[-1].odds_used == 20


def test_t90_place_display_uses_saved_probabilities_and_price_range(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ROOT", tmp_path)
    prepare(tmp_path, top3={n: .5 if n in (1, 2) else .25 for _, n in FIELD})
    raw = quote(90)
    for row in raw["rows"]:
        if row["horse_number"] in (1, 2):
            row["values"]["place_high"] = 3 if row["horse_number"] == 1 else 3.6
    receipt = publish(tmp_path, 90, raw)
    race = SimpleNamespace(race_date=DAY, race_id=RID, track_type="芝", post_time=POST,
                           win_odds_observed_at=at(11, 35))
    panel = api.read_candidates(race, dict.fromkeys(FIELD, 21), False, now=at(11, 36))
    item = panel.slots[1]
    assert item.status == "historical" and item.reason == "odds_changed"
    assert item.decision_sha == receipt["decision_sha"]
    assert item.place_selection.status == "evaluated"
    assert item.place_selection.candidate.model_dump() == {
        "horse_id": "2024100002", "horse_number": 2, "place_probability": .5,
        "official_place_low": 2., "official_place_high": 3.6, "score": 1.2,
    }


def test_win_rank_requires_the_signed_t15_quote_and_a_current_field(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ROOT", tmp_path)
    prepare(tmp_path)
    publish(tmp_path, 30, quote(30))
    race = SimpleNamespace(race_date=DAY, race_id=RID, track_type="芝",
                           post_time=POST, win_odds_observed_at=None)
    prices = {key: 5 + key[1] for key in FIELD}
    before = api.read_win_rank_selection(race, prices, False, now=at(12, 44))
    assert before.status == "pending"
    absent = api.read_win_rank_selection(race, prices, False, now=at(12, 46))
    assert absent.status == "unavailable" and not absent.candidates

    publish(tmp_path, 15, quote(15))
    selection = api.read_win_rank_selection(race, prices, False, now=at(12, 46))
    assert selection.status == "evaluated" and selection.expires_at == at(12, 55)
    assert [(horse.horse_number, horse.model_rank, horse.market_rank) for horse in selection.candidates] == [
        (8, 1, 8), (9, 1, 9), (10, 1, 10),
    ]
    assert api.read_win_rank_selection(race, prices, False, now=at(12, 55)).status == "expired"

    scratched = {key: value for key, value in prices.items() if key[1] != 1}
    assert api.read_win_rank_selection(race, scratched, False, now=at(12, 46)).reason == "field_changed"
    race.win_odds_observed_at = at(12, 47)
    assert api.read_win_rank_selection(race, prices, False, now=at(12, 48)).status == "evaluated"
    key = next(key for key in prices if key[1] == 1)
    moved = api.read_win_rank_selection(race, {**prices, key: 4}, False, now=at(12, 48))
    assert moved.reason == "odds_changed" and not moved.candidates
    race.post_time += dt.timedelta(minutes=1)
    assert api.read_win_rank_selection(race, prices, False, now=at(12, 48)).reason == "post_time_changed"


def test_win_rank_uses_all_prices_with_minimum_tied_ranks():
    field = [(1, .30, 4.), (2, .25, 9.), (3, .15, 12.), (4, .15, 12.), (5, .10, 20.),
             (6, .02, 5.), (7, .02, 6.), (8, .01, 7.)]
    rows = [{"horse_id": f"horse-{n}", "horse_number": n, "win_probability": p,
             "official_win_odds": odds, "win_expected_return": p * odds} for n, p, odds in field]
    assert [(horse.horse_number, horse.model_rank, horse.market_rank)
            for horse in api._win_rank_candidates(rows)] == [(2, 2, 5), (3, 3, 6), (4, 3, 6)]


def test_t90_place_rule_enforces_boundaries_ties_and_price_coverage():
    def row(number, p, low, high):
        return {"horse_id": f"horse-{number}", "horse_number": number, "place_probability": p,
                "official_place_low": low, "official_place_high": high}

    def decide(rows, time=at(11, 31)):
        return api._t90_place_selection(rows, decided=time, post=POST)

    assert decide([row(1, .5, 2, 2.4), row(2, .4499, 8, 12)]).candidate is None
    assert decide([row(2, .45, 2.5, 3)]).candidate.horse_number == 2
    ranks = [row(3, .5, 2.4, 3.2), row(2, .65, 2, 2), row(1, .65, 2, 2)]
    assert decide(ranks).candidate.horse_number == 1
    assert decide(ranks + [row(4, .2, None, None)]).status == "odds_unavailable"
    assert decide([row(4, None, 2, 3)]).status == "unsupported_field"
    assert decide(ranks, at(12)).status == "outside_slot"


def test_prices_before_model_after_slot_and_missing_are_rejected(tmp_path):
    prepare(tmp_path, computed=at(10, 1))
    for offset, raw in [(None, quote(None)), (90, quote(90,time=at(12, 1))), (5, quote(5, missing=True))]:
        with pytest.raises(ValueError):
            publish(tmp_path, offset, raw)


def test_cutover_preserves_the_earlier_slot_window(tmp_path):
    prepare(tmp_path, activated=at(12, 25))
    with pytest.raises(ValueError, match="STABLE_SLOT_NOT_ACTIVE"):
        publish(tmp_path, 60, quote(60))
    new = publish(tmp_path, 30, quote(30))
    assert new["slot"] == "t30"


def test_turf_cutover_keeps_saved_slots_bound_to_their_original_model(tmp_path):
    prepare(tmp_path)
    prior = quote(90)
    issued = publish(tmp_path, 90, prior)
    prepare(tmp_path, model=forecast.TURF_MODEL)
    path = (tmp_path / "artifacts/source-exclusive180/service" / DAY.isoformat()
            / "automatic184" / prior["event_key"] / slots.DECISION)
    assert slots.read_decision(tmp_path, path, DAY, RID, 90, now=at(12)) == issued
    assert publish(tmp_path, 60, quote(60))["model_version"] == forecast.TURF_MODEL


def test_turf_identity_cutover_keeps_prior_season_slot_history(tmp_path):
    prepare(tmp_path, model=forecast.SEASON_MODEL)
    prior = quote(90)
    issued = publish(tmp_path, 90, prior)
    prepare(tmp_path, model=forecast.TURF_IDENTITY_MODEL)
    path = (tmp_path / "artifacts/source-exclusive180/service" / DAY.isoformat()
            / "automatic184" / prior["event_key"] / slots.DECISION)
    assert slots.read_decision(tmp_path, path, DAY, RID, 90, now=at(12)) == issued
    assert publish(tmp_path, 60, quote(60))["model_version"] == forecast.TURF_IDENTITY_MODEL
