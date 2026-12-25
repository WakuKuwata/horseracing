import datetime as dt
import json
from types import SimpleNamespace

import pytest
from horseracing_api import body_weight_forecast as own
from horseracing_api import purchase_candidates as api
from horseracing_eval import stable_slots as slots

from .test_stable_slots import DAY, FIELD, POST, RID, at, prepare, publish, quote, write

NOW, SHA = POST - dt.timedelta(minutes=20), "9" * 64
PLACES = {
    number: (0.055 + 0.01 * (number - 1), 0.11 + 0.02 * (number - 1), 0.165 + 0.03 * (number - 1))
    for number in range(1, 11)
}


@pytest.fixture
def shown(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ROOT", tmp_path)
    prepare(tmp_path)
    receipt = publish(tmp_path, 30, quote(30))
    race = SimpleNamespace(
        race_date=DAY, race_id=RID, track_type="芝", post_time=POST, win_odds_observed_at=None
    )
    base = own.home(tmp_path)

    def save(**changes):
        write(
            base / DAY.isoformat() / f"{RID}.json",
            {
                "schema": own.SCHEMA,
                "model_version": own.MODEL,
                "race_id": RID,
                "race_date": DAY.isoformat(),
                "post_at": POST.isoformat(),
                "weights_observed_at": at(11, 58).isoformat(),
                "computed_at": at(12).isoformat(),
                "release_sha": SHA,
                "parent_model": receipt["model_version"],
                "parent_forecast_sha": receipt["forecast_sha"],
                "target_market_prices_used": False,
                "horses": [
                    {
                        "horse_id": h,
                        "horse_number": n,
                        "win_probability": PLACES[n][0],
                        "top2_probability": PLACES[n][1],
                        "top3_probability": PLACES[n][2],
                    }
                    for h, n in sorted(FIELD)
                ],
                **changes,
            },
            "forecast_sha",
        )

    def activate(**changes):
        write(
            base / "releases/2026-07-01/active.json",
            {
                "release_sha": SHA,
                "effective_date": "2026-11-01",
                "valid_until": "2027-01-01",
                **changes,
            },
            "active_sha",
        )

    return SimpleNamespace(
        save=save,
        activate=activate,
        base=base,
        receipt=receipt,
        panel=lambda now=NOW: api.read_candidates(race, dict.fromkeys(FIELD), False, now=now),
    )


def morning(panel):
    return (
        panel.market_ev.model_version != own.MODEL
        and "bodyweight" not in panel.market_ev.logic_version
    )


@pytest.mark.parametrize(
    "version",
    [
        own.CARRY_MODEL,
        own.RUNS_MODEL,
        own.READING_MODEL,
        own.YEARS_MODEL,
        own.ABILITY_MODEL,
        own.PEOPLE_MODEL,
        own.OLD_MIX_MODEL,
        own.RACE_NET_MODEL,
    ],
)
def test_the_version_is_the_one_made_from_this_mornings_forecast(shown, monkeypatch, version):
    """Each version is read only over its own morning version, from its own folder; never another's."""
    morning_model = shown.receipt["model_version"]
    monkeypatch.setitem(own.VERSIONS, version, ("carry", morning_model))
    shown.activate()
    shown.save()
    assert morning(shown.panel())  # a v37 file does not serve a v38 morning
    carry = own.home(shown.base.parents[2], version)
    shown.base.rename(carry)
    assert morning(shown.panel())  # nor does a file of the other version in the right folder
    path = carry / DAY.isoformat() / f"{RID}.json"
    value = json.loads(path.read_text())
    value.pop("forecast_sha")
    path.unlink()
    write(path, {**value, "model_version": version}, "forecast_sha")
    assert shown.panel().market_ev.model_version == version
    monkeypatch.setitem(own.VERSIONS, version, ("carry", "another"))
    assert morning(shown.panel())


def test_the_three_probabilities_and_the_return_are_the_remade_ones(shown):
    before = shown.panel()
    shown.activate()
    shown.save()
    after = shown.panel()
    assert morning(before) and after.market_ev.model_version == own.MODEL
    assert (
        after.market_ev.logic_version
        == f"jrdb-stable-slot-v1;t30;oddsobs=quote;bodyweight={at(11, 58).isoformat()}"
    )
    for h in after.market_ev.horses:
        win, top2, top3 = PLACES[h.horse_number]
        assert (h.top2_prob, h.top3_prob) == (top2, top3) and h.expected_return == pytest.approx(
            win * h.odds_used
        )
        assert h.exceeds_threshold == (h.expected_return > 1.2)
    assert [h.odds_used for h in after.market_ev.horses] == [
        h.odds_used for h in before.market_ev.horses
    ]
    assert after.slots == before.slots  # the saved slot records and purchase candidates never move


@pytest.mark.parametrize(
    "changes",
    [
        {"parent_forecast_sha": "8" * 64},
        {"release_sha": "8" * 64},
        {"computed_at": POST.isoformat()},
        {"post_at": at(14).isoformat()},
        {"model_version": "another"},
        {"target_market_prices_used": True},
        {"weights_observed_at": at(12, 30).isoformat()},
        {"horses": []},
    ],
)
def test_any_doubt_keeps_the_morning_values(shown, changes):
    shown.activate()
    shown.save(**changes)
    assert morning(shown.panel())


def test_it_is_used_only_while_activated_and_after_it_was_made(shown):
    shown.save()
    assert morning(shown.panel())
    shown.activate(effective_date="2026-12-01")
    assert morning(shown.panel())
    shown.activate()
    assert not morning(shown.panel())
    assert slots.instant(shown.panel().market_ev.computed_at.isoformat()) >= at(12)
    write(shown.base / "releases/2026-07-01/stop.json", {"stop_from": DAY.isoformat()}, "stop_sha")
    assert morning(shown.panel())


def test_a_broken_file_keeps_the_morning_values(shown):
    shown.activate()
    shown.save()
    path = shown.base / DAY.isoformat() / f"{RID}.json"
    path.write_text(path.read_text().replace("0.055", "0.056"))
    assert morning(shown.panel())
