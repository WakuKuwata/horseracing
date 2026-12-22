import datetime as dt
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from horseracing_scrape.jra import navigate
from horseracing_scrape.jra.parse.odds import parse_win_odds
from scripts import jrdb_10am_purchase_live as live
from scripts.tests.test_source_exclusive180_official import DAY, RID, raw


def test_capture_accepts_fresh_official_minutes_and_retries_stale_page(monkeypatch):
    nominal = live.nominal_time(DAY)
    current = nominal - dt.timedelta(seconds=1)
    second = RID[:-2] + "12"
    responses = {RID: [nominal - dt.timedelta(minutes=6), nominal - dt.timedelta(minutes=1)],
                 second: [nominal - dt.timedelta(minutes=2)]}
    sent = []

    def clock():
        return current

    def sleep(seconds):
        nonlocal current
        current += dt.timedelta(seconds=seconds)

    def post(url, cname, *, kind):
        nonlocal current
        sent.append(cname)
        stamp = responses[cname].pop(0)
        current = max(current + dt.timedelta(seconds=10), stamp)
        return SimpleNamespace(fetched_at=current, official_at=stamp, race_id=cname, kind="current")

    class FakeWalk:
        def __init__(self, fetcher, *, date):
            pass

        def day_pages(self, route):
            return [(SimpleNamespace(venue_code="05"), SimpleNamespace(text="links"))]

    monkeypatch.setattr(navigate, "Walker", FakeWalk)
    monkeypatch.setattr(navigate, "race_links", lambda _: [SimpleNamespace(url="jra", cname=k, label=k) for k in responses])
    monkeypatch.setattr(navigate, "odds_cname_race_no", lambda key: int(key[-2:]))
    collector = SimpleNamespace(fetcher=SimpleNamespace(post=post), _response=lambda response, _: response,
                                _parse=lambda kind, response, day: response)
    accepted, audit = live.capture_quotes(collector, DAY, {RID: nominal+dt.timedelta(hours=3), second: nominal+dt.timedelta(hours=4)},
                                          nominal, clock, sleep=sleep)
    assert sent == [RID, second, RID]
    assert set(accepted) == {RID, second}
    assert audit[RID]["official_at"] == (nominal - dt.timedelta(minutes=1)).isoformat()
    assert audit[second]["status"] == "MORNING_QUOTE_CAPTURED"
    assert audit[second]["official_at"] == (nominal - dt.timedelta(minutes=2)).isoformat()


def test_native_parser_uses_displayed_timestamp_and_training_window():
    nominal = live.nominal_time(DAY)
    html = raw("odds_tokyo11r_20261101_0822.sjis.html").decode("cp932")
    old = parse_win_odds(html, expected_date=DAY)
    exact = parse_win_odds(html.replace("8時22分", "10時00分"), expected_date=DAY)
    assert not live.exact_quote(old.official_at, nominal, nominal)
    assert live.exact_quote(exact.official_at, nominal+dt.timedelta(seconds=10), nominal)
    assert live.exact_quote(nominal-dt.timedelta(minutes=5), nominal, nominal)
    assert not live.exact_quote(nominal-dt.timedelta(minutes=5, seconds=1), nominal, nominal)
    assert not live.exact_quote(nominal+dt.timedelta(seconds=1), nominal, nominal)
    assert not live.exact_quote(exact.official_at, nominal+live.CAPTURE_END, nominal)
    assert not live.eligible(nominal + dt.timedelta(minutes=89), nominal)
    assert live.eligible(nominal + dt.timedelta(minutes=90), nominal)


def test_purchase_uses_nominal_lead_and_strict_threshold():
    nominal = live.nominal_time(DAY)
    post = nominal + dt.timedelta(minutes=90)
    p = pd.DataFrame({"race_id": [RID, RID], "horse_id": ["2021000001", "2021000002"],
                      "horse_number": [1, 2], "odds": [2.0, 9.0], "p_raw": [0.3, 0.31]})
    kyi = p.assign(k=0.1)

    class Booster:
        def feature_name(self):
            return ["lead", "k"]

        def predict(self, matrix, *, num_threads):
            assert matrix.lead.tolist() == [90.0, 90.0]
            return np.array([4.0, 4.0])

    recipe = {"JRDB_FEATURES": ["k"], "market_matrix": lambda frame, lead: pd.DataFrame({"lead": [lead] * len(frame)})}
    selected = live.paired_predictions(p, kyi, post, nominal, Booster(), recipe, ["lead", "k"], live.PURCHASE_RULE)
    assert [r["selected"] for r in selected] == [False, True]
    assert [r["odds"] for r in selected] == [2, 9]
    assert [r["morning_rank"] for r in selected] == [1, 2]
    assert [r["purchase_threshold"] for r in selected] == [1.20, 1.20]
    with pytest.raises(live.C.AutomationNotReady, match="TEN_AM_PAYOUT_FEATURES_INCOMPLETE"):
        live.paired_predictions(p, kyi.assign(k=np.nan), post, nominal, Booster(), recipe, ["lead", "k"], live.PURCHASE_RULE)


def test_popularity_threshold_uses_whole_fields_and_minimum_rank_for_ties():
    horses = pd.DataFrame({"race_id": [RID] * 11 + [RID[:-2] + "12"] * 10,
                           "odds": [*range(1, 10), 9, 11, *range(1, 11)]})
    score = pd.Series([1.20] * 8 + [1.21, 1.20, 1.40] + [1.21] * 9 + [1.41])
    rank, limit, selected = live.purchase_decisions(horses, score, live.PURCHASE_RULE)
    assert rank.tolist() == [*range(1, 10), 9, 11, *range(1, 11)]
    assert limit.tolist() == [1.20] * 10 + [1.40] + [1.20] * 9 + [1.40]
    assert selected.tolist() == [False] * 8 + [True, False, False] + [True] * 10


def test_winner_override_is_bound_to_saved_annual_winner_and_calibration():
    frame = pd.DataFrame({"p_raw": [0.55, 0.4]})
    corrected = frame.assign(p_raw=[0.57, 0.38])
    receipt = {"manifest": {"sha256": "fixture"}, "base_annual_promotion_sha": "annual", "base_calibration_exponent": 1.045513}
    release = {"winner_adjustment": receipt}
    calibration = {"exponent": 1.045513, "applied": True}
    blend = {"annual_winner_promotion_sha": "annual", "win_calibration_by_race": {RID: calibration}}
    prediction = SimpleNamespace(frame=frame, audit={"prediction_rows_sha": "base", "sk_blend": blend})
    winner = SimpleNamespace(predict=lambda base, _: (corrected, {"baseline_prediction_sha": "base"}))

    output, audit = live.adjusted_win_prediction(release, prediction, None, RID, winner)
    pd.testing.assert_frame_equal(output, corrected)
    assert audit["winner_adjustment"]["base_annual_promotion_sha"] == "annual"
    assert audit["winner_adjustment"]["release"] == receipt["manifest"]

    calibration["applied"] = False
    output, audit = live.adjusted_win_prediction(release, prediction, None, RID, winner)
    pd.testing.assert_frame_equal(output, frame)
    assert audit["winner_adjustment"]["status"] == "BASE_CALIBRATION_FALLBACK"

    blend["annual_winner_promotion_sha"] = "unexpected"
    with pytest.raises(live.C.AutomationNotReady, match="TEN_AM_WINNER_BASELINE_DIFFERS"):
        live.adjusted_win_prediction(release, prediction, None, RID, winner)
