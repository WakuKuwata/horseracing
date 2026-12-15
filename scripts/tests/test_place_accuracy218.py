"""218: place-head research evaluation — labels, the paired BCE difference and its interval."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.place_accuracy218 import evaluate as E
from scripts.place_accuracy218 import fit as F


def frame(p, days=6, races_per_day=3, field=8, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(days):
        for r in range(races_per_day):
            order = rng.permutation(field) + 1
            for h in range(field):
                rows.append(
                    {
                        "race_id": f"r{d:02d}{r}",
                        "horse_id": f"h{d}{r}{h}",
                        "horse_number": h + 1,
                        "race_date": f"2024-01-{d + 1:02d}",
                        "finish_order": float(order[h]),
                        "result_status": "finished",
                        "field_size": field,
                    }
                )
    out = pd.DataFrame(rows)
    out["p"] = p if np.ndim(p) else np.full(len(out), p)
    out["y"] = F.labels_of(out, "top2")
    out["day"] = out.race_date
    return out


def test_labels_count_only_finishers_inside_the_cutoff():
    rows = pd.DataFrame(
        {
            "result_status": [
                "finished",
                "finished",
                "finished",
                "stopped",
                "disqualified",
            ],
            "finish_order": [1.0, 2.0, 3.0, np.nan, 1.0],
        }
    )
    assert F.labels_of(rows, "top2").tolist() == [1, 1, 0, 0, 0]
    assert F.labels_of(rows, "top3").tolist() == [1, 1, 1, 0, 0]


def test_bce_matches_the_definition_and_survives_the_edges():
    assert E.bce([0.25, 0.25], [1, 0]) == pytest.approx([-np.log(0.25), -np.log(0.75)])
    assert np.isfinite(E.bce([0.0, 1.0], [1, 0])).all()


def test_identical_arms_have_zero_difference_and_zero_spread():
    base = [frame(0.25, seed=1), frame(0.25, seed=1)]
    got = E.paired(base, [f.copy() for f in base])
    assert got["point"] == 0.0 and got["bundle_sd"] == 0.0 and got["sampling_se"] == 0.0
    assert E.total_interval(got) == {
        "low": 0.0,
        "high": 0.0,
        "se_total": 0.0,
        "seed_pad": 0.0,
    }


def test_a_better_candidate_is_negative_and_uses_starters_as_the_denominator():
    base = frame(0.25, seed=2)
    truth = base.y.to_numpy()
    better = base.assign(p=np.where(truth == 1, 0.4, 0.2))
    got = E.paired([better, better], [base, base])
    expected = float(np.mean(E.bce(better.p, truth) - E.bce(base.p, truth)))
    assert got["point"] == pytest.approx(expected) and got["point"] < 0
    assert (
        got["horses"] == len(base)
        and got["races"] == base.race_id.nunique()
        and got["days"] == 6
    )


def test_rows_must_pair_exactly():
    base = frame(0.25, seed=3)
    with pytest.raises(ValueError, match="PAIRED_ROWS_DIFFER"):
        E.paired([base, base], [base, base.iloc[::-1].reset_index(drop=True)])


def test_retraining_spread_widens_the_interval_by_the_bundle_sd_not_by_seed_count():
    base = frame(0.25, seed=4)
    truth = base.y.to_numpy()
    a = base.assign(p=np.where(truth == 1, 0.30, 0.24))
    b = base.assign(p=np.where(truth == 1, 0.27, 0.25))
    got = E.paired([a, b, a, b, a], [base] * 5)
    wide = E.total_interval(got)
    pad = 2.7764451 * got["bundle_sd"] / 5**0.5  # Student-t, 4 degrees of freedom
    assert wide["seed_pad"] == pytest.approx(pad, rel=1e-6)
    assert wide["high"] == pytest.approx(
        got["point"] + np.hypot(got["sampling_high"] - got["point"], pad)
    )
    assert wide["high"] > got["sampling_high"] and wide["low"] < got["sampling_low"]


def test_a_mask_restricts_rows_before_the_ratio_is_taken():
    base = frame(0.25, seed=5)
    truth = base.y.to_numpy()
    cand = base.assign(p=np.where(truth == 1, 0.4, 0.2))
    first_day = lambda f: (f.day == "2024-01-01").to_numpy()  # noqa: E731
    got = E.paired([cand, cand], [base, base], mask=first_day)
    assert got["days"] == 1 and got["horses"] == 24


def test_three_way_guard_reads_the_margin_from_the_interval():
    base = frame(0.25, seed=6)
    truth = base.y.to_numpy()
    worse = base.assign(p=np.where(truth == 1, 0.10, 0.40))
    assert E.three_way(E.paired([worse, worse], [base, base]))["state"] == "FAIL"
    assert (
        E.three_way(E.paired([base, base], [base.copy(), base.copy()]))["state"]
        == "PASS"
    )


def test_normalise_sums_to_the_target_and_caps_at_one():
    base = frame(0.25, days=1, races_per_day=1, field=5, seed=7)
    got = E.normalise(base.assign(p=[0.9, 0.5, 0.05, 0.03, 0.02]), 2.0)
    assert got.p.sum() == pytest.approx(2.0) and got.p.max() <= 1.0
    assert got.p.tolist()[0] == 1.0 and got.p.tolist()[1] == pytest.approx(
        1.0 * 0.5 / 0.6
    )
    same = E.normalise(base.assign(p=[0.5, 0.5, 0.4, 0.3, 0.3]), 2.0)
    assert same.p.tolist() == pytest.approx([0.5, 0.5, 0.4, 0.3, 0.3])


def test_order_rate_counts_whole_races():
    top2 = frame(0.3, days=1, races_per_day=2, field=4, seed=8)
    top3 = top2.assign(p=0.4)
    win = top2[["race_id", "horse_id"]].assign(p_raw=0.1)
    assert E.order_rate(top2, top3, win) == 1.0
    win.loc[0, "p_raw"] = (
        0.35  # one horse breaks win <= top2: its whole race is withheld
    )
    assert E.order_rate(top2, top3, win) == 0.5


def test_null_false_confirmation_rate_stays_inside_the_budget():
    """Day effects shared by every bundle + independent retraining offsets, true effect 0."""
    rng = np.random.default_rng(20261214)
    days, k, hits, runs = 120, 5, 0, 400
    keys = [f"2024-{1 + d // 28:02d}-{1 + d % 28:02d}" for d in range(days)]
    den = np.full(days, 100.0)
    for _ in range(runs):
        day_effect = rng.normal(0, 1.0, days)
        nums = np.array(
            [
                day_effect + rng.normal(0, 0.5, days) + rng.normal(0, 0.08) * 100 / 10
                for _ in range(k)
            ]
        )
        points = nums.sum(axis=1) / den.sum()
        boot = E.race_block_ratio_bootstrap_ci_v1(
            nums.mean(axis=0), den, keys, alpha=0.0125, b=1000, seed=1
        ).row(0)
        result = {
            "alpha": 0.0125,
            "by_bundle": list(points),
            "point": float(points.mean()),
            "bundle_sd": float(points.std(ddof=1)),
            "sampling_se": float(np.std(boot.replicates, ddof=1)),
            "sampling_low": boot.ci_low,
            "sampling_high": boot.ci_high,
        }
        hits += E.total_interval(result)["high"] < 0
    assert hits / runs <= 0.02  # nominal one-sided 0.00625


def test_an_empty_stratum_is_reported_as_no_rows_not_scored():
    base = frame(0.25, seed=9)
    assert E.paired([base, base], [base, base], mask=E.size_mask("<=4")) is None
    assert E.three_way(None) == {"state": "NO_ROWS"}


def _amendment_files(tmp_path, monkeypatch, body):
    import hashlib
    import json

    here, art = tmp_path / "here", tmp_path / "art"
    (art / "evaluation").mkdir(parents=True)
    here.mkdir()
    (art / "evaluation/old.json").write_text("verdict")
    (here / "protocol.hash.txt").write_text("p" * 64)
    value = {
        "amends_protocol_sha": "p" * 64,
        "prior_verdicts": {"old.json": hashlib.sha256(b"verdict").hexdigest()},
        **body,
    }
    raw = json.dumps(value).encode()
    (here / "amendment-v2.json").write_bytes(raw)
    (here / "amendment-v2.hash.txt").write_text(hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(E, "HERE", here)
    monkeypatch.setattr(F, "ART", art)
    return here, art


def test_an_amendment_is_refused_when_it_or_what_it_follows_has_changed(
    tmp_path, monkeypatch
):
    here, art = _amendment_files(tmp_path, monkeypatch, {"x": 1})
    assert E.amendment("v2")["x"] == 1
    (art / "evaluation/old.json").write_text("verdict rewritten")
    with pytest.raises(ValueError, match="PRIOR_VERDICT_CHANGED"):
        E.amendment("v2")
    (art / "evaluation/old.json").write_text("verdict")
    (here / "protocol.hash.txt").write_text("q" * 64)
    with pytest.raises(ValueError, match="AMENDMENT_PROTOCOL_DIFFERS"):
        E.amendment("v2")
    (here / "amendment-v2.json").write_text("{}")
    with pytest.raises(ValueError, match="AMENDMENT_CHANGED"):
        E.amendment("v2")


def test_the_v2_amendment_touches_nothing_but_the_win_model_of_the_order_guard():
    import json

    value = json.loads((E.HERE / "amendment-v2.json").read_text())
    assert (
        value["amends_protocol_sha"]
        == (E.HERE / "protocol.hash.txt").read_text().strip()
    )
    assert set(value["guards"]) == {"order"} and set(value["guards"]["order"]) == {
        "win",
        "rule",
    }
    assert not {"confirmation", "windows", "bundles", "metric", "candidates"} & set(
        value
    )
    used = value["submissions"]
    assert sorted(used["this_amendment"].values()) == [
        used["used_before"] + 1,
        used["used_before"] + 2,
    ]
    assert (
        max(used["this_amendment"].values())
        <= used["annual_max"]
        == (E.PROTOCOL["confirmation"]["annual_budget"]["max_submissions_per_year"])
    )
    assert (
        set(value["arms"]) == {"top2", "top3"} and len(set(value["arms"].values())) == 1
    )
    assert value["guards"]["order"]["win"]["renormalised"] is False


def test_the_adopted_win_model_is_a_half_blend_of_seed_means_without_renormalising(
    monkeypatch,
):
    from scripts.jrdb_loop_probe197 import evaluate as E197
    from scripts.place_accuracy218 import run as R

    base = frame(0.0, days=1, races_per_day=1, field=4, seed=10)
    base = base.assign(won=(base.finish_order == 1).astype(int), odds=5.0)
    binary = {1: [0.6, 0.4, 0.2, 0.2], 2: [0.4, 0.4, 0.2, 0.2]}  # sums to 1.2
    cond = {1: [0.4, 0.3, 0.2, 0.1], 2: [0.4, 0.3, 0.2, 0.1]}
    monkeypatch.setattr(
        E197, "native112", lambda year, seed: base.assign(p_raw=binary[seed], seed=seed)
    )
    monkeypatch.setattr(
        E197,
        "out_dir",
        lambda arm, year, seed: Path(f"{arm}/{seed}"),
    )
    monkeypatch.setattr(
        E197.pd,
        "read_parquet",
        lambda path: base.assign(p_raw=cond[int(str(path).split("/")[1])]),
    )
    spec = {"arm": "S+K", "weights": {"native112": 0.5, "parent": 0.5}, "seeds": [1, 2]}
    got = R._win_adopted(spec, [2024]).sort_values("horse_number")
    assert got.p_raw.tolist() == pytest.approx([0.45, 0.35, 0.2, 0.15])
    assert got.p_raw.sum() == pytest.approx(1.15) and len(got) == 4
    monkeypatch.setitem(spec, "weights", {"native112": 0.4, "parent": 0.6})
    with pytest.raises(ValueError, match="AMENDMENT_WEIGHTS_DIFFER"):
        R._win_adopted(spec, [2024])


def test_the_win_model_refuses_a_file_of_another_seed(monkeypatch):
    from scripts.jrdb_loop_probe197 import evaluate as E197
    from scripts.place_accuracy218 import run as R

    base = frame(0.1, days=1, races_per_day=1, field=4, seed=11)
    base = base.assign(won=(base.finish_order == 1).astype(int), odds=5.0, p_raw=0.2)
    monkeypatch.setattr(E197, "native112", lambda year, seed: base.assign(seed=seed))
    monkeypatch.setattr(E197, "out_dir", lambda arm, year, seed: Path("x"))
    monkeypatch.setattr(E197.pd, "read_parquet", lambda path: base.assign(seed=9))
    spec = {"arm": "S+K", "weights": {"native112": 0.5, "parent": 0.5}, "seeds": [1, 2]}
    with pytest.raises(ValueError, match="WIN_SEED_IDENTITY_DIFFERS"):
        R._win_adopted(spec, [2024])


def test_pinned_inputs_must_keep_their_bytes(tmp_path, monkeypatch):
    import hashlib

    from scripts.place_accuracy218 import run as R

    monkeypatch.setattr(F, "ROOT", tmp_path)
    (tmp_path / "a.parquet").write_bytes(b"one")
    files = {"a.parquet": hashlib.sha256(b"one").hexdigest()}
    R._pinned(files)
    (tmp_path / "a.parquet").write_bytes(b"two")
    with pytest.raises(ValueError, match="AMENDMENT_INPUT_CHANGED"):
        R._pinned(files)


def test_a_submission_is_written_once(tmp_path, monkeypatch, capsys):
    from scripts.place_accuracy218 import run as R

    monkeypatch.setattr(F, "ART", tmp_path)
    R.save("confirm-x", {"verdict": "NOT_CONFIRMED"}, once=True)
    R.save("confirm-x", {"verdict": "NOT_CONFIRMED"}, once=True)  # same bytes: allowed
    with pytest.raises(ValueError, match="SUBMISSION_RESULT_DIFFERS"):
        R.save("confirm-x", {"verdict": "CONFIRMED"}, once=True)
    assert "NOT_CONFIRMED" in (tmp_path / "evaluation/confirm-x.json").read_text()


def test_order_is_joined_by_key_and_refuses_rows_that_could_hide_a_violation():
    top2 = frame(0.3, days=1, races_per_day=2, field=4, seed=12)
    top3 = top2.assign(p=0.4)
    win = top2[["race_id", "horse_id", "horse_number"]].assign(p_raw=0.1)
    win.loc[0, "p_raw"] = 0.35
    shuffled = win.sample(frac=1, random_state=0).reset_index(drop=True)
    assert E.order_rate(top2, top3, shuffled) == E.order_rate(top2, top3, win) == 0.5
    detail = E.order_breakdown(top2, top3, shuffled)
    assert detail["races_win_above_top2"] == detail["races_any"] == 1
    assert detail["races_top2_above_top3"] == 0 and detail["share_any"] == 0.5
    assert detail["max_gap_win_minus_top2"] == pytest.approx(0.05)
    extra = pd.concat([win, win.iloc[[0]].assign(horse_id="other")], ignore_index=True)
    cases = {
        "ORDER_ROWS_DIFFER": [
            win.iloc[1:],
            extra,
            win.assign(horse_id=win.horse_id + "x"),
        ],
        "ORDER_KEYS_INVALID": [
            pd.concat([win.iloc[1:], win.iloc[[1]]]),
            win.assign(horse_id=win.horse_id.where(win.index != 0)),
        ],
        "ORDER_PROBABILITY_INVALID": [
            win.assign(p_raw=win.p_raw.where(win.index != 0)),
            win.assign(p_raw=win.p_raw.where(win.index != 0, 1.2)),
        ],
        "ORDER_HORSE_NUMBER_DIFFERS": [
            win.assign(horse_number=win.horse_number[::-1].to_numpy())
        ],
    }
    for code, frames in cases.items():
        for bad in frames:
            with pytest.raises(ValueError, match=code):
                E.order_rate(top2, top3, bad)
    with pytest.raises(ValueError, match="ORDER_PROBABILITY_INVALID"):
        E.order_rate(top2.assign(p=np.nan), top3, win)


def test_an_amendment_of_order_may_not_move_anything_else():
    from scripts.place_accuracy218 import run as R

    v1 = {
        "primary": {"point": -0.001},
        "guards": {"ece": {"state": "PASS"}, "order": {"state": "FAIL"}},
        "guards_failed": ["order"],
        "verdict": "NOT_CONFIRMED",
        "protocol_sha": "a",
    }
    v2 = {**v1, "guards": {**v1["guards"], "order": {"state": "PASS"}}}
    v2 |= {"guards_failed": [], "verdict": "CONFIRMED"}
    assert R._outside_order(v1) == R._outside_order(v2)
    moved = {**v2, "primary": {"point": -0.002}}
    assert R._outside_order(v1) != R._outside_order(moved)
    other = {**v2, "guards": {"ece": {"state": "FAIL"}, "order": {"state": "PASS"}}}
    assert R._outside_order(v1) != R._outside_order(other)


def _market_rows():
    from horseracing_training.market_ev import market_structure

    rows = pd.DataFrame(
        {
            "race_id": ["a"] * 3 + ["b"] * 2,
            "horse_id": ["h1", "h2", "h3", "h4", "h5"],
            "horse_number": [1.0, 2.0, 3.0, 1.0, 2.0],
            "odds": [2.0, 4.0, 8.0, 1.5, 3.0],
            "prev_odds": [9.0, 9.5, 7.0, 3.0, 2.0],
            "jrdb197_k_kijun_odds": [2.5, 0.0, 10.0, 2.0, 2.0],
            "age": [3, 4, 5, 3, 4],
        }
    )
    rows = market_structure(rows)
    rows["popularity"] = rows.odds_rank
    rows["jrdb197_k_log_odds_over_kijun"] = np.log(
        rows.odds / rows.jrdb197_k_kijun_odds.where(rows.jrdb197_k_kijun_odds.gt(0))
    )
    return rows


def test_swapping_the_price_rebuilds_the_market_columns_and_nothing_else():
    from scripts.place_accuracy218 import odds_timing as T

    rows = _market_rows()
    assert T.rebuilt_from_final(rows) == 5
    with pytest.raises(ValueError, match="MARKET_REBUILD_DIFFERS:q"):
        T.rebuilt_from_final(rows.assign(q=rows.q.where(rows.index != 0)))
    got = T.swap(
        rows, [8.0, 4.0, 2.0, 1.5, 3.0]
    )  # race a: favourite and outsider trade places
    assert got.odds_rank.tolist() == [3.0, 2.0, 1.0, 1.0, 2.0]
    assert got.popularity.tolist() == got.odds_rank.tolist()
    assert got.q.tolist()[:3] == pytest.approx(rows.q.tolist()[2::-1])
    assert got.jrdb197_k_log_odds_over_kijun[0] == pytest.approx(np.log(8.0 / 2.5))
    assert np.isnan(
        got.jrdb197_k_log_odds_over_kijun[1]
    )  # no reference price: stays missing
    for column in (
        "prev_odds",
        "jrdb197_k_kijun_odds",
        "age",
        "horse_id",
        "field_size",
    ):
        assert got[column].tolist() == rows[column].tolist()
    assert got.loc[3:, T.MARKET].equals(rows.loc[3:, T.MARKET])  # race b kept its price
    for bad in ([8.0, 4.0, 2.0, 1.5, np.nan], [8.0, 4.0, 2.0, 1.5, 0.9]):
        with pytest.raises(ValueError, match="PRICE_INVALID"):
            T.swap(rows, bad)


def test_the_reading_of_the_timing_check_follows_the_interval():
    from scripts.place_accuracy218 import odds_timing as T

    assert T.reading({"point": -0.001, "low": -0.002, "high": -0.0001}) == "SUPPORTED"
    assert T.reading({"point": -0.001, "low": -0.002, "high": 0.0002}) == "UNDECIDED"
    assert T.reading({"point": 0.0001, "low": -0.0005, "high": 0.0009}) == "UNDECIDED"
    assert T.reading({"point": 0.001, "low": 0.0, "high": 0.002}) == "AGAINST"
    assert T.overall(["SUPPORTED", "SUPPORTED"]) == "SUPPORTED"
    assert T.overall(["SUPPORTED", "UNDECIDED"]) == "UNDECIDED"
    assert T.overall(["SUPPORTED", "AGAINST"]) == "AGAINST"
    plan = T.plan()
    assert plan["main_price"] == "ten_post_1005" and set(plan["prices"]) == {
        "ten_post_1005",
        "ten",
        "judged",
    }


def test_ten_oclock_prices_keep_whole_fields_and_count_why_a_race_is_left_out():
    from scripts.place_accuracy218 import odds_timing as T

    def race(rid, n):
        return [(rid, f"{rid}-{i}") for i in range(n)]

    names = ("2024a", "2024b", "2024c", "2025d", "2025e", "2025f")
    target = pd.DataFrame(
        [row for rid in names for row in race(rid, 2)], columns=["race_id", "horse_id"]
    )
    quotes = pd.DataFrame(
        [
            ("2024a", "2024a-0", 2.0, 1005.0),  # used
            ("2024a", "2024a-1", 3.0, 1005.0),
            ("2024b", "2024b-0", 2.0, 1000.0),  # posted too early
            ("2024b", "2024b-1", 3.0, 1000.0),
            ("2024c", "2024c-0", 2.0, 1300.0),  # one starter has no record
            ("2025d", "2025d-0", np.inf, 1300.0),  # not a finite price
            ("2025d", "2025d-1", 3.0, 1300.0),
            ("2025e", "2025e-0", 2.0, 1300.0),  # two post times in one race
            ("2025e", "2025e-1", 3.0, 1310.0),
            ("2025f", "2025f-0", 2.0, 1275.0),  # 12:75 is not a time
            ("2025f", "2025f-1", 3.0, 1275.0),
            ("2025x", "2025x-0", 2.0, 1300.0),  # outside the target: ignored
        ],
        columns=["race_id", "horse_id", "price", "post"],
    )
    ten, late, counts = T.ten_prices(target, quotes)
    assert sorted(set(late.race_id)) == ["2024a"]
    assert sorted(set(ten.race_id)) == ["2024a", "2024b", "2025e", "2025f"]
    assert len(ten) == 8  # never a part of a field
    assert {k: v for k, v in counts["2024"].items() if v} == {
        "posted_before_1005": 1,
        "sed_record_missing": 1,
        "used_post_1005": 1,
    }
    assert {k: v for k, v in counts["2025"].items() if v} == {
        "post_time_invalid": 2,
        "price_blank_or_invalid": 1,
    }


def test_timing_comparison_is_zero_for_identical_arms_and_refuses_other_rows():
    from scripts.place_accuracy218 import odds_timing as T

    base = frame(0.25, seed=13)
    got = T.compare(base, base.copy())
    assert got["point"] == 0.0 and got["races"] == base.race_id.nunique()
    assert T.change(base, base, base, base)["point"] == 0.0
    with pytest.raises(ValueError, match="ARM_ROWS_DIFFER"):
        T.compare(base, base.assign(y=1 - base.y))
    with pytest.raises(ValueError, match="PROBABILITY_INVALID"):
        T.compare(base, base.assign(p=np.nan))


def test_a_fit_start_is_refused_once_the_budget_is_used(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "ART", tmp_path)
    monkeypatch.setattr(F, "fit_limit", lambda: 2)
    F.ledger("start", seed=1)
    F.ledger("end", seed=1)
    F.ledger("start", seed=2)
    with pytest.raises(ValueError, match="FIT_BUDGET_EXHAUSTED"):
        F.ledger("start", seed=3)
    F.ledger("end", seed=2)  # ends are always recorded
    assert len((tmp_path / "ledger.jsonl").read_text().splitlines()) == 4


def test_two_fetches_of_a_sed_day_fill_blanks_but_may_not_disagree():
    from scripts.place_accuracy218 import odds_timing as T

    def copy(prices, posts=(1005.0, 1005.0)):
        return pd.DataFrame(
            {
                "race_id": ["r", "r"],
                "horse_id": ["a", "b"],
                "price": prices,
                "post": posts,
            }
        )

    early, formal = copy([np.nan, np.nan]), copy([2.0, 3.5])
    assert T.merge_copies([early, formal]).price.tolist() == [2.0, 3.5]
    assert T.merge_copies([formal, early]).price.tolist() == [2.0, 3.5]
    with pytest.raises(ValueError, match="SED_COPIES_DIFFER:price"):
        T.merge_copies([formal, copy([2.0, 3.6])])
    with pytest.raises(ValueError, match="SED_COPIES_DIFFER:post"):
        T.merge_copies([formal, copy([2.0, 3.5], (1005.0, 1010.0))])
    with pytest.raises(ValueError, match="SED_COPIES_DIFFER:keys"):
        T.merge_copies([formal, formal.assign(horse_id=["b", "a"])])
