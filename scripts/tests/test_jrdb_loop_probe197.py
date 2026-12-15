"""197 feature builders: lag-7 boundaries, self exclusion, roster independence. No fit, no I/O."""

import numpy as np
import pandas as pd

from scripts.jrdb_loop_probe197 import common as C
from scripts.jrdb_loop_probe197 import features_b as B
from scripts.jrdb_loop_probe197 import features_k as K
from scripts.jrdb_loop_probe197 import features_s as S


def _base(rows):
    frame = pd.DataFrame(rows)
    frame["race_date"] = frame.race_date.astype(str)
    return frame


def test_asof_sums_uses_only_sources_at_least_seven_days_old():
    source = pd.DataFrame({"k": [1.0, 1.0, 1.0], "_day": C.days(["2024-01-01", "2024-01-08", "2024-01-09"]), "v": [1.0, 10.0, 100.0]})
    target = pd.DataFrame({"k": [1.0, 1.0, 1.0, np.nan], "_day": C.days(["2024-01-07", "2024-01-08", "2024-01-15", "2024-01-15"])})
    out = C.asof_sums(source, target, "k", ["v"])[:, 0]
    # 01-07 -> cutoff 12-31 (nothing); 01-08 -> cutoff 01-01 (exactly 7 days: included); 01-15 -> cutoff 01-08
    assert out.tolist() == [0.0, 1.0, 11.0, 0.0]


def test_s_takes_latest_source_without_backfilling_and_ignores_future_values():
    base = _base(
        [
            {"race_id": "200701010101", "horse_id": "H1", "race_date": "2024-01-01"},
            {"race_id": "200701010102", "horse_id": "H1", "race_date": "2024-02-01"},
            {"race_id": "200701010103", "horse_id": "H1", "race_date": "2024-02-20"},
            {"race_id": "200701010104", "horse_id": "H1", "race_date": "2024-02-25"},
            {"race_id": "200701010105", "horse_id": "H1", "race_date": "2024-03-10"},
        ]
    )
    sed = base[C.KEYS].copy()
    for name in [*S.NUMERIC, *S.SINGLE, "race_pace", "uma_pace"]:
        sed[name] = np.nan
    sed["idm"] = [50.0, np.nan, 70.0, 80.0, 99.0]
    out, _ = S.build(base, sed)
    prev, mean3, max5 = (out[S.PREFIX + n].tolist() for n in ("prev_idm", "mean3_idm", "max5_idm"))
    assert np.isnan(prev[0])  # no history
    assert prev[1] == 50.0
    assert np.isnan(prev[2])  # latest source (02-01) is blank: never back-filled with the older 50
    assert mean3[2] == 50.0
    assert prev[3] == prev[2] or (np.isnan(prev[3]) and np.isnan(prev[2]))  # 02-20 is only 5 days old on 02-25
    assert prev[4] == 80.0 and mean3[4] == 75.0 and max5[4] == 80.0  # last three sources: blank, 70, 80
    changed = sed.copy()
    changed.loc[4, "idm"] = -1.0  # the target race's own value
    changed.loc[3, "idm"] = 5.0  # changes only targets >= 7 days later
    again, _ = S.build(base, changed)
    pd.testing.assert_frame_equal(out.iloc[:4], again.iloc[:4])
    changed = sed.copy()
    changed.loc[4, "idm"] = -1.0
    again, _ = S.build(base, changed)
    pd.testing.assert_frame_equal(out, again)


def test_k_roster_relatives_do_not_depend_on_base_membership():
    kyi = pd.DataFrame(
        {
            "race_id": ["R1"] * 3,
            "horse_id": ["A", "B", "C"],
            **{n: np.nan for n in [*K.NUMERIC, *K.RANKS, "pred_pace"]},
        }
    )
    kyi["idm"] = [60.0, 50.0, 40.0]
    kyi["kijun_odds"] = [2.0, 4.0, 8.0]
    full = pd.DataFrame({"race_id": ["R1"] * 3, "horse_id": ["A", "B", "C"], "odds": [2.0, 8.0, 8.0]})
    scratched = full.iloc[[0, 1]].reset_index(drop=True)  # horse C did not start
    a, _ = K.build(full, kyi)
    b, _ = K.build(scratched, kyi)
    cols = [K.PREFIX + "idm_rank_frac", K.PREFIX + "idm_minus_top", K.PREFIX + "log_odds_over_kijun"]
    pd.testing.assert_frame_equal(a.iloc[:2][cols], b[cols])
    assert a[K.PREFIX + "idm_rank_frac"].tolist() == [1 / 3, 2 / 3, 1.0]
    assert a[K.PREFIX + "idm_minus_top"].tolist() == [0.0, -10.0, -20.0]
    assert np.isclose(a[K.PREFIX + "log_odds_over_kijun"][1], np.log(2.0))


def _b_rows():
    rows = []

    def race(rid, day, horses):
        for number, (hid, won, q) in enumerate(horses, start=1):
            rows.append(
                {
                    "race_id": rid, "horse_id": hid, "race_date": day, "track_type": "芝", "dist_band": "mile",
                    "going": "良", "age": 3.0, "career_starts": 5.0, "won": won, "q": q,
                    "result_status": "finished", "horse_number": float(number),
                    "finish_order": 1.0 if won else float(number + 1), "field_size": float(len(horses)),
                    "race_ok": True, "complete_results": True,
                }
            )

    race("200701010101", "2024-01-01", [("X1", True, 0.6), ("Y1", False, 0.4)])
    race("200701010102", "2024-01-20", [("X2", False, 0.3), ("Y1", True, 0.7)])
    race("200701010103", "2024-02-10", [("X1", False, 0.5), ("X2", True, 0.5)])
    return _base(rows)


def test_b_excess_is_lagged_and_excludes_the_horse_itself():
    base = _b_rows()
    ukc = pd.DataFrame(
        {"horse_id": ["X1", "X2", "Y1"], "sire": ["SX", "SX", "SY"], "dam": ["D1|2010", "D2|2011", "D3|2012"], "damsire": [None, None, None]}
    )
    out, _ = B.build(base, ukc)
    n, exc = out[B.PREFIX + "sire_log1p_n"], out[B.PREFIX + "sire_exc_all"]
    last = base.index[base.race_id.eq("200701010103")]
    x1, x2 = last[0], last[1]
    # X1 on 02-10: SX progeny before 02-03 excluding X1 itself = X2's run on 01-20 (lost, q .3)
    assert np.isclose(n[x1], np.log1p(1)) and np.isclose(exc[x1], (0 - 0.3) / 51)
    # X2 on 02-10: excluding X2 itself = X1's run on 01-01 (won, q .6)
    assert np.isclose(n[x2], np.log1p(1)) and np.isclose(exc[x2], (1 - 0.6) / 51)
    first = base.index[base.race_id.eq("200701010101")]
    assert n[first[0]] == 0.0 and np.isnan(exc[first[0]])  # known sire, no history: count 0, rate unknown
    assert out[B.PREFIX + "damsire_log1p_n"].isna().all()  # unknown damsire stays unknown
    assert out[B.PREFIX + "dam_exc_all"].isna().all()  # no siblings ran


def test_b_ignores_future_results():
    base = _b_rows()
    ukc = pd.DataFrame({"horse_id": ["X1", "X2", "Y1"], "sire": ["SX", "SX", "SY"], "dam": [None] * 3, "damsire": [None] * 3})
    out, _ = B.build(base, ukc)
    flipped = base.copy()
    final = flipped.race_id.eq("200701010103")
    flipped.loc[final, "won"] = ~flipped.loc[final, "won"]
    flipped.loc[final, "finish_order"] = [1.0, 2.0]
    again, _ = B.build(flipped, ukc)
    pd.testing.assert_frame_equal(out, again)


def test_b2_hierarchical_shrinkage_and_first_surface_interaction():
    from scripts.jrdb_loop_probe197 import features_b2 as B2

    base = _b_rows()
    base["sire_line"], base["damsire_line"] = "L1", None
    ukc = pd.DataFrame({"horse_id": ["X1", "X2", "Y1"], "sire": ["SX", "SX", "SY"], "damsire": [None] * 3})
    out, _ = B2.build(base, ukc)
    last = base.index[base.race_id.eq("200701010103")]
    x1 = last[0]
    # X1 on 02-10 (cutoff 02-03), X1 itself excluded everywhere:
    #   sire SX others: X2 01-20 lost q .3 -> n1 w0 q.3 ; line L1 others: X2 (0,.3), Y1 01-01 (0,.4), Y1 01-20 (1,.7)
    # the line prior leaves out the sire's own progeny (X2): Y1 01-01 (0,.4), Y1 01-20 (1,.7)
    line = (1 - 1.1) / (2 + B2.K_LINE)
    expected = (0 - 0.3 + B2.K_ENTITY * line) / (1 + B2.K_ENTITY)
    assert np.isclose(out[B2.PREFIX + "sire_exc_h"][x1], expected)
    assert np.isclose(out[B2.PREFIX + "sire_progeny_log1p"][x1], np.log1p(1))
    assert np.isclose(out[B2.PREFIX + "own_log1p_n_surface"][x1], np.log1p(1))  # its own 01-01 turf run
    # nobody ran on dirt in this fixture: the other-surface rate, hence the preference, stays unknown
    assert np.isnan(out[B2.PREFIX + "sire_surface_pref"][x1]) and np.isnan(out[B2.PREFIX + "nohist_surface_x_sire_pref"][x1])
    assert out[B2.PREFIX + "lowcareer_x_sire_exc_distband"][x1] == 0.0  # career_starts 5: interaction switched off
    assert out[B2.PREFIX + "damsire_exc_h"].isna().all()
    flipped = base.copy()
    final = flipped.race_id.eq("200701010103")
    flipped.loc[final, "won"] = ~flipped.loc[final, "won"]
    flipped.loc[final, "finish_order"] = [1.0, 2.0]
    again, _ = B2.build(flipped, ukc)
    pd.testing.assert_frame_equal(out, again)


def test_raw_positions_follow_the_public_layouts():
    """Sentinel bytes at the spec positions: each field is read from exactly its own slice."""
    for kind, table, length in (("SED", {**S.NUMERIC, **S.SINGLE}, 374), ("KYI", {**K.NUMERIC, **K.RANKS}, 1022)):
        spans = sorted((pos, pos + size) for pos, size in table.values())
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False)), kind  # no overlap
        assert spans[-1][1] - 1 <= length
        record = bytearray(b" " * length)
        expected = {}
        for index, (name, (pos, size)) in enumerate(table.items(), start=1):
            value = str(index % 10 if size == 1 else index % (10 ** min(size, 2)))
            record[pos - 1 : pos - 1 + size] = value.rjust(size).encode()
            expected[name] = float(value)
        assert {name: C.number(bytes(record), pos, size) for name, (pos, size) in table.items()} == expected
    # spot checks against the published tables (sed_doc 第4版a / kyi_doc 第11版a)
    assert S.NUMERIC["idm"] == (183, 3) and S.NUMERIC["furi"] == (201, 3) and S.NUMERIC["agari_index"] == (229, 5)
    assert S.NUMERIC["last3f_lead_diff"] == (320, 3) and S.SINGLE["corner4_course"] == (370, 1)
    assert K.NUMERIC["idm"] == (55, 5) and K.NUMERIC["kijun_odds"] == (96, 5) and K.NUMERIC["ninki_index"] == (140, 5)
    assert K.NUMERIC["pred_ten_index"] == (359, 5) and K.RANKS["ichi_rank"] == (459, 2) and K.NUMERIC["manken_index"] == (535, 3)
    assert np.isnan(C.number(b"   ", 1, 3))


def test_sr_relatives_use_declared_peers_ties_and_unknowns():
    from scripts.jrdb_loop_probe197 import features_sr as SR

    signals = pd.DataFrame({"race_id": ["R"] * 5, "horse_id": list("ABCDE")})
    for name in SR.SIGNALS:
        signals[name] = np.nan
    signals["mean3_idm"] = [60.0, 60.0, 40.0, np.nan, 50.0]  # A and B tie at the top, D unknown
    rel = SR.relatives(signals).set_index("horse_id")
    pct, gap = rel[SR.PREFIX + "mean3_idm_peer_percentile"], rel[SR.PREFIX + "mean3_idm_minus_best_other"]
    assert np.isclose(pct["A"], (2 + 0.5 * 1) / 3) and np.isclose(pct["C"], 0.0) and np.isclose(pct["E"], 1 / 3)
    assert gap["A"] == 0.0 and gap["C"] == -20.0 and gap["E"] == -10.0  # tie at the top: the best other equals self
    assert np.isnan(pct["D"]) and np.isnan(gap["D"])
    cover = rel[SR.PREFIX + "idm_peer_coverage"]
    assert np.isclose(cover["A"], 3 / 4) and np.isclose(cover["D"], 4 / 4)
    signals.loc[1, "mean3_idm"] = 55.0  # now A is the unique best: gap to the second best
    assert SR.relatives(signals).set_index("horse_id")[SR.PREFIX + "mean3_idm_minus_best_other"]["A"] == 5.0
    assert rel[SR.PREFIX + "prev_idm_peer_percentile"].isna().all()  # nobody has a value


def test_sr_scratched_declared_horse_is_a_peer_and_future_is_ignored():
    from scripts.jrdb_loop_probe197 import features_sr as SR

    rows = [
        {"race_id": "200701010101", "horse_id": "A", "race_date": "2024-01-01"},
        {"race_id": "200701010102", "horse_id": "B", "race_date": "2024-01-01"},
        {"race_id": "200701010103", "horse_id": "C", "race_date": "2024-01-01"},
        {"race_id": "200701010110", "horse_id": "A", "race_date": "2024-02-01"},
        {"race_id": "200701010110", "horse_id": "B", "race_date": "2024-02-01"},
    ]
    base = _base(rows)
    sed = base[C.KEYS].copy()
    for name in ("idm", "agari_index", "ten_index", "pace_index"):
        sed[name] = [50.0, 60.0, 70.0, 1.0, 2.0]
    # C is declared for the 02-01 race in the KYI but did not start (absent from base)
    roster = pd.concat([base[C.KEYS], pd.DataFrame({"race_id": ["200701010110"], "horse_id": ["C"]})], ignore_index=True)
    out, audit = SR.build(base, sed, roster)
    last = out.iloc[3:]
    assert audit["roster_not_in_base"] == 1
    assert last[SR.PREFIX + "mean3_idm_minus_best_other"].tolist() == [-20.0, -10.0]  # best other is scratched C (70)
    assert last[SR.PREFIX + "mean3_idm_peer_percentile"].tolist() == [0.0, 0.5]
    changed = sed.copy()
    changed.loc[3:, "idm"] = [999.0, -999.0]  # the target race's own figures
    again, _ = SR.build(base, changed, roster)
    pd.testing.assert_frame_equal(out, again)
