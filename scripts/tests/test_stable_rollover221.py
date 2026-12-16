"""221: 2027 年版の学習行の作り手の単体テスト(データに触れない部分)。"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import pandas as pd

from scripts.stable_rollover221 import flat_rows, ledger


def test_align_dtypes_casts_to_training_types_and_widens_missing_integers():
    rows = pd.DataFrame({"a": [1, 2], "b": [1.0, np.nan], "c": [3, 4]})
    out, changed = flat_rows.align_dtypes(rows.copy(), {"a": np.dtype("float64"), "b": np.dtype("int64"), "z": np.dtype("int64")})
    assert out["a"].dtype == np.float64
    assert out["b"].dtype == np.float64 and changed == {"b": "float64 (missing values)"}
    assert out["c"].dtype == np.int64


def test_compare_reports_bit_differences_and_treats_nan_as_equal():
    keys = flat_rows.KEYS
    base = pd.DataFrame({k: ["2026-10-31", "r1", "h1", 1][i:i + 1] * 2 for i, k in enumerate(keys)})
    base["horse_id"] = ["h1", "h2"]
    ref = base.assign(x=[1.0, np.nan], y=[0.1, 0.2])
    new = base.assign(x=[1.0, np.nan], y=[0.1, 0.2 + 1e-16 + 1e-15])
    ok, matched, bad = flat_rows.compare(ref, new, ["x", "y"])
    assert ok and matched == 2 and bad == {"y": 1}


def _member(acquired, races):
    return SimpleNamespace(acquired_at=acquired, variant="daily", races=races)


def test_resolve_bac_keeps_all_members_without_conflict_and_newest_on_conflict(monkeypatch):
    def by_race(member):
        return {rid: (SimpleNamespace(track_code=t, distance=d),) for rid, (t, d) in member.races.items()}

    monkeypatch.setattr(ledger.base, "_by_race", by_race)
    a = _member("2026-11-30T10:00", {"r1": (1, 1200), "r2": (2, 1800)})
    b = _member("2026-12-04T22:00", {"r1": (1, 1200), "r2": (2, 1800)})
    chosen, conflicts = ledger.resolve_bac([a, b])
    assert chosen == [a, b] and conflicts == {}

    c = _member("2026-12-04T22:00", {"r1": (2, 1200), "r2": (2, 1800)})
    chosen, conflicts = ledger.resolve_bac([a, c])
    assert chosen == [c] and list(conflicts) == ["r1"]
    assert conflicts["r1"][0]["track_distance"] == [2, 1200]


def test_resolve_bac_refuses_newest_member_missing_races(monkeypatch):
    def by_race(member):
        return {rid: (SimpleNamespace(track_code=t, distance=d),) for rid, (t, d) in member.races.items()}

    monkeypatch.setattr(ledger.base, "_by_race", by_race)
    a = _member("2026-11-30T10:00", {"r1": (1, 1200), "r2": (2, 1800)})
    c = _member("2026-12-04T22:00", {"r1": (2, 1200)})
    try:
        ledger.resolve_bac([a, c])
    except ValueError as error:
        assert "LEDGER221_NEWEST_BAC_INCOMPLETE" in str(error)
    else:
        raise AssertionError("expected refusal")


def test_covered_through_stops_at_the_first_unsettled_day():
    days = {
        "2026-11-07": {"status": "FORMAL"},
        "2026-11-08": {"status": "NO_ELIGIBLE_RACES"},
        "2026-11-14": {"status": "VENUES_INCOMPLETE"},
        "2026-11-15": {"status": "FORMAL"},
    }
    from datetime import date

    end, calendar = date(2026, 12, 24), date(2026, 12, 31)
    assert flat_rows.covered_through(days, end, calendar) == "2026-11-13"
    days["2026-11-14"] = {"status": "FORMAL"}
    # Every race day settled: closed days up to the requested end are covered too.
    assert flat_rows.covered_through(days, end, calendar) == "2026-12-24"
    assert flat_rows.covered_through(days, end, date(2026, 12, 20)) == "2026-12-20"
    days["2026-11-21"] = {"status": "NO_ENTRIES"}
    assert flat_rows.covered_through(days, end, calendar) == "2026-11-20"


def test_venue_check_requires_exactly_the_official_venues():
    from datetime import date

    day = date(2026, 12, 5)
    official = {day: {"06", "07", "09"}}
    full = pd.DataFrame({"venue_code": pd.array(["06", "07", "09", "06"], dtype="string")})
    assert flat_rows.venue_check(full, day, official) is None
    partial = full.iloc[:2]
    assert flat_rows.venue_check(partial, day, official) == {"official": ["06", "07", "09"], "entries": ["06", "07"]}
    assert flat_rows.venue_check(partial, date(2026, 10, 31), official) is None
    assert flat_rows.venue_check(partial, day, None) is None


def test_packet_align_casts_only_without_value_changes():
    from scripts.stable_rollover221 import packet

    old = pd.DataFrame({"a": np.array([1.0, 2.0]), "b": pd.array([True, False], dtype="boolean"), "z": [0, 0]})
    new = pd.DataFrame({"a": np.array([1, 2], dtype="int64"), "b": np.array([True, False]), "extra": [9, 9]})
    out, kept, columns, cast = packet.align(new, old)
    assert columns == ["a", "b"] and list(out.dtypes) == [old.a.dtype, old.b.dtype]
    assert set(cast) == {"a", "b"} and kept.equals(old[["a", "b"]])
    holes = pd.DataFrame({"a": [1.0, np.nan], "b": [True, False]})
    old_int = old.assign(a=np.array([1, 2], dtype="int64"))
    out, kept, _, cast = packet.align(holes, old_int)
    assert kept.a.dtype == np.float64 and out.a.dtype == np.float64 and "missing" in cast["a"]
    lossy = pd.DataFrame({"a": [1.5, 2.0], "b": [True, False]})
    old_int = old.assign(a=np.array([1, 2], dtype="int64"))
    try:
        packet.align(lossy, old_int)
    except ValueError as error:
        assert "PACKET221_LOSSY_CAST" in str(error)
    else:
        raise AssertionError("expected refusal")


def _workout_db(path, cha_versions):
    import sqlite3

    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE versions (kind TEXT, day TEXT, member_sha TEXT, rejected INTEGER);
        CREATE TABLE sources (kind TEXT, day TEXT, member_sha TEXT);
        CREATE TABLE rows_KYI (day TEXT, member_sha TEXT, race_id TEXT, horse_id TEXT, horse_number INTEGER);
        CREATE TABLE rows_CHA (day TEXT, member_sha TEXT, race_id TEXT, horse_number INTEGER, workout_date TEXT);
        CREATE TABLE rows_CYB (day TEXT, member_sha TEXT, race_id TEXT, horse_number INTEGER,
                               workout_index REAL, finish_index REAL);
        """
    )
    day = "2026-11-23"
    db.executemany("INSERT INTO rows_KYI VALUES (?, 'kyi', ?, ?, ?)",
                   [(day, "r1", "h1", 1), (day, "r2", "h2", 1)])
    for sha, rows in cha_versions.items():
        db.execute("INSERT INTO versions VALUES ('CHA', ?, ?, 0)", (day, sha))
        db.execute("INSERT INTO sources VALUES ('CHA', ?, ?)", (day, sha))
        db.executemany("INSERT INTO rows_CHA VALUES (?, ?, ?, ?, ?)", [(day, sha, *r) for r in rows])
    db.commit()
    db.close()


def test_db_workouts_uses_the_single_version_covering_the_card(tmp_path):
    rows = pd.DataFrame({
        "race_date": pd.array(["2026-11-23"] * 2, dtype="string"),
        "race_id": pd.array(["r1", "r2"], dtype="string"),
        "horse_id": pd.array(["h1", "h2"], dtype="string"),
        "horse_number": np.array([1, 1], dtype="int64"),
    })
    early = [("r2", 1, "2026-11-18")]
    full = [("r1", 1, "2026-11-19"), ("r2", 1, "2026-11-20")]
    _workout_db(tmp_path / "a.sqlite3", {"early": early, "full": full})
    out, chosen = flat_rows.db_workouts(rows, [("2026-11-23", "kyi")], tmp_path / "a.sqlite3")
    assert chosen == [["CHA", "2026-11-23", "full"]]
    assert out.cha_workout_days_ago.tolist() == [4, 3]

    # Two versions that both cover the card: ambiguous, so no workouts (the original rule).
    _workout_db(tmp_path / "b.sqlite3", {"one": full, "two": full})
    out, chosen = flat_rows.db_workouts(rows, [("2026-11-23", "kyi")], tmp_path / "b.sqlite3")
    assert chosen == [] and out.cha_workout_days_ago.isna().all()


def test_compare_treats_integer_and_float_storage_of_same_numbers_as_equal():
    base = pd.DataFrame({"race_date": ["2026-10-31"] * 2, "race_id": ["r1"] * 2, "horse_id": ["h1", "h2"], "horse_number": [1, 2]})
    ref = base.assign(x=np.array([3, 4], dtype="int64"))
    same = base.assign(x=np.array([3.0, 4.0]))
    other = base.assign(x=np.array([3.0, 4.5]))
    assert flat_rows.compare(ref, same, ["x"])[2] == {}
    assert flat_rows.compare(ref, other, ["x"])[2] == {"x": 1}


def test_turf_fit_split_bounds_refuse_calibration_rows_in_training():
    from scripts.stable_rollover221 import turf_fit

    rules = {"calibration_from": "2026-01-01", "results_through": "2026-12-24"}
    learn = pd.DataFrame({"race_date": ["2007-01-06", "2025-12-28"], "race_id": ["a", "b"]})
    tune = pd.DataFrame({"race_date": ["2026-01-04", "2026-12-20"], "race_id": ["c", "d"]})
    turf_fit._check_split(learn, tune, rules, "2007-01-01")
    late = learn.assign(race_date=["2007-01-06", "2026-01-04"])
    with pytest.raises(Exception, match="TURF221_SPLIT_BOUNDS"):
        turf_fit._check_split(late, tune, rules, "2007-01-01")
    future = tune.assign(race_date=["2026-01-04", "2026-12-26"])
    with pytest.raises(Exception, match="TURF221_SPLIT_BOUNDS"):
        turf_fit._check_split(learn, future, rules, "2007-01-01")


def _analogue_rows():
    return pd.DataFrame({
        "race_date": ["2024-01-06"] * 3 + ["2024-01-07"] * 3,
        "race_id": ["a"] * 3 + ["b"] * 3,
        "horse_id": list("pqrstu"),
        "horse_number": [1, 2, 3] * 2,
        "win": [1, 0, 0, 0, 1, 0],
        "top2": [1, 1, 0, 0, 1, 1],
        "top3": [1, 1, 1, 1, 1, 1],
    })


def test_analogue_losses_follow_the_three_definitions():
    from scripts.stable_rollover221 import turf_analogue as ta

    rows = _analogue_rows()
    p = np.array([[0.5, 0.7, 0.9], [0.3, 0.7, 0.9], [0.2, 0.6, 0.9]] * 2)
    units = ta.Losses(rows).units(p)
    np.testing.assert_allclose(units["winner_nll"][0], [-np.log(0.5), -np.log(0.3)])
    y = rows.top2.to_numpy(float)
    np.testing.assert_allclose(units["top2_bce"][0], -(y * np.log(p[:, 1]) + (1 - y) * np.log(1 - p[:, 1])))
    assert list(units["top3_bce"][1]) == [0, 0, 0, 1, 1, 1]


def test_analogue_difference_and_verdict():
    from scripts.stable_rollover221 import turf_analogue as ta

    rows = _analogue_rows()
    losses = ta.Losses(rows)
    strata = np.array(["2024-01-01", "2024-01-01"])
    a = np.array([[0.4, 0.6, 0.9], [0.3, 0.7, 0.9], [0.3, 0.7, 0.9]] * 2)
    same = ta.difference(losses, a, a, np.arange(2), strata)
    assert all(same[m]["delta"] == 0 and same[m]["ci95"] == [0.0, 0.0] for m in ta.METRICS)
    assert same["winner_nll"]["units"] == 2 and same["top2_bce"]["units"] == 6
    assert ta.verdict(same) == "INCONCLUSIVE"
    b = a.copy()
    b[[0, 4], 0] += 0.1
    better = ta.difference(losses, a, b, np.arange(2), strata)
    expected = (np.log(0.4) - np.log(0.5) + np.log(0.3) - np.log(0.4)) / 2
    np.testing.assert_allclose(better["winner_nll"]["delta"], expected)
    worse = {m: {"ci95": [0.001, 0.002]} for m in ta.METRICS}
    good = {m: {"ci95": [-0.002, -0.001]} for m in ta.METRICS}
    assert ta.verdict(worse) == "HARM" and ta.verdict(good) == "IMPROVES"
    assert ta.verdict({**good, "top3_bce": {"ci95": [-0.001, 0.0]}}) == "INCONCLUSIVE"
    assert ta.verdict({**good, "winner_nll": {"ci95": [0.0001, 0.002]}}) == "HARM"


def test_analogue_dead_heat_and_stratified_draws():
    from scripts.stable_rollover221 import turf_analogue as ta

    rows = _analogue_rows().assign(win=[1, 1, 0, 0, 1, 0])
    p = np.array([[0.5, 0.7, 0.9], [0.3, 0.7, 0.9], [0.2, 0.6, 0.9]] * 2)
    np.testing.assert_allclose(ta.Losses(rows).units(p)["winner_nll"][0], [-np.log(0.8), -np.log(0.3)])
    strata = np.array(["a", "a", "b", "b", "b"])
    pick = ta.draws(strata)
    assert pick.shape == (ta.DRAWS, 5)
    assert set(np.unique(pick[:, :2])) <= {0, 1} and set(np.unique(pick[:, 2:])) <= {2, 3, 4}
    with pytest.raises(Exception, match="TURF221_ANALOGUE_NO_WINNER"):
        ta.Losses(rows.assign(win=[0, 0, 0, 0, 1, 0]))


def test_analogue_recipes_pair_the_right_vintages():
    from scripts.stable_rollover221 import turf_analogue as ta

    assert ta.recipe("X_held_layers", "2025-01-01") == {"trunk": "2025-01-01", "layers": "2024-07-01", "embedding": "2025-01-01"}
    assert ta.recipe("I_incumbent", "2025-01-01") == {"trunk": "2024-07-01", "layers": "2024-07-01", "embedding": "2024-07-01"}
    assert ta.recipe("M_matched", "2025-01-01") == {"trunk": "2025-01-01", "layers": "2025-01-01", "embedding": "2025-01-01"}


def test_turf_extension_predict_is_the_production_predict_with_four_changes():
    import inspect

    from scripts.jrdb_archive200 import stable_turf_annual_adopted_runtime as runtime
    from scripts.stable_rollover221 import turf_extension as ext

    expected = inspect.getsource(runtime.predict)
    for old, new in [
        ("    release_dir=None,\n", "    release_dir,\n"),
        ('    """Replace complete turf fields in the aligned raw matrix and return a signed input proof."""\n'
         "    manifest, paths = (\n        package(root) if release_dir is None else verify_release(release_dir)\n    )\n",
         '    """`stable_turf_annual_adopted_runtime.predict` with the validity window of the extension record."""\n'
         "    manifest, paths, extension = verify_extension(release_dir)\n"),
        ('        and manifest["period"]["anchor"] <= stamp < manifest["period"]["next_anchor"],\n'
         '        "TURF_ANNUAL_RUNTIME_CUTOFF_OR_VINTAGE",\n',
         '        and extension["valid_from"] <= stamp < extension["valid_until"],\n'
         '        "TURF221_EXTENSION_CUTOFF_OR_WINDOW",\n'),
        ('            "stage": STAGE,\n',
         '            "stage": STAGE,\n            "extension_sha": extension["extension_sha"],\n'
         '            "trained_period": extension["trained_period"],\n'
         '            "valid_window": [extension["valid_from"], extension["valid_until"]],\n'),
    ]:
        assert expected.count(old) == 1
        expected = expected.replace(old, new)
    assert inspect.getsource(ext.predict) == expected
    assert ext._forecasts is runtime._forecasts and ext.projection is runtime.projection


def _extension(tmp_path):
    from scripts.jrdb_morning184 import common as c
    from scripts.stable_rollover221 import turf_extension as ext

    folder = tmp_path / "turf"
    record = ext.prepare(c.ROOT, folder)
    return ext, c, folder, record


def _reseal(c, folder, record, change):
    edited = {k: v for k, v in record.items() if k != "extension_sha"} | change
    (folder / "extension.json").write_text(json.dumps(c.seal(edited, "extension_sha")))


def test_turf_extension_record_and_window(tmp_path):
    import datetime as dt

    ext, c, folder, record = _extension(tmp_path)
    assert record["valid_from"] == "2027-01-01" and record["valid_until"] == "2027-07-01"
    assert record["trained_period"]["anchor"] == "2026-07-01" and record["refitted"] is False
    assert record["evidence"]["report_sha"] == ext.EVIDENCE_PINS["report_sha"]
    assert c.file_sha(folder / "manifest.json") == ext.DEPLOYED_MANIFEST_SHA
    _, _, again = ext.verify_extension(folder)
    assert again == record
    jst = dt.timezone(dt.timedelta(hours=9))

    def call(day):
        rows = pd.DataFrame({"race_date": ["1999-01-01"]})  # wrong on purpose: fails right after the window check
        ext.predict(c.ROOT, day, dt.datetime(day.year, day.month, day.day, 9, tzinfo=jst),
                    rows, pd.DataFrame(), np.zeros((1, 3)), release_dir=folder)

    for day in (dt.date(2026, 12, 31), dt.date(2027, 7, 1), dt.date(2027, 8, 1)):
        with pytest.raises(Exception, match="TURF221_EXTENSION_CUTOFF_OR_WINDOW"):
            call(day)
    for day in (dt.date(2027, 1, 1), dt.date(2027, 1, 4), dt.date(2027, 6, 30)):
        with pytest.raises(Exception, match="TURF_ANNUAL_RUNTIME_EXPECTED_FLAT_KEYS"):
            call(day)


@pytest.mark.parametrize("change,code", [
    ({"valid_from": "2027-01-04"}, "TURF221_EXTENSION_RECORD"),
    ({"valid_until": "2027-07-02"}, "TURF221_EXTENSION_RECORD"),
    ({"valid_until": "20270701"}, "TURF221_EXTENSION_DATE"),
    ({"valid_until": "2027-W26-4"}, "TURF221_EXTENSION_DATE"),
    ({"base_release_sha": "0" * 64}, "TURF221_EXTENSION_RECORD"),
    ({"refitted": True}, "TURF221_EXTENSION_RECORD"),
    ({"extra": 1}, "TURF221_EXTENSION_RECORD"),
])
def test_turf_extension_refuses_an_edited_record(tmp_path, change, code):
    ext, c, folder, record = _extension(tmp_path)
    _reseal(c, folder, record, change)
    with pytest.raises(Exception, match=code):
        ext.verify_extension(folder)


def test_turf_extension_refuses_other_evidence(tmp_path):
    ext, c, folder, record = _extension(tmp_path)
    _reseal(c, folder, record, {"evidence": {**record["evidence"], "file": "../report.json"}})
    with pytest.raises(Exception, match="TURF221_EXTENSION_RECORD"):
        ext.verify_extension(folder)
    _reseal(c, folder, record, {})
    (folder / ext.EVIDENCE_FILE).write_text(json.dumps(c.seal({"schema": ext.EVIDENCE_SCHEMA}, "report_sha")))
    with pytest.raises(Exception, match="TURF221_EXTENSION_EVIDENCE"):
        ext.verify_extension(folder)


def test_dirt_fit_refuses_learn_rows_beyond_the_teacher():
    from scripts.stable_rollover221 import dirt_fit

    january = {"calibration_from": "2026-01-01"}
    document = {"flat_result_teacher": {"teacher_covered_through": "2026-11-01"}}
    assert dirt_fit.check_teacher_range(document, january)["last_learn_day"] == "2025-12-31"
    assert dirt_fit.check_teacher_range(document, {"calibration_from": "2026-11-02"})
    with pytest.raises(Exception, match="DIRT221_TEACHER_DOES_NOT_COVER_LEARN_ROWS"):
        dirt_fit.check_teacher_range(document, {"calibration_from": "2026-11-03"})
    with pytest.raises(Exception, match="DIRT221_TEACHER_RANGE_UNKNOWN"):
        dirt_fit.check_teacher_range({}, january)


def _teacher_packet(tmp_path, matched, clock, incident):
    from scripts.jrdb_morning184 import common as c
    from scripts.stable_rollover221 import packet as packets

    keys = pd.DataFrame({"race_date": ["2020-01-05", "2020-01-05"], "race_id": ["r", "r"],
                         "horse_id": ["a", "b"], "horse_number": pd.array([1, 2], dtype="Int64")})
    keys.to_parquet(tmp_path / "flat.parquet")
    keys.assign(finish_time=clock, abnormal_code=incident, form_matched=matched).to_parquet(tmp_path / "teacher.parquet")
    doc = c.seal({
        "families": {"flat": {"path": "flat.parquet", "sha256": c.file_sha(tmp_path / "flat.parquet")}},
        "flat_result_teacher": {"source": "JRDB", "fields": packets.TEACHER_FIELDS, "path": "teacher.parquet",
                                "sha256": c.file_sha(tmp_path / "teacher.parquet")},
    }, "projection_sha")
    (tmp_path / "inputs.json").write_text(json.dumps(doc))
    return tmp_path / "inputs.json"


@pytest.mark.parametrize("matched,clock,incident,code", [
    ([True, False], [80.0, 81.0], [0.0, 0.0], "DIRT221_TEACHER_SOURCE_OMISSION"),
    ([True, True], [80.0, np.nan], [0.0, 0.0], "DIRT221_TEACHER_UNEXPLAINED_NULL_CLOCK"),
])
def test_dirt_teacher_check_refuses_omissions_and_unexplained_nulls(tmp_path, matched, clock, incident, code):
    from scripts.stable_rollover221 import dirt_fit

    path = _teacher_packet(tmp_path, matched, clock, incident)
    with pytest.raises(Exception, match=code):
        dirt_fit.teacher_check(path, {"calibration_from": "2026-01-01"}, {})


def test_o9_verify_release_is_v8_with_only_the_named_differences():
    import inspect

    from scripts.jrdb_archive200 import stable_obstacle_halfyear_release as v8
    from scripts.stable_rollover221 import o9_release

    expected = inspect.getsource(v8.verify_release)
    # The only differences: the local name for the training registration (`training` is the policy module here).
    for old, new in (
        ("train, training, retrospective", "train, training_, retrospective"),
        ("_training_evidence(train, training, compared", "_training_evidence(train, training_, compared"),
        ('training["registration_sha"]', 'training_["registration_sha"]'),
        ('release["period"] == training["period"]', 'release["period"] == training_["period"]'),
        ('training["period"]["results_through"]', 'training_["period"]["results_through"]'),
        ('== training["contracts"]', '== training_["contracts"]'),
    ):
        assert expected.count(old) == 1, old
        expected = expected.replace(old, new)
    # MODEL, ANCHOR, `_training_evidence` and `_code_pins` resolve to O9's module-level names.
    assert inspect.getsource(o9_release.verify_release) == expected


def test_o9_training_evidence_requires_the_policy_period(monkeypatch):
    from scripts.stable_rollover221 import o9_release

    rules = {"anchor": "2027-01-01", "calibration_from": "2026-01-01", "results_through": "2026-12-24",
             "next_anchor": "2027-07-01"}
    policy = {"history_from": {"obstacle": "2007-01-01"}, "calibration_months": 12}
    monkeypatch.setattr(o9_release, "period", lambda: dict(rules))
    monkeypatch.setattr(o9_release.training, "policy", lambda: dict(policy))
    files = {"model.txt": "a", "model-inputs.json": "b"}
    good = {"trained_from": "2007-01-07", "trained_through": "2025-12-28", "calibrated_from": "2026-01-03",
            "calibrated_through": "2026-12-20", "files": {"obstacle/model.txt": "a", "obstacle/model-inputs.json": "b"}}

    def documents(period=None, source=None, **changes):
        registration = {"registration_sha": "r", "same_day_jra_odds_in_predictors": False,
                        "policy": dict(policy), "period": dict(rules) if period is None else period,
                        "covered_through": {"obstacle": "2026-12-24"}, "inputs": {"/x/packet/inputs.json": "s"},
                        "contracts": {"obstacle": {"recipe": "x", "numeric": ["f"], "categorical": []}}, **changes}
        report = {"registration_sha": "r", "status": "candidate_trained", "models": {"obstacle": source or good}}
        return report, registration, {"common_recipe": "x", "features_by_arm_family": {"full_canonical": ["f"]}}

    o9_release._training_evidence(*documents(), files)
    bad = [documents({**rules, key: value}) for key, value in (
        ("results_through", "2026-12-17"), ("calibration_from", "2025-12-01"),
        ("next_anchor", "2028-01-01"), ("anchor", "2026-07-01"))]
    bad += [
        documents(policy={**policy, "calibration_months": 6}),
        documents(covered_through={"obstacle": "2026-12-20"}),
        documents(inputs={"/x/other.json": "s"}),
        documents(inputs={"/x/a/inputs.json": "s", "/x/b/inputs.json": "t"}),
        documents(source={**good, "trained_from": "2016-01-09"}),
        documents(source={**good, "trained_through": "2026-01-03"}),
    ]
    for docs in bad:
        with pytest.raises(Exception, match="O9_TRAINING_BINDING"):
            o9_release._training_evidence(*docs, files)


def test_h25_predict_is_v17_predict_with_the_verified_components():
    import inspect

    from scripts.jrdb_archive200 import stable_flat_annual_release as v17
    from scripts.stable_rollover221 import h25_release

    body = inspect.getsource(h25_release.predict)
    original = inspect.getsource(v17.predict)
    # Same surface split and scope check; turf goes through the extension and dirt through H25's own folder.
    for line in (
        'turf_rows = rows.track_code.eq(1).to_numpy()',
        'np.array_equal(turf_values[~turf_rows], incumbent[~turf_rows])',
        'and np.array_equal(values[turf_rows], turf_values[turf_rows]),',
        'expected_binding=release["dirt_foundation"], bundle_dir=folder / "dirt",',
        'root, day, cutoff, rows, form, incumbent,',
        'release_dir=folder / "turf", history_receipts=history_receipts,',
        'root, day, cutoff, rows, form, turf_values,',
    ):
        assert line in original and line in body, line
    assert "turf_extension.predict(" in body and "routes.flat_annual_release_path" not in body


def _h25_dirt_folder(tmp_path, **changes):
    from scripts.jrdb_morning184 import common as c
    from scripts.stable_rollover221 import dirt_fit

    rules = {"anchor": "2027-01-01", "calibration_from": "2026-01-01", "results_through": "2026-12-24",
             "next_anchor": "2027-07-01"}
    files = {f"{arm}/{name}": f"{arm}-{name}" for arm in ("control", "decisive_result_weight")
             for name in ("model.txt", "model-inputs.json")}
    (tmp_path / "report.json").write_text(json.dumps(c.seal({"files": files}, "report_sha")))
    plan = {"period": rules, "training_through": "2025-12-28", "calibration_through": "2026-12-20"}
    plan.update(changes.pop("plan", {}))
    (tmp_path / "registration.json").write_text(json.dumps(c.seal(plan, "registration_sha")))
    teacher = {"anchor": "2027-01-01", "keys_identical": True, "values_and_nulls_identical": True,
               "learn_through": "2025-12-28"}
    teacher.update(changes.pop("teacher", {}))
    check = {
        "schema": dirt_fit.SCHEMA, "anchor": "2027-01-01", "period": rules,
        "dirt_report_sha256": c.file_sha(tmp_path / "report.json"),
        "trained": {arm: {name: files[f"{arm}/{name}"] for name in ("model.txt", "model-inputs.json")}
                    for arm in ("control", "decisive_result_weight")},
        "teacher": {"check": teacher, "last_learn_day": "2025-12-31", "teacher_covered_through": "2026-11-01"},
    }
    check.update(changes)
    (tmp_path / "fit-check.json").write_text(json.dumps(c.seal(check, "check_sha")))
    return tmp_path, rules


@pytest.mark.parametrize("changes", [
    {"anchor": "2026-07-01"},
    {"dirt_report_sha256": "0" * 64},
    {"trained": {}},
    {"teacher": {"values_and_nulls_identical": False}},
    {"teacher": {"keys_identical": False}},
    {"teacher": {"learn_through": "2026-01-03"}, "plan": {"training_through": "2026-01-03"}},
    {"teacher": {"learn_through": "2025-12-21"}},
    {"plan": {"calibration_through": "2026-12-27"}},
    {"schema": "other"},
])
def test_h25_refuses_a_dirt_fit_without_a_passing_dirt_fit_check(tmp_path, changes):
    from scripts.stable_rollover221 import h25_release

    for name in ("ok", "bad"):
        (tmp_path / name).mkdir()
    folder, rules = _h25_dirt_folder(tmp_path / "ok")
    assert h25_release._dirt_fit_check(folder, rules)
    folder, rules = _h25_dirt_folder(tmp_path / "bad", **changes)
    with pytest.raises(Exception, match="H25_DIRT_FIT_CHECK"):
        h25_release._dirt_fit_check(folder, rules)
