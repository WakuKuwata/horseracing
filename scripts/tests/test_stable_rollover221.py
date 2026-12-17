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


# ---- 221 J3: the wiring patch, routing and records (patched sources executed in this process only) ----

import datetime as _dt  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

from scripts.stable_rollover221 import j3_release as j3  # noqa: E402

_JST = _dt.timezone(_dt.timedelta(hours=9))


def _at(text):
    return _dt.datetime.fromisoformat(text).replace(tzinfo=_JST)


@pytest.fixture
def j3_root(tmp_path):
    """Copies of every production activation file (2026 generations included); routing reads only these."""
    from horseracing_eval import stable_forecast as serving

    real = serving.artifact_root(j3.ROOT)
    if not (real / "turf-clock-profile-active.json").exists():
        pytest.skip("production activation records not present")
    for path in real.glob("*.json"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    with j3.live_patch(), _patch.object(serving, "artifact_root", lambda root: tmp_path):
        yield serving, tmp_path


def _activate(serving, kind, *, effective="2027-01-05", valid_until="2027-07-01", now="2027-01-04T10:00", override=None):
    flat = kind == "flat"
    parent = (serving.turf_clock_profile_activation if flat else serving.obstacle_collateral_activation)(
        j3.ROOT, now=_at(now))
    release = {"release_sha": "a" * 64, "parent_release_sha": parent["release_sha"],
               "base_release_sha": parent["base_release_sha"]}
    record = j3.activation_record(
        j3.H25 if flat else j3.O9, release, parent, j3.FLAT_PARENT_FIELD if flat else j3.OBSTACLE_PARENT_FIELD,
        now=_at(now), effective=effective, valid_until=valid_until,
        track_code=None if flat else serving.OBSTACLE_TRACK_CODE,
    )
    if override:
        record = j3.c.seal({**record, **override}, "active_sha")
    path = (serving.flat_halfyear_2027h1_activation_path if flat else serving.obstacle_halfyear_2027h1_activation_path)(j3.ROOT)
    path.write_text(json.dumps(record))
    return record


def _flat(serving, day, now="2027-01-05T07:00"):
    return serving.release_for(j3.ROOT, _dt.date.fromisoformat(day), now=_at(now))["model_version"]


def _obstacle(serving, day, now="2027-01-05T07:00"):
    return serving.obstacle_release_for(j3.ROOT, _dt.date.fromisoformat(day), now=_at(now))["model_version"]


def test_j3_patch_applies_to_the_base_bytes_and_registers_the_names(j3_root):
    serving, _ = j3_root
    assert j3.tree() == "base"  # the working tree is not changed by the patched execution
    assert j3.H25 in serving.VERSIONED_MODELS and j3.O9 in serving.OBSTACLE_MODELS
    assert serving.forecast_path(j3.ROOT, _dt.date(2027, 1, 5), "202701050101", model=j3.H25).parent.name == j3.H25


def test_j3_routing_window_without_and_with_activation(j3_root):
    serving, _ = j3_root
    assert _flat(serving, "2027-01-05") == serving.TURF_CLOCK_PROFILE_MODEL
    assert _obstacle(serving, "2027-01-05") == serving.OBSTACLE_COLLATERAL_MODEL
    assert _flat(serving, "2026-12-20", now="2026-12-16T07:00") == serving.FLAT_EXPOSURE_SPECIALIST_MODEL
    _activate(serving, "flat")
    _activate(serving, "obstacle")
    assert _flat(serving, "2027-01-04") == serving.TURF_CLOCK_PROFILE_MODEL
    assert _flat(serving, "2027-01-05") == j3.H25
    assert _flat(serving, "2027-06-30") == j3.H25
    assert _flat(serving, "2027-07-01") == serving.TURF_CLOCK_PROFILE_MODEL
    assert _obstacle(serving, "2027-01-04") == serving.OBSTACLE_COLLATERAL_MODEL
    assert _obstacle(serving, "2027-01-05") == j3.O9
    assert _obstacle(serving, "2027-07-01") == serving.OBSTACLE_COLLATERAL_MODEL
    # 2026 days keep their own generations
    assert _flat(serving, "2026-12-20", now="2027-01-05T07:00") == serving.FLAT_EXPOSURE_SPECIALIST_MODEL
    assert _obstacle(serving, "2026-12-20", now="2027-01-05T07:00") == serving.OBSTACLE_HALFYEAR_MODEL


@pytest.mark.parametrize("changes, code", [
    ({"effective_date": "2026-12-31", "activated_at": "2026-12-20T10:00:00+09:00"},
     "STABLE_HALFYEAR_2027H1_ACTIVE_INVALID"),
    ({"valid_until": "2027-07-02"}, "STABLE_HALFYEAR_2027H1_ACTIVE_INVALID"),
    ({"valid_until": "2027-01-05"}, "STABLE_HALFYEAR_2027H1_ACTIVE_INVALID"),
    ({"note": "x"}, "STABLE_HALFYEAR_2027H1_ACTIVE_INVALID"),
    ({"turf_clock_profile_release_sha": "b" * 64}, "STABLE_FLAT_HALFYEAR_2027H1_PARENT_RELEASE_CHANGED"),
    ({"base_release_sha": "b" * 64}, "STABLE_FLAT_HALFYEAR_2027H1_PARENT_RELEASE_CHANGED"),
    ({"activated_at": "2027-01-05T08:00:00+09:00"}, "STABLE_SURFACE_ACTIVE_INVALID"),
])
def test_j3_flat_activation_rejected(j3_root, changes, code):
    serving, _ = j3_root
    _activate(serving, "flat", override=changes)
    with pytest.raises(Exception, match=code):
        _flat(serving, "2027-01-10", now="2027-01-10T07:00")


def test_j3_obstacle_activation_needs_track_code_and_parent(j3_root):
    serving, root = j3_root
    _activate(serving, "obstacle", override={"track_code": 2})
    with pytest.raises(Exception, match="STABLE_HALFYEAR_2027H1_ACTIVE_INVALID"):
        _obstacle(serving, "2027-01-10", now="2027-01-10T07:00")
    serving.obstacle_halfyear_2027h1_activation_path(j3.ROOT).unlink()
    _activate(serving, "obstacle")
    (root / "obstacle-collateral-active.json").unlink()
    with pytest.raises(Exception, match="STABLE_OBSTACLE_HALFYEAR_2027H1_PARENT_RELEASE_MISSING"):
        _obstacle(serving, "2027-01-10", now="2027-01-10T07:00")


def test_j3_overlap_with_a_2026_generation_is_rejected(j3_root):
    serving, _ = j3_root
    with _patch.object(serving, "HALFYEAR_2027H1_FROM", "2026-07-01"), \
         _patch.object(j3, "WINDOW", ("2026-07-01", "2027-07-01")):
        parent = serving.turf_clock_profile_activation(j3.ROOT, now=_at("2026-12-16T10:00"))
        release = {"release_sha": "a" * 64, "parent_release_sha": parent["release_sha"],
                   "base_release_sha": parent["base_release_sha"]}
        record = j3.activation_record(j3.H25, release, parent, j3.FLAT_PARENT_FIELD, now=_at("2026-12-16T10:00"),
                                      effective="2026-12-20", valid_until="2027-07-01", window=j3.WINDOW)
        serving.flat_halfyear_2027h1_activation_path(j3.ROOT).write_text(json.dumps(record))
        with pytest.raises(Exception, match="STABLE_FLAT_GENERATIONS_OVERLAP"):
            _flat(serving, "2026-12-20", now="2026-12-20T07:00")
        assert _flat(serving, "2027-01-05") == j3.H25


def test_j3_stop_record_keeps_earlier_days(j3_root):
    serving, _ = j3_root
    active = _activate(serving, "flat")
    stop = j3.stop_record(active, now=_at("2027-02-27T12:00"), stop_from="2027-03-01")
    serving.flat_halfyear_2027h1_stop_path(j3.ROOT).write_text(json.dumps(stop))
    assert _flat(serving, "2027-02-28", now="2027-02-28T07:00") == j3.H25
    assert _flat(serving, "2027-03-01", now="2027-03-01T07:00") == serving.TURF_CLOCK_PROFILE_MODEL
    assert _flat(serving, "2027-01-10", now="2027-03-01T07:00") == j3.H25  # a past day keeps H25
    # a stop that is not yet recorded at `now` is not visible: reading at that time fails closed
    with pytest.raises(Exception, match="STABLE_HALFYEAR_2027H1_STOP_INVALID"):
        _flat(serving, "2027-02-20", now="2027-02-20T07:00")
    with pytest.raises(Exception, match="J3_STOP_IN_THE_PAST"):
        j3.stop_record(active, now=_at("2027-03-02T12:00"), stop_from="2027-03-01")


@pytest.mark.parametrize("changes", [
    {"release_sha": "b" * 64}, {"model_version": "x"}, {"stop_from": "2027-02-26"}, {"note": "x"},
])
def test_j3_stop_record_rejected(j3_root, changes):
    serving, _ = j3_root
    active = _activate(serving, "flat")
    stop = j3.c.seal({**j3.stop_record(active, now=_at("2027-02-27T12:00"), stop_from="2027-03-01"), **changes},
                     "stop_sha")
    serving.flat_halfyear_2027h1_stop_path(j3.ROOT).write_text(json.dumps(stop))
    with pytest.raises(Exception, match="STABLE_HALFYEAR_2027H1_STOP_INVALID"):
        _flat(serving, "2027-03-01", now="2027-03-01T07:00")


def test_j3_stop_without_activation_is_rejected(j3_root):
    serving, _ = j3_root
    active = _activate(serving, "flat")
    stop = j3.stop_record(active, now=_at("2027-02-27T12:00"), stop_from="2027-03-01")
    serving.flat_halfyear_2027h1_activation_path(j3.ROOT).unlink()
    serving.flat_halfyear_2027h1_stop_path(j3.ROOT).write_text(json.dumps(stop))
    with pytest.raises(Exception, match="STABLE_HALFYEAR_2027H1_STOP_INVALID"):
        _flat(serving, "2027-03-01", now="2027-03-01T07:00")


@pytest.mark.parametrize("effective, valid_until", [
    ("2027-01-04", "2027-07-01"), ("2026-12-31", "2027-07-01"), ("2027-01-05", "2027-07-02"),
    ("2027-01-05", "2027-01-05"),
])
def test_j3_activation_record_refuses(j3_root, effective, valid_until):
    serving, _ = j3_root
    with pytest.raises(Exception, match="J3_ACTIVATION_RECORD"):
        _activate(serving, "flat", effective=effective, valid_until=valid_until)


def test_j3_live_patch_restores_the_modules():
    from horseracing_eval import stable_forecast as serving

    with j3.live_patch():
        assert hasattr(serving, "flat_halfyear_2027h1_activation")
    assert j3.H25 not in serving.VERSIONED_MODELS


@pytest.fixture
def j3_ops(j3_root):
    """The production commands against the temporary root (tree reported as applied; locks and release checks faked)."""
    import contextlib

    serving, root = j3_root
    parents = {}

    def installed(model, folder, now):
        flat = model == j3.H25
        parent = (serving.turf_clock_profile_activation if flat else serving.obstacle_collateral_activation)(
            j3.ROOT, now=now)
        parents[model] = parent
        return {"release_sha": ("a" if flat else "b") * 64, "parent_release_sha": parent["release_sha"],
                "base_release_sha": parent["base_release_sha"]}

    with _patch.object(j3, "tree", lambda: "patched"), \
         _patch.object(j3, "_activation_locks", contextlib.nullcontext), \
         _patch.object(j3, "_verify_installed", installed):
        yield serving, root


def test_j3_activate_and_stop_commands(j3_ops):
    serving, _ = j3_ops
    value = j3.activate(j3.H25, "2027-01-05", now=_at("2027-01-04T12:00"))
    assert value["effective_date"] == "2027-01-05" and value["valid_until"] == "2027-07-01"
    j3.activate(j3.O9, "2027-01-05", now=_at("2027-01-04T12:00"))
    assert _flat(serving, "2027-01-05") == j3.H25 and _obstacle(serving, "2027-01-05") == j3.O9
    with pytest.raises(Exception, match="J3_ACTIVATION_EXISTS"):
        j3.activate(j3.H25, "2027-01-06", now=_at("2027-01-04T12:00"))
    j3.stop(j3.H25, "2027-02-01", now=_at("2027-01-31T12:00"))
    assert _flat(serving, "2027-01-31", now="2027-02-01T07:00") == j3.H25
    assert _flat(serving, "2027-02-01", now="2027-02-01T07:00") == serving.TURF_CLOCK_PROFILE_MODEL
    assert _obstacle(serving, "2027-02-01", now="2027-02-01T07:00") == j3.O9
    with pytest.raises(Exception, match="J3_STOP_PRECONDITION"):
        j3.stop(j3.H25, "2027-02-02", now=_at("2027-02-01T12:00"))


def test_j3_activate_refuses_today_and_outside_the_window(j3_ops):
    for effective, now in (("2027-01-04", "2027-01-04T12:00"), ("2026-12-31", "2026-12-30T12:00"),
                           ("2027-07-01", "2027-01-04T12:00")):
        with pytest.raises(Exception, match="J3_ACTIVATION_RECORD|J3_PARENT_NOT_ROUTED"):
            j3.activate(j3.H25, effective, now=_at(now))
        assert not j3.serving.flat_halfyear_2027h1_activation_path(j3.ROOT).exists()


def test_j3_runtime_pins_cover_the_imported_package_modules():
    """In a fresh process: every module of this package that H25/O9 load is pinned with the patch."""
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import sys, scripts.stable_rollover221.h25_release, scripts.stable_rollover221.o9_release\n"
        "print('\\n'.join(m.__file__ for n, m in list(sys.modules.items())"
        " if n.startswith('scripts.stable_rollover221') and getattr(m, '__file__', None)))"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=j3.ROOT, capture_output=True, text=True, check=True)
    loaded = {Path(line).resolve() for line in out.stdout.split()}
    assert loaded and loaded <= set(j3.RUNTIME_PINS)


# ---- 221 J5: X26 (the July v24 extended over 2027H1) and its wiring on top of J3 ----

from scripts.stable_rollover221 import j5_release as j5  # noqa: E402
from scripts.stable_rollover221 import v24_extension as x26  # noqa: E402


def _peer_rows(day):
    import pandas as pd

    return pd.DataFrame({
        "race_date": [day] * 3, "race_id": ["202701050101"] * 3, "horse_id": ["a", "b", "c"],
        "horse_number": [1, 2, 3], "track_code": [2] * 3, "age": [3, 4, 5], "sex_code": [1, 2, 1],
        "field_size": [3] * 3,
    })


def test_x26_lifts_replace_only_the_upper_date_bound():
    import inspect

    for module, name, replacements in x26.LIFTS:
        original = inspect.getsource(getattr(module, name))
        lifted = x26.lifted_source(module, name, replacements)
        expected = original
        for old, new in replacements:
            assert original.count(old) == 1 and x26.VALID_UNTIL in new or "X26_" in new
            expected = expected.replace(old, new)
        assert lifted == expected and lifted != original
        changed = [b for a, b in zip(original.splitlines(), lifted.splitlines(), strict=True) if a != b]
        assert changed and all(x26.VALID_UNTIL in line or '"X26_' in line for line in changed)
        function = x26.lifted_function(module, name, replacements)
        assert function.__globals__ is getattr(module, name).__globals__


def test_x26_lifted_runtime_rows_accept_the_window_and_still_refuse_after_it():
    module, name, replacements = x26.LIFTS[0]
    reg = {"period": dict(x26.TRAINED_PERIOD), "predictor_order": []}
    with pytest.raises(Exception, match="DIRT_PEER_JULY_INFERENCE_SCOPE"):
        getattr(module, name)(_peer_rows("2027-01-05"), reg)
    lifted = x26.lifted_function(module, name, replacements)
    assert len(lifted(_peer_rows("2027-01-05"), reg)) == 3
    assert len(lifted(_peer_rows("2026-12-13"), reg)) == len(getattr(module, name)(_peer_rows("2026-12-13"), reg))
    for day in ("2027-07-01", "2026-06-30"):
        with pytest.raises(Exception, match="X26_DIRT_PEER_JULY_EXTENDED_SCOPE"):
            lifted(_peer_rows(day), reg)


def test_x26_lifted_context_is_scoped_and_routes_turf_only_from_the_v17_folder(tmp_path):
    from scripts.jrdb_archive200 import stable_turf_annual_adopted_runtime as turf_runtime

    originals = [getattr(m, n) for m, n, _ in x26.LIFTS] + [turf_runtime.predict]
    with x26.lifted(x26.c.ROOT, tmp_path):
        assert all(getattr(m, n) is not o for (m, n, _), o in zip(x26.LIFTS, originals, strict=False))
        with pytest.raises(Exception, match="X26_TURF_CALLER"):
            turf_runtime.predict(x26.c.ROOT, None, None, None, None, None, release_dir=tmp_path)
        with pytest.raises(Exception, match="X26_TURF_CALLER"):
            turf_runtime.predict(x26.c.ROOT, None, None, None, None, None)
    assert [getattr(m, n) for m, n, _ in x26.LIFTS] + [turf_runtime.predict] == originals


@pytest.fixture
def x26_folder(tmp_path):
    from horseracing_eval import stable_forecast as serving

    from scripts.stable_rollover221 import rehearsal

    if not (rehearsal.EXTENSION / "extension.json").exists() or not x26.EVIDENCE_SOURCE.exists():
        pytest.skip("turf extension or J4 evidence not present")
    parent = serving.turf_clock_profile_activation(x26.c.ROOT, now=_at("2026-12-17T09:00"))
    path = x26.prepare(x26.c.ROOT, tmp_path / "x26", parent, turf_dir=rehearsal.EXTENSION)
    return path.parent, x26.c.read(path), parent


def _x26_reseal(folder, **changes):
    record = x26.c.read(folder / "manifest.json")
    (folder / "manifest.json").write_text(json.dumps(x26.c.seal({**record, **changes}, "release_sha")))
    return x26.c.read(folder / "manifest.json")


def test_x26_load_binds_the_deployed_chain(x26_folder):
    folder, record, parent = x26_folder
    assert x26.load(x26.c.ROOT, record, parent, folder=folder)[0] == record
    assert record["valid_window"] == ["2027-01-01", "2027-07-01"] and len(record["chain"]) == 7
    assert record["chain"][x26.routes.FLAT_EXPOSURE_SPECIALIST_MODEL]["release_sha"] == x26.V24_RELEASE_SHA
    with pytest.raises(Exception, match="X26_RELEASE_BINDING"):
        x26.load(x26.c.ROOT, record, {**parent, "release_sha": "b" * 64}, folder=folder)
    with _patch.object(x26, "_folder_digest", lambda folder: "0" * 64), \
         pytest.raises(Exception, match="X26_RELEASE_BINDING"):
        x26.load(x26.c.ROOT, record, parent, folder=folder)


@pytest.mark.parametrize("changes", [
    {"valid_window": ["2027-01-01", "2027-07-02"]}, {"trained_period": {"anchor": "2027-01-01", "next_anchor": "2027-07-01"}},
    {"lifts": []}, {"decision": {}}, {"code_sha": {}}, {"note": "x"},
])
def test_x26_load_refuses_a_changed_record(x26_folder, changes):
    folder, _, parent = x26_folder
    record = _x26_reseal(folder, **changes)
    with pytest.raises(Exception, match="X26_RELEASE_BINDING"):
        x26.load(x26.c.ROOT, record, parent, folder=folder)


def test_x26_load_refuses_changed_evidence_or_turf(x26_folder):
    folder, record, parent = x26_folder
    evidence = folder / x26.EVIDENCE_FILE
    evidence.write_bytes(evidence.read_bytes() + b" ")
    with pytest.raises(Exception, match="X26_EVIDENCE_FILE"):
        x26.load(x26.c.ROOT, record, parent, folder=folder)


def test_x26_predict_refuses_days_outside_the_window(x26_folder):
    folder, record, _ = x26_folder
    for day in (_dt.date(2026, 12, 31), _dt.date(2027, 7, 1)):
        with pytest.raises(Exception, match="X26_PREDICT_RELEASE_OR_WINDOW"):
            x26.predict(x26.c.ROOT, record, day, None, None, None, None, history_receipts=(), ukc_member=None,
                        bac_member=None, form_archive_sha=None, folder=folder)


@pytest.fixture
def j5_root(tmp_path):
    from horseracing_eval import stable_forecast as serving

    real = serving.artifact_root(j5.ROOT)
    if not (real / "turf-clock-profile-active.json").exists():
        pytest.skip("production activation records not present")
    for path in real.glob("*.json"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    with j5.live_patch(), _patch.object(serving, "artifact_root", lambda root: tmp_path):
        yield serving, tmp_path


def _activate_flat(serving, model, *, effective="2027-01-05", now="2027-01-04T10:00", override=None):
    parent = serving.turf_clock_profile_activation(j5.ROOT, now=_at(now))
    release = {"release_sha": ("c" if model == j5.X26 else "a") * 64, "parent_release_sha": parent["release_sha"],
               "base_release_sha": parent["base_release_sha"]}
    record = j3.activation_record(model, release, parent, j3.FLAT_PARENT_FIELD, now=_at(now), effective=effective,
                                  valid_until="2027-07-01")
    if override:
        record = j3.c.seal({**record, **override}, "active_sha")
    j5._paths(model)[0].write_text(json.dumps(record))
    return record


def test_j5_patch_file_is_the_built_patch_and_keeps_j3(j5_root):
    serving, _ = j5_root
    text, after = j5.patch_text()
    assert j5.PATCH.read_text() == text and j5.AFTER_SHAS.read_text() == after
    assert j5.tree() == "base" and j3.tree() == "base"
    assert {j5.H25, j5.X26} <= serving.VERSIONED_MODELS and j5.O9 in serving.OBSTACLE_MODELS


def test_j5_routes_x26_inside_its_window(j5_root):
    serving, _ = j5_root
    assert _flat(serving, "2027-01-05") == serving.TURF_CLOCK_PROFILE_MODEL
    _activate_flat(serving, j5.X26)
    assert _flat(serving, "2027-01-04") == serving.TURF_CLOCK_PROFILE_MODEL
    assert _flat(serving, "2027-01-05") == j5.X26
    assert _flat(serving, "2027-06-30") == j5.X26
    assert _flat(serving, "2027-07-01") == serving.TURF_CLOCK_PROFILE_MODEL
    assert _flat(serving, "2026-12-20", now="2027-01-05T07:00") == serving.FLAT_EXPOSURE_SPECIALIST_MODEL


def test_j5_x26_and_h25_on_the_same_day_are_refused(j5_root):
    serving, _ = j5_root
    _activate_flat(serving, j5.X26)
    _activate_flat(serving, j5.H25, effective="2027-03-01")
    assert _flat(serving, "2027-02-27", now="2027-02-27T07:00") == j5.X26
    with pytest.raises(Exception, match="STABLE_FLAT_2027H1_RELEASES_OVERLAP"):
        _flat(serving, "2027-03-01", now="2027-03-01T07:00")


def test_j5_x26_stop_hands_over_to_h25(j5_root):
    serving, _ = j5_root
    active = _activate_flat(serving, j5.X26)
    stop = j3.stop_record(active, now=_at("2027-02-27T12:00"), stop_from="2027-03-01")
    j5._paths(j5.X26)[1].write_text(json.dumps(stop))
    _activate_flat(serving, j5.H25, effective="2027-03-01", now="2027-02-27T13:00")
    assert _flat(serving, "2027-02-28", now="2027-02-28T07:00") == j5.X26
    assert _flat(serving, "2027-03-01", now="2027-03-01T07:00") == j5.H25


@pytest.mark.parametrize("changes, code", [
    ({"turf_clock_profile_release_sha": "b" * 64}, "STABLE_FLAT_EXTENDED_2027H1_PARENT_RELEASE_CHANGED"),
    ({"valid_until": "2027-07-02"}, "STABLE_HALFYEAR_2027H1_ACTIVE_INVALID"),
    ({"note": "x"}, "STABLE_HALFYEAR_2027H1_ACTIVE_INVALID"),
])
def test_j5_x26_activation_rejected(j5_root, changes, code):
    serving, _ = j5_root
    _activate_flat(serving, j5.X26, override=changes)
    with pytest.raises(Exception, match=code):
        _flat(serving, "2027-01-10", now="2027-01-10T07:00")


def test_j5_x26_overlap_with_a_2026_generation_is_rejected(j5_root):
    serving, _ = j5_root
    with _patch.object(serving, "HALFYEAR_2027H1_FROM", "2026-07-01"):
        parent = serving.turf_clock_profile_activation(j5.ROOT, now=_at("2026-12-16T10:00"))
        release = {"release_sha": "c" * 64, "parent_release_sha": parent["release_sha"],
                   "base_release_sha": parent["base_release_sha"]}
        record = j3.activation_record(j5.X26, release, parent, j3.FLAT_PARENT_FIELD, now=_at("2026-12-16T10:00"),
                                      effective="2026-12-20", valid_until="2027-07-01",
                                      window=("2026-07-01", "2027-07-01"))
        j5._paths(j5.X26)[0].write_text(json.dumps(record))
        with pytest.raises(Exception, match="STABLE_FLAT_GENERATIONS_OVERLAP"):
            _flat(serving, "2026-12-20", now="2026-12-20T07:00")


def test_j5_activate_and_stop_commands(j5_root):
    import contextlib

    serving, _ = j5_root

    def installed(model, folder, now):
        parent = serving.turf_clock_profile_activation(j5.ROOT, now=now)
        return {"release_sha": "c" * 64, "parent_release_sha": parent["release_sha"],
                "base_release_sha": parent["base_release_sha"]}

    with _patch.object(j5, "tree", lambda: "patched"), \
         _patch.object(j3, "_activation_locks", contextlib.nullcontext), \
         _patch.object(j5, "_verify_installed", installed):
        value = j5.activate(j5.X26, "2027-01-05", now=_at("2027-01-04T12:00"))
        assert value["model_version"] == j5.X26 and value["valid_until"] == "2027-07-01"
        assert _flat(serving, "2027-01-05") == j5.X26
        with pytest.raises(Exception, match="J5_ACTIVATION_EXISTS"):
            j5.activate(j5.X26, "2027-01-06", now=_at("2027-01-04T12:00"))
        j5.stop(j5.X26, "2027-02-01", now=_at("2027-01-31T12:00"))
        assert _flat(serving, "2027-02-01", now="2027-02-01T07:00") == serving.TURF_CLOCK_PROFILE_MODEL
        assert _flat(serving, "2027-01-31", now="2027-02-01T07:00") == j5.X26


def test_j5_runtime_pins_cover_the_imported_package_modules():
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import sys, scripts.stable_rollover221.h25_release, scripts.stable_rollover221.o9_release,"
        " scripts.stable_rollover221.v24_extension\n"
        "print('\\n'.join(m.__file__ for n, m in list(sys.modules.items())"
        " if n.startswith('scripts.stable_rollover221') and getattr(m, '__file__', None)))"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=j5.ROOT, capture_output=True, text=True, check=True)
    loaded = {Path(line).resolve() for line in out.stdout.split()}
    assert loaded and loaded <= set(j5.RUNTIME_PINS)
