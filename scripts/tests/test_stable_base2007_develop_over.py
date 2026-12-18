import json

import pandas as pd
import pytest

from scripts.jrdb_morning184.common import seal
from scripts.stable_base2007 import build, candidates, develop, develop_over, materials


def test_code_maps_digits_grades_and_weekdays():
    got = materials._code(pd.Series(["01", "B", "水", None, "?", float("nan")]))
    assert got.iloc[:3].tolist() == [1.0, 2.0, 2.0]
    assert got.iloc[3:].isna().all()


def test_reference_must_match_rows_and_anchors(tmp_path):
    anchors = develop.DEV_ANCHORS[:2]
    report = seal({"rows_receipt_sha": "r1", "anchors": [a.isoformat() for a in anchors],
                   "candidate": {"name": "jrdb_sk"}}, "report_sha")
    (tmp_path / "predictions").mkdir()
    for a in anchors:
        pd.DataFrame({"race_id": ["1"]}).to_parquet(tmp_path / f"predictions/{a.isoformat()}.parquet")
    (tmp_path / "report.json").write_text(json.dumps(report))
    got, preds = develop_over._reference(tmp_path, {"receipt_sha": "r1"}, anchors)
    assert got["candidate"]["name"] == "jrdb_sk" and set(preds) == {a.isoformat() for a in anchors}
    with pytest.raises(build.BuildError):
        develop_over._reference(tmp_path, {"receipt_sha": "other"}, anchors)
    with pytest.raises(build.BuildError):
        develop_over._reference(tmp_path, {"receipt_sha": "r1"}, develop.DEV_ANCHORS[:3])
    (tmp_path / "report.json").write_text(json.dumps({**report, "anchors": []}))
    with pytest.raises(build.BuildError):
        develop_over._reference(tmp_path, {"receipt_sha": "r1"}, anchors)


def test_run_refuses_anchors_in_the_evaluation_window(tmp_path):
    with pytest.raises(build.BuildError):
        develop_over.run(tmp_path, "sk_m1", tmp_path, tmp_path / "out", anchors=(develop.DEV_FROM.replace(year=2018),))


def test_sk_plus_candidates_extend_sk_without_overlap():
    sk = set(candidates.CANDIDATES["jrdb_sk"].columns)
    for name in ("sk_m1", "sk_t1", "sk_t2", "sk_kyi_rest"):
        if name not in candidates.CANDIDATES:
            continue
        columns = candidates.CANDIDATES[name].columns
        extra = [c for c in columns if c not in sk]
        assert set(columns) >= sk and extra, name
        assert not any("odds" in c for c in extra), name
    groups = [set(candidates._jrdb179_group(g)) for g in ("M1", "T1", "T2")]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
