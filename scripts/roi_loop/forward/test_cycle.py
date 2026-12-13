"""forward-v1 の記録を回す cycle.step の分岐(training/.venv/bin/python -m pytest -q scripts/roi_loop/forward/test_cycle.py)。"""
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cycle as Y  # noqa: E402

DAY = dt.date(2026, 12, 19)


def at(h, m):
    return dt.datetime.combine(DAY, dt.time(h, m), tzinfo=Y.JST)


def setup(monkeypatch, morning=True):
    calls = []
    monkeypatch.setattr(Y.D, "day_file", lambda k, d: Path("/x") if morning else None)
    monkeypatch.setattr(Y, "first_post", lambda d: at(9, 50))

    def build(day, out_root, push):
        calls.append(day)
        (out_root / day.isoformat()).mkdir(parents=True, exist_ok=True)
        (out_root / day.isoformat() / "f.parquet").write_text("x")
        return {"n_races": 36, "f_sha256": "s"}

    monkeypatch.setattr(Y.D, "build", build)
    import decide as X
    monkeypatch.setattr(X, "decide", lambda *a, **k: {"new": 0})
    return calls


def test_builds_once_before_deadline(tmp_path, monkeypatch):
    calls = setup(monkeypatch)
    assert [a["action"] for a in Y.step(at(8, 30), out_root=tmp_path, push=False)] == ["build"]
    assert Y.step(at(8, 35), out_root=tmp_path, push=False) == []
    assert calls == [DAY]


def test_late_morning_is_missed_and_never_built(tmp_path, monkeypatch):
    calls = setup(monkeypatch)
    assert [a["action"] for a in Y.step(at(9, 41), out_root=tmp_path, push=False)] == ["missed_build"]
    assert Y.step(at(9, 46), out_root=tmp_path, push=False) == [] and calls == []


def test_no_morning_files_does_nothing(tmp_path, monkeypatch):
    calls = setup(monkeypatch, morning=False)
    assert Y.step(at(8, 30), out_root=tmp_path, push=False) == [] and calls == []
