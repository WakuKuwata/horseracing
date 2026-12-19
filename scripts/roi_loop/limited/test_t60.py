"""227 v2 段 2: 60 分前の版は t30.py の写しの定数だけを差し替え、30 分前の版には何も影響しない。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t30  # noqa: E402
import t60  # noqa: E402


def test_t60_overrides_only_its_own_copy():
    T = t60.T
    assert T is not t30
    assert (T.OFFSET, T.DEADLINE, T.VERSION) == (60, 30.0, "limited-t60-v1")
    assert (t30.OFFSET, t30.DEADLINE, t30.VERSION) == (30, 15.0, "limited-t30-v1")
    # 既定の引数も 60 分前の置き場・lock に差し替わり、30 分前の lock を書き換えない
    assert T.write_lock.__defaults__ == (t60.SELF_LOCK,) and T.self_integrity.__defaults__ == (t60.SELF_LOCK,)
    assert t30.write_lock.__defaults__[0].name == "t30-lock.json"
    assert T.decide.__defaults__[0] == t60.OUT and T.cycle.__defaults__[1] == t60.OUT
    assert t30.decide.__defaults__[0].name == "limited-t30"


def test_t60_lock_covers_t30_source():
    assert t60.SELF_FILES == ["scripts/roi_loop/limited/t60.py", "scripts/roi_loop/limited/t30.py"]
