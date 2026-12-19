"""227 v2 段 2: 発走 60 分前の期待値(馬体重が出た時点の補正)。お金は動かさない。本番 DB は読みも書きもしない。

  training/.venv/bin/python scripts/roi_loop/limited/t60.py cycle [--now ISO]    # launchd から 1 分ごと(登録は承認後)
  training/.venv/bin/python scripts/roi_loop/limited/t60.py replay 2026-12-19    # 当日の受領で作り直し(出力は別の置き場)
  training/.venv/bin/python scripts/roi_loop/limited/t60.py lock                  # 自分の lock(t60-lock.json)を書き直す

226 の 30 分前の版(t30.py)と、入力・式・判断の手順はまったく同じで、使うスロットだけが 60 分前。
- t30.py は書き換えず、別の名前のモジュールとして読み込み、定数(スロット・締切・版・置き場・lock)だけを差し替える。
  本番の t30 のモジュールとは別物なので、30 分前の版には何も影響しない。
- 馬体重は JRA 公式が発走のおよそ 60〜70 分前に公表する。60 分前のスロットの受領に馬体重がまだ無いレースは出さない
  (30 分前の版に任せる)。発走 30 分前までに受領がそろわなければ「出せず」にする(そこからは 30 分前の版がある)。
- 自分の lock は t60.py と t30.py の両方の sha を持つ。t30.py が変われば止まり、照合をやり直してから lock を書き直す。
- 前向きの記録は監視用。採否・停止・変更には使わない(過去データだけで決める)。
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("limited_t60_base", HERE / "t30.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

ROOT = T.ROOT
VERSION = "limited-t60-v1"
OUT = ROOT / "artifacts/roi_loop/limited-t60"
REPLAY_OUT = ROOT / "artifacts/roi_loop/limited-t60-replay"
SELF_LOCK = HERE / "t60-lock.json"
SELF_FILES = ["scripts/roi_loop/limited/t60.py", "scripts/roi_loop/limited/t30.py"]

# t30.py の関数はモジュールの定数を呼び出しのたびに読むので、この写しの定数だけを差し替える
T.OFFSET = 60
T.DEADLINE = 30.0
T.VERSION = VERSION
T.OUT = OUT
T.SELF_LOCK = SELF_LOCK
T.SELF_FILES = SELF_FILES
# 既定の引数は t30.py を読み込んだときに 30 分前の置き場・lock で固まっている。それも 60 分前のものに差し替える
# (差し替えないと write_lock() が t30-lock.json を書き換え、self_integrity() が 30 分前の lock を見てしまう)
_OLD = {T.ROOT / "artifacts/roi_loop/limited-t30": OUT, HERE / "t30-lock.json": SELF_LOCK}
for _fn in vars(T).values():
    if callable(_fn) and getattr(_fn, "__module__", None) == T.__name__ and getattr(_fn, "__defaults__", None):
        _fn.__defaults__ = tuple(_OLD.get(v, v) if isinstance(v, Path) else v for v in _fn.__defaults__)
assert T.self_integrity.__defaults__ == (SELF_LOCK,) and T.write_lock.__defaults__ == (SELF_LOCK,)
assert T.decide.__defaults__[0] == OUT and T.cycle.__defaults__[1] == OUT


def cycle(now: dt.datetime | None = None) -> dict:
    return T.cycle(now, OUT)


def replay(day: dt.date) -> dict:
    """60 分前の受領で作り直し、30 分前・直前の版と、同じ馬体重のレースで f がビット一致するかも測る。"""
    rep = T.replay(day, REPLAY_OUT)
    rows = {r["race_id"]: r for r in T.R.decisions(REPLAY_OUT / day.isoformat() / "decisions.jsonl")
            if r.get("status") == "OK"}
    t30 = {r["race_id"]: r for r in T.R.decisions(T.ROOT / "artifacts/roi_loop/limited-t30" / day.isoformat() / "decisions.jsonl")
           if r.get("status") == "OK"}
    same_weight = []
    for rid, r in rows.items():
        x = t30.get(rid)
        if x is None or x["horses"] != r["horses"]:
            continue
        same_weight.append({"race_id": rid, "f_max_abs_diff": max(abs(a - b) for a, b in zip(x["f"], r["f"], strict=True)),
                            "weight_dir_t60": r["weight_source"].get("dir"), "weight_dir_t30": x["weight_source"].get("dir")})
    rep["vs_t30"] = same_weight
    return rep


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cycle":
        t = dt.datetime.fromisoformat(sys.argv[3]).astimezone(T.JST) if len(sys.argv) > 3 and sys.argv[2] == "--now" else None
        print(json.dumps(cycle(t), ensure_ascii=False))
    elif cmd == "replay":
        day = dt.date.fromisoformat(sys.argv[2])
        rep = replay(day)
        (REPLAY_OUT / f"replay-{day}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str) + "\n")
        print(json.dumps({k: v for k, v in rep.items() if k not in ("g1", "g2", "vs_t30")}, ensure_ascii=False, default=str))
    elif cmd == "lock":
        print(json.dumps(T.write_lock(), ensure_ascii=False))
