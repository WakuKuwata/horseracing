"""251: 過去の開催日の朝をまるごと流し、net_job.py の本物の計算が最後まで通るかを確かめる(使い捨ての置き場・本番には書かない)。

  live/.venv/bin/python scripts/roi_loop/limited/replay251.py 2026-12-20 --output 置き場 [--mode december|extension|shifted]

v56 の適用の前に使った再生(scripts/stable_race_net/release.py の replay)をそのまま呼び、v56 が書かれた直後の同じ置き場で、
net_job の `races` を朝の仕事と同じ順に動かす。`races` は、受け取った入力が v34 の記録と同じこと・v56 の点数を再現できることを自分で確かめる。
shifted = 2027 年 1 月の日付にずらした朝(年の変わり目の一式で動くこと)。
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]
import net_job as J

from scripts.stable_race_net import release as V56


class Done(BaseException):
    """朝の計算が最後まで通った。"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("day", type=dt.date.fromisoformat)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", default="december", choices=("december", "extension", "shifted"))
    p.add_argument("--year", type=int, default=2026, help="使う一式の年")
    a = p.parse_args()
    form = J.RN.HOME / str(a.year) / "form.json"
    forms = {y: J.c.file_sha(form) for y in (2026, 2027)}
    seen = {}

    def on_top(target, half, step, run):
        began, before = time.monotonic(), V56.r2027._digest_tree(J.s.artifact_root(J.ROOT) / target.isoformat())
        own = J.B.nets_of(J.RN.HOME / str(a.year))
        made = J.races(target, own, run)
        J.c.require(V56.r2027._digest_tree(J.s.artifact_root(J.ROOT) / target.isoformat()) == before, "RACENET_TOUCHED_THE_FORECASTS")
        J.c.require(J.ready(target) and set(made) == {p.stem for p in (J.s.artifact_root(J.ROOT) / target.isoformat() / J.B.MODEL).glob("20*.json")}, "RACENET_RACES")
        J.write_once(a.output, J.document(target, dt.datetime.now(dt.UTC), made, began))
        seen.update(target=str(target), races=len(made), horses=sum(len(r["net"]) for r in made.values()), without_score=sum(bool(r["reason"]) for r in made.values()),
                    largest=max(abs(v) for r in made.values() for v in r["net"].values()), seconds=round(time.monotonic() - began))
        raise Done  # この後の点検は v56 自身のもの(v56 を入れたときに済んでいる)

    with patch.object(J.RN, "FORMS", forms), contextlib.suppress(Done):
        V56.replay(a.mode, a.day, V56.ROOT / "artifacts/stable-race-net/staging-v1", rest_of_day=on_top)
    print(json.dumps(seen), flush=True)


if __name__ == "__main__":
    main()
