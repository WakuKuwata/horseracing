"""発走の数十分前の期待値の帯ごとの、過去の単勝の回収率(specs/222-live-roi-reference)。

表は live_roi_v1.json に凍結してある(scripts/roi_loop/winplace/liveroi_reading.py)。limited-v1 の
期待値だけに当てはまる。説明の表で、採否・購入の判断の規則ではない。
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

VOLATILE_ODDS = 30.0

NOTES = [
    "JRA の単勝は、控除の後に戻る割合が平均で約 80% です"
    "(どの馬も同じ額だけ買った場合の過去の平均は 72%)。",
    "過去の回収率は、同じ期待値だった多くの馬の平均です。1 レースごとの結果は大きく振れ、"
    "オッズ 30 倍以上の馬では特に振れが大きくなります。",
    "期待値 1.0 以上の単勝は、2019〜2026 年の過去データで回収率 110.0%"
    "(偶然を除いた下限 100.5%)でした。利益を保証するものではありません。",
    "出走表の「期待回収率」は別のモデルの値です。この過去の回収率は当てはまりません。",
]


class Band(BaseModel):
    """期待値の帯 [lower, upper)。upper が無い帯は上限なし。"""

    lower: float
    upper: float | None
    bets: int
    hit_rate: float
    roi: float
    roi_lower95: float
    roi_since_2019: float
    roi_at_final_odds: float
    #: 通算・下限・2019 年以降のどれも 90% 以上(点数 500 以上)
    reference: bool


class Table(BaseModel):
    table: str
    model: str
    period: str
    source: str
    source_sha256: str
    all_horses_roi: float
    bands: list[Band]


TABLE = Table.model_validate(
    json.loads(Path(__file__).with_name("live_roi_v1.json").read_text(encoding="utf-8"))
)


def band_for(ev: float, table: Table = TABLE) -> Band:
    if not (math.isfinite(ev) and ev >= 0):
        raise ValueError("ev_out_of_range")
    return next(b for b in reversed(table.bands) if ev >= b.lower)


def ev_at_odds(ev: Sequence[float], odds: Sequence[float]) -> list[float]:
    """判断の期待値を、別のオッズでの期待値に直す。

    期待値 = e^f ÷ Σ(e^f ÷ オッズ) なので、レースの中の比(e^f)はオッズによらず同じ。
    """
    total = math.fsum(e / o for e, o in zip(ev, odds, strict=True))
    return [e / total for e in ev]


def consistent(odds: Sequence[float], p: Sequence[float], ev: Sequence[float]) -> bool:
    """期待値 = 勝率 × オッズ で、勝率の合計が 1(上の計算の前提)。"""
    return (
        all(math.isfinite(o) and o >= 1 and 0 < q < 1 for o, q in zip(odds, p, strict=True))
        and all(abs(e - q * o) <= 1e-6 * o for o, q, e in zip(odds, p, ev, strict=True))
        and abs(math.fsum(p) - 1) <= 1e-6
    )
