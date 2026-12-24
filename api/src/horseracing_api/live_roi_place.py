"""複勝の期待値 1.2 以上の参考(specs/222-live-roi-reference §11)。読み取りだけ。

複勝の期待値 = 3 着内(7 頭以下は 2 着内)に入る確率 × 判断時の複勝オッズ(払戻の下限)。
勝つ確率は limited-v1 の判断の行の値、3 着内の確率は Plackett–Luce(研究の r8dev.places と同じ式)。
複勝オッズは、判断に使った JRDB の直前情報の版(判断の行の tyb_raw_sha256)から読む。DB には無い。
表は live_roi_place_v1.json に凍結してある(scripts/roi_loop/winplace/liveroi_reading.py)。
説明の表で、採否・購入の判断の規則ではない。
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
import math
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from horseracing_eval.independent_heads import repository_root
from pydantic import BaseModel

from . import live_roi

TABLE = live_roi.Table.model_validate(
    json.loads(Path(__file__).with_name("live_roi_place_v1.json").read_text(encoding="utf-8"))
)
#: limited が判断に使う版の置き場(scripts/roi_loop/forward/decide.py の OWN・STORE と同じ)
OWN_DIR = repository_root() / "artifacts" / "roi_loop" / "forward" / "tyb"
STORE_DIR = repository_root() / "artifacts" / "jrdb-archive200" / "raw" / "blobs" / "sha256"
RECORD = 126
#: 画面に出す複勝の期待値の下限(利用者の決定 2026-12-17)。表の「過去 90% 以上」の印とは別
SHOWN_FROM = 1.2

NOTES = [
    "複勝は、期待値 1.2 以上の馬だけを出しています。0.9〜1.2 の帯は過去 92〜99% で、"
    "1.2 以上の 105% より低めです。",
    "判断時の複勝オッズは払戻の下限です。締切までに大きく動きます"
    "(期待値 0.9 以上の馬が締切でも同じ帯に残ったのは 29%。単勝は 80%)。",
    "DB に今の複勝オッズが無いので、今のオッズでは計算し直しません。判断時の値だけです。",
    "2019 年以降、この帯の馬は 1 レースに約 0.17 頭です。利益を保証するものではありません。",
]

PlaceReason = Literal["tyb_unavailable", "tyb_mismatch", "place_odds_missing"]


class PlaceUnavailable(Exception):
    def __init__(self, reason: PlaceReason):
        super().__init__(reason)
        self.reason: PlaceReason = reason


class PlaceHorse(BaseModel):
    horse_number: int
    #: 判断時の複勝オッズ(払戻の下限)
    place_odds_low: float
    #: 3 着内(7 頭以下は 2 着内)に入る確率
    place_p: float
    ev: float
    past_roi: float
    past_roi_lower95: float
    past_roi_since_2019: float


def place_prob(p: Sequence[float], three: bool) -> list[float]:
    """勝つ確率 p(1 レース)から複勝圏に入る確率。研究の r8dev.places と同じ順で足す。"""
    n = len(p)
    out = list(p)
    for j in range(n):
        a = p[j] / max(1 - p[j], 1e-12)
        for i in range(n):
            if i != j:
                out[i] += p[i] * a
        if not three:
            continue
        for k in range(n):
            if k == j:
                continue
            b = a * p[k] / max(1 - p[j] - p[k], 1e-12)
            for i in range(n):
                if i != j and i != k:
                    out[i] += p[i] * b
    return [min(x, 1.0) for x in out]


def race_key(race_id: str) -> str:
    """race_id(年・場・回・日・R)→ JRDB のレースキー(場・年 2 桁・回 1 桁・日 16 進・R)。"""
    kai, day = int(race_id[6:8]), int(race_id[8:10])
    if not (1 <= kai <= 9 and 1 <= day <= 15):
        raise PlaceUnavailable("tyb_mismatch")
    return f"{race_id[4:6]}{race_id[2:4]}{kai}{day:x}{race_id[10:12]}"


def _blob(day: str, raw_sha256: str, own: Path, store: Path) -> Path:
    for path in (own / day / "blobs" / f"{raw_sha256}.zip", store / raw_sha256):
        if path.is_file():
            return path
    raise PlaceUnavailable("tyb_unavailable")


@functools.lru_cache(maxsize=32)
def _records(path: str, raw_sha256: str) -> dict[str, tuple[bytes, ...]]:
    """版の TYB のレコードをレースキーごとに。中身の sha256 が違えば使わない。"""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != raw_sha256:
        raise PlaceUnavailable("tyb_unavailable")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names = [n for n in z.namelist() if n.upper().startswith("TYB")]
            if len(names) != 1:
                raise PlaceUnavailable("tyb_unavailable")
            body = z.read(names[0])
    except zipfile.BadZipFile as e:
        raise PlaceUnavailable("tyb_unavailable") from e
    out: dict[str, list[bytes]] = {}
    for line in body.split(b"\n"):
        d = line.removesuffix(b"\r")
        if not d.strip():
            continue
        if len(d) != RECORD:
            raise PlaceUnavailable("tyb_unavailable")
        out.setdefault(d[:8].decode("ascii", errors="replace").lower(), []).append(d)
    return {k: tuple(v) for k, v in out.items()}


def _number(d: bytes, a: int, b: int) -> float | None:
    s = d[a:b].strip()
    return float(s) if s else None


def tyb_place_odds(
    row: dict, own: Path | None = None, store: Path | None = None
) -> dict[int, float | None]:
    """判断の行が使った版から、そのレースの {馬番: 複勝オッズ}。

    取消でない馬の集合と単勝オッズが判断の行と完全に一致しなければ使わない(同じ版を読んだ証拠)。
    """
    path = _blob(row["date"], row["tyb_raw_sha256"], own or OWN_DIR, store or STORE_DIR)
    recs = _records(str(path), row["tyb_raw_sha256"]).get(race_key(row["race_id"]), ())
    win: dict[int, float | None] = {}
    place: dict[int, float | None] = {}
    for d in recs:
        if d[47:48] == b"1":  # 取消
            continue
        num = int(d[8:10])
        if num in win:
            raise PlaceUnavailable("tyb_mismatch")
        win[num], place[num] = _number(d, 72, 78), _number(d, 78, 84)
    if win != dict(zip(row["horses"], row["odds"], strict=True)):
        raise PlaceUnavailable("tyb_mismatch")
    return place


def place_reference(
    row: dict, own: Path | None = None, store: Path | None = None
) -> tuple[list[PlaceHorse], PlaceReason | None]:
    """期待値 1.2 以上の馬だけ。使えないときは空と理由。"""
    try:
        odds = tyb_place_odds(row, own, store)
    except PlaceUnavailable as e:
        return [], e.reason
    except (OSError, ValueError, KeyError, TypeError):
        return [], "tyb_unavailable"
    numbers, p = row["horses"], row["p"]
    low = [odds[n] for n in numbers]
    if any(o is None or not (math.isfinite(o) and o >= 1.0) for o in low):
        return [], "place_odds_missing"
    three = len(numbers) >= 8
    pp = place_prob(p, three)
    if abs(math.fsum(pp) - (3 if three else 2)) > 1e-9:
        return [], "tyb_mismatch"
    out = []
    for n, o, q in zip(numbers, low, pp, strict=True):
        ev = q * o
        if ev >= SHOWN_FROM:
            band = live_roi.band_for(ev, TABLE)
            out.append(
                PlaceHorse(
                    horse_number=n,
                    place_odds_low=o,
                    place_p=q,
                    ev=ev,
                    past_roi=band.roi,
                    past_roi_lower95=band.roi_lower95,
                    past_roi_since_2019=band.roi_since_2019,
                )
            )
    return out, None
