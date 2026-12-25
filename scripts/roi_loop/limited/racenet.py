"""第 25 回で合格した「過去 8 走とレースの相手全体を読むニューラルネット」を、直前・30 分前・60 分前の期待値に足す(specs/251)。

- 式(レースごと): 勝率 ∝ exp( (1+a)·log(市場) + (1+c)·f + b·net )。f は今の補正(第 19 回)のまま。a・b・c は年ごとの固定値(form.json)。
- net は朝の別の仕事(net_job.py)が `artifacts/roi_loop/limited/<日>/net.json` に 1 回だけ書く。ここでは読むだけで、計算はしない。
- net.json が無い・そのレースの点数が無い・取消や除外で朝の顔ぶれと違うときは、今の形(市場 + f)のまま出し、理由を判断の行に残す。
- net.json が壊れている・別の一式で作られているときも同じ(判断は止めない)。採点でも、点数の無いレースは今の形で数えている。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT / "artifacts/roi_loop/limited-net/v1"
FILE = "net.json"
STOP = HOME.parent / "stop.json"  # この名前のファイルがある間は使わない(apply_net.py の stop・resume)
VERSION = "limited-net-v1"
FORMS: dict[int, str] = {2027: "4444356cb5fa0ab2f1ee045c406d92d030203a7a22a5fc7b4e3850b22530dd0e"}  # {予測年: form.json の sha256}。この年だけで使う


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def form(year: int, home: Path = HOME) -> dict | None:
    """その年の一式の強さ(市場・補正・net)。使わない年は None。封入と違えば止まる。"""
    if year not in FORMS:
        return None
    raw = (home / str(year) / "form.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != FORMS[year]:
        raise ValueError("RACENET_FORM_CHANGED")
    return json.loads(raw)


def note(root: Path, day: str, year: int) -> tuple[dict | None, str | None]:
    """(その日の net.json, 使えない理由)。root = limited-v1 のその日の置き場。"""
    if year not in FORMS:
        return None, "NOT_USED_THIS_YEAR"
    if STOP.exists():
        return None, "STOPPED"
    try:
        doc = json.loads((root / FILE).read_text())
    except FileNotFoundError:
        return None, "NOT_MADE"
    except ValueError:
        return None, "INVALID_FILE"
    try:
        body = {k: v for k, v in doc.items() if k != "sha256"}
        ok = doc["sha256"] == digest(body) and doc["version"] == VERSION and doc["date"] == day and doc["form_sha256"] == FORMS[year]
    except (KeyError, TypeError, ValueError):
        ok = False
    return (doc, None) if ok else (None, "INVALID_FILE")


def mix(logq: np.ndarray, f: np.ndarray, race_id: str, horses: list[str], year: int, found: tuple[dict | None, str | None], home: Path = HOME) -> tuple[np.ndarray, dict | None]:
    """(レースの中の強さ z, 判断の行に残す記録)。使わない年は今の形で、記録も残さない。"""
    now, (doc, why) = logq + f, found
    if why == "NOT_USED_THIS_YEAR":
        return now, None
    race = (doc or {}).get("races", {}).get(race_id)
    if doc is not None:
        if race is None:
            why = "RACE_NOT_MADE"
        elif race["reason"]:
            why = race["reason"]
        elif set(horses) != set(race["net"]):  # 取消・除外があった。採点でも、取消のあるレースは今の形で数えている
            why = "HORSES_DIFFER"
    if why:
        return now, {"reason": why}
    w = form(year, home)["weights"]
    v = np.array([race["net"][h] for h in horses], float)
    v -= v.mean()
    z = w["power"] * logq + w["scale"] * f + w["net"] * v
    if not np.isfinite(z).all():
        return now, {"reason": "NOT_FINITE"}
    return z, {"reason": None, "power": w["power"], "scale": w["scale"], "weight": w["net"], "score": [float(x) for x in v], "sha256": doc["sha256"]}


def strength(row: dict) -> np.ndarray:
    """判断の行から、オッズによらない分(補正と net)を戻す。レースの平均を 0 にした値。"""
    o, p = np.array(row["odds"], float), np.array(row["p"], float)
    v = np.log(p) + ((row.get("net") or {}).get("power") or 1.0) * np.log(o)
    return v - v.mean()
