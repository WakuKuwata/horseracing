"""前夜に作られた補正の値 f(limited-eve-v1・specs/242)を読み、1 着の確率に足す。

- f は「確定の市場がまだ外している分」を、その年より前の年だけで学んだ値。当日のオッズも馬体重も入っていない。
- 使うのは、朝の予測の入力の締切より前に、前夜の入力で作られた記録だけ。朝に作り直された記録は使わない(予測より後にできる)。
- 記録が無い・止まっている・形が違う・馬が食い違うときは理由を返し、そのレースは親の値のままになる。予測は止めない。
- 1 着の確率 ∝ (親の 1 着)^a × exp(b × f)。和は親と同じ。2 着以内・3 着以内は動かさない。1 着が 2 着以内を超える馬が出るレースは親のまま。
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

from scripts.jrdb_morning184 import common as c

ROOT = c.ROOT
LIVE = ROOT / "artifacts/roi_loop/limited-eve/live"
TIMED = ROOT / "artifacts/roi_loop/timed-v1/live"  # the night's frozen inputs (its KYI says which horse has which number)
MANIFESTS = ROOT / "docs/roi-loop-20261211"
VERSION = "limited-eve-v1"
COLUMNS_SHA = "d1ef2fbfab42236930948ef4aad055e47fd8a81bdbb192ef9e3469c5fbf78dd5"  # the 182 columns of the score that was confirmed
LIMIT = 3.5  # |f - its mean in the race|; the largest of 2003-2026 is 2.80
HEADS = ("win_probability", "top2_probability", "top3_probability")


def _runners(path):
    """{race_id: {horse_number: the 8 digits of the horse's registration}} of one KYI file."""
    out = {}
    for line in Path(path).read_bytes().splitlines():
        if len(line) > 18:
            key = line[:18].decode("ascii")
            race = f"20{key[2:4]}{key[:2]}{int(key[4]):02d}{int(key[5], 16):02d}{int(key[6:8]):02d}"
            out.setdefault(race, {})[int(key[8:10])] = key[10:18]
    return out


def source(day, until):
    """{"reason", "files", "made_at", "races": {race: {number: (registration, f)} or a reason}}: what the night left for `day`."""
    folder = LIVE / day.isoformat()
    try:
        path, manifest = folder / "eve.json", MANIFESTS / f"limited-eve-v1-{day.year}.json"
        if not path.is_file():
            return {"reason": "MISS_NOT_MADE", "files": {}, "races": {}}
        doc, state, spec = c.read(path), c.read(LIVE / "state.json"), c.read(manifest)
        c.require(state["version"] == VERSION and state["display"] is True and not state["integrity"], "MISS_STOPPED")
        c.require(doc["version"] == spec["version"] == VERSION and doc["date"] == day.isoformat()
                  and doc["predict_year"] == spec["predict_year"] == day.year and doc["manifest_sha256"] == c.file_sha(manifest)
                  and c.digest(spec["features"]["columns"]) == COLUMNS_SHA, "MISS_OTHER_SCORE")
        c.require(doc["source"] == "night" and dt.datetime.fromisoformat(doc["made_at"]) <= until, "MISS_MADE_TOO_LATE")
        night = c.read(TIMED / day.isoformat() / "day.json")["bundle"]["files"]["KYI"]
        kyi = TIMED / day.isoformat() / night["file"]
        c.require(doc["inputs"]["KYI"] == night["sha256"] == c.file_sha(kyi), "MISS_CARDS_CHANGED")
        runners, races = _runners(kyi), {}
        for row in doc["races"]:
            race = row["race_id"]
            if row["status"] != "OK":
                races[race] = "MISS_" + "_".join(map(str, row["reasons"]))
                continue
            f = [float(v) for v in row["f"]]
            middle = math.fsum(f) / len(f)
            c.require(len(row["horses"]) == len(f) and all(math.isfinite(v) for v in f), "MISS_ROW")
            races[race] = ({int(n): (runners[race][int(n)], v) for n, v in zip(row["horses"], f, strict=True)}
                           if max(abs(v - middle) for v in f) <= LIMIT else "MISS_OUT_OF_RANGE")
        return {"reason": None, "made_at": doc["made_at"], "races": races,
                "files": {"eve": c.file_sha(path), "manifest": doc["manifest_sha256"], "kyi": night["sha256"]}}
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError, AttributeError) as error:
        why = str(error)
        return {"reason": why if why.startswith("MISS_") and " " not in why else f"MISS_UNREADABLE_{type(error).__name__}", "files": {}, "races": {}}


def race_note(found, race_id, horses):
    """The record of one race: every runner's f (centred on the runners), or the reason why there is none."""
    own = found["races"].get(race_id, "MISS_RACE_ABSENT")
    reason = found["reason"] or (own if isinstance(own, str) else None)
    if reason is None and any(own.get(h["horse_number"], ("",))[0] != h["horse_id"][-8:] for h in horses):
        reason = "MISS_OTHER_RUNNERS"
    f = [0.0 if reason else own[h["horse_number"]][1] for h in horses]
    middle = math.fsum(f) / len(f)
    return {"reason": reason, "made_at": None if reason else found["made_at"], "files": found["files"],
            "horses": [{"horse_id": h["horse_id"], "f": 0.0 if reason else v - middle} for h, v in zip(horses, f, strict=True)]}


def displayed(parent, note, weights):
    """(the race's horses with the moved winner, kept as the parent?). `parent`: v44's or v45's horses."""
    c.require([h["horse_id"] for h in parent] == [h["horse_id"] for h in note["horses"]], "MISS_RUNNERS")
    same = [dict(h) for h in parent]
    win = [h[HEADS[0]] for h in parent]
    if note["reason"] or min(win) <= 0:
        return same, True
    z = [weights["power"] * math.log(p) + weights["score"] * h["f"] for p, h in zip(win, note["horses"], strict=True)]
    e = [math.exp(v - max(z)) for v in z]
    scale = math.fsum(win) / math.fsum(e)
    moved = [{**h, HEADS[0]: v * scale} for h, v in zip(parent, e, strict=True)]
    return (same, True) if any(h[HEADS[0]] > h[HEADS[1]] for h in moved) else (moved, False)
