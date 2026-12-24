"""前夜に作った旧 6 モデル平均の記録を読み、v50 の 3 つの確率に足す。オッズも馬体重も過去走も読まない。

- v50 と同じ作り:**v44 の値**から、1 着の点数に s·log(v44 の 1 着) + a·能力の点数 + b·騎手と調教師を切り離した点数 + c·m、
  着内の点数も同じ形(2 着以内と 3 着以内の両方を動かす)。m = 旧モデルの 1 着の確率の log(レースの平均との差)。重みは確認の前に固定した 1 組。
- 使うのは、朝の予測の入力の締切より前に作られた記録だけ。記録がない・作りが違う・馬が足りない・走った馬がいないレース・確率の順序が崩れるレースは、
  v50 の値のまま(理由を残す)。予測は止めない。
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd

from scripts.jrdb_morning184 import common as c
from scripts.stable_people_stage.people import HEADS
from scripts.stable_text_stage import formula

ROOT = c.ROOT
LIVE = ROOT / "artifacts/stable-old-mix/live"
SCHEMA = "stable-old-mix-night-v1"
MODELS_SHA = "28f39715a9c1dba13755ee44f3a439099d5aaffd94685ac11e4d23166b388471"  # the six models that were confirmed


def source(day, until):
    """{"reason", "files", "made_at", "races": {race: {horse: chance}}}: the newest record for `day` made by `until`."""
    try:
        found = []
        for path in sorted((LIVE / day.isoformat()).glob("mix-*.json")):
            doc = c.read(path)
            if dt.datetime.fromisoformat(doc["made_at"]) <= until:
                found.append((dt.datetime.fromisoformat(doc["made_at"]), path))
        if not found:
            return {"reason": "MIX_NOT_MADE", "files": {}, "races": {}}
        path = max(found)[1]
        doc = c.sealed(c.read(path), "mix_sha")
        c.require(doc["schema"] == SCHEMA and doc["race_date"] == day.isoformat() and doc["model_bundle_sha"] == MODELS_SHA
                  and doc["target_market_prices_used"] is False and doc["body_weight_known"] is False, "MIX_OTHER_MODELS")
        return {"reason": None, "made_at": doc["made_at"], "races": doc["races"], "files": {"record": path.name, "mix_sha": doc["mix_sha"], "frozen_sha": doc["frozen_sha"]}}
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError) as error:
        why = str(error)
        return {"reason": why if why.startswith("MIX_") and " " not in why else f"MIX_UNREADABLE_{type(error).__name__}", "files": {}, "races": {}}


def race_note(found, race_id, horses):
    """The record of one race: every runner's log chance (centred on the runners), or the reason why there is none."""
    own = found["races"].get(race_id)
    reason = found["reason"] or (None if own else "MIX_RACE_ABSENT")
    if reason is None and any(not (isinstance(own.get(h["horse_id"]), float) and 0 < own[h["horse_id"]] < 1) for h in horses):
        reason = "MIX_OTHER_RUNNERS"
    v = [0.0 if reason else math.log(own[h["horse_id"]]) for h in horses]
    middle = math.fsum(v) / len(v)
    return {"reason": reason, "made_at": None if reason else found["made_at"], "files": found["files"],
            "horses": [{"horse_id": h["horse_id"], "mix": 0.0 if reason else x - middle} for h, x in zip(horses, v, strict=True)]}


def reason(people, mix):
    """Why nothing is added to a race, or None. `people`: v50's own record of it; `mix`: this version's."""
    return mix["reason"] or people["reason"]


def displayed(parent, base, people, mix, weights):
    """(the race's horses, kept as the parent?). `parent`: v50's or v51's horses, what stays when nothing is moved; `base`: v44's or v45's,
    which every term is added to; `weights`: {"win", "top3"} -> [scale, ability, people, mix]."""
    ids = [h["horse_id"] for h in parent]
    c.require(all(ids == [h["horse_id"] for h in t] for t in (base, people["horses"], mix["horses"])), "OLD_MIX_RUNNERS")
    same, now = [dict(h) for h in parent], pd.DataFrame(base)
    win = now[HEADS[0]].to_numpy(float)
    if reason(people, mix) or win.min() <= 0:
        return same, True
    x = np.array([[h["ability"], h["people"], m["mix"]] for h, m in zip(people["horses"], mix["horses"], strict=True)])
    p = np.clip(now[HEADS[2]].to_numpy(float), 1e-9, 1 - 1e-9)
    score = {k: weights[k][0] * v + x @ np.asarray(weights[k][1:]) for k, v in (("win", np.log(win)), ("top3", np.log(p / (1 - p))))}
    out, stats = formula.apply(now.assign(race_id="race"), score, 1.0)
    if stats["races_kept_as_parent"]:
        return same, True
    return [{**h, **{k: float(out.loc[i, k]) for k in HEADS}} for i, h in enumerate(parent)], False
