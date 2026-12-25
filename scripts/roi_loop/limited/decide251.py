"""251: 過去の開催日で、直前・30 分前・60 分前の期待値が「式どおり」に変わることを、手計算と比べて確かめる(本番には書かない)。

  training/.venv/bin/python scripts/roi_loop/limited/decide251.py 2026-12-20 --net 置き場/2026-12-20.json --work 使い捨ての置き場

code.patch を当てた写しの中で動かす。net.json が無いときの判断は今の本番の形と同じはずで、その p から補正 f を逆算し、
勝率 ∝ (1/オッズ)^power × exp(scale·f + weight·net) をここで別に計算して、net.json があるときの判断と比べる。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import racenet as RN
import run as R
import t30 as T30
import t60 as T60


def by_hand(row: dict, race: dict, horses: list[str], w: dict) -> tuple[np.ndarray, np.ndarray]:
    o, p = np.array(row["odds"]), np.array(row["p"])
    f = np.log(p) + np.log(o)
    v = np.array([race["net"][h] for h in horses])
    z = -w["power"] * np.log(o) + w["scale"] * f + w["net"] * (v - v.mean())
    e = np.exp(z - z.max())
    return e / e.sum(), e / e.sum() * o


def ok(path: Path) -> dict:
    return {r["race_id"]: r for r in R.decisions(path) if r.get("status") == "OK"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("day", type=dt.date.fromisoformat)
    p.add_argument("--net", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    doc, day = json.loads(a.net.read_text()), a.day
    w = json.loads((RN.HOME / str(day.year) / "form.json").read_text())["weights"]
    late, rep, rows = dt.datetime.combine(day, dt.time(23), R.JST), {}, {}
    defaults = {t: t.decide.__defaults__ for t in (T30, T60.T)}
    for form in ("without", "with"):
        RN.FORMS = {day.year: doc["form_sha256"]}
        out = a.work / form / "limited"
        R.morning(day, out)
        if form == "with":
            (out / day.isoformat() / RN.FILE).write_text(json.dumps(doc))
        R.decide(day, late, out)
        rows[form, "tyb"] = ok(out / day.isoformat() / "decisions.jsonl")
        for name, t in (("t30", T30), ("t60", T60.T)):
            t.LIMITED = out
            t.decide.__defaults__ = tuple(out if d == R.OUT else d for d in defaults[t])
            t.replay(day, a.work / form / name)
            rows[form, name] = ok(a.work / form / name / day.isoformat() / "decisions.jsonl")
    ids = R.pd.read_parquet(a.work / "with/limited" / day.isoformat() / "features.parquet").set_index(["race_id", "horse_number"]).horse_id.astype(str)
    for name in ("tyb", "t30", "t60"):
        old, new = rows["without", name], rows["with", name]
        gap, used, why = 0.0, 0, {}
        R.J.require(set(old) == set(new), f"RACES_DIFFER:{name}")
        for rid, x in new.items():
            y, note = old[rid], x["net"]
            R.J.require(x["odds"] == y["odds"] and y["net"] == {"reason": "NOT_MADE"}, f"INPUT_DIFFERS:{rid}")
            if note["reason"]:
                R.J.require(x["p"] == y["p"] and x["ev"] == y["ev"], f"SHOULD_BE_THE_PRESENT_FORM:{rid}")
                why[note["reason"]] = why.get(note["reason"], 0) + 1
                continue
            q, ev = by_hand(y, doc["races"][rid], [ids[rid, n] for n in x["horses"]], w)
            gap, used = max(gap, float(np.abs(q - x["p"]).max()), float(np.abs(ev - x["ev"]).max())), used + 1
            R.J.require(x["candidates"] == [n for n, e in zip(x["horses"], x["ev"], strict=True) if e > 1.0], f"CANDIDATES:{rid}")
        rep[name] = {"races": len(new), "with_net": used, "present_form": why, "largest_gap_by_hand": gap,
                     "candidates_before": sum(len(r["candidates"]) for r in old.values()), "candidates_after": sum(len(r["candidates"]) for r in new.values())}
    both = [(rows["with", "tyb"][r], x) for r, x in rows["with", "t30"].items() if r in rows["with", "tyb"] and rows["with", "tyb"][r]["horses"] == x["horses"]]
    d = [float(np.abs(RN.strength(a_) - RN.strength(b_)).max()) for a_, b_ in both]
    rep["tyb_vs_t30_same_strength"] = {"races": len(d), "equal_to_1e-9": sum(v < 1e-9 for v in d), "largest": max(d, default=None)}
    print(json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
