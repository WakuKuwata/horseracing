"""211 入口検査: 既存 10 時ジョブが保存した JRA 公式 10:00 単勝オッズと、JRDB SED の 10 時単勝オッズ(研究の値)を全馬で照合する。

  live/.venv/bin/python scripts/roi_loop/timed/parity_t10.py
  出力 artifacts/roi_loop/timed-v1/parity/t10.json(読むだけ・DB には触らない)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.jrdb_loop_probe197 import common as J  # noqa: E402

SERVICE = ROOT / "artifacts/source-exclusive180/service"
FORMAL = ROOT / "artifacts/source-adoption187/formal-sources"
OUT = ROOT / "artifacts/roi_loop/timed-v1/parity/t10.json"


def sed_file(day: dt.date) -> Path | None:
    hits = sorted(FORMAL.glob(f"{day.isoformat()}/attempts/*/SED{day:%y%m%d}.txt"))
    return hits[-1] if hits else None


def sed_t10(day: dt.date, path: Path) -> dict:
    out = {}
    for d in J.records("SED", path):
        rid, _hid = J.race_and_horse(d, day)
        if rid is None:
            continue
        v = J.number(d, 297, 6)
        out[(rid, int(J.number(d, 9, 2)))] = float(v) if v == v and v > 0 else None
    return out


def main() -> None:
    days, races, horses = [], [], []
    for svc in sorted(SERVICE.glob("*/automatic1000/races")):
        day = dt.date.fromisoformat(svc.parents[1].name)
        sp = sed_file(day)
        caps = sorted(svc.glob("*/stable-slot.json")) + sorted(svc.glob("*/decision.json"))
        days.append({"day": day.isoformat(), "captured_races": len(caps), "sed": str(sp.relative_to(ROOT)) if sp else None,
                     "sed_sha256": hashlib.sha256(sp.read_bytes()).hexdigest() if sp else None})
        if not sp or not caps:
            continue
        sed = sed_t10(day, sp)
        for c in caps:
            s = json.loads(c.read_text())
            q = s["quote"] if "quote" in s else s["official_quote"]
            post = s.get("post_at") or s.get("scheduled_post_at") or q.get("scheduled_post_at")
            exact = q["official_at"] == f"{day.isoformat()}T10:00:00+09:00"
            rid = s["race_id"]
            started = [r for r in q["rows"] if r["values"]["entry_status"] == "started"]
            sed_keys = {k for k in sed if k[0] == rid}
            n_match = n_diff = n_missing = 0
            for r in started:
                k = (rid, int(r["horse_number"]))
                jra, jr = r["values"]["win_odds"], sed.get(k, "absent")
                rec = {"race_id": rid, "horse_number": k[1], "jra": jra, "sed": None if jr == "absent" else jr}
                if jr == "absent" or jr is None:
                    n_missing += 1
                    rec["status"] = "SED_MISSING"
                elif abs(float(jra) - jr) < 1e-9:
                    n_match += 1
                    rec["status"] = "MATCH"
                else:
                    n_diff += 1
                    rec["status"] = "DIFF"
                horses.append(rec)
            races.append({"race_id": rid, "official_at": q["official_at"], "observed_at": q["observed_at"], "exact_10": exact,
                          "post_at": post, "file": c.name, "jra_started": len(started), "sed_horses": len(sed_keys),
                          "sed_with_t10": sum(1 for k in sed_keys if sed[k] is not None),
                          "match": n_match, "diff": n_diff, "sed_missing": n_missing})
    st = {s: sum(1 for h in horses if h["status"] == s) for s in ("MATCH", "DIFF", "SED_MISSING")}
    rep = {"days": days, "races": len(races), "exact_10_races": sum(r["exact_10"] for r in races), "horses": len(horses), "status": st,
           "all_match": bool(horses) and st["MATCH"] == len(horses),
           "race_detail": races, "non_match": [h for h in horses if h["status"] != "MATCH"]}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: rep[k] for k in ("days", "races", "exact_10_races", "horses", "status", "all_match")}, ensure_ascii=False, indent=1))
    for h in rep["non_match"][:20]:
        print(h)


if __name__ == "__main__":
    main()
