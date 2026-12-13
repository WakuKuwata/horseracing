"""回収率ループの台帳から、画面に出す一覧(artifacts/roi_loop/display.json)を書き出す。

出すのは「買える時点」(前日・当日 10 時・直前)で選んだ非対照の型のうち、直近 3 年(V)の回収率が 100% 以上のもの。
確定オッズで選んだ行は買えない価格なので出さない。同じ型 × 時点がラウンドをまたいで採り直されていれば最新だけ。
判定は台帳の値をそのまま写す(この一覧は採用ではない)。

使い方: training/.venv/bin/python scripts/roi_loop/export_display.py
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEDGER = REPO / "docs" / "roi-loop-20261211" / "ledger.jsonl"
OUT = REPO / "artifacts" / "roi_loop" / "display.json"
SCHEMA_VERSION = "roi-loop-display-v1"
FEW_HITS = 100  # 採用条件の的中下限と同じ

TIMING = {  # 台帳の時点 → 画面の時点
    "pre": "prev",  # ラウンド 1〜3 の「前日の基準オッズ」
    "prev": "prev",
    "t10": "t10",
    "tyb": "tyb",
}
FAIL_CODES = [  # 台帳の不合格理由(前方一致)→ 理由コード。画面の言葉は front が持つ
    ("ROI<=1", "roi_not_above_100"),
    ("p>=", "chance_not_excluded"),
    ("not all 3 years", "some_year_not_above_100"),
    ("coverage", "too_few_races"),
    ("hits<", "too_few_hits"),
    ("ex-top10", "depends_on_top10_hits"),
    ("noise", "fragile_to_odds_noise"),
    ("D<=1", "dev_period_not_above_100"),
]
V_RACES = 10383  # 直近 3 年(2023-11-09〜2026-11-08)の全レース


def timing_of(r: dict) -> str | None:
    return TIMING.get(r.get("timing") or r["price_basis"])


def code_of(name: str) -> str:
    """型の番号(P01・X21 など)。ラウンドをまたいだ同じ型の採り直しをまとめる鍵。"""
    base = name.split("@")[0]
    base = re.sub(r"^(T|R\d+)_", "", base)
    return base.split("_")[0]


def fail_codes(fails: list[str]) -> list[str]:
    out = []
    for f in fails:
        code = next((c for prefix, c in FAIL_CODES if f.startswith(prefix)), None)
        if code is None:
            raise ValueError(f"unknown fail reason in ledger: {f}")
        out.append(code)
    return out


def main() -> None:
    raw = LEDGER.read_bytes()
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    tried = [r for r in rows if not r["control"] and timing_of(r)]
    latest: dict[tuple[str, str, str], dict] = {}
    for r in tried:  # 型 × 券種 × 時点の最新版を先に決めてから、丸め前の回収率で絞る
        key = (code_of(r["name"]), r["bet_type"], timing_of(r))
        if key in latest and latest[key]["round"] == r["round"]:
            raise ValueError(f"two ledger rows share {key} in round {r['round']}")
        if key not in latest or r["round"] > latest[key]["round"]:
            latest[key] = r
    fav = next(r for r in rows if r["name"] == "C01_win_fav")
    items = []
    for (code, _bet, timing), r in latest.items():
        v = r["V"]
        if v["roi"] is None or v["roi"] < 1.0:
            continue
        items.append({
            "id": r["name"],
            "round": r["round"],
            "code": code,
            "description": r["hypothesis"],
            "angle": r["angle"],
            "bet_type": r["bet_type"],
            "timing": timing,
            "roi": v["roi"],
            "roi_ci_low": v["ci_lo"],
            "roi_ci_high": v["ci_hi"],
            "races": v["n_races"],
            "race_share": v["n_races"] / V_RACES,
            "bets": v["n_bets"],
            "hits": v["n_hits"],
            "hit_races": v.get("n_hit_races", v["n_hits"]),
            "few_hits": v["n_hits"] < FEW_HITS,
            "roi_without_top10": v["roi_ex_top10"],
            "yearly_roi": r["V_years"],
            # 本当の回収率が 100% ちょうどでも、偶然これ以上の成績が出る確率(片側 p・正規近似)
            "chance_by_luck": max(0.0, min(1.0, v["p_one_sided"])),
            "dev_roi": r["D"]["roi"],
            "status": "candidate" if r["verdict"] == "CANDIDATE" else "not_adopted",
            "reasons": fail_codes(r["fails"]),
        })
    order = {"prev": 0, "t10": 1, "tyb": 2}
    items.sort(key=lambda x: (order[x["timing"]], -x["races"], x["id"]))
    body = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "ledger_sha256": hashlib.sha256(raw).hexdigest(),
        "period": {"start": "2023-11-09", "end": "2026-11-08"},
        "tried": len(latest),
        "period_races": V_RACES,
        "adopted": sum(1 for r in rows if r["verdict"] == "CANDIDATE"),
        "baseline_roi": fav["V"]["roi"],  # 確定オッズ 1 番人気の単勝
        "items": items,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(body, ensure_ascii=False, indent=1))
    tmp.replace(OUT)  # 読み手が書きかけを見ないよう置換
    print(json.dumps({k: body[k] for k in ("tried", "adopted", "baseline_roi")} | {"items": len(items)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
