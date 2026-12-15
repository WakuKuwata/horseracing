"""197 K: same-day JRDB pre-race indices from the KYI of the target race day (delivered the evening before)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import common as C

# name -> (1-based position, bytes) in the KYI record (public spec 第11版a)
NUMERIC = {
    # 指数
    "idm": (55, 5),
    "jockey_index": (60, 5),
    "info_index": (65, 5),
    "sogo_index": (85, 5),
    "ninki_index": (140, 5),
    "chokyo_index": (145, 5),
    "kyusha_index": (150, 5),
    "gekiso_index": (161, 3),
    "manken_index": (535, 3),
    "jockey_exp_win": (461, 4),
    "jockey_exp_rentai": (157, 4),
    "jockey_exp_show": (465, 4),
    # 状態・適性(コードを数値のまま)
    "josho": (92, 1),
    "rotation": (93, 3),
    "chokyo_arrow": (155, 1),
    "kyusha_hyoka": (156, 1),
    "distance_aptitude": (91, 1),
    "omo_aptitude": (166, 1),
    "turf_aptitude": (334, 1),
    "dirt_aptitude": (335, 1),
    "predicted_style": (90, 1),
    # 展開予想
    "pred_ten_index": (359, 5),
    "pred_pace_index": (364, 5),
    "pred_agari_index": (369, 5),
    "pred_ichi_index": (374, 5),
    "pred_mid_rank": (380, 2),
    "pred_mid_diff": (382, 2),
    "pred_late3f_rank": (385, 2),
    "pred_late3f_diff": (387, 2),
    "pred_goal_rank": (390, 2),
    "pred_goal_diff": (392, 2),
    "start_index": (520, 4),
    "deokure_rate": (524, 4),
    # 印の数
    "tokutei_honmei": (110, 3),
    "tokutei_taikou": (113, 3),
    "tokutei_tanana": (116, 3),
    "tokutei_renka": (119, 3),
    "tokutei_batsu": (122, 3),
    "sogo_honmei": (125, 3),
    "sogo_taikou": (128, 3),
    "sogo_tanana": (131, 3),
    "sogo_renka": (134, 3),
    "sogo_batsu": (137, 3),
    # 基準オッズ
    "kijun_odds": (96, 5),
    "kijun_popularity": (101, 2),
    "kijun_place_odds": (103, 5),
}
RANKS = {
    "gekiso_rank": (449, 2),
    "ls_rank": (451, 2),
    "ten_rank": (453, 2),
    "pace_rank": (455, 2),
    "agari_rank": (457, 2),
    "ichi_rank": (459, 2),
}
PACE = {"H": 1.0, "M": 0.0, "S": -1.0}
PREFIX = "jrdb197_k_"
FEATURES = tuple(
    [PREFIX + n for n in NUMERIC]
    + [PREFIX + "pred_pace"]
    + [PREFIX + n + "_frac" for n in RANKS]
    + [
        PREFIX + "log_odds_over_kijun",
        PREFIX + "idm_rank_frac",
        PREFIX + "idm_minus_top",
        PREFIX + "sogo_rank_frac",
        PREFIX + "sogo_minus_top",
    ]
)


def read_kyi():
    rows = []
    for day, path in C.raw_days("KYI"):
        for data in C.records("KYI", path):
            rid, hid = C.race_and_horse(data, day)
            if rid is None:
                continue
            row = {"race_id": rid, "horse_id": hid}
            for name, (pos, size) in {**NUMERIC, **RANKS}.items():
                row[name] = C.number(data, pos, size)
            row["pred_pace"] = PACE.get(C.text(data, 379, 1), np.nan)
            rows.append(row)
    kyi = pd.DataFrame(rows)
    C.require(not kyi.duplicated(C.KEYS).any(), "KYI_KEYS_AMBIGUOUS")
    return kyi


def roster_relatives(kyi):
    """In-race relatives over every declared KYI horse (no final start/scratch knowledge)."""
    out = kyi.copy()
    out.loc[~out.josho.between(1, 4), "josho"] = np.nan  # 5 = "?"; anything else is not a spec code
    group = out.groupby("race_id", sort=False)
    declared = group.horse_id.transform("size")
    for name in RANKS:
        value = out[name].where(out[name].between(1, 18))
        out[name + "_frac"] = value / declared
    for name in ("idm", "sogo_index"):
        short = "idm" if name == "idm" else "sogo"
        known = group[name].transform("count")
        rank = group[name].rank(method="average", ascending=False)
        out[short + "_rank_frac"] = (rank / known).where(known.ge(2))
        out[short + "_minus_top"] = (out[name] - group[name].transform("max")).where(known.ge(2))
    return out


def build(base, kyi):
    rel = roster_relatives(kyi)
    merged = base[C.KEYS + ["odds"]].merge(rel, on=C.KEYS, how="left", validate="one_to_one", indicator=True)
    C.require(merged[C.KEYS].equals(base[C.KEYS].reset_index(drop=True)), "K_JOIN_CHANGED_BASE")
    found = merged.pop("_merge").eq("both")
    kijun = merged.kijun_odds.where(merged.kijun_odds.gt(0))
    merged["log_odds_over_kijun"] = np.log(merged.odds.where(merged.odds.gt(0)) / kijun)
    out = base[C.KEYS].reset_index(drop=True).copy()
    for name in FEATURES:
        out[name] = merged[name.removeprefix(PREFIX)].to_numpy(float)
    return out, {
        "rows": len(out),
        "kyi_rows": len(kyi),
        "joined": int(found.sum()),
        "coverage": {name: float(out[name].notna().mean()) for name in FEATURES},
    }


def main():
    base = C.load_base(C.KEYS + ["odds"])
    kyi = read_kyi()
    (C.ART / "features").mkdir(parents=True, exist_ok=True)
    kyi.to_parquet(C.ART / "features/kyi_raw.parquet", index=False)
    out, audit = build(base, kyi)
    out.to_parquet(C.ART / "features/K.parquet", index=False)
    (C.ART / "features/K.audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1))
    print(json.dumps({k: audit[k] for k in ("rows", "kyi_rows", "joined")} | {"features": len(FEATURES)}))


if __name__ == "__main__":
    main()
