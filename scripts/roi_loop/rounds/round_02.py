"""ラウンド 2(2026-12-11): ラウンド 1 の学び → v5 期待値だけが D で 100% 近辺。それを「広げる」「過大を削る」「別の券種に移す」。

D(2010〜2023-11)の EV 帯 × オッズ帯の表(round_02 の設計メモ):
  EV 1.2〜1.5 で 6〜10 倍 1.07・10〜20 倍 1.00・20〜40 倍 1.11、EV>1.5 は 0.96〜1.05。EV 1.0〜1.2 は 0.88〜1.04。
  EV>1 & 21 倍未満の年別は 0.90〜1.03(2010〜2023)= 広い集合は損益分岐の手前。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import Pattern, combos, formation, single  # noqa: E402

ROUND = 2


def W(mask_fn):
    return lambda h: single(h[mask_fn(h)])


def mix_ev(h, a=0.3):
    """市場と混ぜて勝者の呪いを削る: p_mix ∝ q^a · p^(1-a)(レース内で正規化)× 確定オッズ。"""
    lp = a * np.log(h.q_s) + (1 - a) * np.log(h.p_v5)
    w = np.exp(lp)
    pm = w / w.groupby(h.race_id).transform("sum")
    return pm * h.odds_s


def value_pairs(h, bet_type, ev_min=1.0, max_rank=4):
    """期待回収率>ev_min の馬どうしの 2 頭券(各レース EV 上位 max_rank 頭まで)。"""
    v = (h.ev_s > ev_min) & (h.ev_rank <= max_rank)
    return combos(h, "ev_rank", max_rank, bet_type, mask=v)


PATTERNS = [
    Pattern("C01_win_fav_r2", "対照", "単勝 1 番人気(再現)", "close", "win", W(lambda h: h.pop_s == 1), control=True),

    # 細胞を広げる
    Pattern("E11_win_ev1.2_6to40", "モデル期待値", "EV>1.2 を 6〜40 倍へ広げる(D 表で 1.00〜1.11)", "close", "win",
            W(lambda h: (h.ev_s > 1.2) & h.odds_s.between(6, 40))),
    Pattern("E12_win_ev1.15_10to60", "モデル期待値", "EV>1.15 × 10〜60 倍(中穴の過小評価)", "close", "win",
            W(lambda h: (h.ev_s > 1.15) & h.odds_s.between(10, 60))),
    # 過大を削る(勝者の呪い対策)
    Pattern("E13_win_mixev1.05_cap40", "モデル期待値", "市場と 3:7 で混ぜた EV>1.05・40 倍未満(過大評価を削った期待値)", "close", "win",
            W(lambda h: (mix_ev(h) > 1.05) & (h.odds_s < 40))),
    Pattern("E14_win_mixev1.1_all", "モデル期待値", "市場混合 EV>1.1 全オッズ", "close", "win",
            W(lambda h: mix_ev(h) > 1.1)),
    # 別の情報で裏づけ
    Pattern("E15_win_ev1.1_idm_top3", "合議", "EV>1.1 かつ JRDB IDM 上位 3 位(独立した能力評価が支持)", "close", "win",
            W(lambda h: (h.ev_s > 1.1) & (h.idm_rank <= 3))),
    Pattern("E16_win_ev1.0_steam", "合議", "EV>1.0 かつ前日基準より売れた(当日の金が支持)・40 倍未満", "close", "win",
            W(lambda h: (h.ev_s > 1.0) & (h.drift < 0) & (h.odds_s < 40))),
    Pattern("E17_win_ev1.0_drift_out", "合議", "EV>1.0 かつ前日基準より売れなかった(見放しの反発)・40 倍未満", "close", "win",
            W(lambda h: (h.ev_s > 1.0) & (h.drift > 0.2) & (h.odds_s < 40))),
    # モデル本命が市場に過小評価されている時だけ
    Pattern("E18_win_ptop_under_q", "モデル期待値", "モデル 1 位の p が市場 q の 1.25 倍以上の時、その馬の単勝", "close", "win",
            W(lambda h: (h.p_rank == 1) & (h.p_v5 >= 1.25 * h.q_s))),
    # 組合せ券に移す(控除率は高いが、2 頭とも割安なら掛け算で効くか)
    Pattern("X11_quinella_value_pairs", "券種", "馬連: EV>1.0 の馬どうし(EV 上位 4 頭まで)", "close", "quinella",
            lambda h: value_pairs(h, "quinella")),
    Pattern("X12_wide_value_pairs", "券種", "ワイド: EV>1.0 の馬どうし(EV 上位 4 頭まで)", "close", "wide",
            lambda h: value_pairs(h, "wide")),
    Pattern("X13_trio_ptop_x_value", "券種", "3連複: モデル 1 位軸 × EV>1.0 の相手 2 頭(相手 4 頭まで)", "close", "trio",
            lambda h: trio_axis(h)),
    Pattern("X14_quinella_ptop_x_value", "券種", "馬連: モデル 1 位軸 × EV>1.1 の相手(EV 上位 4 頭)", "close", "quinella",
            lambda h: formation(h, h.p_rank == 1, (h.ev_s > 1.1) & (h.ev_rank <= 4) & (h.p_rank > 1), "quinella")),
]


def trio_axis(h):
    import itertools

    axis = h[h.p_rank == 1][["race_id", "horse_number"]].set_index("race_id").horse_number
    part = h[(h.ev_s > 1.0) & (h.p_rank > 1)].sort_values(["race_id", "ev_rank"]).groupby("race_id").head(4)
    rows = []
    for rid, nums in part.groupby("race_id").horse_number:
        if rid not in axis.index or len(nums) < 2:
            continue
        a = int(axis[rid])
        for b, c in itertools.combinations([int(x) for x in nums], 2):
            rows.append((rid, "-".join(map(str, sorted((a, b, c))))))
    return pd.DataFrame(rows, columns=["race_id", "key"])
