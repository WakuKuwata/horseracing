"""ラウンド 5(2026-12-11): 直前(JRDB TYB・発走 3〜30 分前の単勝オッズ)を足した 4 時点の比較。

時点: 前日(基準オッズ)/ 当日 10 時 / 直前(TYB)/ 確定(対照)。共通レースは 4 時点すべてで価格がそろうレース。
直前オッズは 2023 年からなので、このラウンドの D は 2023-01〜2023-11 だけ(足切りは同じ時点の D)。
ラウンド 4 の型を同じ定義で採り直し(名前は R5_ で新しい検定として数える)+ 直前ならではの「10 時からの売れ方」の型。
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import Pattern, combos, formation, single  # noqa: E402

ROUND = 5
TIMINGS = ["prev", "t10", "tyb", "final"]


def W(mask_fn):
    return lambda h: single(h[mask_fn(h)])


def mix_ev(h, a=0.3):
    w = np.exp(a * np.log(h.q_s) + (1 - a) * np.log(h.p_s))
    return w / w.groupby(h.race_id).transform("sum") * h.odds_s


def since10(h):
    """10 時から選定時点までの売れ方(負=売れた)。10 時より前の時点では NaN。"""
    return np.log(h.odds_s / h.odds_t10)


PATTERNS = [
    Pattern("R5_C01_win_fav", "対照", "単勝 1 番人気(時点ごと)", "timed", "win", W(lambda h: h.pop_s == 1), control=True),
    Pattern("R5_E01_win_ev1.0_cap21", "モデル期待値", "v5 期待値>1.0・21 倍未満", "timed", "win",
            W(lambda h: (h.ev_s > 1.0) & (h.odds_s < 21))),
    Pattern("R5_E04_win_evtop_ge1", "モデル期待値", "レース内 v5 期待値 1 位を 1.0 超の時だけ", "timed", "win",
            W(lambda h: (h.ev_rank == 1) & (h.ev_s > 1.0))),
    Pattern("R5_E11_win_ev1.2_6to40", "モデル期待値", "v5 期待値>1.2 × 6〜40 倍", "timed", "win",
            W(lambda h: (h.ev_s > 1.2) & h.odds_s.between(6, 40))),
    Pattern("R5_E14_win_mixev1.1", "モデル期待値", "市場と 3:7 で混ぜた期待値>1.1", "timed", "win",
            W(lambda h: mix_ev(h) > 1.1)),
    Pattern("R5_P01_win_preEV1.2", "前日モデル", "前日モデル勝率 × その時点のオッズ > 1.2", "timed", "win",
            W(lambda h: h.p_pre * h.odds_s > 1.2)),
    Pattern("R5_X02_quinella_p12", "券種", "馬連 v5 勝率 1-2 位の 1 点", "timed", "quinella",
            lambda h: combos(h, "p_rank", 2, "quinella")),
    Pattern("R5_X14_quinella_ptop_x_ev1.1", "券種", "馬連 v5 1 位軸 × 期待値>1.1 の相手(期待値上位 4 頭)", "timed", "quinella",
            lambda h: formation(h, h.p_rank == 1, (h.ev_s > 1.1) & (h.ev_rank <= 4) & (h.p_rank > 1), "quinella")),
    Pattern("R5_X21_quinella_ptop_x_mixev", "券種", "馬連 v5 1 位軸 × 市場混合期待値>1.05 の相手(4 頭まで)", "timed", "quinella",
            lambda h: (lambda m: formation(h, h.p_rank == 1, (m > 1.05) & (h.p_rank > 1)
                                           & (m.groupby(h.race_id).rank(method="first", ascending=False) <= 4), "quinella"))(mix_ev(h))),
    # 直前ならではの型(10 時より後の時点でだけ買い目が出る)
    Pattern("R5_S01_win_late_steam_5to30", "売れ方", "10 時から 2/3 以下まで売れた 5〜30 倍(直前の賢い金に乗る)", "timed", "win",
            W(lambda h: (since10(h) < -0.405) & h.odds_s.between(5, 30))),
    Pattern("R5_S02_win_ev1.0_steaming", "売れ方", "v5 期待値>1.0 で 10 時より売れている・30 倍未満", "timed", "win",
            W(lambda h: (h.ev_s > 1.0) & (since10(h) < 0) & (h.odds_s < 30))),
    Pattern("R5_S03_win_ev1.1_drifting", "売れ方", "v5 期待値>1.1 で 10 時より売れなくなった(見放しの反発)・40 倍未満", "timed", "win",
            W(lambda h: (h.ev_s > 1.1) & (since10(h) > 0.2) & (h.odds_s < 40))),
]
