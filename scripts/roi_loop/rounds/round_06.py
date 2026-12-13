"""ラウンド 6(2026-12-11): 期待値を「勝つ確率 × 勝った場合の予想確定オッズ」で出す(資料 win-market-odds-20261211 の第 6 節 順序 3)。

時点: 直前(JRDB TYB・発走 3〜30 分前)/ 確定(参照)。
- c_s = 17 分前の市場^a × 前日モデル^b(D で決めた 2 母数)、m_s = 市場だけ(D で補正)
- fo_s = 勝った場合の予想確定オッズ(final_forecast.py・月ごとの拡大窓・勝ち馬補正)。確定時点では確定オッズそのもの
- 型は Codex に事前に示した 5 本+市場だけの対照。V を見た後に型・閾値を変えていない(既読期間の探索採点)。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import Pattern, single  # noqa: E402

ROUND = 6
TIMINGS = ["tyb", "final"]


def W(mask_fn):
    return lambda h: single(h[mask_fn(h)])


PATTERNS = [
    Pattern("R6_C01_win_fav", "対照", "単勝 1 番人気(時点ごと)", "timed", "win", W(lambda h: h.pop_s == 1), control=True),
    Pattern("R6_F01_win_evf1.0", "予想確定オッズ", "勝つ確率 × 勝った場合の予想確定オッズ > 1.0", "timed", "win",
            W(lambda h: h.evf_s > 1.0)),
    Pattern("R6_F02_win_evf1.1", "予想確定オッズ", "勝つ確率 × 勝った場合の予想確定オッズ > 1.1", "timed", "win",
            W(lambda h: h.evf_s > 1.1)),
    Pattern("R6_F03_win_evf1.0_cap20", "予想確定オッズ", "勝つ確率 × 予想確定オッズ > 1.0 で、その時点のオッズ 20 倍未満", "timed", "win",
            W(lambda h: (h.evf_s > 1.0) & (h.odds_s < 20))),
    Pattern("R6_F04_win_evf_top", "予想確定オッズ", "レース内で 勝つ確率 × 予想確定オッズ が 1 位かつ 1.0 超", "timed", "win",
            W(lambda h: (h.evf_rank == 1) & (h.evf_s > 1.0))),
    Pattern("R6_F05_win_naive1.0", "予想確定オッズ(比較)", "勝つ確率 × その時点のオッズ > 1.0(確定オッズを予想しない素朴な期待値)", "timed", "win",
            W(lambda h: h.c_s * h.odds_s > 1.0)),
    Pattern("R6_F06_win_mkt_evf1.0", "予想確定オッズ(市場だけ)", "市場だけの勝つ確率 × 予想確定オッズ > 1.0(前日モデルを使わない対照)", "timed", "win",
            W(lambda h: h.m_s * h.fo_s > 1.0)),
]
