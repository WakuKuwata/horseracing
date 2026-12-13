"""ラウンド 8(2026-12-11): 市場の誤りの補正 f を判断時点の市場に掛ける(new-info-study の購入側)。

f は確定市場をオフセットにした条件付きロジットで、KYI 前日指数・基準オッズ・当日馬体重・SED 過去走評価値(lag 7)・血統だけから学習
(市場の列は f に入れない・学習 2010〜2022-11-08・早期停止 〜2023-11-08)。V の対数損失は確定市場の再校正より −0.0086。
判断時点の勝つ確率 pn_s = softmax(log q_s + f)、期待値 evn_s = pn_s × その時点のオッズ。
- 時点: 10 時(発走 30 分以上前)/ 直前(TYB)/ 確定(参照)。共通レースだけ。
- D は f の学習期間と重なる(学習内=楽観)。V は既読期間だが f と型は V の回収率を見る前に固定。
- 当日馬体重は発走約 70 分前の公表なので、10 時の時点では本来使えない(注記・前向き確認では 10 時に使わない)。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import Pattern, single  # noqa: E402

ROUND = 8
TIMINGS = ["t10", "tyb", "final"]


def W(mask_fn):
    return lambda h: single(h[h.evn_s.notna() & mask_fn(h)])


PATTERNS = [
    Pattern("R8_C01_win_fav", "対照", "単勝 1 番人気(時点ごと)", "timed", "win", W(lambda h: h.pop_s == 1), control=True),
    Pattern("R8_N01_win_evn1.0", "市場の誤りの補正", "(その時点の市場 × 補正)の勝つ確率 × その時点のオッズ > 1.0", "timed", "win",
            W(lambda h: h.evn_s > 1.0)),
    Pattern("R8_N02_win_evn1.2", "市場の誤りの補正", "同 > 1.2", "timed", "win", W(lambda h: h.evn_s > 1.2)),
    Pattern("R8_N03_win_evn1.0_cap21", "市場の誤りの補正", "同 > 1.0 で、その時点のオッズ 21 倍未満", "timed", "win",
            W(lambda h: (h.evn_s > 1.0) & (h.odds_s < 21))),
    Pattern("R8_N04_win_evn1.1_cap21", "市場の誤りの補正", "同 > 1.1 で、その時点のオッズ 21 倍未満", "timed", "win",
            W(lambda h: (h.evn_s > 1.1) & (h.odds_s < 21))),
    Pattern("R8_N05_win_evn_top", "市場の誤りの補正", "レース内で期待値 1 位かつ 1.0 超", "timed", "win",
            W(lambda h: (h.evn_rank == 1) & (h.evn_s > 1.0))),
]
