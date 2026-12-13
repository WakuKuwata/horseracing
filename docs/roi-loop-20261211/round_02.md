# ラウンド 2 の結果

- ラウンド定義の sha256: `8d5fab411b08f2a7`(V の採点前に凍結)
- 検証 V: 2023-11-09〜2026-11-08 の 10,383 レース / 開発 D: 2010-01-01〜2023-11-08 の 47,879 レース
- 累積の検定本数 M = 6(D で 100% 超の足切りを通った非対照の型だけを数える・Bonferroni の片側水準 0.0083)
- 精算の自己検査: 勝馬の単勝払戻と確定オッズ×100 の相対差 中央値 0.0000・払戻のあるレース 100.00%

| 判定 | パターン | 角度 | 券種 | 価格 | V 回収率 [95%] | 年別 (Y1/Y2/Y3) | 賭け数 | 購入レース(被覆) | 的中 | 上位10除く | ノイズ0.1/0.2 | D 回収率 | 落ちた条件 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REJECT | E14_win_mixev1.1_all | モデル期待値 | win | close | 114.4% [76%, 158%] | 92%/83%/171% | 1,188 | 1,056 (10%) | 51 | 57.5% | 103%/95% | 108.7% | p>=0.0083(Bonferroni M=6)・not all 3 years >1・hits<100・ex-top10<=1 |
| REJECT | X14_quinella_ptop_x_value | 券種 | quinella | close | 104.5% [85%, 127%] | 98%/104%/112% | 5,091 | 3,549 (34%) | 256 | 82.8% | 100%/93% | 96.6% | p>=0.0083(Bonferroni M=6)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | E11_win_ev1.2_6to40 | モデル期待値 | win | close | 102.6% [83%, 123%] | 93%/125%/91% | 1,569 | 1,349 (13%) | 105 | 80.9% | 89%/86% | 103.8% | p>=0.0083(Bonferroni M=6)・not all 3 years >1・ex-top10<=1・noise0.10<=1 |
| REJECT | E15_win_ev1.1_idm_top3 | 合議 | win | close | 98.3% [74%, 127%] | 105%/79%/109% | 576 | 562 (5%) | 79 | 66.3% | 97%/87% | 97.5% | ROI<=1・p>=0.0083(Bonferroni M=6)・not all 3 years >1・coverage<10%・hits<100・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | E12_win_ev1.15_10to60 | モデル期待値 | win | close | 97.2% [79%, 116%] | 96%/97%/99% | 2,296 | 1,877 (18%) | 105 | 76.2% | 92%/89% | 99.0% | ROI<=1・p>=0.0083(Bonferroni M=6)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | E13_win_mixev1.05_cap40 | モデル期待値 | win | close | 96.2% [76%, 117%] | 105%/96%/86% | 1,543 | 1,378 (13%) | 93 | 74.7% | 92%/88% | 100.5% | ROI<=1・p>=0.0083(Bonferroni M=6)・not all 3 years >1・hits<100・ex-top10<=1・noise0.10<=1 |
| REJECT | E16_win_ev1.0_steam | 合議 | win | close | 95.0% [87%, 103%] | 95%/95%/95% | 4,827 | 3,702 (36%) | 595 | 88.7% | — | 96.8% | ROI<=1・p>=0.0083(Bonferroni M=6)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | X11_quinella_value_pairs | 券種 | quinella | close | 92.9% [64%, 129%] | 101%/87%/91% | 7,691 | 3,166 (30%) | 84 | 49.3% | — | 94.4% | ROI<=1・p>=0.0083(Bonferroni M=6)・not all 3 years >1・hits<100・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | E18_win_ptop_under_q | モデル期待値 | win | close | 91.2% [80%, 103%] | 85%/88%/101% | 689 | 689 (7%) | 196 | 82.5% | — | 94.3% | ROI<=1・p>=0.0083(Bonferroni M=6)・not all 3 years >1・coverage<10%・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | X12_wide_value_pairs | 券種 | wide | close | 89.8% [73%, 109%] | 67%/117%/87% | 7,691 | 3,166 (30%) | 270 | 68.4% | — | 89.2% | ROI<=1・p>=0.0083(Bonferroni M=6)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | X13_trio_ptop_x_value | 券種 | trio | close | 86.9% [60%, 119%] | 46%/141%/75% | 7,193 | 2,981 (29%) | 86 | 46.0% | — | 87.0% | ROI<=1・p>=0.0083(Bonferroni M=6)・not all 3 years >1・hits<100・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | E17_win_ev1.0_drift_out | 合議 | win | close | 81.9% [67%, 97%] | 71%/76%/102% | 2,594 | 2,182 (21%) | 141 | 69.0% | — | 101.1% | ROI<=1・p>=0.0083(Bonferroni M=6)・not all 3 years >1・ex-top10<=1・noise0.10<=1 |
| CONTROL | C01_win_fav_r2 | 対照 | win | close | 79.0% [77%, 81%] | 79%/79%/78% | 10,383 | 10,383 (100%) | 3,503 | 78.5% | — | 77.9% |  |

## 仮説

- **C01_win_fav_r2**: 単勝 1 番人気(再現)
- **E11_win_ev1.2_6to40**: EV>1.2 を 6〜40 倍へ広げる(D 表で 1.00〜1.11)
- **E12_win_ev1.15_10to60**: EV>1.15 × 10〜60 倍(中穴の過小評価)
- **E13_win_mixev1.05_cap40**: 市場と 3:7 で混ぜた EV>1.05・40 倍未満(過大評価を削った期待値)
- **E14_win_mixev1.1_all**: 市場混合 EV>1.1 全オッズ
- **E15_win_ev1.1_idm_top3**: EV>1.1 かつ JRDB IDM 上位 3 位(独立した能力評価が支持)
- **E16_win_ev1.0_steam**: EV>1.0 かつ前日基準より売れた(当日の金が支持)・40 倍未満
- **E17_win_ev1.0_drift_out**: EV>1.0 かつ前日基準より売れなかった(見放しの反発)・40 倍未満
- **E18_win_ptop_under_q**: モデル 1 位の p が市場 q の 1.25 倍以上の時、その馬の単勝
- **X11_quinella_value_pairs**: 馬連: EV>1.0 の馬どうし(EV 上位 4 頭まで)
- **X12_wide_value_pairs**: ワイド: EV>1.0 の馬どうし(EV 上位 4 頭まで)
- **X13_trio_ptop_x_value**: 3連複: モデル 1 位軸 × EV>1.0 の相手 2 頭(相手 4 頭まで)
- **X14_quinella_ptop_x_value**: 馬連: モデル 1 位軸 × EV>1.1 の相手(EV 上位 4 頭)
