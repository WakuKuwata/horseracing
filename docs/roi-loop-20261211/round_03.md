# ラウンド 3 の結果

- ラウンド定義の sha256: `377976117c37541c`(V の採点前に凍結)
- 検証 V: 2023-11-09〜2026-11-08 の 10,383 レース / 開発 D: 2010-01-01〜2023-11-08 の 47,879 レース
- 累積の検定本数 M = 8(D で 100% 超の足切りを通った非対照の型だけを数える・Bonferroni の片側水準 0.0063)
- 精算の自己検査: 勝馬の単勝払戻と確定オッズ×100 の相対差 中央値 0.0000・払戻のあるレース 100.00%

| 判定 | パターン | 角度 | 券種 | 価格 | V 回収率 [95%] | 年別 (Y1/Y2/Y3) | 賭け数 | 購入レース(被覆) | 的中 | 上位10除く | ノイズ0.1/0.2 | D 回収率 | 落ちた条件 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REJECT | P01_win_preEVk1.2 | 前日モデル | win | pre | 111.9% [92%, 135%] | 125%/118%/91% | 2,380 | 2,103 (20%) | 421 | 85.2% | — | 91.6% | p>=0.0063(Bonferroni M=8)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | X21_quinella_ptop_x_mixev | 券種 | quinella | close | 111.3% [82%, 144%] | 104%/88%/143% | 2,355 | 1,936 (19%) | 92 | 75.7% | 109%/100% | 99.2% | p>=0.0063(Bonferroni M=8)・not all 3 years >1・hits<100・ex-top10<=1・D<=1 |
| REJECT | E22_win_mixev0.3_1.1_cap50 | モデル期待値 | win | close | 102.3% [70%, 138%] | 93%/89%/127% | 795 | 742 (7%) | 44 | 55.9% | 96%/92% | 105.7% | p>=0.0063(Bonferroni M=8)・not all 3 years >1・coverage<10%・hits<100・ex-top10<=1・noise0.10<=1 |
| REJECT | X22_quinella_ptop_x_ev1.1_pre | 合議 | quinella | close | 98.2% [79%, 118%] | 102%/103%/88% | 1,176 | 1,121 (11%) | 132 | 76.7% | 92%/87% | 94.5% | ROI<=1・p>=0.0063(Bonferroni M=8)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | E21_win_mixev0.5_1.1 | モデル期待値 | win | close | 97.7% [20%, 201%] | 158%/86%/58% | 164 | 158 (2%) | 5 | 0.0% | 104%/93% | 111.4% | ROI<=1・p>=0.0063(Bonferroni M=8)・not all 3 years >1・coverage<10%・hits<100・ex-top10<=1 |
| REJECT | P02_win_preEVk1.1_cap30 | 前日モデル | win | pre | 93.7% [85%, 102%] | 93%/92%/96% | 4,157 | 3,652 (35%) | 979 | 85.5% | — | 90.4% | ROI<=1・p>=0.0063(Bonferroni M=8)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | P12_win_preEVc1.05_v5EV1.05 | 合議 | win | close | 83.9% [61%, 109%] | 72%/86%/100% | 1,669 | 1,442 (14%) | 70 | 50.3% | — | 95.6% | ROI<=1・p>=0.0063(Bonferroni M=8)・not all 3 years >1・hits<100・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | P03_win_pretop_kpop3plus | 前日モデル | win | pre | 80.5% [63%, 98%] | 81%/69%/92% | 343 | 343 (3%) | 71 | 63.5% | — | 89.1% | ROI<=1・p>=0.0063(Bonferroni M=8)・not all 3 years >1・coverage<10%・hits<100・ex-top10<=1・D<=1 |
| REJECT | P06_wide_pre1_x_pre2to4 | 前日モデル | wide | pre | 77.8% [76%, 80%] | 77%/79%/77% | 30,051 | 10,017 (96%) | 7,215 | 77.3% | — | 80.0% | ROI<=1・p>=0.0063(Bonferroni M=8)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | P05_quinella_pre12 | 前日モデル | quinella | pre | 77.0% [73%, 81%] | 79%/75%/77% | 10,017 | 10,017 (96%) | 1,530 | 75.1% | — | 78.5% | ROI<=1・p>=0.0063(Bonferroni M=8)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | P04_place_pretop_kplace1.8 | 前日モデル | place | pre | 74.4% [68%, 81%] | 69%/68%/89% | 676 | 676 (7%) | 271 | 70.3% | — | 86.3% | ROI<=1・p>=0.0063(Bonferroni M=8)・not all 3 years >1・coverage<10%・ex-top10<=1・D<=1 |
| REJECT | P11_win_preEVc1.15 | 前日モデル | win | close | 69.3% [62%, 77%] | 71%/68%/68% | 30,758 | 9,377 (90%) | 789 | 61.5% | — | 80.5% | ROI<=1・p>=0.0063(Bonferroni M=8)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| CONTROL | C01_win_fav_r3 | 対照 | win | close | 79.0% [77%, 81%] | 79%/79%/78% | 10,383 | 10,383 (100%) | 3,503 | 78.5% | — | 77.9% |  |

## 仮説

- **C01_win_fav_r3**: 単勝 1 番人気(再現)
- **P01_win_preEVk1.2**: 前日モデル勝率 × 基準オッズ > 1.2(前日に買える期待値)
- **P02_win_preEVk1.1_cap30**: 前日期待値 > 1.1 かつ基準 30 倍未満
- **P03_win_pretop_kpop3plus**: 前日モデル 1 位が基準人気 3 位以下
- **P04_place_pretop_kplace1.8**: 前日モデル 1 位で基準複勝 1.8 倍以上の複勝
- **P05_quinella_pre12**: 馬連 前日モデル 1-2 位の 1 点
- **P06_wide_pre1_x_pre2to4**: ワイド 前日モデル 1 位軸 × 2〜4 位(3 点)
- **P11_win_preEVc1.15**: 前日モデル勝率 × 確定オッズ > 1.15(当日売れなかった前日評価馬)
- **P12_win_preEVc1.05_v5EV1.05**: 前日モデルと v5 の両方で期待値 > 1.05
- **E21_win_mixev0.5_1.1**: 市場混合を 5:5 にした EV>1.1(より強く削る)
- **E22_win_mixev0.3_1.1_cap50**: 市場混合 3:7 EV>1.1・50 倍未満(大穴の 1 発依存を外す)
- **X21_quinella_ptop_x_mixev**: 馬連 モデル 1 位軸 × 市場混合 EV>1.05 の相手(4 頭まで)
- **X22_quinella_ptop_x_ev1.1_pre**: 馬連 モデル 1 位軸 × EV>1.1 かつ前日モデル上位 5 位の相手
