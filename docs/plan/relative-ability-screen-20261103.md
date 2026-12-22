# ROI77既存能力軸の相対化6列・3seed検証計画

2026年11月3日。059のレース内相対化という機構を、ROI77に存在する能力軸だけへ限定移植する。059全13列や元059そのものを再現した実験とは呼ばない。

## 固定した候補と学習

追加列は `career_win_rate`, `career_top3_rate`, `avg_last3_finish`, `jockey_win_rate_365`, `trainer_win_rate_365` の self − 他started馬の非欠損平均5列と、`career_win_rate` の全started馬内平均同順位percentile 1列。高い元値ほど高percentileとし、欠損は順位母数から除外してNaNを保つ。自己欠損または他の有効値0件の差分はNaN。欠損を0埋めせず、finish軸も符号反転しない。completefieldのみ使う。

元143 weighted_baselineの77列+固定6列、binary、同BASE_PARAMS、300round、元installed LightGBMの行baggingを使う。query baggingの隔離修正ライブラリは使用しない。重みは同じ143 OOFから同関数で再構築し、全ベクトルbytes SHAと重みmetadataを同年全3対照に照合する。カテゴリ辞書は学習年だけで作成し、既存77列の対照と一致させる。

seed 1,2,3 × 2019〜2026年の24新fitのみ。2007年以降から各評価年の前年末まで学習し、評価上限は2026年6月26日（実際の最終開催6月21日）。年の実行順は2026から降順、最大2worker各1thread。対照は同じ3seedの元143保存モデル。15seedの旧③正規化結果は参考であり主対照にしない。このprotocolは24本で止め、結果からseed・期間・閾値・列・パラメータを変更しない。拡大は全体計画 `docs/plan/roi-next-methods-20261103.md` の事前固定gate成立時だけ、既存3model/sourceを保つ別extension protocolで96本を追加する。本protocol自身は拡大を実行しない。

## 評価と凍結

候補と対照とも3本の未正規化binary確率を先に平均し、その後に全出走馬合計1へ正規化する。主政策はstrict EV>1.2、1レース予算1000円、最大10頭、EV降順・同値は馬番/horse_id順、均等100円単位floor、残額現金。補助政策は全該当馬を各100円。保存確定オッズ精算の近似であり、当時実行可能な利益とは呼ばない。

全24,855レース・807日を共通母集団として、利益・ROI・最大DD（開催日/race_id順）・上位5払戻を0にした利益・NLL・年別を報告する。共通全開催日を同期再抽出するbootstrap4000回、seed20261103、利益差・共通レース当たり利益差・ROI差の95%と、2政策のfamily補正用各97.5%区間を出す。無購入日も除外しない。

本学習前に独立コード/設計レビューを行い、計画・source・tests・加工済み入力・raw入力・OOF・元143対照全24本・installed native libraryのSHAを凍結する。学習後は同じ固定条件で一度だけ採点。真正判断入力と公式払戻への移送は親の別プロトコルで実施し、長期proxy結果と合算しない。過去期間は反復参照済みで未参照holdoutではない。screen研究であり `can_adopt=false`, `eligible_for_verdict=false`。既存source・成果物・本番・DBは変更しない。
