# Implementation Plan: CLR improvement192

Python3.12と既存live/.venv、LightGBM4.6、pandas/numpy/pyarrowを使用する。scripts/jrdb_clr_probe192内にfeatures/register/runner/evaluate/cycleを追加し、旧190conditional objective、182保存112、190保存CLR、191採用証跡を再利用する。旧コードと本番は変更しない。

1. 現本番112推論pin/84自動化pin、旧研究、190と191の証跡をbefore-researchへ固定する。
2. 新W14/OPP6と共通datasetを生成し、旧190の937,475行・190列・適格895,515行を全セル・型・順序まで維持する。時刻、未知、完走除外、同日順序不変、将来ラベル変動不変を合成試験と独立再計算で確認する。
3. 33保存112モデル（内側2020を含む）と30保存CLR、current191 promotion/qualityを物理SHAで結び、新108fitの登録・予算・全仮説を固定する。独立prefit PASS前に実学習を開始しない。
4. 18内側600roundのnative prefix・round choiceを封印し、外側90fitを単workerで実行する。中断からは正しく完了した同一登録receiptだけを再利用する。
5. 全3案の各期間・各年度を集計し、現CLR対照と元112品質基準、通常99%NI/今回family補正99.6666667%改善条件を評価する。
6. 全実モデルのnative再予測、prefix選択・指標・bootstrap・予算・本番不変を独立担当が検証し、結果文書と受入証跡を作る。

実JRDB学習の予算とは別のsynthetic smokeは予約6開始内に記録する。新HTTP・DB接続・外部文章送信・自動スケジュール・配備変更は不要。設定と入力不足時のB50以下の経路は現191のまま維持する。
