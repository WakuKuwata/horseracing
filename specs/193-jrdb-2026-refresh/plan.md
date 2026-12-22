# Implementation Plan: JRDB 2026 refresh193

Python3.12 / 既存live/.venv、LightGBM4.6、pandas/numpy/pyarrow、既存source-only180の純粋特徴量・190の条件付き目的関数・192のW14/OPP6を再利用する。旧コードを修正せず、scripts/jrdb_refresh193とartifacts/jrdb-refresh193に分離する。業務DBへ接続・書込せず、本番設定を変更しない。

1. 192の独立科学終端参照と最終受入・文書・現本番の固定値をbefore-researchへ保存する。
2. 不足6日次原本を共有gate経由でprivate CASへ隔離取得する。SEDは実取得時刻による速報分類を保持し、JRA公式結果と照合した最新target専用契約を作る。過去源の正式SED契約には混ぜない。
3. 元192の937,475行・210列を保持し、監査済み最新行を末尾へ追加するdataset.pyを作る。全KYI宣言馬のR18と、正式源のみのlag7P16/OPP、W14を再構成する。新行・旧セル・全頭集合・出所・時刻を独立検算する。
4. 日付範囲を登録するrunner.py/cycle.pyを作る。5親×外側3/15seedと2組の内側6fit、固定common112混合、全開始・費用・上限・厳格な完了再利用を実装する。旧年次runnerの上限や登録を緩めない。
5. register.py/evaluate.pyでコード・原本・dataset・現行保存親・内側選択・raw品質・family4比較を固定し、合成検証と独立prefit後に102実fitを単workerで実行する。
6. 指標、全モデルの独立native再予測、内側選択、原本・旧研究・本番不変、費用・終了プロセスを照合する。広いCVの支持と最新2日の点推定を分け、旧現行・更新CLR・3案を結果文書に記録する。

担当境界: rootはcapture/register/evaluateと文書、dataset担当はdatasetと原本監査・合成試験、runner担当はrunner/cycleと合成試験、独立担当は設計・新特徴・指標・終端検算。実装者の運用検証と独立native/統計監査を区別する。新たな外部文章送信・自動スケジュール・本番配備はない。
