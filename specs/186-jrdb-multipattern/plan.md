# 186 実装・検証計画

新 `scripts/jrdb_feature_probe186/`、`artifacts/jrdb-feature-probe186/` に分離する。既存live/.venv Python3.12/LightGBM4.6/pandas/numpy/pyarrowを固定。旧180〜185のsource/data/modelsと本番48source・朝自動化17sourceを編集しない。新HTTP/業務DB接続/書込0。

## 原本とデータ

canonical provenanceとSHAを照合したKYI2144日から施設原名をnative馬/レースへ対応させ、rawmember・record番号・日時・正規化規則を保存する。生名称をログへ出さない。共通Parquetは185の172列全cell/dtype/順序へF3/D6を追加した181保存列。937475行・eligible895515行・元112/P16・ラベル・価格・全頭を維持し、追加欠損で行を削除しない。

デコードと馬ID変換が直接依存するJRDBのids/decode/models/errors/profile/layout共通定義6本も、生成前後の物理SHAをmanifestへ記録し、登録のsource closureへ追加する。親研究のpinだけに依存して新しい桁切出し・ID変換の実装を未固定にしない。新施設名はpandas3の明示str型で保存し、混合NA/全NAを含むplain Parquet再読で型・値一致を確認する。

真の直前native出走をラベル/値の有無より先に固定する。差分は元の観測値だけから作り、日付・gap・曖昧性・欠測規則を合成テストと独立原本/セル監査で照合する。arm別のextra schemaとparamsをrecipes定数・登録・fitidentity・manifest・native replayに結ぶ。

## 学習・計算上限

6候補×3開発年×3seed=54実fit。選択が学習候補なら確認6・最終15を加えて最大75実fit、混合候補なら後続fit0。保守予約6開始/120秒込み81開始・36000worker秒、各600秒/RSS16GiB/単worker・各1thread。全開始を起動前に記帳、失敗の自動再試行0。完成fitは全ファイル/receiptとnative再予測を検証して再利用する。

学習例は全2007年から前年末まで、train-only辞書、固定300round。L31/FF1以外は旧パラメータを維持し、全候補でsample weightingは行わない。試験後に候補・列・パラメータを追加しない。

## 混合と比較

182の112モデル30本と185のP128モデル30本の自己入力を検証し再利用する。各seedのraw値を同一全頭で混合し、比率・親receipt/予測SHA・新fit0・再正規化/校正fit0をvirtual receiptへ保存する。通常モデルとvirtualを明確に区別し、stage closureも別statusで記録する。

開発でbest1だけを選び、確認では候補を選び直さない。全8の年別/pooledNLL・raw logloss/Brier/ECE/Σp・Top1・99/95区間と、選択理由・失敗を保存する。確定価格proxyは診断のみ、実収益や採用根拠としない。

## 監査と完了

新data/recipe/virtual/選抜/AND/予算/復元を合成検証し、独立pre-fit PASSを実学習開始の条件とする。終了後に全新モデルと親モデル・virtual出力を独立再構成、指標・区間・選択・費用・本番/朝設定不変を検算する。再計算済み親はbytes一致で既監査証跡を再利用できる。

8候補比較・選択1候補の後続診断・独立終端監査・結果文書・受入証跡までを今回の完了とする。失敗/不通過も結果であり、改善が出るまで無制限に探索しない。
