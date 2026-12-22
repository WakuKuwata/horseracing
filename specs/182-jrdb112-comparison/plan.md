# Plan: native100＋T1＝112列の単一仮説比較

現180/181登録source・data・モデル・本番44pin/config/policyを編集しない。新namespace `scripts/jrdb_feature_probe182/` と `artifacts/jrdb-feature-probe182/` を用いる。live/.venv Python3.12/LightGBM4.6.0/pandas3.0.3/numpy2.5.0の現runtimeを固定、新HTTP/DB0。

## データと同条件

181 `dataset/featuresT.parquet` SHA5243bfac4c1ead68e136e2a647352e66e4f453925f6d50407fbecc733175d0d6を再利用。DATA_READY ad3eb5…と前回全cell独立検算terminal0524cc…へanchor。元144列のディスク再読比較、100列定義82num18catとT1 4num8cat・112 unique・対象ラベル/価格/eligible不変を再検証する。raw再取得・再decodeは不要。

原100のnumeric順＋T1 numeric、原100 categorical順＋T1 categoricalをmodel列順にする。既存100名の相対順序は保持。3未確認TカテゴリはallNA、2008非対応CHA4member1473行を含め欠損規則は前回のまま。feature_fraction=.8による既存列の抽選/分岐変化も含む、固定学習手順へ12列を追加したモデル効果として解釈する。

## 実装

- runner.py: 181の全attempt/閉包/予算/timeout/RSS/保存native再予測を独立新ファイルへ最小adapt。base=incumbent.features_for(win100)、single C112、historical21jobs(2019..25×3)→final15。PR/選抜なし。旧moduleをmonkeypatchせず、2007〜前年末のtrain-only category map。
- register.py: 既存DATA_READY/原source/root proofs・元100値/全field/対象・基準win10036receiptと副win77_2026_15receipt・runtime/params/300round/年度/費用/評価/新旧codehashと本番snapshotを学習前固定。
- evaluate.py: 181の検算済みfields/summary/ensemble/closingproxyを読み再利用。日付補正済みbaseline helperを読み、現100の自身入力だけで全native再予測。新112もcompleted閉包＋native再現。local GATE/compare99%、95%診断、各yearと2021..25/2019..25/24..25pooledを固定。
- cycle.py: daemon単一controllerでhistorical学習→採点→final学習→採点を連続実行。全成功36＋予約6開始/120秒込み42/18000秒/RSS16GiB/600秒/1worker。failed0retry、全完成を再利用可能。

## 受入と監査

データ/同100条件・100/112列順・未知/日付比較・train-only・年度cutoff・完全field・cache/自己SHA・型不一致の対策を新fit前に検証。独立レビューは100旧36model原本とdataSHAを確認済み。主判定99%と同180の95%NIは明確に分離、2021..25＋2026 AND・各年rawで評価し、95%や有利な一年度で救済しない。2019/20と24/25も全結果を保存する。本番自動採用0。

既読2026と181の結果から着想した追試。未参照holdoutでも研究全体の多重比較調整済みでもない。T2/M1とCHAの実09前入力/前向き検証は今後の別段階。
