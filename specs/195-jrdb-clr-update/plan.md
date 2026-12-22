# Implementation Plan: canonical入力と旧112固定CLR比較195

Python3.12・既存live/.venv・LightGBM4.6・pandas/numpy/pyarrow。新研究はscripts/jrdb_clr_update195とartifacts/jrdb-clr-update195へ分離。mainのdirty workspaceをreset/branch切替しない。JRDB/JRAの追加取得・研究DB接続は不要。

1. 194の独立最終監査参照を終了時点のbaselineとして再ハッシュ。既存17920参照、177runtime/configの変更前bytesをCASへ保全済み。必要な変更だけを明示ledgerで認める。
2. 新canonical純関数とlive公式→モデル境界の限定callsiteでgoingを統一する。原文・canonical値・変換版・receiptを結ぶ。入力の修正とモデル採用は分け、191の全重み・親・混合を保った新pin/activationを作る。旧schema/カテゴリ符号化を変更する案より、旧学習コードを保全できる配置を独立レビューで採用。
3. 新datasetを作成し165goingセルだけの差、旧training projectionの同値と全保存親のnative再利用条件を検査する。修正済みruntime/configをbefore-training guardへ固定する。
4. rootがregister/evaluate、runner担当がrunner/cycle、入力担当がcanonical/datasetと配備準備、独立担当が仕様・source・数学・native・指標・終端を検証する。作者の運用検査と独立ML監査を区別する。
5. 4条件・3fold・selection・全開始/予算・parent receiptsを登録。early18新fit→選抜seal→h2の9新fit→latestの0または15新fitを単workerで完了する。標準保存親の再利用は新fitへ数えない。
6. 既存と同じcanonical targetへの再予測を必須にし、F1/F2のFULL_STD＝年初固定CLRをnegative controlにする。h2の主3seed/補助本番15seed、latestの両15seedを混同しない。
7. 全新モデル・保存親・ensemble・指標/CI・選抜・旧保全/許可変更・運用終了を監査し、結果を記録する。本番の候補モデルへの切替はしない。

## Constitution check

- ID/source: nativeJRDB/JRAのみ、旧対応表や推測結合なし。
- Time: formal源lag7・train-only辞書・target-only速報を維持。市場入力の既存180/190契約を継承し、当時取得PITは未証明とする。
- Evaluation: 評価・選抜・4比較/dual raw・母数不足を学習前に固定。旧研究全体への多重補正とは呼ばない。
- Probability: .5旧112+.5conditional、rawを勝手に校正/正規化しない。head間順序やfallbackを本件で変更しない。
- Audit: 旧原本/モデル/研究記録は不変。許可されたruntime/configだけはsnapshot＋変更ledger＋新activationで追跡する。

## Independent decisions

独立担当の提案を採用して、旧共通training schemaを直接変更する案からlive境界の限定修正へ変更した。W/縮約率を選抜へ入れる案は今回の4条件比較から除外した。窓幅5年案もあったが証拠による最適性は未同定であり、194で合意した7年へ事前固定する。27＋15＝42は別Nov1/latest窓である。同じh2を3→15へ増やす場合の39と区別し、本件は前者を実施する。
