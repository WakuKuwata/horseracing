# 184 配備結果

2026-11-16、朝のJRDB原本取得・登録と発走前予測の自動実行をmacOSへ登録した。次回公式開催は **2026-11-21**。現在は `WAITING_NEXT_MEETING`。採用済み183の112列モデルを、当日の原本と公式価格が適格なレースから実予測へ接続する。

## 配備した内容

- 07:30に当日BAC/KYI/UKC/CYB/CHAを取得・原本保存・native登録。不足分は08:00/08:30/08:45に有限回再確認し、08:55で新規送信を終了。09:00以降は登録済み証跡の検証のみ。
- 発走15分前・5分前にJRA公式価格で予測し、検証済みreceiptをDBへ登録。T2/M1＋CHAが揃えば112、CHA不足なら100、T2/M1も不足なら77。基礎入力や価格不足時は理由付きNOT_READY。
- 発走後の公式結果更新と、次開催日のnative履歴補完も接続。11/21に必要な履歴は11/15まで確認済み。
- 新 `jp.horseracing.jrdb-morning184` を60秒間隔で登録。旧 `jp.horseracing.forecast-adoption-20261107` はbytes/mode/load状態をバックアップ後に停止・退役。他のLaunchAgentは変更していない。
- 原本・取得receipt・SHA・真正時刻・seal・イベント状態をprivate保存。資格情報をplistや通常ログへ保存しない。学習・購入処理は追加していない。

## 確認結果

- 109合成テスト成功、Ruff成功。ZIP重複拒否テストの意図的な警告1件。
- 実LaunchAgentのRunAtLoadで11/16の非開催no-opを観測。次回開催11/21、source通信0、終了コード0。登録済みplistと計画bytes一致、新label loaded、旧label unloaded。
- 実資格情報の存在、JRDB共有間隔5秒、JRA公式10秒、native DBの接続先/利用権限をローカル検査した。資格情報そのものは証跡へ記録していない。
- API health・ops API openapi・11/8の既存日次応答はHTTP200。8業務表の全行SHAは配備前後で一致、active jobs0。本番モデル設定・source policyの物理SHAは183の配備完了時から不変。
- 新17コード・本番48コード・研究31コードの固定を維持する。研究結果・モデル・旧予測・購入/判断記録への変更、再学習、今回の配備による実予測書込みは0。

次回原本の取得と実112予測のcommitはまだ発生していない。入力READY_112と実モデル使用を分け、当日予測のreceipt/commitを検証してから `actual_live112_prediction_observed` をtrueにする。原本や公式側の利用可否に応じた100/77への選択・拒否は記録に残る。

## 運用上の範囲

PCが起動し、利用者がログインした状態で実行される。電源・スリープ設定は変更していない。2026-12-31で自動運用の対象期間が終了し、2027年はカレンダーとモデルの更新が必要。

## 証跡

- 設定: `config/jrdb-morning184.json`、物理SHA `1296d73c3c523a7839a4f0bd8fa1339a2fd0b4004ffa4277b07c79ada9670156`
- 新plist物理SHA: `52c2dd4405f4d83abf946a7979946e3018682dbd9f54c5e59772713c5563f112`
- prepare: `artifacts/jrdb-morning184/deployment/prepare-20261116/prepare.json`
- install・復旧素材: `artifacts/jrdb-morning184/deployment/install-20261116/`
- 起動前検査・DB比較: `artifacts/jrdb-morning184/deployment/{pre-install,post-install}/`
- 独立監査: `artifacts/jrdb-morning184/reviews/independent-{preinstall,postinstall}-20261116/review.json`
- 受入: `artifacts/jrdb-morning184/acceptance-final.json`

詳細は[実装計画](plan.md)と[運用手順](quickstart.md)を参照。
