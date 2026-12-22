# 183 運用手順

112列は採用済みreleaseに含まれる。実際の選択は原本の証明で決まり、09時前T2/M1＋CHAが検証できれば112、CHAのみ不成立なら100、T2/M1も不成立なら77。旧V5/netkeibaへ戻らない。これは過去182の99%改善支持を成立に変更する操作ではない。

## 朝の入力

まず既存180の当日entries登録とT2/M1の真正朝原本sealを作成・登録する（specs/180-jrdb-jra-exclusive/quickstart.md）。当日の同じKYIを使ったCHA原本について、以下4receiptと原本bytesを用意する。歴史版や処理時刻の後付けは使用できない。

proof-inputs.jsonの構造:

```json
{
  "cha_member": {"member_receipt_id": "original receipt and its other fields"},
  "cha_archive": {"receipt_id": "original archive receipt and its other fields"},
  "kyi_member": {"member_receipt_id": "the exact selected original KYI receipt and its other fields"},
  "kyi_archive": {"receipt_id": "original KYI archive receipt and its other fields"},
  "blob_paths": {"<each required SHA>": "/absolute/path/to/original/bytes"}
}
```

ここで省略したreceiptの全項目は取得時に生成された原本receiptそのものを入れる。日時やSHAを推測で埋めない。

```sh
live/.venv/bin/python -m scripts.jrdb_production183.morning create \
  --config config/source-exclusive-model180.json \
  --entry-receipt /absolute/path/to/current-entry.json \
  --proof-file /absolute/path/to/proof-inputs.json \
  --out /absolute/path/to/new-private-workout-directory

live/.venv/bin/python -m scripts.jrdb_production183.morning register \
  --config config/source-exclusive-model180.json \
  --manifest /absolute/path/to/new-private-workout-directory/workout-input.json
```

createは実当日の09:00以前のdecode・保存までを要求する。registerは同日の保存済み真正原版だけを再生し、日中から初めて作った原版を朝の入力とは認めない。100sealの登録と同じlockを使用する。CHA内の個別馬欠測は12NAで馬を残すが、CHA原本自体の欠如/遅延/競合は112を選ばない理由になる。新たな自動スケジュールは追加していない。

## 配備・復旧の保存先

採用原本はartifacts/source-adoption183/release-20261116-v4。最終source pinは同所のstaged-config-formatting-v3.jsonとformatting-amendment*.jsonへ連結し、最新の配備証跡はacceptance-final.jsonから参照する。旧44source/config/policyはbackup/に保存済み。実施済み切替・実rollback・最終3プロセス・DB/HTTP比較はartifacts/source-adoption183/deployment、独立監査はreviews/にある。private-processes等の環境snapshotは秘密情報を含み得るため表示/共有しない。

実施に使ったdeployment/tools/apply_release.pyはv4候補の物理SHAとsourceを固定した今回専用の復旧手段である。再実行時は稼働worker/APIの停止とactive jobs0を先に確認する。過去のPIDを流用せず、新しいprocess identityを採取する。予測を書いた後の復旧はcodeの復元だけと区別し、発走前の再計算/発走後のUnavailableを維持する。
