# Validation guide

1. 棚卸し一覧とsource policyを確認する。以下1〜7は今回実施済みの移行検証順序であり、今後の再実施でも新候補の検証前にはactive policyを切り替えない。
2. 保存JRDB原本とcanonical DBをread-only export。禁止対応表へのreadを拒否した合成/実行監査を通す。
3. native列・person code・fullfield・lag/将来不変とsource evidenceを検証しDATA_READYを凍結。
4. 評価fixtureを先に通し、別の予算登録でyearly fit、保存再予測とV5/purebaseline比較。
5. strict CLI dry-runはDBwrite/HTTP0、fake公式再生はnetkeiba0を確認。
6. 正式原本/履歴更新と当日公式header/価格を接続し、新source contractのモデルだけで予測する。
7. worker停止/job0、snapshot保全後にsource-only policy/activationへ切替、実API/実source拒否/再起動/rollbackを独立確認。

実行結果はresult-review.mdに保存済み。次の開催の実入力については下記の運用手順で取得・登録する。

## native出馬表の取得・登録と公式refresh

JRDB原本が公開された承認開催日について実行する。下記は将来11/21の実入力が提供された時の手順であり、現在の文書更新ではHTTP/業務DB更新を行っていない。出力先は新しい保存先を選ぶ。3原本が欠ける・拒否される場合は追加送信せず証跡を保持する。

```bash
export ENTRY_DAY_TASK=2026-11-21
export ENTRY_OUT_TASK="artifacts/source-exclusive180/service/$ENTRY_DAY_TASK/entries-1"

live/.venv/bin/python - <<'PY'
import os
from dotenv import load_dotenv
from scripts.source_exclusive180.service import main
load_dotenv("config/.env.jrdb", override=False)
raise SystemExit(main([
    "--action", "entries", "--date", os.environ["ENTRY_DAY_TASK"],
    "--database-profile", "artifacts/source-exclusive180/private/operations.env",
    "--policy", "config/source-operations.json",
    "--model-config", "config/source-exclusive-model180.json",
    "--write-profile", "current", "--collect-entries",
    "--out", os.environ["ENTRY_OUT_TASK"], "--send",
]))
PY

shasum -a 256 "$ENTRY_OUT_TASK/entry-receipt.json"
live/.venv/bin/python -m scripts.source_exclusive180.activate register-entry \
  --config config/source-exclusive-model180.json \
  --receipt "$ENTRY_OUT_TASK/entry-receipt.json" --receipt-sha ENTRY_RECEIPT_FILE_SHA
```

表示された物理SHAをplaceholderに設定し、COMMITTED全頭receiptだけを登録する。既存旧sourceの将来出走や既存判断・結果との衝突は無断で書き換えず拒否する。JRDB人物codeをnative namespaceへ保存するため、旧人物対応表は必要ない。前開催までのnative結果履歴が更新済みであることも必要（11/21用は11/15まで補完済み）。

当日は、必要なら次節のmorningを09前に作成・登録し、公式当日情報と価格の更新を実行する。`--race-id`で1レースに限定できる。既存opsのrefresh/expected_returnも同じnative serviceへ接続済み。

```bash
live/.venv/bin/python -m scripts.source_exclusive180.service \
  --action refresh --date 2026-11-21 \
  --database-profile artifacts/source-exclusive180/private/operations.env \
  --policy config/source-operations.json --model-config config/source-exclusive-model180.json \
  --out artifacts/source-exclusive180/service/2026-11-21/refresh-1 --send
```

`--send`を省略すればHTTP/DBwrite0のdry plan。post後は同serviceの `--action results` でJRA公式の結果・単勝払戻を反映できる。結果は原本・同一全頭・出走状態が揃う場合だけ新規保存し、相反する既存結果は上書きしない。以後の開催には公式calendarに基づく履歴補完と新しいactivation/entry登録が必要。

## 当日09:00前のT2/M1入力とnative100接続

`native77`は追加原本が無い場合の採用済みモデル。`native100`には、同日09:00 JSTまでに取得・decode・T2再認可・特徴量作成・保存を全て完了した真正のKYI/CYBが必要。過去日への作り直し、09:00後の新規seal、旧179派生frameの流用は拒否する。現在はこの真正当日原本が無いため、100入力を登録済みとは扱わない。以下は承認された開催日の実行手順であり、この文書作成時のHTTP送信は0。

先にnative `entries`でBAC/KYI/UKCを取得・全頭照合し、そのreceiptをactivationへ登録する。entriesの3GETはCYBを含まないため、以下のraw capture（KYI/CYB専用、最大2GET）を別途行う。KYIがentriesの原本と異なるとmorning作成は拒否される。source policyの`capture_only_dates`に対象日が明示され、JRDBの共有5秒間隔・blackout・日付制限・owner/rollout検証が成立する必要がある。拒否・404・partialなら追加送信せず77を継続する。

リポジトリrootで、対象日と**実際にインストールされた**activation絶対pathを設定する。未切替のcandidateを本番activationとして指定しない。

```bash
export MORNING_DAY_TASK=2026-11-21
export MORNING_ROOT_TASK=/Users/kuwatawaku/workspace/horseracing
export MORNING_CONFIG_TASK="$MORNING_ROOT_TASK/config/source-exclusive-model180.json"
export MORNING_POLICY_TASK="$MORNING_ROOT_TASK/config/source-operations.json"
export MORNING_WORK_TASK="$MORNING_ROOT_TASK/artifacts/source-exclusive180/morning/$MORNING_DAY_TASK"

live/.venv/bin/python -m scripts.source_exclusive180.morning capture-plan \
  --date "$MORNING_DAY_TASK" --policy "$MORNING_POLICY_TASK" \
  --out "$MORNING_WORK_TASK/capture-plan.json"
```

raw取得には既存179の`capture`だけを正式に再利用する。この入口はraw archive/member/CASの保存のみで、DB・モデル・旧base/observations・ID対応表を読まない。`forward179 prepare-index`は使用しない。既存のVERIFIED rolloutとraw CASを保持したまま、新しい保存先名を使う。credentialsはdotenvからプロセス内で読み、表示しない。

```bash
live/.venv/bin/python - <<'PY'
import os
from pathlib import Path
from dotenv import load_dotenv
from horseracing_training.jrdb_feature_cycle179.cli import main
root = Path(os.environ["MORNING_ROOT_TASK"])
day = os.environ["MORNING_DAY_TASK"]
load_dotenv(root / "config/.env.jrdb", override=False)
raise SystemExit(main([
    "capture", "--plan", str(Path(os.environ["MORNING_WORK_TASK"]) / "capture-plan.json"),
    "--policy", os.environ["MORNING_POLICY_TASK"],
    "--artifact-root", str(root / "artifacts/jrdb-feature-cycle179"),
    "--out", f"operations/source180/{day}/capture.json", "--json",
]))
PY
```

COMPLETEかつKYI/CYB各1原本が揃った場合のみ、raw/public proofを明示SHAで準備する。`shasum -a 256 PATH`で得たSHAを以下のplaceholderへ設定する。既存承認anchorの物理SHAは`33ca0862f3ae40e3eb9ed16c2a4f3d0b47f3759c96d2236f0aa35397fe9c4304`、trust reviewは`d59ec2c84a98ef2f7cde3c1a76fe8171de71efd703052dbabb0238a4380f72dc`。再利用範囲はpublic component/revision/review・承認codebook・raw member/archiveだけで、過去のAUTHORIZED結果は再利用しない。

```bash
live/.venv/bin/python -m scripts.source_exclusive180.morning prepare-proof \
  --capture "$MORNING_ROOT_TASK/artifacts/jrdb-feature-cycle179/operations/source180/$MORNING_DAY_TASK/capture.json" \
  --capture-sha CAPTURE_FILE_SHA \
  --cas-root "$MORNING_ROOT_TASK/artifacts/jrdb-feature-cycle179" \
  --anchor "$MORNING_ROOT_TASK/artifacts/jrdb-feature-cycle179/operations/forward-preparation-20261115/index-evidence/approval-anchor.json" \
  --anchor-sha 33ca0862f3ae40e3eb9ed16c2a4f3d0b47f3759c96d2236f0aa35397fe9c4304 \
  --out "$MORNING_WORK_TASK/proof"

live/.venv/bin/python -m scripts.source_exclusive180.morning create \
  --date "$MORNING_DAY_TASK" --config "$MORNING_CONFIG_TASK" --policy "$MORNING_POLICY_TASK" \
  --proof-bundle "$MORNING_WORK_TASK/proof/proof-bundle.json" \
  --proof-bundle-sha PROOF_BUNDLE_FILE_SHA --out "$MORNING_WORK_TASK/frozen"

live/.venv/bin/python -m scripts.source_exclusive180.morning register \
  --config "$MORNING_CONFIG_TASK" --policy "$MORNING_POLICY_TASK" \
  --manifest "$MORNING_WORK_TASK/frozen/morning-input.json" --manifest-sha MORNING_MANIFEST_FILE_SHA
```

`create`はnative履歴と当日全頭からKEYS＋days_since_lastを作り、原本・public証明からT2を再認可する。`register`も同じ原本を再認可し、immutableなfreeze/sealを検証してactivationの`morning_inputs[日付]`へmanifest絶対pathとfileSHAを追加する。登録前activationはbyte単位で保存し、初回切替日時を保持、共有lock下で0600のatomic置換を行う。同一日別入力への差し替えは拒否する。09:00前に完成したsealの同日登録・読込は09:00後にも可能だが、後日への持越しは拒否する。これらの3コマンドはHTTP/業務DBwrite/fitを行わない。

serviceは公式当日価格を取得する前に登録morningを読み、保存済AUTHORIZEDフラグを信頼せず原本から再認可する。入力なし・変更・不足・時刻不成立なら理由付きでnative77を継続し、旧V5/179には戻らない。モデル・activation・履歴契約の不正は別途fatalのまま。manualの汎用`morning`ではなく、上記専用CLIを実行する。

## 本番の到達状態（2026-11-16）

JRDB/JRA限定policyとnative180 activationでAPI/ops/workerを最終再起動済み。最終設定は `config/source-operations.json` と `config/source-exclusive-model180.json`。旧構成への実復旧も確認済みで、旧4入口を含む5CLIの拒否はOS終了コード2。詳しい実行・検証証跡は [result-review.md](result-review.md) と `artifacts/source-exclusive180/deployment/final-review.json` を参照。過去予測は切替前の記録として保存する。

次の開催に必要なのは許可元の実入力。native entryを取得・登録し、前開催までのnative履歴を更新してからrefreshを実行する。100列版は前節のmorning手順で当日09前に作成したgenuine原版sealがある場合だけ使用し、それ以外は品質適合77列版。未知IDや原本/価格/履歴が不足した場合は未提供となる。新しい自動スケジュールは追加していない。
