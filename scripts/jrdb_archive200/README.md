# JRDB 会員配信の原本収集

`jp.horseracing.jrdb-archive200` が会員用の案内・索引で見つけたファイルを、1回につき1要求ずつ取得する。既存のJRDB共有ロックと取得間隔を使う。

- 日次・週次配信は非開催平日の日中と夜、開催後の夜に取得する。
- 年度パックとバックナンバーは、検証済みのカレンダーで非開催と分かる平日の10:00〜23:00に順次取得する。年度パックと追加索引の枠をそれぞれ設け、直近日次ファイルの取得と並行して進める。
- 開催中のTYB累積版は、登録された発走予定時刻のおおむね12〜8分前に取得する。どの競走場でも既存の発走15分前・5分前の予測枠の近辺は空ける。
- JRDBの拒否・流量制限応答は取得を停止し、理由を台帳に残す。404は対象の未提供として記録する。

保存先は `artifacts/jrdb-archive200/`。受信原本は `raw/` に内容のSHA-256で保存し、同じファイル名の別内容や別取得時刻の記録も残す。取得時刻、HTTPの更新時刻、配信対象日を記録し、後日取得した原本から過去の発走前利用時刻を推定しない。会員URLを含む探索キューは同じ非公開ディレクトリの `catalog.sqlite3` にあり、`latest.json` が集計済みの稼働状態を示す。

集計の分母は、既知の索引と、会員サイト上で実際に発見できた対応形式のダウンロードリンク。既存のJRDB原本と本番の予測・業務DBは別の経路で管理する。配信終了後に取得できなくなった直前版や過年度の原版は、この台帳からは確定できない。

## JRDB-API

`jp.horseracing.jrdb-api200` は `config/.env.jrdb-api` に `JRDB_API_KEY` と `JRDB_AUTH_KEY` がそろうと取得を始める。キーは[公式のダッシュボード](https://jrdb-api.keiba.bigtime.world/dashboard)から取得し、権限0600のローカルファイルに設定する。稼働状態は `artifacts/jrdb-archive200/api-latest.json` に記録する。

今週データは開催前・当日の各枠で保存し、過去データは年月をまたがない期間で分割して取得する。上限到達は期間を分割し、最小区間でも上限に達した場合は未完として残す。馬マスタはAPIの応答で確認できた12桁IDから取得する。騎手・調教師マスタは全件取得の仕様を使う。キーの値を含む応答は原本保存から除外し、理由を記録する。

APIのJSON応答と証跡は `artifacts/jrdb-archive200/api/raw/`、取得台帳は `api-jobs.sqlite3` に保存する。未取得、空の応答、取得上限、権限による制限は台帳で区別する。過去の対象範囲と今週の取得時刻はそれぞれ記録する。APIの年度別一括Parquetは、ダッシュボードで発行される期限付きURLを使う別機能。

## 充足状況

`coverage.md` に種別の要約、`coverage.json` に種別・年の保存実績、広告済みで未保存の件数、APIの取得範囲を記録する。配信原本の保存を確認できた年度でも、全開催や全項目が揃ったとは判定しない。学習に進む前に、対象のレース日・列・取得時点を確認する。

## JRDV2照合で見つかった学習候補

`artifacts/jrdb-candidates/inputs.sqlite3` に既存原本から抽出した列を保存する。KYIの蹄・体型・印・管理状態、SEDの10時単複・確定価格・区間不利・ペースの流れ、SRBのラップ・馬場傾向・短評、TYBのパドック・馬具変化・脚元、SKBの過去走特記・馬具・短評、CHA・CYBの調教、JRA公式の発走前単複スナップショットを対象とする。

`backfill` は既存の日別ファイル・研究原本・会員配信原本から読み込む。`sync` は現行の朝収集、会員配信収集、JRA公式単複保存の証跡から新規版を読み込む。どちらもネットワーク取得と業務DBへの書き込みは行わない。再実行時は既存の版・受信証跡と照合する。LZH展開には既存scrapeの `lzh` extraと同じ `lhafile` を使う。

```sh
live/.venv/bin/python -m scripts.jrdb_archive200.candidates backfill
live/.venv/bin/python -m scripts.jrdb_archive200.install --candidates
live/.venv/bin/python -m scripts.jrdb_archive200.candidates status
live/.venv/bin/python -m scripts.jrdb_archive200.candidates export \
  --kind SED --from 2010-01-01 --through 2023-12-31 \
  --output artifacts/jrdb-candidates/sed-2010-2023.parquet
```

日付だけのexportは後日取得・訂正版を含む。SEDの10時欄は過去の朝オッズの参照値であり、SED自体の事前配信を証明しない。対象レースの事前情報として当日のSED・SRB・SKBを混ぜず、過去走は必要な公開ラグを決めて使う。現行日以降の実市場は `JRA_QUOTE` の `official_at`、`quote_observed_at`、`available_at`、`offset_minutes` で確認する。

締切付きの再生にはタイムゾーンつき `--as-of 2026-11-21T15:15:00+09:00` を指定する。取得・保存時刻の証跡がある版だけを選ぶ。さらに `--materialized` を付けると、候補DBへの取り込みが締切以前のものに限定する。TYBの同じレースは一つの発走前版から取り、発走後の最終版や別時刻の馬を混ぜない。TYB・CHA・CYBは同じ日・レース・馬番のKYIで馬IDを結び、結べない値は欠損として返す。予測前には公式の出走馬集合と照合し、全頭が揃ったレースを使う。TYBの取得枠はおおむね発走12〜8分前のため、15分前の値が揃うとは限らない。

`latest.json` に種別・年別の収録数と未解釈原本を集計する。原本SHA、展開member SHA、元行、取得・保存・抽出時刻はexportに含む。画面独自の集計値や映像はこの入力に含めていない。
