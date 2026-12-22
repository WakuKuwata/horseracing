# JRDB179 T2＋M1の本番採用結果

2026-11-15、利用者の「本番採用したい」に基づき、`mev-ens15-jrdb179-t2m1-v1` をROI勝率・期待回収率の優先系列として有効化した。採用設定とAPI・ops API・workerの実プロセスへ反映済み。

これは過去検証に基づく利用者判断の例外採用である。元の統計支持なし、探索union、12開催日未実施、最低300点未確認、175正式互換未確認はactivationに保存し、合格へ書き換えていない。元の学習528完了・保存モデル・研究manifest・旧判断記録を保持した。新しいfitは0。

## 実際に使用するモデル

真正な当日原版、09:00までの封印、全頭とID、現在のV5と同じ基準77列・価格、exact年、source/model SHA、発走前の条件を満たすレースだけ179を使う。不足・不整合・更新失敗では従来のV5を実モデル名のまま表示する。V5の確率を179と偽って保存しない。

V5の通常更新を先にcommitし、その同じframeから179を別versionとして計算する。APIは現在のV5 run・価格・全頭と候補receiptの対応も確認するため、V5だけが更新された後に古い179が優先されることはない。現在V5用の市場混合と独立着内cacheは179へ流用しない。V5の注目条件・prospective・coverageの記録も分けたまま保持する。

本日の実API確認は **34レースすべてV5、179適用0レース**。真正な本日09:00入力が存在しないためで、優先設定は179になっている。画面/APIに優先対象と実効モデル、V5継続の理由、前向き・回収率検証未完了を表示する。次の当日入力を正規手順で封印すれば、通常のROI更新から179を使用できる。12日経過を適用の前提にはしていない。

## 将来推論の修正と新登録

前回の準備監査では、ResearchModelの2026-11-08上限が将来推論にも掛かる問題を見落としていた。今回の独立監査で検出した。45モデルの読み込み成功だけでは将来推論の確認にならなかった。

元研究sourceの制限を変えず、新NativeEnsemble179が保存Boosterと各seedの辞書で推論する。新契約は2026-11-09〜12-31、2026年の15seed、2025年末以前の学習だけ。実保存B179/unionの295頭23レースで過去予測bit一致と、11/21日付の合成frameで有限なnative出力を独立確認した。合成入力を真正な当日原版の証明にはしない。

現在有効なruntime-v3は `6aff2b7fe93c420e061da66f71fe19ea385112772689fc24efef4864277657b1`。89 source、元26 snapshot、107モデル関連ファイルを固定。v2の資料は当時の準備監査として保持し、修正後の実行はv3へ切り替えた。v2と元学習・model/evidence mapは一致している。

## 配備・戻し方の確認

API・ops API・workerは既存環境をメモリ内だけで引き継ぎ、通常終了後に新ソースで再起動した。旧勝率自動生成OFF、ROI自動更新ON、既存情報源の間隔と取得方針を維持。認証値を出力・保存していない。opsはeval/MLをimportせず、採用時だけ依存の揃ったlive projectで学習CLIを起動する。inactive時は従来training projectを使う。

実activationを一度無効化して、全34レースのAPIが採用メタデータを除いて完全一致することを確認し、元の採用設定へ戻した。単勝・V5の保存966行は値・runを含め変更なし。実179保存行は0、判断記録は21件のまま。

```bash
# 現在の採用設定
live/.venv/bin/python -m scripts.jrdb179_adopt status

# V5優先へ戻す。元行は削除しない。
live/.venv/bin/python -m scripts.jrdb179_adopt rollback

# 検証済みproposalを再度有効化
live/.venv/bin/python -m scripts.jrdb179_adopt activate
```

当日のJRDB取得・既存174朝入力・09:00封印は[前向き入力の手順](../../specs/179-jrdb-feature-cycle/forward-readiness.md)を使う。CLIの既定runtimeはv3。新しい自動取得jobや開催日の追加はしていない。2027年へ2026年の179モデルを暗黙流用しない。

## 検証と証跡

- API unit 305件、学習・既存着内・native推論101件、forward/production結合83件、ops更新26件＋実行環境2件がPASS。
- フロント494対象のうち初回493件PASS。OpenAPIの数値表記による形式差を正規化し、該当3件を再実行してPASS。型を両フロントへ再生成し、build・lintがPASS。
- 真CAS日次→decode→T2承認→alias→09:00封印→同じ77列→candidate保存→receipt→API選択を合成fixtureで検証。入力/ID/価格/run変更、遅着、proxy価格、発走後、保存失敗でV5を維持する。
- 実opsと同じlive interpreter/training cwdでactive経路を試験し、原版不足のfallbackまで確認。実DB・HTTP・fitなし。
- 具体的なproposal、元研究不変、新runtime、45保存モデルと将来native推論を独立監査しPASS。

[採用設定](../../config/jrdb-production179.json) · [独立監査](../../artifacts/jrdb-production179/independent-adoption-review.json) · [検証記録](../../artifacts/jrdb-production179/validation.json) · [実配備確認](../../artifacts/jrdb-production179/production-rollout-verification.json) · [戻し方の実検証](../../artifacts/jrdb-production179/rollback-verification.json) · [計画](../plan/jrdb179-production-adoption-20261115.md)
