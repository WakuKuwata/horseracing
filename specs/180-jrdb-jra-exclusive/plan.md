# Implementation Plan: JRDB・JRA公式への限定移行

**Branch**: main（切替なし） | **Date**: 2026-11-16 | **Spec**: [spec.md](spec.md)

## Summary

既存178のJRDB正本DB・JRA公式更新と179の原本/T2監査を再利用し、新しいsource contract、native学習projection、別登録モデル、source-only本番入口へ置換する。元の学習/モデル/予測を保全し、設定だけで学習元も移行済みとは扱わない。

## Technical Context

**Language/Version**: Python3.12、既存live/.venv、pandas/numpy/LightGBM/SQLAlchemy/pyarrow。APIはstdlib/evalだけ。
**Storage**: PostgreSQL16の既存JRDB正本をread-only export、artifacts/source-exclusive180へprivate immutable原本参照・Parquet・登録/学習/配備証跡。
**Testing**: 合成原本と一時DB/HTTP fake、禁止先/旧表遮断、native train-only辞書、時系列・キー・再予測、CLIと配備の実接続smoke。
**Target Platform**: 現macOSの既存ローカルAPI/ops/worker。手動batch、max2 fit worker/各1thread、RSS16GiB上限。
**Project Type**: 既存monorepoの純粋なデータ/学習packageとsource-only CLI、既存配信への限定接続。
**Performance Goals**: canonical全履歴exportをstream/partitionし16GiB以内、日次は全field単位で処理。性能の約束より原本/時刻/キーの拒否を優先。
**Constraints**: 全レース2007以降、旧DB由来語彙・人物写像・netkeibaの新読取0。新パラメータ探索/群選抜/自動スケジュールなし。ユーザー購入/印/原判断記録は保持。
**Scale/Scope**: 937千程度の平地出走履歴。2026本番のpure77/pureT2M1各15seed＋top2/top3各3seed=36fit。2019〜2025は各3seedの両単勝/両着内を診断する84fit、計120成功まで、smoke/失敗含む144開始/42,600worker秒上限。元179予算から独立。

## Constitution Check

- [x] I: race_id12桁、公式/血統番号で馬を結ぶ。人物統計はJRDB codeを独立namespaceとし旧IDの推測写像をしない。
- [x] II: historical revisedと当時原版を区別。前年末学習、既存strict lag/集計、追加群09:00監査を継承。
- [x] III: 先にbaseline/ECE/全頭評価とsource gateを固定。旧V5との共通field比較とpure77増分を分ける。
- [x] IV: raw市場連動確率の既存表示契約を継承し無断再正規化しない。独立着内との順序不整合は非表示。Unknownと0を区別。
- [x] V: data/source/model/code/native/実行/quoteをhashで結ぶ。旧原本・判断履歴を更新しない。
- [x] VI: 新source/モデルactivation契約を先に定義し、APIにMLを持ち込まない。
- [x] 品質ゲート: data/routesの独立担当が設計を調査し、下記researchへ採否を保存。実装後は別担当が再照合。

## Project Structure

- training/src/horseracing_training/source_exclusive180/: source contract、native dataset、yearly runner、native inference
- scripts/source_exclusive180/: inventory/manual/export/train/verify/activate/replayの手動入口
- scripts/source_exclusive_ops.sh: netkeiba旧wrapperから分離した入口
- eval/src/horseracing_eval/source_exclusive180.py: stdlib activationと表示binding
- live/src/horseracing_live/source_exclusive180.py: 原版・native履歴・公式価格から当日入力を組む
- config/source-exclusive180.json: 正のallowlistと将来日のsource-only policy
- artifacts/source-exclusive180/: metadata/CAS references/dataset/fit/quality/cutover

## Architecture and Decisions

1. 学習基準をrows_v5から再利用せず、horseracing_jrdbの値と正式SED/KYI原本から再生成する。DB来歴の全件許可元を検査し、人物IDをrawcodeで置換する。脚質/系統はnative値を保持する。旧id_mappings、vocab学習済木、bloodline_forを一切参照しない。
2. 人物のモデル内キーはjrdb:jockey:<5桁>/jrdb:trainer:<5桁>。表示用JRA IDが必要な経路だけ、KZA/CZAと公式プロフィール原本で裏付けた別crosswalkを使える。未解決は不明/拒否とし旧表へ戻らない。
3. 予測用の履歴も同じnative projectionを使い、現行DBから読むのは公式由来を証明した当日情報と利用者の操作情報だけ。新出走の馬IDはJRDB/JRAの正規ID。過去のnk履歴の再利用は新入力から切り離す。
4. JRA公式ルートは既存fetcher/parserを新OfficialCollector/serviceから呼び、旧alias/upsertを経由せずnative writerへ接続する。JRDB entriesを前提とし、馬場/天候は公式entries/headerから接続する。禁止元が無効なら送信前に遮断し、設定欠落で許可へ戻さない。
5. pure77をsource-only fallbackにする。pureT2M1は原版・09:00入力が成立したときだけ。同じsource contractを持たない旧V5/179/旧headsへfallbackしない。旧系列は過去記録として参照可能。
6. 当日履歴が正本に無い場合はJRDB正式版又は公式原本から補い、その原本がないうちはtyped unavailable。source purityの名で未来/未提供値を捏造しない。

## Evaluation and Rollout

独立設計レビューの7項目を [contracts/source.md](contracts/source.md) に受入条件として反映した。列別lineage、公式ルート内部の旧表遮断、policy/activation不一致拒否、3種類の時間境界、旧基準自身の保存予測、事前固定のhead/coverage、全開始・中断を含む予算を必須とする。詳細の根拠は [plan-review.md](plan-review.md)、現依存は [inventory.md](inventory.md)。

全2019〜2026年は前年末まで学習。2019〜2025は3seed、2026本番は15seed(独立着内は各3seed)。同じseed数のpure77/pure100を比較し、既存V5 savedモデルとの共通fieldでNLL・raw logloss/Brier/ECE・Σpと年別を報告。旧モードのROIは確定価格proxyとし正式当日収益と区別。

2026の実本番15seedでV5比NLL差の開催日bootstrap95%上限<+0.002、ECE<=max(V5*1.5,V5+0.001)、有限raw0..1を非劣化の切替基準に固定。pure100が不成立でもpure77を同じ基準で判定できる。どちらも不足/不通過なら旧モデルを純粋と偽装せず、運用切替を未完了として理由を残す。新しい探索を追加しない。

先に原本/依存監査とCLI拒否→native dataset→評価fixture→別登録fit→再予測/品質/独立監査→source-only配信→実official再生の順。新モデルがreadyになる前にglobal policyだけを切り替えて稼働入力を破壊しない。切替直前にworker停止・実行中job0を確認し、policy/activationを反映して再起動する。復旧は記録済み設定から行うが、source-onlyで動いている間の通常fallbackには旧モデルを含めない。
