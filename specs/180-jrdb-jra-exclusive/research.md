# Research / independent design decisions

2026-11-16、source_migration_dataとsource_migration_routesが独立read-only調査。

- Decision: JRDB正本DBを出発点に、raw人物codeをoverlayしてnative特徴を作る。
  Rationale: 脚質965,194native行・系統132,903native頭、来歴race573,524/racehorse6,766,565が全jrdb。人物表はpair-derived1,516等の旧依存があるので流用不可。
  Alternative: 旧DBへ旧語彙変換を続ける案は、依存を残すので棄却。
- Decision: モデル人物キーはnative code。公式名鑑で根拠のあるcrosswalkだけを表示/公式更新に使える。
  Rationale: 地方/外国人/退役者は名鑑だけで全履歴を埋められない。名前だけの誤結合を避ける。
  Alternative: 旧id_mappingsの逆引きは元の外部対応表に依存するため不可。
- Decision: 通常更新は既存official_refresh、手動wrapperは別入口。
  Rationale: flags対応自体は実装済みだが旧wrapperと当日header供給が不足。
  Alternative: flagsだけ変更は旧対応表・補充欠損が残るため不採用。
- Decision: source-only fallbackは新pure77又はunavailable。
  Rationale: 旧V5/179へ戻すと学習済み旧表依存が再混入する。
- Decision: source purityとhistorical PITを別属性にする。
  Rationale: 正本は11/8まで。11/14・15分の更新と次開催日原版は取得/来歴gateが必要。rawがあるというだけで当時性を宣言しない。
