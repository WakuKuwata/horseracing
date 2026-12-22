# Data model

- SourceContract: version/allowed_sources={jrdb,jra_official}/native categoricals/person IDs/from2007/cutoff/positive deny/hash。
- DependencyInventory: path/role/external dependency/evidence/replacement/status/remaining reason。
- NativeRawRows: race/horse/number/date、JRDB raw jockey/trainer code、native style/line、原本SHA・edition、DB来歴source。SQL load時点で旧mapped IDはNULLとして旧IDを読まず、正式raw人物codeをoverlayしてから特徴生成。
- DatasetManifest: source/row/label/schema/code hash、raw receipt一覧、history-through、historical_revised flag、source-only checks、完全field/年度。
- FitRegistration/Ledger: params/seed/year/cutoff/targetkeys/sourcecontract/attempt/resource/FAILED/reuse/保存modelhash。
- Activation/PredictionBinding: pureモデル、sourcecontract、年度/全field/価格/原版・baseline関係、実際のseries、unavailable reasons。

モデルは状態 INVENTORIED→SOURCE_READY→DATA_READY→REGISTERED→TRAINED→VERIFIED→ACTIVATED。未達は各stageに拒否理由を保存し、次へ格上げしない。業務購入・印・旧判断記録は不変。
