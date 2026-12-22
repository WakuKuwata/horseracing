# 複勝直接収益回帰：legacyデータ上の探索を先行する固定計画

元計画 `highhit-place-return-temporal-extension-20261108.md` は変更しない。公式公開払戻の完備証拠が必要な正式評価・目標達成条件も変更しない。本計画は別source/outputで行う一度限りの探索である。既存内部整合データ上で有望性を計算し、追加原本照合に投じる優先順位を決める。正式候補、実購入の期待回収率、採用、goal completeには使わない。

## 先行する理由と根拠の区分

固定2,995レースのDB来歴診断は1 SELECTで成功したが、今回固定したfield group `exotic_payouts` の来歴は全件なく、job照会は不要だった。これはこの固定群・現在の保存状態に関する結果であり、既存払戻の誤りやDB全体に証拠が存在しないことを示さない。source/runtime固定、READ ONLY/RR/timeout5秒、rollback/closeは確認済み。

- 2024Q4の教師は、原画像金額・全頭照合・別実装による全8,971行22列検算を通過した631レースだけを使う。旧pilotから保留・除外を戻さず、値を補完しない。発売開始頭数/予測時k/モデル入力の時点資格はこの精算確認とは別である。
- 2025年797レースと2026年2,198レースは、旧phase6で内部整合確認された保存DB払戻をそのまま弱い根拠として使う。`legacy_db_internal_consistency_only` と明示し、公式公開positive全件との対応を認証したとは呼ばない。sourceや空欄を補修しない。
- train/eval双方の全行・全モデル・集計に根拠区分を保存する。fold2の学習自体にもlegacyが含まれる。精算誤り・欠落・非一様coverageはCI外の系統誤差で、今回bootstrapでは補償されない。

## 固定モデルと時系列

元計画のアルゴリズム、特徴、価格健全性filter、係数再利用、18条件、実fit上限6をそのまま使う。booster/6mix/λの新fitは0。

1. 2021〜2023の旧研究教師だけで2024用market/plus_ability集合較正を2fit。train最大日<2024-01-01を検査し、2024全予測を保存する。新公式精算教師を較正fitへ流さない。
2. 正式精算2024Q4だけでmean市場特徴[a,b]・能力追加[a,b,c]を2fitし、2025へ適用する。
3. 正式精算2024Q4＋legacy2025だけで同2armを2fitし、2026-01-01〜08-23へ適用する。2026教師・統計・availabilityをfitへ流さない。

旧2025/26較正4本は同recipeを確認して再利用する。研究kは既存final-nルートのまま固定し、scoreを実払戻事象の較正済み確率とは呼ばない。元 `b=log(n/k)`、q正規化、c残差、train-only mean/std(ddof0)、race等重み、非切片L2=.01/2、bounds±5、ゼロ初期、L-BFGS-B設定を維持する。混合年のtrain/apply検査だけを新wrapperで一般化し、年を偽装して旧2025専用validatorを通さない。収束失敗を原本保存し、自動で設定変更/refitしない。

正しい時点の6cache/receipt・過年λ・既存較正器・特徴源のSHA/cutoffを確認する。当時native booster本体未保存という既存限界を継承する。新しい特徴や価格情報は追加しない。

## 入力と選抜の順序

保存済み全頭予測からpredictor列だけを射影する。2024集合較正/全頭予測、各foldのmean係数/全頭mu/選択キーを耐久保存・readback封印した後で、当該適用年のlegacy availability・教師・払戻をjoinする。fitは別teacher配列のみ、selectorには教師・払戻・availability列を渡さない。この順序を既読データの未参照化とは呼ばない。

legacyは元phase6の保存training/evaluation official universeを使用し、元SHAと全キー/全頭/日時/金額単位を検査する。元内部整合gateを通過済みの固定母集団を、今回の成績を見て再選別しない。未精算は未知のまま、0円や推定値へ置換しない。全forecast母数の選択率と、そのうち精算できた母数の選択率・未精算数を併記する。

2024新正式精算のtargetは公式positive集合に基づく。legacyのtarget/returnは保存版のまま出所を区分し、研究kとの不一致を保存する。paid件数からasof kを逆算しない。全データの完備資格を新しく宣言しない。

## 18条件、評価、探索判定

各mean armで共通p_plus_ability>=.5/.6/.7 × mu>=1/1.1/1.2、計18。inclusive、各100円、全該当馬。主集計2025+2026、後期2026、2025単年/月別は点診断。期間ごとに違う条件をつなぎ合わせない。

元計画どおり、全forecast開催日（0購入・未精算日を含む）のyear別共通poolから開催日cluster bootstrap、40,000回/seed20261107、全条件/arm/期間で同期したdraw。ROI/hit/gross gap ×18×2期間=108 familyに両側alpha=.05/108。0分母はnull/回数記録、tailのMC限界も記載。全研究履歴・学習不確実性・精算誤りを補正したCIではない。

元の暫定gateを探索上の判定にも維持する。同じ一条件が主・後期双方で300点/50購入日/実的中50%/公式と称さないlegacy精算母数の購入race率10%/全forecast選択race率10%/ROI>1かつ補正ROI下限>1。通過名は `exploratory_candidate` だけで、全結果の `can_adopt=false`, `eligible_for_formal_verdict=false`, `goal_achieved=false` を無条件に維持する。型と根拠の弱さを条件通過で上書きしない。

全18の結果を公開し、成績を見て閾値・モデル・期間・bootstrap・既存教師を調整しない。全失敗なら「このデータ版・固定手順では有望性未確認」と限定し、手法の一般的な統計的棄却とは呼ばない。通過があれば、原本と購入時点の追加確認対象を絞るための仮説とする。

## 事前固定の感度診断

元計画の全条件・主/後期に対する上位5払戻0化（購入額・選択キーを固定）を点診断する。加えて、同じ精算済み選択キーと購入額を固定したときROI<=1にするのに必要な払戻減額（yenと総払戻比率）、高額払戻から順に0化した場合の最小件数を点診断する。同額の順はrace_date/race_id/horse_number/horse_idで固定する。すでにROI<=1なら必要減額/件数は0。これは未精算の補完や修正の推定ではなく、結果がどれだけ少数の精算値に依存するかの診断。新CI・採否gate・モデル選択は増やさない。

## 実行と独立監査

新source/tests/本addendum/元plan/独立review/全素材/実runtimeをfit前にfreezeする。sourceは旧ファイルを変更しない別wrapper。max2heavy workers・各1thread、当studyは1worker。予測・係数・選択・teacher出所・日別会計・全件予測・fit回数を保存する。合成fitと本番の追加較正2/mean4を分ける。必要な合成はcutoff、train-only統計、selectorへの精算非access、混合年、弱い根拠flag、未知払戻の0化拒否、year共通daypool/ratio会計、感度診断を中心に少数。sourceと計画の独立レビュー後に実行する。

独立監査は追加fitせず保存係数から予測・選択・会計・CI・探索判定を別式で再計算する。初回失敗保持・独立診断前retry禁止・有限1retryを維持する。新DB/HTTP/本番変更は当studyに含めない。実購入・source完備認証・前向きの確認が欠ける限り、探索通過をユーザーの目標達成と扱わない。

本計画保存時点の新MLfit=0、新ROI採点=0。既存6screen/90policyの探索履歴を継承し、今回18の再適用を追加の18 policy評価として明示する。
