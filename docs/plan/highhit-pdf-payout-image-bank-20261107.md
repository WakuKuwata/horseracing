# 単複欄の原画像bankと読取viewport

状態: 親と独立担当が設計を支持。下記の例外ID集合の隔離を明文化し、source/tests作成へ進む。テスト・Ruff・原本描画は、sourceレビューと事前freezeの後に別途実施する。

## 固定する範囲と既存証拠

親計画は `docs/plan/highhit-pdf-payout-image-qa-20261107.md`、最終設計レビューは `artifacts/highhit-pdf-payout-bulk-20261107/image-qa-design-review-final.json`。既存の抽出source/protocol/初回出力、旧見出し誤読・訂正、独立監査、pilot143頭の資格は変更しない。

原画像bankは固定70文書のpage0=0..5、計420原頁とする。各頁の左右2列、計840のphysical panelを同型の技術IDで管理する。候補金額・的中率・利益・抽出件数によって原頁やviewportを選ばない。原画像からの確認を原text再parseの一致へ置き換えない。

coordinatorが持つ現状の対応は正数候補821パネル、明示同着除外18、競走全体中止1。これらは配布用ファイルへ書かず、全840カードは同じ生成規則・ID形式を使う。例外19の追加full-column構造bankを作るが、その選択理由・主抽出verdict・期待値は通常reader入力へ渡さない。未同定補助領域は別scopeであり、本bankへ集計金額を追加しない。補助領域の関連release holdもこの処理だけで解除しない。

## 段階と420頁の描画回数

1. source/tests/依存runtimeとviewport式をレビュー・凍結する。保存inventoryの構造metadataだけから、420頁/840列の技術queue・座標・card配置・読取batchを作って封印する。候補pairsを含むpanel本文をviewport生成へ渡さない。
2. 既知pilotであるcatalog index49の先頭6頁をsmoke専用protocolで各1回、scale3.0の全頁PNGへ描画する。12パネルのheader・単複欄全体・次bet境界・footerが欠けないか、文字を改描せず構造だけ確認する。過去pilotへの露出を明記し、新しい匿名金額確認や全70の一般化確認とは呼ばない。
3. smokeの6全頁PNG・native receipt・protocol/source/runtime/raw/geometryを封印する。cropの視認結果と全頁原画像の来歴を別々に保存する。full開始条件はviewportに関する両担当の確認と独立sourceレビューであり、金額・収益の一致ではない。
4. full protocolは6全頁PNGをそのSHAと元native receipt付きで継承し、残414頁だけ新たにnative描画する。継承PNGはexclusiveなbyte copyで保存し、hardlinkや上書きをしない。最終420頁=smoke由来6+追加414、native描画はこのstage全体で各原頁1回となる。
5. 全420頁から840カード、索引contact、読取sheet、例外full-columnを作る。各出力のcoverageを検査してからreaderへ配布する。実行不能・不明なviewportを落として母数を減らさない。

smoke再利用には元PDF/SHA/page/scale/rotation/crop/background/render flags/geometry/runtime591/native render処理の同一性を要求する。native receiptのsource/protocolをfullのreceiptへ置き換えない。full側の処理は `inherited_smoke_native_image` と明記する。再利用条件が不成立なら自動的に6頁を再描画せず停止する。

smokeで座標の不足を見つけても原PNGと初回結果を保持する。独立診断と明示的な限定補足の承認なしに座標を広げたり再実行したりしない。補足が承認され、native描画条件が不変なら、保存6全頁PNGから新しいcropを作る別処理として記録し、native再描画とは区別する。全件ALL70/840という選択は変えない。

## 原頁描画と幾何

既存隔離Python、pypdf/pypdfium2/PIL、凍結runtime591を使う。原PDFは編集・保存しない。1worker/1threadで文書と頁を逐次処理し、使用後にpage/bitmap/image/documentを閉じる。

各文書の全頁数は元inventoryの7又は8と一致させる。pypdfでMediaBox/CropBox/Rotate/UserUnitを元pypdf metadataへexact照合する。対象420頁のnative width/height/rotationは元PDFium値へsame-runtime exact照合する。native bbox/明示boxは保存float64座標を明示的にIEEE754 float32へ変換した値と照合する。optional native boxのNoneはNoneのまま記録し、fallback数値で実測成功を装わない。

本layoutは未回転、UserUnit=1、MediaBox=CropBox、原点0を要求する。この契約に合わない頁を暗黙に補正・回転・拡大せず、理由と対象IDを残して停止又は未対応とする。別layoutへの対応は別の事前レビューが必要である。

描画条件はscale=3.0、rotation=0、crop=(0,0,0,0)、固定の白背景とする。全頁PNGの期待寸法は `ceil(native_width*3)` × `ceil(native_height*3)` とし、文書ごとの実数値をコードへ決め打ちしない。caption/枠線/数字/強調は原全頁へ重ねない。

`scripts/roi_explore/highhit_pdf_held_auxiliary_image_qa_20261107/render.py` のretained protocol bytes、runtimeのloaded origins/native/PILの在籍とSHA、geometry、ceil寸法、exclusive PNG、fsync、前後SHA検査は純粋helperとして移植又はSHAを拘束して再利用できる。9頁専用queue・8頁決め打ちdriver・auxの読取schemaは流用しない。旧source自体は変更しない。

## 座標を金額から決めない

anchorは保存inventory `pages.columns.header_candidates` と `printed_headcounts` の構造metadataから取る。候補金額、馬番、positive-pair bbox、馬番集合、期待件数を引数にしない。見出しの3pt groupingと本文の1pt groupingを混ぜない。過去の大きい競走番号が別baselineへ分かれた問題もsmokeの12header全件で確認する。

native座標系で頁幅をW、高さをH、列をc=0又は1とする。水平範囲は列全幅と固定2ptのgutter余白を使う。

`x_left=max(0,c*W/2-2)`、`x_right=min(W,(c+1)*W/2+2)`。

一意な見出しbaselineをh、一意なprinted-n baselineをnとしたとき、通常カードの原regionを次の二つに固定する。

- header: `y_bottom=h-24` から `y_top=H`。原頁上端まで残し、印字の年月日・会場・回次・開催日数・完全な競走番号を含める。
- payout: `y_bottom=0` から `y_top=n+12`。単複のmarker、全行、次bet境界、footerまでを列全幅で含める。

金額bboxや次betラベルそのものを下端の切断位置へ使わない。全payout tableの下枠vectorで下端を絞る案は今回は採らない。別betや注記の罫線との誤同定で欠落が増える一方、page bottomまで残す案ならその追加仮説が不要なためである。

範囲が頁外、anchorが無い/複数、header/payout regionが重なる、対応する列が曖昧なら、通常cropを成立扱いしない。元のfull-columnをfallback画像として保存し、`VIEWPORT_UNRESOLVED_FULL_COLUMN` と理由をcoordinator台帳へ記録する。対象IDは840から外さない。fallbackを通常crop確認の成功へ数えず、readerがfull-column/fullpageで確認できるかを別に記録する。

既知の全体中止パネルにも数値やnを補わず、同じ技術IDのfull-columnを提示する。計画上の13予定馬をstartedや負例へ変えない。

## pixel変換とカード

原点0/未回転の契約の下でPDF rectangleをpixelへ外向きに丸める。scaleをs=3としてleft=`floor(x_left*s)`、right=`ceil(x_right*s)`、top=`floor((H-y_top)*s)`、bottom=`ceil((H-y_bottom)*s)`。全頁の端では保存PNG寸法に一致するかを検査し、未説明のclamp・一画素の切捨てをしない。

各regionは全頁PNGのpixelを1:1でcropする。再描画、resampling、拡大縮小、sharpen、二値化、色変換による見栄え調整、数字の書換えはしない。画像mode/alphaの扱いを固定し、元pixelを変えずに貼れるRGB又はopaque RGBAに限定する。

カードはheader regionとpayout regionを、元pixelのまま縦に貼る。両者が元頁で連続していたとは扱わない。source画像の外に技術ID用の24px帯と12pxの明瞭な接合余白を置き、manifestにregionごとの元座標・pixel rectangle・貼付先rectangle・source PNG SHAを保存する。表示文字は技術IDだけで、抽出race/date/horse/yen/verdictをcaptionへ加えない。

例外構造bankは凍結した19の技術ID全件のfull-columnをcoordinator-only領域へ別保存する。19だけのID集合、file一覧、manifest自体もprimary verdictを推測させるsidechannelなので、関連initial記録前はreaderへ渡さない。reader用manifestには全840共通のfullpage/card traceだけを載せ、coordinator-onlyのpath一覧や全体files manifestへの参照を含めない。例外bankの追加配布は関連initial記録が封印された後に限る。通常カードが生成できても元頁へ戻れるtraceを持つ。

## 索引contactと縦reading sheet

8カードの2列×4行contactを全840カードから機械順に作る。105枚は索引であり、読値の唯一の根拠にしない。cell内は原pixelを縮小せず配置し、高さ差は空白で埋める。画面上でcontact全体が縮小表示されれば、そのまま数字を確定しない。

実読取を助ける別の縦reading sheetを次の規則で作る。

- 幅は1888px以下、高さは1600px以下。source cardのpixelを1:1で縦配置する。
- 固定batch内のID順にgreedy packingし、1sheet最大2カードとする。ID帯と接合余白も寸法に含める。
- 次カードを足すと上限を超えるならそのsheetを閉じる。単独card自体が上限を超える場合は縮小・分割せず、`INDIVIDUAL_CARD_ONLY_OVERSIZE` として個別原card/fullpageへの参照を渡す。
- カード間に24pxの空白/技術ID帯を置き、接合を明示する。字形へ線やcaptionを重ねない。
- sheet→card→region→全頁→PDFの全SHA/座標traceを残す。readersは表示が縮小された/細字が判別不能なら、個別原card又は全頁のnative pixelへ戻って確認する。未確認は不明のまま残す。

reading sheetは閲覧効率のための容器であり、新しい原画像でも独立した証拠でもない。sheetを開いたことを、その中の全カード・全ペアの読了へ自動変換しない。

## readerへ渡す情報と初回記録

配布入力はID、画像、画像SHA、原頁/列/座標trace、空schemaに限定する。抽出した馬番・円額、期待WIN/PLACE件数、primary verdict、normal/exception分類map、教師、予測、ROI、他readerの記録は渡さない。raw catalogの暦日付を印字読値の既定値へ入れない。

初回recordには少なくとも次を持たせる。

- technical card ID、実際に見たPNGとSHA、個別card/fullpage/native-resolution確認の記録。
- 印字のyear/month/day・会場・回次・開催日数・競走番号。未印字/判別不能はnullとし、技術catalogから補完しない。
- 観察したstate: `usual` / `tie` / `cancelled` / `unknown`。例外は構造観察だけでもよく、数値を強制しない。
- 自由長WIN pairs / PLACE pairs。未読はnullとし、1件/2件/3件の既定値や期待長をschemaへ埋め込まない。各pairの印字馬番・100円賭金当たりの円額・clarityを記録する。読めない値はnullであり0ではない。
- 読者が観察した件数、単複label/marker/次bet境界が見えるか、見切れ・不明・extra/missingの自由記録。

転記前validatorは、抽出器が受け付ける通常件数や金額条件に合わない読値を消したり補正したりしない。原画像での観察と、後の通常精算文法・候補比較の可否は別段階とする。

全840 IDをcatalog/page/column順に固定8IDずつ、計105batchへ割り当てる。各readerの初回batch JSONを別のexclusive pathへ保存しSHAを封印してから比較する。各batch内のreading sheet配置は画像寸法だけで決まり、値やverdictを使わない。両readerが記録した後に初めてcoordinatorが原読値相互および候補と突合する。

過去pilot・旧22代表画像・見出し誤読訂正への露出を担当別に明記する。親が既読000-page01を構造確認のため再表示した記録 `artifacts/highhit-pdf-payout-image-qa-20261107/parent-prior-exposure-supplement.json` もreader exposure来歴へ含める。これは新しい匿名読取ではない。匿名数値blind又は未参照の収益検証とは呼ばない。

## 上限、凍結、失敗

案として固定する上限は、70PDF、最終全頁420、stage合計native420回（smoke6+full追加414）、カード840、例外full-column19、索引105、reading sheet最大840、scale3.0、各PNG50Mpixel/50MB、1worker/1threadとする。8up索引のcanvasも50Mpixel/50MB以内を要求し、超過時に自動縮小しない。

全bankの圧縮出力上限案は8GiBで、開始前に上限と作業余裕分の空き容量を確認する。これは収益・金額と無関係な運用上限である。smokeのファイルサイズmetadataからfull freeze前に実現性を確認する。変更が必要なら独立レビューと別freezeで明記し、処理途中で上限を伸ばしたりtruncateして成功扱いしたりしない。

protocolには新source/tests、親計画/本計画/独立レビュー、完全queue/viewport/読取batch manifest、原raw70のSHA/sizeと原seal manifest、inventoryのSHA closure、候補独立監査とID-only scope、smokeの全receipt/PNG/protocol/確認記録、runtime591を拘束する。protocolは一回読んだ同bytesからSHAとJSONを得て、PDF open前・公開前の現SHAも照合する。入力/原本/runtimeと保存PNG/receiptを前後照合する。

各PNG/receipt/manifestはnew-exclusive保存とfsyncを行う。summaryを先に保存してからself以外を網羅したfiles manifestを作り、実directoryのfile集合一致とfailure marker不在を検査する。hash/schema/runtime/geometry/I/O/cap矛盾はglobal stopであり、prefixを完了扱いしない。自動再試行はしない。初回失敗・旧sourceを保存し、独立診断後に明示された限定1回以外は再試行しない。

## 完了と公開の境界

画像bankの完了は420原頁/840カード/19構造scope/105batchの機械coverageである。読取の完了は各IDの両担当初回記録と未完了/重複/余剰/不明の照合である。viewport未確定、片担当未読、不一致未解消を黙って除かない。

この段階では単複正数候補、非的中0、全頭資格、既存モデル、ROIを変更・公開しない。金額が原画像と一致しても、全順位同着・非出走/中止・horse ID・complete started field・当時のk/価格証拠が解決したとは扱わない。別の全頭joinと必要な全画像資格が揃ったraceだけが後段のrelease候補になる。
