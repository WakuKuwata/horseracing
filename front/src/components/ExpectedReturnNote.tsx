import type { ErrorInfo } from "../api/client";
import type { MarketEvAvailable, MarketEvResponse, MarketEvUnavailable } from "../api/types";
import { formatJstDateTime, PLACEHOLDER } from "../lib/format";
import { isMorning8, isSealedSlot } from "../lib/roiSource";
import { MARKET_RATIO_NOTE } from "../lib/marketRatio";
import {
  isNative180Version, LEGACY_HISTORICAL_SOURCE_TEXT, SOURCE_UNAVAILABLE_TEXT,
  TOP2_ORDER_WITHHELD, TOP2_ORDER_WITHHELD_TEXT, TOP2_USER_AUTHORIZED, TOP2_USER_AUTHORIZED_TEXT,
} from "../lib/sourceExclusive";

/**
 * Feature 137: 勝率×オッズの注記。出走表の直前に常時表示する。
 *
 * 勝率×オッズはROI勝率 × 計算時の単勝オッズ。過去検証の数値は凍結値の転記であり、画面側で計算しない。
 * 120% 超でも利益は確認できていない — これを隠さないことがこの注記の目的である。
 *
 * 2026-11-10: 表示版を `mev-ens15-v1` → `mev-ens15-jrdb-v5`(JRDB で学習・同じ精度)に切り替え、検証要約・混合の文言を
 * 再凍結値(specs/138 evidence/rules_S1_S5_freeze.json・market_mix_20261110_jrdb_v5)に置き換えた。
 *
 * Feature 138(T038): 列の値は 15 seed 平均(`mev-ens15-v1`)に切り替わった。検証要約は 138 の
 * 再凍結値(spec の S3 = 15 seed 平均 >120% の通算・確認窓、全馬は `all_horses.all`)に置き換え、
 * 単 seed 表示との系列の違いを明記する。137 の「120%超の目印」は注目条件チップに統合したので、
 * その文は削除した。
 *
 * 表示しないもの: 利益を約束する表現・買いを勧める表現・損益色・操作要素。
 */

/** 過去検証の要約(固定文言・spec 138 の再凍結値=S3 の通算/確認窓と全馬から転記)。 */
export const EXPECTED_RETURN_VALIDATION =
  "過去検証(2010〜2026 年、各年を前年までのデータで学習): 「勝率×オッズ」が 120% 超の馬の単勝回収率は 101.1%(95% 区間 94〜108%)、2019 年以降は 105.0%。参考として全馬は 72%。120% を超えても利益は確認できていません。";

/** 表示系列の切り替え(spec 138 FR-007)。 */
export const EXPECTED_RETURN_SERIES_CHANGE =
  "2026 年 11 月 11 日から、JRDB のデータで学習したモデル(15 seed 平均)に切り替えました。精度は以前のモデルと同じ程度ですが、選ばれる馬は一部変わるため、それ以前の表示や注目条件の記録とは比較できません(2026 年 10 月の単 seed からの切替も同様です)。";

/** 直近の不確かさ(spec 137 SC-004・憲法 III の開示)。 */
export const EXPECTED_RETURN_UNCERTAINTY =
  "2025〜26 年は保存オッズに発走前の値が混ざるため検証の精度が落ちます。発走前オッズでの前向きの検証はまだ行っていません。";

export const EXPECTED_RETURN_DISCLAIMER = "的中や利益を保証するものではありません。";

/** Feature 141: 市場混合(並走表示)の固定文言。数値は fit_mix.py / heldout.py の凍結値の転記。 */
export const MIX_DEFINITION =
  "『勝率×オッズ(市場混合)』は、推定勝率を市場の評価(単勝オッズの支持率)と混ぜ直して、単勝オッズを掛けた値です。混ぜ方の係数は各年、前年までのデータで決めています。「勝率×オッズ」が高く出た馬ほど過大になりやすい分を抑えます。「勝率×オッズ」の列と注目条件はこれまでどおりです。";

export const MIX_VALIDATION =
  "過去検証(2013〜2026 年 6 月・確定オッズ・各年を前年までのデータで決定): 市場混合で 100% を超えた馬(23,529 頭)では、推定に対する実際の勝ち数の比が 0.97 でした(混ぜる前は 120% 超の馬で 0.74)。120% を超える馬ではなお推定が高すぎる(比 0.83)ため、表の「100%超」は 100% を境にしています。この境は以前のモデルの検証の結果を見て決めました。";

export const MIX_HELDOUT =
  "以前のモデルでは、検証に使っていない期間(2026 年 8 月 10 日〜10 月 18 日)で勝ち馬の当てはまりの悪化は見られませんでした。2026 年 11 月に切り替えた今のモデルの混ぜる比率は同じ手順で決め直したもので、この確認はしていません(使っていない期間が残っていないため)。";

export const MIX_LIMIT =
  "混ぜる比率は確定オッズで決めたもので、発走前のオッズで表示した値の検証はこれから記録します。";

const MIX_UNAVAILABLE_TEXT: Record<string, string> = {
  no_coefficients: "このレースの年の混ぜる比率がまだ決まっていないため、市場混合は表示していません",
  invalid_inputs: "このレースは計算に必要な値がそろわないため、市場混合は表示していません",
  model_mismatch: "このモデルの値には市場混合を計算していません",
  disabled: "市場混合の表示は停止中です",
};

function definition(modelVersion: string): string {
  return (
    "「勝率×オッズ」は、出走表のROI勝率を推定する市場連動モデル" +
    `(${modelVersion})の推定勝率 × 計算時の単勝オッズです。`
  );
}

const UNAVAILABLE_TEXT: Record<MarketEvUnavailable["reason"], string> = {
  not_computed: "このレースの「勝率×オッズ」はまだ計算されていません",
  field_changed: "出走馬が変わったため再計算待ちです",
  odds_unavailable: "単勝オッズがそろっていないため表示していません",
  source_unavailable: SOURCE_UNAVAILABLE_TEXT,
};

export function ExpectedReturnNote({
  marketEv,
  isLoading,
  error,
}: {
  marketEv: MarketEvResponse | undefined;
  isLoading: boolean;
  error: ErrorInfo | null;
}) {
  return (
    <div className="ev-note" data-testid="expected-return-note">
      <p className="ev-note__title">「勝率×オッズ」について</p>
      <NoteBody marketEv={marketEv} isLoading={isLoading} error={error} />
    </div>
  );
}

function NoteBody({
  marketEv,
  isLoading,
  error,
}: {
  marketEv: MarketEvResponse | undefined;
  isLoading: boolean;
  error: ErrorInfo | null;
}) {
  if (isLoading) {
    return <p data-testid="expected-return-loading">「勝率×オッズ」を読み込み中…</p>;
  }
  // Neutral: no alert role / error colour — the rest of the page stays the primary content.
  if (error) {
    return (
      <p data-testid="expected-return-error">
        「勝率×オッズ」を取得できませんでした(HTTP {error.status} {error.code})
      </p>
    );
  }
  if (!marketEv) {
    return <p data-testid="expected-return-loading">「勝率×オッズ」を読み込み中…</p>;
  }
  if (marketEv.status === "unavailable") {
    return <p data-testid="expected-return-unavailable">{UNAVAILABLE_TEXT[marketEv.reason]}</p>;
  }
  if (isMorning8(marketEv.logic_version)) {
    const official = "odds_official_at" in marketEv && typeof marketEv.odds_official_at === "string"
      ? marketEv.odds_official_at : null;
    return <>
      <p data-testid="expected-return-definition">{MARKET_RATIO_NOTE}ここでの市場の確率は、8時に取得したJRA公式単勝オッズから出しています。出走表の単勝欄は今のオッズです。</p>
      <p data-testid="morning8-timing">オッズ公式時刻 {formatJstDateTime(official) ?? PLACEHOLDER} ／ オッズ取得 {formatJstDateTime(marketEv.odds_observed_at)} ／ 予測計算 {formatJstDateTime(marketEv.computed_at)}</p>
      <p data-testid="morning8-scope">8時の表示は判断の記録ではなく、単勝候補・購入記録・注目条件・前向き集計の対象外です。発走前の自動予測ができると、そちらに切り替わります。</p>
    </>;
  }
  if (isSealedSlot(marketEv.logic_version)) {
    return <>
      <p data-testid="expected-return-definition">{MARKET_RATIO_NOTE}ここでの市場の確率は、判定枠のJRA公式単勝オッズから出しています。</p>
      <p>オッズ取得 {formatJstDateTime(marketEv.odds_observed_at)} ／ 判定 {formatJstDateTime(marketEv.computed_at)}</p>
    </>;
  }
  if (marketEv.source?.status === "legacy_historical") {
    return <HistoricalExpectedReturnNote marketEv={marketEv} />;
  }
  if (isNative180Version(marketEv.model_version)) {
    return <NativeExpectedReturnNote marketEv={marketEv} />;
  }

  const observedAt = formatJstDateTime(marketEv.odds_observed_at) ?? PLACEHOLDER;
  const computedAt = formatJstDateTime(marketEv.computed_at) ?? PLACEHOLDER;
  const isJrdb179 = marketEv.adoption?.status === "adopted";
  return (
    <>
      <p data-testid="expected-return-definition">{definition(marketEv.model_version)}</p>
      {marketEv.adoption && (
        <p data-testid="jrdb179-adoption">
          調教・入厩休養の特徴量を追加した179モデルを、利用者判断で本番に採用しました。
          {isJrdb179
            ? "このレースは179モデルで計算しています。前向き検証と回収率改善の確認は未完了です。"
            : "このレースは179モデルの当日入力・保存証跡がそろわないため、従来のV5モデルで表示しています。"}
        </p>
      )}
      <p>
        「ROI勝率」は「勝率×オッズ」の計算に使った確率です。全頭合計を100%に調整しておらず、市場混合後の推定勝率は合計100%になるよう調整しています。
      </p>
      <p data-testid="independent-heads-note">
        {isJrdb179
          ? "179モデルの単勝予測に対応する2着以内・3着以内予測は未確認のため表示していません。"
          : "2着以内・3着以内は独立したモデルです。全体の予測精度の改善を根拠に表示へ採用しましたが、回収率の改善・利益は未確認です。5〜7頭の2着以内は精度改善が確認できていません。確率の順序を確認できない馬の着内率は表示保留にします。"}
      </p>
      {marketEv.independent_heads?.status === "unavailable" && (
        <p>独立した着内予測は未計算、または現在の単勝予測に対応する保存値がないため表示していません。</p>
      )}
      <p data-testid="expected-return-times">
        オッズ取得 {observedAt} ・計算 {computedAt}
      </p>
      {marketEv.odds_changed_after_compute && (
        <p data-testid="expected-return-odds-changed">
          計算後に単勝オッズが変わっています(表示は計算時のオッズ基準)
        </p>
      )}
      {!marketEv.result_pending_at_compute && (
        <p data-testid="expected-return-post-result">
          結果確定後のオッズで計算した事後の参考値です
        </p>
      )}
      <p data-testid="expected-return-validation">
        {isJrdb179 ? "179モデルは過去データで誤差の縮小が見られましたが、選抜後の探索結果です。改善を独立した検証で確認したという意味ではありません。" : EXPECTED_RETURN_VALIDATION}
      </p>
      <p data-testid="expected-return-series">
        {isJrdb179 ? "2026年11月15日に採用した179モデルの成績は、従来のV5モデルの記録と分けて扱います。" : EXPECTED_RETURN_SERIES_CHANGE}
      </p>
      <p data-testid="expected-return-uncertainty">
        {isJrdb179 ? "今回の採用は過去検証に基づく判断です。当日のデータ・価格を使う前向きの検証は未完了です。" : EXPECTED_RETURN_UNCERTAINTY}
      </p>
      <p className="ev-note__subtitle">市場混合について</p>
      <p data-testid="expected-return-mix-definition">{MIX_DEFINITION}</p>
      {marketEv.mix.status === "unavailable" && (
        <p data-testid="expected-return-mix-unavailable">
          {MIX_UNAVAILABLE_TEXT[marketEv.mix.reason] ?? MIX_UNAVAILABLE_TEXT.invalid_inputs}
        </p>
      )}
      {!isJrdb179 && <>
        <p data-testid="expected-return-mix-validation">{MIX_VALIDATION}</p>
        <p data-testid="expected-return-mix-heldout">{MIX_HELDOUT}</p>
        <p data-testid="expected-return-mix-limit">{MIX_LIMIT}</p>
      </>}
      <p data-testid="expected-return-disclaimer">{EXPECTED_RETURN_DISCLAIMER}</p>
    </>
  );
}

function HistoricalExpectedReturnNote({ marketEv }: { marketEv: MarketEvAvailable }) {
  return (
    <>
      <p data-testid="legacy-historical-source">{LEGACY_HISTORICAL_SOURCE_TEXT}</p>
      <p data-testid="expected-return-definition">{definition(marketEv.model_version)}</p>
      <p data-testid="expected-return-times">
        オッズ取得 {formatJstDateTime(marketEv.odds_observed_at) ?? PLACEHOLDER}
        {" ・計算 "}{formatJstDateTime(marketEv.computed_at) ?? PLACEHOLDER}
      </p>
      {marketEv.odds_changed_after_compute && (
        <p data-testid="expected-return-odds-changed">計算後に単勝オッズが変わっています(表示は計算時のオッズ基準)</p>
      )}
      {!marketEv.result_pending_at_compute && (
        <p data-testid="expected-return-post-result">結果確定後のオッズで計算した事後の参考値です</p>
      )}
      <p data-testid="expected-return-disclaimer">{EXPECTED_RETURN_DISCLAIMER}</p>
    </>
  );
}

function NativeExpectedReturnNote({ marketEv }: { marketEv: MarketEvAvailable }) {
  const observedAt = formatJstDateTime(marketEv.odds_observed_at) ?? PLACEHOLDER;
  const computedAt = formatJstDateTime(marketEv.computed_at) ?? PLACEHOLDER;
  const additionalFeatures = marketEv.model_version.includes("-t2m1-");
  const earlySk = marketEv.model_version === "mev-ens15-native203-sk10-v1";
  const marketSk = marketEv.model_version === "mev-ens15-native204-sk-market-v1";
  const sk = marketEv.model_version === "mev-ens15-native201-sk-v1";
  const conditional = marketEv.model_version === "mev-ens15-native191-clr-v1";
  const blend = marketEv.model_version === "mev-ens15-native187-b50-v1";
  const workout = marketEv.model_version === "mev-ens15-native183-t2m1t1-v1";
  return (
    <>
      <p data-testid="expected-return-definition">{definition(marketEv.model_version)}</p>
      <p data-testid="native180-source">
        学習と予測にはJRDB・JRA公式だけを使用し、既存DBの対応表は使用していません。
      </p>
      <p data-testid="native180-feature-head">
        {marketSk
          ? "発走まで60分を超える予測です。112特徴量モデルを35.2%、2010〜2023年の10時オッズで学習したS+Kにオッズ変化補正を加えたモデルを64.8%使っています。"
          : earlySk
          ? "発走まで60分を超える予測です。112特徴量モデルを35.2%、JRDBの10時オッズで再学習した234特徴量モデルを64.8%使っています。"
          : sk
          ? "このレースは112特徴量モデルと、過去走と当日朝のJRDB指数を使う234特徴量モデルを組み合わせて計算しています。"
          : conditional
          ? "このレースは112特徴量モデルと、出走馬同士の比較を加えてレース単位で学習した146特徴量モデルの勝率を50%ずつ混合して計算しています。比較に必要な当日原本と取得証跡がそろわない場合は112・128特徴量の混合モデルを使用し、その入力も不足する場合は112・100・77特徴量の検証済みモデルを使用します。"
          : blend
          ? "このレースは112特徴量モデルと、過去走情報を加えた128特徴量モデルの勝率を50%ずつ混合して計算しています。原本・当日入力がそろわない場合は112・100・77特徴量の検証済みモデルを使用します。"
          : workout
            ? "このレースは本追切・中間調教・入厩休養を含む112特徴量モデルで計算しています。追加入力と取得証跡がそろわない場合は100・77特徴量モデルを使用します。"
            : <>このレースは{additionalFeatures ? "調教・入厩休養を含む100" : "77"}特徴量モデルで計算しています。
              調教などの追加入力と取得証跡がそろわない場合は、同じ取得元だけを使う77特徴量モデルを使用します。</>}
      </p>
      {marketEv.source?.history_through && (
        <p data-testid="native180-history-through">
          計算に使う履歴は{marketEv.source.history_through.replaceAll("-", "/")}までです。
        </p>
      )}
      <p>
        「ROI勝率」は「勝率×オッズ」の計算に使った確率です。全頭合計を100%に調整していません。
      </p>
      <p data-testid="independent-heads-note">
        単勝・2着以内・3着以内はそれぞれ独立した予測です。対応する検証済みの保存値がない着内予測は表示しません。
        {marketEv.independent_heads?.reason === "top2_quality_not_pass" &&
          "2着以内は検証基準を満たしていないため表示していません。3着以内は検証を通過した保存値だけを表示します。"}
        {marketEv.independent_heads?.reason === TOP2_USER_AUTHORIZED && TOP2_USER_AUTHORIZED_TEXT}
        {marketEv.independent_heads?.reason === TOP2_ORDER_WITHHELD && TOP2_ORDER_WITHHELD_TEXT}
      </p>
      <p data-testid="expected-return-times">オッズ取得 {observedAt} ・計算 {computedAt}</p>
      {marketEv.odds_changed_after_compute && (
        <p data-testid="expected-return-odds-changed">計算後に単勝オッズが変わっています(表示は計算時のオッズ基準)</p>
      )}
      {!marketEv.result_pending_at_compute && (
        <p data-testid="expected-return-post-result">結果確定後のオッズで計算した事後の参考値です</p>
      )}
      <p data-testid="expected-return-validation">
        このモデルの検証結果は従来モデルと分けて扱います。回収率の改善や利益は確認できていません。
      </p>
      <p data-testid="expected-return-uncertainty">
        当日の発走前オッズを使う前向き検証はまだ完了していません。
      </p>
      {marketEv.mix.status === "unavailable" && (
        <p data-testid="expected-return-mix-unavailable">このモデルでは検証済みの市場混合を表示していません。</p>
      )}
      <p data-testid="expected-return-disclaimer">{EXPECTED_RETURN_DISCLAIMER}</p>
    </>
  );
}
