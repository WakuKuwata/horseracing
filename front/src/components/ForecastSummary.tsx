import { Link } from "react-router-dom";

import type { EveForecastHorse, HorseEntry, HorseMarketEv, MarketEvResponse } from "../api/types";
import { eveExpectedReturn } from "../lib/eveForecast";
import { formatJstDateTime, formatPct, PLACEHOLDER } from "../lib/format";
import { formatEv } from "../lib/limitedReason";
import { CORRECTED_WIN_LABEL, LIVE_EV_PENDING, type LiveEv } from "../lib/liveEv";
import { formatRatio, MARKET_RATIO_DEFINITION, MARKET_RATIO_LABEL, MARKET_RATIO_NOTE, marketRatio, marketScale } from "../lib/marketRatio";
import type { OddsFreeHorse } from "../lib/obstacleForecast";
import { isMorning8, isStableForecast } from "../lib/roiSource";
import {
  isNative180Version, native180PlaceHeads, TOP2_ORDER_WITHHELD, TOP2_ORDER_WITHHELD_TEXT,
  TOP2_USER_AUTHORIZED, TOP2_USER_AUTHORIZED_TEXT,
} from "../lib/sourceExclusive";
import { PseudoValue } from "./PseudoValue";

type SummaryHorse = HorseEntry & {
  roi?: HorseMarketEv; roiWin: number | null; roiReturn: number | null;
  top2: number | null; top3: number | null;
};

function probability(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1;
}

function expectedReturn(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

function roiWin(roi: HorseMarketEv | undefined): number | null {
  if (!roi || !expectedReturn(roi.expected_return) || !Number.isFinite(roi.odds_used) || roi.odds_used < 1) return null;
  const value = roi.expected_return / roi.odds_used;
  return probability(value) ? value : null;
}

function sameField(rows: Pick<HorseMarketEv, "horse_id" | "horse_number">[], started: HorseEntry[]) {
  const byId = new Map(rows.map((horse) => [horse.horse_id, horse]));
  return byId.size === rows.length && rows.length === started.length
    && new Set(started.map((horse) => horse.horse_id)).size === started.length
    && started.every((horse) => byId.has(horse.horse_id)
      && (byId.get(horse.horse_id)?.horse_number ?? null) === (horse.horse_number ?? null));
}

function headsConsistent(horse: SummaryHorse) {
  const { roi, roiWin: win, top2, top3 } = horse;
  return win !== null && roi?.heads_reason == null
    && probability(top2) && probability(top3) && win <= top2 && top2 <= top3;
}

function horseOrder(a: SummaryHorse, b: SummaryHorse) {
  return (a.horse_number ?? Number.MAX_SAFE_INTEGER) - (b.horse_number ?? Number.MAX_SAFE_INTEGER)
    || a.horse_id.localeCompare(b.horse_id);
}

function HorseFacts({ horse, rate, showRoi = true, stable = false, oddsFree = false, scale = null }: {
  horse: SummaryHorse; rate?: "win" | "top3"; showRoi?: boolean; stable?: boolean;
  /** 当日のオッズを使わないモデルの値(オッズがまだ無くても「予想勝率」と呼ぶ) */
  oddsFree?: boolean;
  /** オッズを使わないモデルのとき Σ(1/オッズ)。勝率×オッズの代わりに市場との差を出す。 */
  scale?: number | null;
}) {
  const ratio = scale != null ? marketRatio(horse.roiReturn, scale) : null;
  const value = rate === "win" ? horse.roiWin : horse.top3;
  return (
    <>
      <Link className="forecast-summary__horse" to={`/horses/${horse.horse_id}`}>
        {horse.horse_number ?? PLACEHOLDER}番 {horse.horse_name ?? horse.horse_id}
      </Link>
      <span className="forecast-summary__values">
        {rate && probability(value) && <span>
          {rate === "win" ? (oddsFree ? "予想勝率" : "ROI勝率") : stable ? "3着以内率" : "3着以内率（独立モデル）"}{" "}
          <PseudoValue kind={rate === "win" ? "roi_win_prob" : "independent_top3_prob"}>
            {formatPct(value)}
          </PseudoValue>
        </span>}
        {showRoi && scale != null && ratio != null && (
          <span>{MARKET_RATIO_LABEL} <PseudoValue kind="market_ratio">{formatRatio(ratio)}</PseudoValue></span>
        )}
        {showRoi && !oddsFree && expectedReturn(horse.roiReturn) && (
          <span>勝率×オッズ <PseudoValue kind="expected_return">{formatPct(horse.roiReturn)}</PseudoValue></span>
        )}
      </span>
    </>
  );
}

/** 期待値が高い順に最大 3 頭(補正モデルの値・全頭の値は出走表の「期待値」の列)。 */
function LiveEvCard({ liveEv, horses }: { liveEv: LiveEv | null; horses: HorseEntry[] }) {
  const ranked = liveEv ? horses
    .map((horse) => ({ horse, ev: horse.horse_number != null ? liveEv.byNumber.get(horse.horse_number) : undefined }))
    .filter((x) => x.ev !== undefined)
    .sort((a, b) => b.ev!.ev - a.ev!.ev || (a.horse.horse_number ?? 0) - (b.horse.horse_number ?? 0)) : [];
  return (
    <section className="forecast-summary__card" aria-label="期待値">
      <h4>期待値{liveEv && `(${liveEv.label}・${liveEv.odds})`}</h4>
      {liveEv && ranked.length > 0 ? <>
        <p className="forecast-summary__note">期待値が高い順に最大3頭</p>
        <ol className="forecast-summary__list" data-testid="live-ev-top">
          {ranked.slice(0, 3).map(({ horse, ev }) => (
            <li key={horse.horse_id}>
              <Link className="forecast-summary__horse" to={`/horses/${horse.horse_id}`}>
                {horse.horse_number ?? PLACEHOLDER}番 {horse.horse_name ?? horse.horse_id}
              </Link>
              <span className="forecast-summary__values">
                <span>期待値 {formatEv(ev!.ev)}・{ev!.odds.toFixed(1)}倍・{CORRECTED_WIN_LABEL} {formatPct(ev!.p)}</span>
              </span>
            </li>
          ))}
        </ol>
        <p className="forecast-summary__note">
          期待値は「{CORRECTED_WIN_LABEL}」(市場の確率を JRDB の情報で直したもの)× 単勝オッズで、「予想勝率」とは別の値です。補正もオッズも、開いたときにある最新のものを使うので、オッズが動けば値も動きます。
          1.0 は、計算の上で賭け金と同じだけ戻る値です。1 レースごとの結果は大きく振れ、利益を保証するものではありません。
        </p>
      </> : <p className="forecast-summary__note">{LIVE_EV_PENDING}。</p>}
    </section>
  );
}

/** Read-only summaries of the ROI snapshot and its independently learned place heads. */
export function ForecastSummary({
  raceId,
  entries,
  marketEv,
  eveHorses: eveOnlyHorses,
  stableHorses,
  marketEvLoading = false,
  marketEvFailed = false,
  liveEv,
}: {
  raceId: string;
  entries: HorseEntry[];
  marketEv?: MarketEvResponse | null;
  eveHorses?: EveForecastHorse[] | null;
  /** 障害レースの予測(当日のオッズを使わないモデル・2着以内と3着以内つき) */
  stableHorses?: OddsFreeHorse[];
  marketEvLoading?: boolean;
  marketEvFailed?: boolean;
  /** 補正モデルの期待値(発走 30 分前・直前)。渡されたら 3 枚目のカードを期待値にする。null = まだ無い */
  liveEv?: LiveEv | null;
}) {
  const validRoi = !marketEvFailed && marketEv?.race_id === raceId && marketEv.status === "available" ? marketEv : null;
  const obstacle = stableHorses !== undefined;
  const eveHorses: EveForecastHorse[] | null | undefined = stableHorses ?? eveOnlyHorses;
  const stable = obstacle || isStableForecast(validRoi?.logic_version);
  const morning = isMorning8(validRoi?.logic_version);
  const rois = new Map(validRoi?.horses.map((horse) => [horse.horse_id, horse]) ?? []);
  const started = entries.filter((horse) => horse.entry_status === "started");
  const liveFieldMatches = validRoi != null && sameField(validRoi.horses, started);
  const useEve = !liveFieldMatches && !!eveHorses?.length && sameField(eveHorses, started);
  const stableById = new Map(stableHorses?.map((horse) => [horse.horse_id, horse]));
  const eveById = new Map(useEve ? eveHorses.map((horse) => [horse.horse_id, horse]) : []);
  const horses: SummaryHorse[] = started.map((horse) => {
    if (useEve) {
      const eve = eveById.get(horse.horse_id);
      return { ...horse, roiWin: eve?.win_probability ?? null, roiReturn: eveExpectedReturn(eve),
        top2: stableById.get(horse.horse_id)?.top2_probability ?? null,
        top3: stableById.get(horse.horse_id)?.top3_probability ?? null };
    }
    const roi = rois.get(horse.horse_id);
    return { ...horse, roi, roiWin: roiWin(roi), roiReturn: roi?.expected_return ?? null,
      top2: roi?.top2_prob ?? null, top3: roi?.top3_prob ?? null };
  });
  const win = horses.filter((horse) => horse.roiWin !== null).sort((a, b) =>
    b.roiWin! - a.roiWin! || horseOrder(a, b),
  );
  const native = !!validRoi && validRoi.source?.status !== "legacy_historical" && isNative180Version(validRoi.model_version);
  const top3 = horses.filter((horse) => native
    ? native180PlaceHeads(horse.roiWin, horse.top2, horse.top3,
      horse.roi?.heads_reason ?? validRoi?.independent_heads?.reason).top3 !== null
    : headsConsistent(horse)).sort((a, b) =>
    b.top3! - a.top3! || horseOrder(a, b),
  );
  const roi = horses.filter((horse) => expectedReturn(horse.roiReturn)).sort((a, b) =>
    b.roiReturn! - a.roiReturn! || horseOrder(a, b),
  );
  const fullRoi = horses.length > 0 && (liveFieldMatches || useEve)
    && roi.length === horses.length;
  // These are raw binary estimates, not a joint probability model with fixed 1/2/3 masses.
  const fullWin = (fullRoi || useEve) && win.length === horses.length;
  const headsAvailable = obstacle || validRoi?.independent_heads?.status === "available"
    || validRoi?.independent_heads?.status === "partial";
  const fullTop3 = fullWin && headsAvailable && top3.length === horses.length;
  const winLeaders = new Set(win.slice(0, 3).map((horse) => horse.horse_id));
  const leaderBelowPar = fullWin && fullRoi ? win.slice(0, 3).find((horse) => horse.roiReturn! <= 1) : undefined;
  const otherAbovePar = fullWin ? roi.find((horse) =>
    !winLeaders.has(horse.horse_id) && horse.roiReturn! > 1,
  ) : undefined;
  // 2026-12-19: オッズを使わないモデル(安定予測・8 時・前日の暫定)では、勝率×オッズの代わりに市場との差を出す
  const oddsFree = stable || useEve;
  const scale = !oddsFree ? null : useEve
    ? marketScale((eveHorses ?? []).map((horse) => horse.win_odds))
    : marketScale(validRoi?.horses.map((horse) => horse.odds_used) ?? []);
  const roiState = useEve ? "市場との差は単勝オッズの取得後に表示します。"
    : marketEvLoading ? "ROI予測を読み込み中です。"
    : marketEvFailed ? "ROI予測を取得できませんでした。"
      : validRoi ? "出走構成に対応するROI予測の再計算待ちです。全頭の保存値の整合性を確認できません。"
        : "ROI予測は未計算または再計算待ちです。";
  const headsState = useEve && !obstacle ? "独立した着内予測は当日の計算後に表示します。"
    : !fullWin ? roiState
    : headsAvailable ? "独立した着内予測の全頭・確率の整合性を確認できないため、候補表示を保留しています。"
      : "独立した3着以内予測は未計算または再計算待ちです。";

  return (
    <section className="forecast-summary" aria-label="自動予想サマリー">
      <h3>自動予想サマリー</h3>
      <p className="forecast-summary__note">{obstacle
        ? "JRDBの障害用モデルの勝率・着内率と、JRA公式オッズの市場との差を表示します。"
        : morning
        ? "JRDBモデルの勝率・着内率と、8時に取得したJRA公式オッズの市場との差を表示します。"
        : stable
        ? "JRDBモデルの勝率・着内率と、判定枠のJRA公式オッズの市場との差を表示します。"
        : "保存済みのROI勝率・独立した着内予測・「勝率×オッズ」を整理しています。"}</p>
      <div className="forecast-summary__grid">
        <section className="forecast-summary__card" aria-label="勝利候補">
          <h4>勝利候補</h4>
          <p className="forecast-summary__note">{oddsFree ? "予想勝率" : "ROI勝率"}が高い順に最大3頭</p>
          {fullWin ? <ol className="forecast-summary__list">
            {win.slice(0, 3).map((horse) => <li key={horse.horse_id}><HorseFacts horse={horse} rate="win" oddsFree={oddsFree} scale={scale} /></li>)}
          </ol> : <p className="forecast-summary__note">{roiState}</p>}
        </section>
        <section className="forecast-summary__card" aria-label="上位入着候補">
          <h4>上位入着候補</h4>
          <p className="forecast-summary__note">{stable ? "3着以内率が高い順に最大3頭" : "独立モデルの3着以内率が高い順に最大3頭"}</p>
          {fullTop3 ? <ol className="forecast-summary__list">
            {top3.slice(0, 3).map((horse) => <li key={horse.horse_id}><HorseFacts horse={horse} rate="top3" stable={stable} oddsFree={oddsFree} showRoi={!oddsFree} /></li>)}
          </ol> : <p className="forecast-summary__note">{headsState}</p>}
        </section>
        {liveEv !== undefined ? <LiveEvCard liveEv={liveEv} horses={started} /> : oddsFree ? <section className="forecast-summary__card" aria-label="市場との比較">
          <h4>市場との比較</h4>
          {fullRoi && scale != null ? <>
            <p className="forecast-summary__note">モデルが市場より最も高く評価している馬</p>
            <div className="forecast-summary__comparison"><HorseFacts horse={roi[0]} rate="win" oddsFree scale={scale} /></div>
            <p className="forecast-summary__note">{obstacle ? MARKET_RATIO_DEFINITION : MARKET_RATIO_NOTE}</p>
          </> : <p className="forecast-summary__note">{roiState}</p>}
        </section> : <section className="forecast-summary__card" aria-label="配当との比較">
          <h4>配当との比較</h4>
          {fullRoi ? <>
            {roi[0].horse_id !== otherAbovePar?.horse_id && roi[0].horse_id !== leaderBelowPar?.horse_id && <>
              <p className="forecast-summary__note">「勝率×オッズ」が最も高い馬</p>
              <div className="forecast-summary__comparison"><HorseFacts horse={roi[0]} /></div>
            </>}
            {leaderBelowPar && <div className="forecast-summary__comparison">
              <p className="forecast-summary__note" title="ROI勝率上位3頭・「勝率×オッズ」100%以下のうちROI勝率が最も高い馬">ROI勝率上位の配当評価（勝率×オッズが100%以下）</p>
              <HorseFacts horse={leaderBelowPar} rate="win" />
            </div>}
            {otherAbovePar && <div className="forecast-summary__comparison">
              <p className="forecast-summary__note" title="ROI勝率上位3頭以外・「勝率×オッズ」100%超のうち「勝率×オッズ」が最も高い馬">ROI勝率上位3頭以外の配当評価（勝率×オッズが100%超）</p>
              <HorseFacts horse={otherAbovePar} rate="win" />
            </div>}
            {!fullWin && <p className="forecast-summary__note">全頭のROI勝率の整合性を確認できると、勝率の順位と「勝率×オッズ」を比較できます。</p>}
            {fullWin && !leaderBelowPar && !otherAbovePar && <p className="forecast-summary__note">今回の表示条件に該当する比較対象はありません。</p>}
          </> : <p className="forecast-summary__note">{roiState}</p>}
        </section>}
      </div>
      <p className="forecast-summary__note">
        {obstacle
          ? "勝率・連対率・3着以内率は開催日の朝の同じ予測を使い、市場との差は発走前に取得した最新のJRA公式オッズで計算します。"
          : morning
          ? "勝率・連対率・3着以内率は朝の同じ予測を使い、市場との差は8時に取得したJRA公式オッズで計算します。発走前の自動予測ができると、そちらに切り替わります。"
          : stable ? "勝率・連対率・3着以内率は朝の同じ予測を使い、市場との差を枠ごとのJRA公式オッズで計算します。" : "ROI勝率はモデルの推定値で、全頭合計を100%に調整していません。"}
        {!stable && (native
          ? validRoi?.independent_heads?.reason === TOP2_USER_AUTHORIZED
            || validRoi?.independent_heads?.reason === TOP2_ORDER_WITHHELD
            ? "3着以内は検証を通過した保存値だけを表示します。回収率の改善は未確認です。"
            : "2着以内・3着以内は、それぞれ検証を通過した保存値だけを表示します。回収率の改善は未確認です。"
          : "着内予測は精度改善で表示採用・回収率は検証中です。")}
        {!oddsFree && "100%は配当比較の表示上の区切りで、購入推奨ではありません。"}
      </p>
      {native && validRoi?.independent_heads?.reason === "top2_quality_not_pass" && (
        <p className="forecast-summary__note" data-testid="native180-top2-quality">
          2着以内は検証基準を満たしていないため表示していません。3着以内は確認できた値だけを表示しています。
        </p>
      )}
      {native && validRoi?.independent_heads?.reason === TOP2_ORDER_WITHHELD && (
        <p className="forecast-summary__note" data-testid="native180-top2-order">
          {TOP2_ORDER_WITHHELD_TEXT}
        </p>
      )}
      {native && validRoi?.independent_heads?.reason === TOP2_USER_AUTHORIZED && (
        <p className="forecast-summary__note" data-testid="native180-top2-authorized">
          {TOP2_USER_AUTHORIZED_TEXT}
        </p>
      )}
      {validRoi && <p className="forecast-summary__note" data-testid="forecast-summary-timing">
        ROI予測計算: {formatJstDateTime(validRoi.computed_at) ?? PLACEHOLDER}
        {" ／ オッズ取得: "}{formatJstDateTime(validRoi.odds_observed_at) ?? PLACEHOLDER}
        {validRoi.independent_heads?.computed_at && <> ／ 着内予測計算: {formatJstDateTime(validRoi.independent_heads.computed_at) ?? PLACEHOLDER}</>}
        {validRoi.odds_changed_after_compute && "。計算後に単勝オッズが更新されています。"}
      </p>}
    </section>
  );
}
