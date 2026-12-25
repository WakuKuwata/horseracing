import { Fragment, useMemo, useState } from "react";

import { Link } from "react-router-dom";

import type {
  AttentionAvailable,
  AttentionHorse,
  AttentionResponse,
  EveForecastHorse,
  HorseEntry,
  HorseMarketEv,
  HorsePrediction,
  MarketEvResponse,
} from "../api/types";
import {
  chipLabel,
  chipNowLabel,
  emphasisLevel,
  freshnessLevel,
  type Level,
} from "../lib/attention";
import { eveExpectedReturn } from "../lib/eveForecast";
import { formatEv } from "../lib/limitedReason";
import { CORRECTED_WIN_LABEL, LIVE_EV_PENDING, LIVE_EV_TITLE, type LiveEv } from "../lib/liveEv";
import { formatRatio, MARKET_RATIO_LABEL, MARKET_RATIO_TITLE, marketRatio, marketScale } from "../lib/marketRatio";
import type { OddsFreeHorse } from "../lib/obstacleForecast";
import { isStableForecast } from "../lib/roiSource";
import { formatNum, formatPct, PLACEHOLDER } from "../lib/format";
import {
  isNative180Version, native180PlaceHeads, TOP2_USER_AUTHORIZED, TOP2_USER_AUTHORIZED_TITLE,
} from "../lib/sourceExclusive";
import { FORECAST_MARKS, isForecastMark, type ForecastMark, type ForecastMarks } from "../lib/useForecastMarks";
import { AttentionPanel, hasAttentionDetail } from "./AttentionPanel";
import { DataBackingBadge } from "./DataBackingBadge";
import { ExplanationPanel } from "./ExplanationPanel";
import { PseudoValue } from "./PseudoValue";

// Feature 029: link a name to its profile when an id is present. `nk:` surrogates DO resolve to a
// profile (the surrogate horse/jockey exists in the DB with its scraped identity + accumulated
// results), so they are linkable too; only a null/empty id has no target → render plain text.
function isLinkable(id: string | null | undefined): id is string {
  return !!id;
}

type Pred = Pick<
  HorsePrediction,
  "win" | "top2" | "top3" | "market_win_prob" | "explanation" | "divergence" | "prior_starts_band"
>;

type ColKey =
  | "frame"
  | "horse_number"
  | "horse_name"
  | "jockey_name"
  | "weight"
  | "odds"
  | "win"
  | "roi_win"
  | "top2"
  | "top3"
  | "ev"
  | "ev_mix"
  | "live_ev";

type Row = HorseEntry & { pred?: Pred };

const NUMERIC: ColKey[] = ["horse_number", "weight", "odds", "win", "roi_win", "ev", "ev_mix", "live_ev"];
//: a first click on a "bigger is better" value column shows the largest first.
const DESC_FIRST: ColKey[] = ["win", "roi_win", "ev", "ev_mix", "live_ev"];

// 市場評価 (q = odds converted to a win share) lives INSIDE the 単勝 cell as a sub-line — it is
// the same information as the odds, so it shares the column (user decision 2026-07-02). Sorting
// by 単勝 therefore covers q too (q is monotone in the odds).
const BASE_COLUMNS: { key: ColKey; label: string; title?: string }[] = [
  { key: "horse_number", label: "枠/馬番" },
  { key: "horse_name", label: "馬名" },
  { key: "jockey_name", label: "騎手" },
  { key: "weight", label: "馬体重" },
  {
    key: "odds",
    label: "単勝",
    title:
      "単勝オッズと人気。下段の市場評価=オッズを勝率に換算した市場の支持率 (1/オッズ)÷Σ(1/オッズ)。推定値であり実測ではありません(FLバイアス含む)",
  },
];

// win p is sortable (a model-side ordering); the 市場との差 column is intentionally NOT sortable —
// ordering by the disagreement would be an edge sort (021/040 US3 prohibition).
// top2/top3 are CUMULATIVE P(2着以内)/P(3着以内) — labelled 連対/複勝, stacked as sub-lines under
// the 勝率 (user decision: vertical stack, no extra columns; the 予想 table shares this cell since
// 2026-11-08 — three separate rate columns were judged harder to read). Sorting stays on win only.
const PRED_COLUMNS: { key: ColKey; label: string; title?: string }[] = [
  {
    key: "win",
    label: "モデル勝率",
    title: "上段=勝率、下段=連対率(2着以内)・複勝率(3着以内)。いずれもモデルの確率です",
  },
];

// 040 US3 divergence band (pre-registered p ⋛ q±max(0.03,0.5q)) — shown as a NEUTRAL colour on the
// 市場との差 value instead of a separate badge column. Two categorical hues (blue/purple), never
// win/loss green/red; "similar" stays muted. Full factual sentence lives in the tooltip.
type Div = NonNullable<HorsePrediction["divergence"]>;

const DIVERGENCE_LONG: Record<Div, string> = {
  market_higher: "市場評価がモデルより高い",
  model_higher: "モデル評価が市場より高い",
  similar: "モデルと市場の評価はほぼ同等",
};

const DIVERGENCE_TOOLTIP =
  "モデル勝率と市場評価の差です。意見の相違であり、的中や利益を保証するものではありません";

// Feature 137: 勝率×オッズ comes from a SEPARATE market-aware model (current win odds are among its
// inputs), not from the モデル勝率 column. Pseudo → always via <PseudoValue>, never green/red.
// Sortable since 2026-10-31 (user decision; it overrides 137's "no edge sort" choice for this
// column — the default order stays 単勝/人気順, sorting by 勝率×オッズ is the user's own click).
const EV_HEADER_TITLE =
  "ROI勝率 × 計算時の単勝オッズ。市場連動モデルによる推定値であり実績ではありません";

// Feature 141: the market-mixed PARALLEL value of 勝率×オッズ (API `expected_return_mix`). Never
// replaces the 勝率×オッズ column; sortable like it (2026-10-31); its >100% mark is neutral text
// (no colour, fill or weight) so it cannot be confused with the 137/138 emphasis.
const MIX_HEADER_TITLE =
  "推定勝率を市場の評価と混ぜ直して、単勝オッズを掛けた値。「勝率×オッズ」が高く出た馬ほど過大になりやすい分を抑えた推定で、実績ではありません";
export const MIX_MARK_TEXT = "100%超";
const MIX_MARK_TITLE = "市場混合後に 100% を超える(推定)。的中や利益を保証するものではありません";
const ROI_WIN_TITLE =
  "「勝率×オッズ」の計算に使ったROIモデルの推定勝率。全頭合計は100%に調整していません";
const MIX_WIN_TITLE =
  "「勝率×オッズ(市場混合)」の計算に使った推定勝率。全頭合計が100%になるよう調整した推定値です";

const STABLE_PLACE_TITLE = "勝率と同じ、当日のオッズを使わないモデルの推定です。実績ではありません";

// Recover the exact probability underlying each return before display rounding. The current
// odds in HorseEntry may have changed; only the stored calculation-time odds belong here.
function roiWinProbability(expectedReturn: number | null | undefined, oddsUsed: number): number | null {
  if (expectedReturn == null || !Number.isFinite(expectedReturn) ||
      !Number.isFinite(oddsUsed) || oddsUsed < 1) return null;
  const probability = expectedReturn / oddsUsed;
  return probability >= 0 && probability <= 1 ? probability : null;
}

/** Feature 138: 注目条件チップ(判断時点の表示)。どの条件か・段階・S2 副チップは API の値
 *  (`chip_rule`/`chip_stage`/`chip_s2`)をそのまま使い、front は該当を導き直さない。強調レベル
 *  (4 軸の最小値)は `lib/attention.ts` が決め、形(塗り/枠/文字のみ)で 3 段に描き分ける。
 *  閾値の数値は出さない(期待値シグナルとして読まれる)。「印」「推奨」「おすすめ」は使わない。 */
function AttentionChip({ horse, level }: { horse: AttentionHorse; level: Level }) {
  if (horse.chip_rule == null) return null;
  const label = horse.chip_stage
    ? chipLabel(horse.chip_rule, horse.chip_stage)
    : `注目条件 ${horse.chip_rule}`;
  const now = chipNowLabel(horse.chip_now);
  return (
    <span className="cell-sub attn-chips" data-testid="attention-chips">
      <span className={`attn-chip attn-chip--${level}`} role="note" aria-label={label}>
        {label}
      </span>
      {horse.chip_s2 && (
        <span className="attn-chip attn-chip--sub" title="S2 にも該当">
          S2
        </span>
      )}
      {now && <span className="attn-now">{now}</span>}
    </span>
  );
}

/** チップの強調レベル(描画時に 1 回評価・自動更新しない)。 */
function chipLevel(horse: AttentionHorse, race: AttentionAvailable, now: Date | number): Level {
  const freshness = freshnessLevel(
    horse.current?.odds_observed_at,
    race.post_time,
    race.has_results,
    now,
  );
  return emphasisLevel(horse.levels, freshness.level, horse.chip_now, horse.chip_stage);
}

function value(row: Row, key: ColKey): number | string | null | undefined {
  if (key === "win" || key === "top2" || key === "top3") return row.pred?.[key] ?? null;
  return (row as Record<string, unknown>)[key] as number | string | null | undefined;
}

/** Thin horizontal bar under a probability figure — same scale for p and q (shared max) so the
 *  two columns are visually comparable. Neutral colours; NOT a signal. */
function ProbBar({
  value,
  max,
  variant,
}: {
  value: number | null | undefined;
  max: number;
  variant: "p" | "q";
}) {
  if (value == null || max <= 0) return null;
  const frac = Math.max(0, Math.min(1, value / max));
  return (
    <span
      className={`prob-bar prob-bar--${variant}`}
      style={{ width: `calc((100% - 0.8rem) * ${frac.toFixed(3)})` }}
      aria-hidden="true"
    />
  );
}

/** Sortable per-horse entry table: 枠(色) 馬番 馬名(性齢+出走歴) 騎手(斤量) 馬体重
 *  単勝(人気+市場評価) モデル勝率(連対率/複勝率を縦積み) 市場との差(乖離バンド色) 寄与.
 *  Prediction columns only render when a prediction run exists. 市場評価 (q) is pseudo (odds
 *  vote-share): its disclosure lives in the 単勝 header tooltip + the always-visible note under
 *  the table (user decision 2026-07-02 — badges were noise; the labelled sub-line + note keep
 *  021's "q never unlabelled" intent). Cancelled horses are dimmed with a badge next to the name
 *  (no dedicated 状態 column). Feature 137 adds a 勝率×オッズ column (sortable since 2026-10-31; a separate
 *  market-aware model, pseudo-badged) whenever that value is available. Feature 138 puts the
 *  注目条件 chip (judgment-time, from the API) in that cell and the breakdown (AttentionPanel) in the
 *  expansion row; the outline + left bar fire only at emphasis level 3 (never colour-only, never
 *  green/red). 137's 「120%超」 text chip is gone — S1–S3 already imply ens15 EV > 1.2. */
export function HorseEntriesTable({
  variant = "prediction",
  entries,
  predictions,
  oddsAsOf,
  canonicalConsistent,
  marketEv,
  eveHorses: eveOnlyHorses,
  stableHorses,
  attention,
  now,
  marks,
  onMarkChange,
  liveEv,
}: {
  variant?: "roi" | "prediction" | "forecast";
  entries: HorseEntry[];
  predictions: HorsePrediction[];
  oddsAsOf?: string | null;
  canonicalConsistent?: boolean | null;
  /** Feature 137: the market-aware expected return. The column shows only when available —
   *  independent of whether the win model has predicted this race. */
  marketEv?: MarketEvResponse | null;
  eveHorses?: EveForecastHorse[] | null;
  /** 障害レースの予測(当日のオッズを使わないモデル・2着以内と3着以内つき)。[] = まだ無い */
  stableHorses?: OddsFreeHorse[];
  /** Feature 138: 注目条件(判断時点のチップと内訳)。`available` のときだけ使う。 */
  attention?: AttentionResponse | null;
  /** 描画時刻(価格鮮度の評価)。省略時は描画のたびに現在時刻 — 自動では再描画しない。 */
  now?: Date | number;
  marks?: ForecastMarks;
  onMarkChange?: (horseId: string, mark: ForecastMark) => void;
  /** 2026-12-19: 補正モデルの期待値(発走 30 分前・直前)。予想の出走表で全頭ぶん列に出す。null = まだ無い */
  liveEv?: LiveEv | null;
}) {
  // Sort = the user's explicit choice (a header click) or, until they click, a default derived
  // from the data: 単勝 ascending (人気順 — the market's own order, not a model/edge ordering)
  // when current or previous-day odds are displayed. Without odds the ROI overview falls back
  // to starter order and the comparison tab to the legacy model-win ordering. The
  // default is derived on every render so odds landing after a refresh re-order the table —
  // unless the user has already picked a column.
  const [userSort, setUserSort] = useState<{ key: ColKey; asc: boolean } | null>(null);
  const [expanded, setExpanded] = useState<Set<string>>(new Set());

  const roiProbabilities = variant !== "prediction";
  const hasPreds = variant === "prediction" && predictions.length > 0;
  const forecast = variant === "forecast";
  const eveHorses: EveForecastHorse[] | null | undefined = stableHorses ?? eveOnlyHorses;
  const stableById = useMemo(
    () => new Map(stableHorses?.map((horse) => [horse.horse_id, horse])), [stableHorses],
  );
  const eveByHorse = useMemo(() => new Map(
    forecast ? eveHorses?.map((horse) => [horse.horse_id, horse]) : undefined,
  ), [forecast, eveHorses]);
  const diagnostics = variant === "prediction" && hasPreds;
  const hasOdds = entries.some((e) => (!forecast || e.entry_status === "started") && e.odds != null);
  const evAvailable = marketEv?.status === "available";
  // The primary source is chosen for the whole field so one sort never mixes times or models.
  const eveOddsPrimary = forecast && !hasOdds && eveHorses?.some((horse) => horse.win_odds != null) === true;
  const eveWinPrimary = !evAvailable && eveByHorse.size > 0;
  const defaultSort: { key: ColKey; asc: boolean } = hasOdds || eveOddsPrimary
    ? { key: "odds", asc: true }
    : variant !== "prediction" || !hasPreds
      ? { key: "horse_number", asc: true }
      : { key: "win", asc: false };
  const { key: sortKey, asc } = userSort ?? defaultSort;
  // 差(p−q) is only meaningful when the API confirms p and q share one canonical field (021 R1).
  const comparable = diagnostics && canonicalConsistent === true;
  const evByHorse = useMemo(
    () =>
      new Map<string, HorseMarketEv>(
        marketEv?.status === "available" ? marketEv.horses.map((h) => [h.horse_id, h]) : [],
      ),
    [marketEv],
  );
  // Feature 138: the chip is judged at the race's first computation and stays when the latest
  // market-ev is unavailable (再計算待ち/オッズ欠落 → 「現在値なし」) — so the 勝率×オッズ column also
  // shows whenever the attention state is available (values "—", chips kept; US1 scenario 11).
  const attentionRace = attention?.status === "available" ? attention : null;
  const attentionByHorse = useMemo(
    () =>
      new Map<string, AttentionHorse>(
        attention?.status === "available" ? attention.horses.map((h) => [h.horse_id, h]) : [],
      ),
    [attention],
  );
  const liveEvColumns = evAvailable || attentionRace !== null;
  // 2026-12-19: オッズを使わないモデル(安定予測・8 時・前日の暫定)の勝率 × オッズは回収率の見込みとして
  // 確かめていないので、勝率×オッズの列を「市場との差」(予想勝率 ÷ 市場の確率)に替える。並びは同じ。
  const oddsFree = stableHorses !== undefined || eveWinPrimary || (marketEv?.status === "available" && isStableForecast(marketEv.logic_version));
  const ratioScale = useMemo(() => {
    if (!oddsFree) return null;
    if (eveWinPrimary) return marketScale((eveHorses ?? []).map((horse) => horse.win_odds));
    return marketEv?.status === "available" ? marketScale(marketEv.horses.map((horse) => horse.odds_used)) : null;
  }, [oddsFree, eveWinPrimary, eveHorses, marketEv]);
  // オッズを使わないモデルの「勝率×オッズ」は列にせず、予想勝率の下に「市場との差」として小さく添える
  const evColumn = (liveEvColumns || eveWinPrimary) && !oddsFree;
  // 補正モデルの期待値(全頭)。予想の出走表で、値がまだ無いときも列は出す(— と、いつから出るか)
  const liveEvColumn = forecast && liveEv !== undefined;
  // 141: shown next to 勝率×オッズ whenever that column is; cells are "—" without a mixed value.
  // オッズを使わないモデルでは混合の値が無く、「勝率×オッズ」と名の付く列は出さない(2026-12-19)。
  const mixColumn = liveEvColumns && !oddsFree;
  // Evaluated at render (FR-006): not auto-refreshed; a refetch re-renders and re-evaluates it.
  const renderNow = now ?? Date.now();

  function toggleExpand(id: string) {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  const rows: Row[] = useMemo(() => {
    const byId = new Map((roiProbabilities ? [] : predictions).map((p) => [p.horse_id, p]));
    return entries.map((e) => ({
      ...e,
      pred: forecast && e.entry_status !== "started" ? undefined : byId.get(e.horse_id),
    }));
  }, [entries, predictions, forecast, roiProbabilities]);

  // Shared bar scale: max over BOTH p and q so the two columns compare visually.
  const probMax = useMemo(
    () =>
      rows.reduce(
        (m, r) => roiProbabilities
          ? Math.max(m, r.entry_status === "started" ? stableById.get(r.horse_id)?.win_probability ?? 0 : 0,
            r.entry_status === "started" && evByHorse.has(r.horse_id)
            ? roiWinProbability(evByHorse.get(r.horse_id)!.expected_return, evByHorse.get(r.horse_id)!.odds_used) ?? 0 : 0)
          : Math.max(m, r.pred?.win ?? 0, r.pred?.market_win_prob ?? 0),
        0,
      ),
    [rows, roiProbabilities, evByHorse, stableById],
  );

  const sorted = useMemo(() => {
    const dir = asc ? 1 : -1;
    // Sort on the same source and value as the visible cell.
    const sortValue = (row: Row, key: ColKey): number | string | null | undefined => {
      if (key === "odds" && eveOddsPrimary) {
        return row.entry_status === "started" ? eveByHorse.get(row.horse_id)?.win_odds : null;
      }
      if (key === "roi_win") {
        if (eveWinPrimary) {
          return row.entry_status === "started" ? eveByHorse.get(row.horse_id)?.win_probability : null;
        }
        const ev = evAvailable && row.entry_status === "started" ? evByHorse.get(row.horse_id) : null;
        return ev ? roiWinProbability(ev.expected_return, ev.odds_used) : null;
      }
      if (key === "live_ev") {
        return row.entry_status === "started" && row.horse_number != null
          ? liveEv?.byNumber.get(row.horse_number)?.ev : null;
      }
      if (key === "ev" || key === "ev_mix") {
        if (row.entry_status !== "started") return null;
        if (key === "ev" && eveWinPrimary) return eveExpectedReturn(eveByHorse.get(row.horse_id));
        if (!evAvailable) return null;
        const ev = evByHorse.get(row.horse_id);
        return (key === "ev" ? ev?.expected_return : ev?.expected_return_mix) ?? null;
      }
      return value(row, key);
    };
    return [...rows].sort((a, b) => {
      const av = sortValue(a, sortKey);
      const bv = sortValue(b, sortKey);
      if (av == null && bv == null) return 0;
      if (av == null) return 1; // nulls last regardless of direction
      if (bv == null) return -1;
      if (NUMERIC.includes(sortKey)) return ((av as number) - (bv as number)) * dir;
      return String(av).localeCompare(String(bv), "ja") * dir;
    });
  }, [rows, sortKey, asc, evAvailable, evByHorse, eveByHorse, eveOddsPrimary, eveWinPrimary, liveEv]);

  function toggle(key: ColKey) {
    if (key === sortKey) setUserSort({ key, asc: !asc });
    else setUserSort({ key, asc: !DESC_FIRST.includes(key) });
  }

  const sortMark = (key: ColKey) => (sortKey === key ? (asc ? " ▲" : " ▼") : "");
  const ariaSort = (key: ColKey) =>
    sortKey === key ? (asc ? ("ascending" as const) : ("descending" as const)) : ("none" as const);

  // 予想 keeps the モデル勝率 column even while predictions are unavailable (cells stay "—"),
  // so marks can be entered against a stable layout.
  const probColumn = roiProbabilities || hasPreds;
  const sortableColumns = [...BASE_COLUMNS];
  if (probColumn) {
    sortableColumns.push(...(roiProbabilities
      ? [{ key: "roi_win" as const, label: oddsFree ? "予想勝率" : "ROI勝率",
          title: eveWinPrimary && !stableHorses ? "前日時点で計算した暫定の1着率"
            : oddsFree ? "オッズを使わない予測モデルの勝率" : ROI_WIN_TITLE }]
      : PRED_COLUMNS));
  }
  // total columns for the expansion row colSpan
  const totalCols =
    sortableColumns.length +
    (liveEvColumn ? 1 : 0) +
    (evColumn ? 1 : 0) +
    (mixColumn ? 1 : 0) +
    (comparable ? 1 : 0) +
    (diagnostics ? 1 : 0) +
    (forecast ? 1 : 0);

  return (
    <div className="table-scroll">
      <table className={`entries-table${forecast ? " entries-table--forecast" : ""}`} aria-label={forecast ? "予想の出走表" : variant === "roi" ? "勝率×オッズの出走表" : "予測モデルの出走表"}>
        <thead>
          <tr>
            {forecast && <th className="forecast-mark-head">自分の印</th>}
            {sortableColumns.map((c) => (
              <th
                key={c.key}
                className={`sortable ${NUMERIC.includes(c.key) ? "num" : ""}`}
                aria-sort={ariaSort(c.key)}
                title={variant !== "prediction" && c.key === "odds"
                  ? (eveOddsPrimary ? stableHorses ? "市場との差に使ったJRA公式の単勝オッズ" : "前日予測に使ったJRA公式の単勝オッズ"
                    : "現在保存されている単勝オッズと人気。「勝率×オッズ」に使用したオッズとは異なる場合があります。")
                  : c.title}
                onClick={() => toggle(c.key)}
              >
                <button type="button" className="table-sort-button">
                  {c.label}{sortMark(c.key)}
                </button>
                {c.key === "roi_win" && oddsFree && (
                  <span className="cell-sub head-sub" data-testid="odds-free-head">当日のオッズを使わない予想</span>
                )}
              </th>
            ))}
            {liveEvColumn && (
              <th
                className="sortable num live-ev-head"
                title={liveEv ? `${LIVE_EV_TITLE}(${liveEv.label}・${liveEv.odds})` : `${LIVE_EV_TITLE}。${LIVE_EV_PENDING}`}
                aria-sort={ariaSort("live_ev")}
                onClick={() => toggle("live_ev")}
              >
                <button type="button" className="table-sort-button">
                  期待値{sortMark("live_ev")}
                </button>
                <span className="cell-sub live-ev-stage" data-testid="live-ev-stage">
                  {liveEv ? `${liveEv.label}・${liveEv.odds}` : "前日 23:30 ごろから"}
                </span>
              </th>
            )}
            {/* 137: right after モデル勝率 (or after 単勝 without predictions); sortable (2026-10-31) */}
            {evColumn && (
              <th
                className="sortable num ev-head"
                title={EV_HEADER_TITLE}
                aria-sort={ariaSort("ev")}
                onClick={() => toggle("ev")}
              >
                勝率×オッズ{sortMark("ev")}
              </th>
            )}
            {mixColumn && (
              <th
                className="sortable num ev-mix-head"
                title={MIX_HEADER_TITLE}
                aria-sort={ariaSort("ev_mix")}
                onClick={() => toggle("ev_mix")}
              >
                勝率×オッズ
                <br />
                (市場混合){sortMark("ev_mix")}
              </th>
            )}
            {comparable && (
              <th
                className="num"
                title="モデル勝率 − 市場評価(pt)。正=モデルの方が高い。意見の相違であり推奨ではありません"
              >
                市場との差
              </th>
            )}
            {diagnostics && <th className="expand-head">寄与</th>}
          </tr>
        </thead>
        <tbody>
          {sorted.map((r, i) => {
            const cancelled = r.entry_status !== "started";
            const eve = cancelled ? undefined : eveByHorse.get(r.horse_id);
            const isOpen = expanded.has(r.horse_id);
            const q = r.pred?.market_win_prob;
            const div = r.pred?.divergence ?? null;
            // 137: a cancelled horse (or one without a stored row) shows "—", never a value.
            const ev = evAvailable && !cancelled ? evByHorse.get(r.horse_id) : undefined;
            const displayedReturn = eveWinPrimary ? eveExpectedReturn(eve) : ev?.expected_return;
            const roiWin = ev ? roiWinProbability(ev.expected_return, ev.odds_used) : null;
            const mixWin = ev ? roiWinProbability(ev.expected_return_mix, ev.odds_used) : null;
            const stableHorse = cancelled ? undefined : stableById.get(r.horse_id);
            const p = roiProbabilities ? stableHorse?.win_probability ?? roiWin : r.pred?.win;
            const diff = comparable && p != null && q != null ? p - q : null;
            const independentAvailable = marketEv?.status === "available"
              && (marketEv.independent_heads?.status === "available" || marketEv.independent_heads?.status === "partial");
            const top2 = ev?.top2_prob;
            const top3 = ev?.top3_prob;
            const headsValid = independentAvailable && !ev?.heads_reason && roiWin != null
              && top2 != null && top3 != null && Number.isFinite(top2) && Number.isFinite(top3)
              && roiWin <= top2 && top2 <= top3 && top3 <= 1;
            const headsReason = marketEv?.status === "available"
              ? ev?.heads_reason ?? marketEv.independent_heads?.reason : undefined;
            const nativeHeads = independentAvailable && marketEv?.status === "available"
              && marketEv.source?.status !== "legacy_historical"
              && isNative180Version(marketEv.model_version)
              ? native180PlaceHeads(roiWin, top2, top3, headsReason)
              : null;
            // 210: shown by the user's choice although its quality gate failed, and says so.
            const top3Title = stableHorse ? STABLE_PLACE_TITLE : undefined;
            const top2Title = stableHorse ? STABLE_PLACE_TITLE : nativeHeads && headsReason === TOP2_USER_AUTHORIZED
              ? TOP2_USER_AUTHORIZED_TITLE : undefined;
            const displayTop2 = stableHorse ? stableHorse.top2_probability : nativeHeads ? nativeHeads.top2 : headsValid ? top2 : null;
            const displayTop3 = stableHorse ? stableHorse.top3_probability : nativeHeads ? nativeHeads.top3 : headsValid ? top3 : null;
            // 138: chip from the API (S1–S4; S5-only horses have none). A cancelled horse gets no
            // chip (its pick is voided by the next computation); the breakdown stays reachable but
            // shows only the scratched fact and the judgment-time rules (no chip title / badges /
            // progress — AttentionPanel `cancelled`).
            const attn = attentionByHorse.get(r.horse_id);
            const showChip = attentionRace !== null && attn?.chip_rule != null && !cancelled;
            const level =
              showChip && attn && attentionRace ? chipLevel(attn, attentionRace, renderNow) : null;
            // The 137 outline + left bar: emphasis level 3 only (unreachable with the frozen values).
            const evOver = level === 3;
            const attnDetail = attentionRace !== null && attn != null && hasAttentionDetail(attn);
            return (
              <Fragment key={r.horse_id}>
                <tr
                  className={`entry-row${i % 2 ? " row--alt" : ""}${
                    cancelled ? " entry--cancelled" : ""
                  }${evOver ? " entry--ev-over" : ""}`}
                >
                  {forecast && (
                    <td className="forecast-mark-cell">
                      <select
                        aria-label={`${r.horse_number ?? ""}番 ${r.horse_name ?? r.horse_id}の自分の印`}
                        value={marks?.[r.horse_id] ?? ""}
                        disabled={cancelled || !onMarkChange}
                        className={marks?.[r.horse_id] ? "forecast-mark-select forecast-mark-select--chosen" : "forecast-mark-select"}
                        onChange={(event) => {
                          const mark = event.target.value;
                          if (isForecastMark(mark)) onMarkChange?.(r.horse_id, mark);
                        }}
                      >
                        {FORECAST_MARKS.map((mark) => (
                          <option key={mark.value} value={mark.value}>{mark.label}</option>
                        ))}
                      </select>
                    </td>
                  )}
                  <td>
                    <span className="umaban-cell">
                      <span className={`waku waku-${r.frame ?? 0}`}>{r.frame ?? PLACEHOLDER}</span>
                      <span className="umaban-no">{r.horse_number ?? PLACEHOLDER}</span>
                    </span>
                  </td>
                  <td>
                    <span className="cell-main">
                      {isLinkable(r.horse_id) ? (
                        <Link to={`/horses/${r.horse_id}`}>{r.horse_name ?? r.horse_id}</Link>
                      ) : (
                        (r.horse_name ?? PLACEHOLDER)
                      )}
                      {cancelled && (
                        <span className="badge badge--cancelled">{r.entry_status}</span>
                      )}
                    </span>
                    <span className="cell-sub">
                      {(r.sex ?? "") + (r.age != null ? r.age : "")}
                      {hasPreds && r.pred?.prior_starts_band && (
                        <>
                          {" "}
                          <DataBackingBadge band={r.pred.prior_starts_band} />
                        </>
                      )}
                    </span>
                  </td>
                  <td>
                    <span className="cell-main">
                      {isLinkable(r.jockey_id) ? (
                        <Link to={`/jockeys/${r.jockey_id}`}>{r.jockey_name ?? r.jockey_id}</Link>
                      ) : (
                        (r.jockey_name ?? PLACEHOLDER)
                      )}
                    </span>
                    <span className="cell-sub">
                      {r.jockey_weight != null ? `${formatNum(r.jockey_weight, 1)}kg` : ""}
                    </span>
                  </td>
                  <td className="num">
                    <span className="cell-main">{r.weight != null ? r.weight : PLACEHOLDER}</span>
                    <span className="cell-sub">
                      {r.weight_diff != null
                        ? `(${r.weight_diff > 0 ? "+" : ""}${r.weight_diff})`
                        : ""}
                    </span>
                  </td>
                  <td className={`num${diagnostics ? " prob-cell" : ""}`}>
                    <span
                      className={
                        "cell-main" +
                        (!eveOddsPrimary && r.popularity != null && r.popularity <= 3 ? " odds-low" : "")
                      }
                    >
                      {formatNum(eveOddsPrimary ? eve?.win_odds : r.odds, 1)}
                    </span>
                    <span className="cell-sub">
                      {!eveOddsPrimary && r.popularity != null ? `${r.popularity}人気` : ""}
                    </span>
                    {/* q = this odds column converted to a win share — same column, labelled
                        sub-line (pseudo disclosure in the header tooltip + table note) */}
                    {diagnostics && q != null && (
                      <span className="cell-sub">市場評価 {formatPct(q)}</span>
                    )}
                    {diagnostics && <ProbBar value={q} max={probMax} variant="q" />}
                  </td>
                  {probColumn && (
                    <td className="num prob-cell">
                      <span className="prob-text">{eveWinPrimary && eve
                        ? <PseudoValue kind="roi_win_prob">{formatPct(eve.win_probability)}</PseudoValue>
                        : roiProbabilities && p != null
                          ? <PseudoValue kind="roi_win_prob">{formatPct(p)}</PseudoValue>
                          : formatPct(p)}</span>
                      {roiProbabilities && displayTop2 != null && (
                        <span className="cell-sub">2着以内 <PseudoValue kind="independent_top2_prob" title={top2Title}>{formatPct(displayTop2)}</PseudoValue></span>
                      )}
                      {roiProbabilities && displayTop3 != null && (
                        <span className="cell-sub">3着以内 <PseudoValue kind="independent_top3_prob" title={top3Title}>{formatPct(displayTop3)}</PseudoValue></span>
                      )}
                      {roiProbabilities && ev && displayTop2 == null && displayTop3 == null && (
                        <span className="cell-sub" title="独立した着内予測は未計算、または整合性を確認できないため表示保留です">着内率 —</span>
                      )}
                      {!roiProbabilities && r.pred?.top2 != null && (
                        <span className="cell-sub">連対 {formatPct(r.pred?.top2, 0)}</span>
                      )}
                      {!roiProbabilities && r.pred?.top3 != null && (
                        <span className="cell-sub">複勝 {formatPct(r.pred?.top3, 0)}</span>
                      )}
                      {oddsFree && marketRatio(displayedReturn, ratioScale) != null && (
                        <span className="cell-sub market-ratio-sub" data-testid="market-ratio" title={MARKET_RATIO_TITLE}>
                          {MARKET_RATIO_LABEL} <PseudoValue kind="market_ratio">{formatRatio(marketRatio(displayedReturn, ratioScale))}</PseudoValue>
                        </span>
                      )}
                      <ProbBar value={p} max={probMax} variant="p" />
                    </td>
                  )}
                  {liveEvColumn && (() => {
                    const h = !cancelled && r.horse_number != null ? liveEv?.byNumber.get(r.horse_number) : undefined;
                    return (
                      <td className="num live-ev-cell" data-testid="live-ev-cell">
                        {h ? (
                          <>
                            <span className="cell-main">{formatEv(h.ev)}</span>
                            <span className="cell-sub">{CORRECTED_WIN_LABEL} {formatPct(h.p)}</span>
                            {h.ev >= 1 && <span className="cell-sub live-ev-mark">1.0 以上</span>}
                          </>
                        ) : PLACEHOLDER}
                      </td>
                    );
                  })()}
                  {evColumn && (
                    <td className="num ev-cell">
                      {displayedReturn != null ? (
                        <span className="cell-main">
                          <PseudoValue kind="expected_return">
                            {formatPct(displayedReturn, 1)}
                          </PseudoValue>
                        </span>
                      ) : (
                        PLACEHOLDER
                      )}
                      {!roiProbabilities && roiWin != null && (
                        <span className="cell-sub ev-win" title={ROI_WIN_TITLE}>
                          推定勝率 <PseudoValue kind="roi_win_prob">{formatPct(roiWin)}</PseudoValue>
                        </span>
                      )}
                      {showChip && attn && level != null && (
                        <AttentionChip horse={attn} level={level} />
                      )}
                      {attnDetail && (
                        <button
                          type="button"
                          className="expand-btn attn-toggle"
                          aria-expanded={isOpen}
                          aria-label="注目条件の内訳"
                          title="注目条件の内訳を表示"
                          onClick={() => toggleExpand(r.horse_id)}
                        >
                          {isOpen ? "▾" : "▸"}
                        </button>
                      )}
                    </td>
                  )}
                  {mixColumn && (
                    <td className="num ev-mix-cell" data-testid="ev-mix-cell">
                      {ev?.expected_return_mix != null ? (
                        <>
                          <span className="cell-main">
                            <PseudoValue kind="expected_return_mix">
                              {formatPct(ev.expected_return_mix, 1)}
                            </PseudoValue>
                          </span>
                          {mixWin != null && (
                            <span className="cell-sub ev-win-mix" title={MIX_WIN_TITLE}>
                              推定勝率 <PseudoValue kind="roi_win_prob_mix">{formatPct(mixWin)}</PseudoValue>
                            </span>
                          )}
                          {ev.exceeds_mix_threshold && (
                            <span className="cell-sub mix-mark" title={MIX_MARK_TITLE}>
                              {MIX_MARK_TEXT}
                            </span>
                          )}
                        </>
                      ) : (
                        PLACEHOLDER
                      )}
                    </td>
                  )}
                  {comparable && (
                    <td
                      className={`num diff-cell${div ? ` diff--${div}` : ""}`}
                      title={
                        div
                          ? `${DIVERGENCE_LONG[div]}。${DIVERGENCE_TOOLTIP}${
                              oddsAsOf ? `（市場評価の基準時点: ${oddsAsOf}）` : ""
                            }`
                          : undefined
                      }
                    >
                      {diff == null
                        ? PLACEHOLDER
                        : `${diff >= 0 ? "+" : ""}${(diff * 100).toFixed(1)}pt`}
                    </td>
                  )}
                  {diagnostics && (
                    <td className="expand-cell">
                      <button
                        type="button"
                        className="expand-btn"
                        aria-expanded={isOpen}
                        aria-label="スコア寄与"
                        title="スコア寄与（モデルの判断要因）を表示"
                        onClick={() => toggleExpand(r.horse_id)}
                      >
                        {isOpen ? "▾" : "▸"}
                      </button>
                    </td>
                  )}
                </tr>
                {isOpen && (
                  <tr className="explanation-row">
                    <td colSpan={totalCols}>
                      {diagnostics && <ExplanationPanel explanation={r.pred?.explanation} />}
                      {attnDetail && attn && attentionRace && (
                        <AttentionPanel
                          horse={attn}
                          race={attentionRace}
                          now={renderNow}
                          cancelled={cancelled}
                        />
                      )}
                    </td>
                  </tr>
                )}
              </Fragment>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
