import { useLiveEvRace, type LiveEvHorse, type LiveEvResponse, type LiveEvStage, type LiveRoiBand } from "../api/limited";
import { formatPostTime } from "./format";
import { marketScale } from "./marketRatio";

/**
 * 出走表の「期待値」の列に出す値(2026-12-19 利用者の定義・specs/227 v2)。
 *
 * 期待値 = 補正モデルの勝率(市場の確率 × exp(補正))× 単勝オッズ。値 x の馬が過去におよそ x 回収した
 * ことを帯ごとに確かめた値だけを「期待値」と呼ぶ。
 * 時点に縛らず、開いたときにある最新の補正(前日 → 発走 60 分前 → 30 分前 → 直前)と最新のオッズで API が計算する。
 * ここは並べるだけ。
 */
export type LiveEv = {
  stage: LiveEvStage;
  /** 「前日の補正」など */
  label: string;
  /** 値に使ったオッズ(「13:02 のオッズ」「前日の予想オッズ」) */
  odds: string;
  byNumber: Map<number, LiveEvHorse>;
  bands: LiveRoiBand[];
};

export const LIVE_EV_LABEL: Record<LiveEvStage, string> = {
  prev: "前日の補正",
  t60: "60 分前の補正",
  t30: "30 分前の補正",
  tyb: "直前の補正",
};

export const LIVE_EV_TITLE =
  "市場の確率を JRDB の情報で補正した勝率 × 単勝オッズ。補正もオッズも、そのときある最新のものを使います。利益を保証するものではありません";

/** 期待値の計算に使う勝率の呼び名。出走表の「予想勝率」(当日のオッズを使わないモデル)と取り違えないように分ける。 */
export const CORRECTED_WIN_LABEL = "補正後の勝率";

export const TWO_RATES_NOTE =
  "期待値は「補正後の勝率」× 単勝オッズです。補正後の勝率は、単勝オッズから出した市場の確率を JRDB の情報で直したものです。" +
  "出走表の「予想勝率」は当日のオッズを使わない別の予想なので、同じ馬でも違う値になります。期待値の計算には使っていません。";

/** 馬番 → 市場の確率(単勝オッズの逆数を、渡した全頭で合計 1 にしたもの)。1 頭でもオッズが使えなければ空。 */
export function marketShares(horses: ReadonlyArray<{ horse_number: number; odds: number }>): Map<number, number> {
  const scale = marketScale(horses.map((h) => h.odds));
  return new Map(scale === null ? [] : horses.map((h) => [h.horse_number, 1 / h.odds / scale]));
}

/** 単勝の候補として並べる期待値の下限(2026-12-22 利用者の決定・docs/roi-loop-20261211/buy-lines-20261222.md)。
 *  API の reference(過去の回収率が 90% 以上の帯 = 0.9 以上)とは別の線。 */
export const BUY_LINE = 1.0;

/** 期待値の列がまだ空のときの説明 */
export const LIVE_EV_PENDING = "期待値は前日 23:30 ごろから出ます";

function oddsText(data: LiveEvResponse): string {
  if (data.odds_source === "kijun") return "前日の予想オッズ";
  return `${formatPostTime(data.odds_at)} のオッズ`;
}

/** 使えない応答・空の応答は null。 */
export function pickLiveEv(data: LiveEvResponse | undefined): LiveEv | null {
  if (data?.status !== "available" || !data.stage || data.horses.length === 0) return null;
  return {
    stage: data.stage,
    label: LIVE_EV_LABEL[data.stage],
    odds: oddsText(data),
    byNumber: new Map(data.horses.map((h) => [h.horse_number, h])),
    bands: data.bands,
  };
}

/** そのレースの今の期待値。まだ無ければ null。 */
export function useLiveEv(raceId: string, raceDate: string | null | undefined, enabled: boolean): LiveEv | null {
  const q = useLiveEvRace(raceId, enabled && !!raceDate);
  if (!raceDate) return null;
  // 再取得に失敗したら、前に読めた値は使わない(古い値を出し続けない)
  return pickLiveEv(q.error ? undefined : q.data);
}
