import { useLimitedRace, type LimitedHorse, type LimitedRaceResponse, type LiveRoiBand } from "../api/limited";
import { formatPostTime } from "./format";
import { isStale } from "./limitedReason";

/**
 * 出走表の「期待値」の列に出す値(2026-12-19 利用者の定義)。
 *
 * 期待値 = 補正モデルの勝率(市場の確率 × exp(補正))× その時点のオッズ。値 x の馬が過去におよそ x 回収した
 * ことを帯ごとに確かめた値だけを「期待値」と呼ぶ(docs/roi-loop-20261211/live-roi-table-20261216.md・
 * live-roi-early-odds-20261219.md)。時点が新しいものを優先する: 直前(JRDB の直前情報)> 発走 30 分前。
 * 値と帯の判定は API が持ち、ここは選んで並べるだけ。
 */
export type LiveEvStage = "tyb" | "t30";

export type LiveEv = {
  stage: LiveEvStage;
  /** 「発走 30 分前」「直前」 */
  label: string;
  /** 値に使ったオッズの時刻(HH:MM) */
  at: string;
  byNumber: Map<number, LimitedHorse>;
  bands: LiveRoiBand[];
};

export const LIVE_EV_LABEL: Record<LiveEvStage, string> = { t30: "発走 30 分前", tyb: "直前" };

export const LIVE_EV_TITLE =
  "市場の確率に情報を足して補正した勝率 × その時点の単勝オッズ。過去の同じ帯の単勝の回収率と一緒に読む値で、利益を保証するものではありません";

/** 期待値の列がまだ空のときの説明 */
export const LIVE_EV_PENDING = "期待値は発走 30 分前から出ます";

function pick(stage: LiveEvStage, data: LimitedRaceResponse | undefined, raceDate: string, now?: Date): LiveEv | null {
  if (data?.status !== "available" || isStale(raceDate, data.heartbeat, now)) return null;
  const useCurrent = data.current.length > 0;
  const horses = useCurrent ? data.current : data.horses;
  if (horses.length === 0) return null;
  return {
    stage,
    label: LIVE_EV_LABEL[stage],
    at: formatPostTime(useCurrent ? data.current_at : data.odds_at),
    byNumber: new Map(horses.map((h) => [h.horse_number, h])),
    bands: data.bands,
  };
}

/** 直前 > 30 分前の順で、そのレースのいちばん新しい期待値。どちらも無ければ null。 */
export function useLiveEv(raceId: string, raceDate: string | null | undefined, enabled: boolean): LiveEv | null {
  const tyb = useLimitedRace(raceId, enabled && !!raceDate);
  const t30 = useLimitedRace(raceId, enabled && !!raceDate, "t30");
  if (!raceDate) return null;
  // 再取得に失敗したら、前に読めた値は使わない(古い値を出し続けない)
  return pickLiveEv(tyb.error ? undefined : tyb.data, t30.error ? undefined : t30.data, raceDate);
}

/** 直前 > 30 分前。止まっている版・空の版は飛ばす。 */
export function pickLiveEv(
  tyb: LimitedRaceResponse | undefined, t30: LimitedRaceResponse | undefined, raceDate: string, now?: Date,
): LiveEv | null {
  return pick("tyb", tyb, raceDate, now) ?? pick("t30", t30, raceDate, now);
}

/** 過去の回収率(整数 %)。 */
export function wholePct(v: number): string {
  return `${Math.round(v * 100)}%`;
}
