import type { EveForecastHorse } from "../api/types";

const JST_OFFSET = 9 * 60 * 60 * 1000;
const DAY = 24 * 60 * 60 * 1000;

export function raceRelativeDate(raceDate: string | null, now: number) {
  const jst = now + JST_OFFSET;
  if (raceDate === new Date(jst + DAY).toISOString().slice(0, 10)) return "eve";
  if (raceDate === new Date(jst).toISOString().slice(0, 10)) return "race_day";
  return null;
}

export function millisecondsUntilNextJstDay(now: number): number {
  return DAY - ((now + JST_OFFSET) % DAY);
}

const EVE_REASONS: Record<string, string> = {
  SOURCE_SCHEDULED_HISTORY_MISSING: "直前の開催結果を予測用履歴に登録する必要があります。",
  NATIVE_ENTRY_RECEIPT_NOT_REGISTERED: "JRDBの出馬表はまだ登録されていません。",
  NATIVE_RACE_DATE_UNAVAILABLE: "JRDBの出馬表で開催日を確認できませんでした。",
  EVE_PRIOR_RACES_IN_PROGRESS: "直前の開催が終了し、全レースの結果を確認できると計算できます。",
  EVE_PRIOR_RESULTS_UNAVAILABLE: "直前の開催のJRA公式結果を確認できていません。",
  EVE_OBSTACLE_UNSUPPORTED: "前日予測は平地レースが対象です。",
  EVE_JRDB_REFERENCE_UNAVAILABLE: "JRA前日オッズと、全頭分のJRDB基準オッズを確認できませんでした。",
  OFFICIAL_EVE_PRICE_INCOMPLETE: "JRA前日オッズが全頭分そろっていません。",
  EVE_DATE_REQUIRED: "前日予測は開催日の前日に計算できます。",
  eve_date_required: "前日予測は開催日の前日に計算できます。",
  EVE_SERVICE_TIMEOUT: "前日予測の計算時間を超過しました。",
  invalid_snapshot: "保存済みの前日予測を確認できませんでした。",
};

export function eveReasonText(reason: string | null | undefined, fallback: string): string {
  if (!reason || reason === "not_saved") return fallback;
  return EVE_REASONS[reason] ?? `${fallback}（${reason}）`;
}

export function eveExpectedReturn(horse?: EveForecastHorse): number | null {
  if (horse?.win_odds == null) return null;
  const result = horse.win_probability * horse.win_odds;
  return Number.isFinite(result) ? result : null;
}
