import { useQuery } from "@tanstack/react-query";

import { parseApiError, type ErrorInfo } from "./client";

/**
 * 前日の参考の買い(timed-v1・specs/211)。読み取りだけ。
 * 型は api/src/horseracing_api/timed.py と同じ。結線(openapi と schema の再生成)は非開催日に行い、
 * そのとき型付きクライアントへ寄せる。
 */
export type TimedSettlement = { refund: boolean; returned: number };
export type TimedPick = {
  horse_number: number;
  O: number;
  p: number;
  r: number;
  ev: number;
  settlement?: TimedSettlement | null;
};
export type TimedRace = {
  race_id: string;
  status: "OK" | "UNAVAILABLE";
  reasons: string[];
  post_at: string | null;
  field: number | null;
  /** 1 頭の規則のときだけ(picks の先頭と同じ) */
  pick: TimedPick | null;
  settlement: TimedSettlement | null;
  /** 選んだ馬(馬番の順)。複数頭の規則では馬ごとに精算が付く */
  picks?: TimedPick[];
};
/** その年の規則(第 6 回の 36 候補のどれか)。null は買わない年 */
export type TimedRule = { thr: number; cap: number | null; payout_adjust: boolean; per_race: "top1" | "all" };
export type TimedDay = {
  status: "PUBLISHED" | "UNAVAILABLE" | "NOT_DECIDED" | "NO_BET_YEAR";
  cutoff: string | null;
  decided_at: string | null;
  published_at: string | null;
  valid_until: string | null;
  after_post: boolean;
  reasons: string[];
};
export type TimedRecord = {
  since: string;
  bets: number;
  hits: number;
  stake: number;
  pnl: number;
  pending: number;
  refunds: number;
  roi: number | null;
};
export type TimedHistory = {
  period: string;
  bets: number;
  hits: number;
  roi: number;
  lower: number;
  loss_per_100: number;
  controls_roi: Record<string, number>;
  by_year: { year: number; bets: number; hits: number; roi: number }[];
  replay_races: number;
  replay_changed: number;
};
export type TimedReason =
  | "not_generated"
  | "invalid_file"
  | "stale"
  | "integrity_failed"
  | "no_model_for_year"
  | "job_error"
  | "lock_changed";
export type TimedDecisionsResponse = {
  status: "available" | "unavailable";
  reason: TimedReason | null;
  detail?: string[];
  version: string;
  time_point: "prev";
  date: string;
  predict_year?: number | null;
  rule?: TimedRule | null;
  heartbeat: string | null;
  notes: string[];
  history: TimedHistory | null;
  day: TimedDay | null;
  races: TimedRace[];
  record: TimedRecord | null;
};

/** 選んだ馬。picks の無い応答(パッチ前の API)は pick の 1 頭として読む。 */
export function racePicks(r: TimedRace): TimedPick[] {
  if (r.picks) return r.picks;
  return r.pick ? [{ ...r.pick, settlement: r.settlement }] : [];
}

export const STALE_AFTER_MS = 15 * 60_000;
const FETCH_TIMEOUT_MS = 15_000;
const jstDate = (t: number) => new Date(t + 9 * 3600_000).toISOString().slice(0, 10);

/** 当日・翌日の表示なのに監視(5 分ごと)が 15 分止まっている(画面を開いたままでも、ここで止める)。 */
export function isStale(d: TimedDecisionsResponse, now: number = Date.now()): boolean {
  if (d.date < jstDate(now)) return false;
  if (!d.heartbeat) return true;
  const hb = Date.parse(d.heartbeat);
  return !Number.isFinite(hb) || now - hb > STALE_AFTER_MS;
}

export function useTimedDecisions(date?: string) {
  return useQuery<TimedDecisionsResponse, ErrorInfo>({
    queryKey: ["timed-decisions", date ?? "default"],
    queryFn: async () => {
      const qs = date ? `?date=${encodeURIComponent(date)}` : "";
      let timer: ReturnType<typeof setTimeout> | undefined;
      const timeout = new Promise<never>((_, reject) => {
        timer = setTimeout(
          () => reject({ status: 0, code: "timeout", detail: "15 秒で応答がありませんでした" } satisfies ErrorInfo),
          FETCH_TIMEOUT_MS,
        );
      });
      const res = await Promise.race([fetch(`${window.location.origin}/api/v1/timed/decisions${qs}`), timeout]).finally(
        () => clearTimeout(timer),
      );
      const body: unknown = await res.json().catch(() => null);
      if (!res.ok) throw parseApiError(res.status, body);
      return body as TimedDecisionsResponse;
    },
    refetchInterval: 60_000,
  });
}
