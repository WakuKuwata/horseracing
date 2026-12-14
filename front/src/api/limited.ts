import { useQuery } from "@tanstack/react-query";

import { parseApiError, type ErrorInfo } from "./client";

/**
 * 合格した単勝の型の参考表示(限定運用 limited-v1・specs/207)。読み取りだけ。
 * 型は api/src/horseracing_api/limited.py と同じ。結線(openapi と schema の再生成)は非開催日に行い、
 * そのとき型付きクライアントへ寄せる。
 */
export type LimitedCandidate = { horse_number: number; odds: number; p: number; ev: number };
export type LimitedDecision = {
  race_id: string;
  post_at: string;
  decided_at: string;
  tyb_acquired_at: string;
  field: number;
  candidates: LimitedCandidate[];
};
export type LimitedRecord = {
  since: string;
  bets: number;
  hits: number;
  stake: number;
  pnl: number;
  pending: number;
  roi: number | null;
};
export type LimitedReason =
  | "not_generated"
  | "invalid_file"
  | "stale"
  | "integrity_failed"
  | "input_incomplete"
  | "no_model_for_year"
  | "job_error";
export type LimitedDecisionsResponse = {
  status: "available" | "unavailable";
  reason: LimitedReason | null;
  /** 停止の内訳(年・欠けの件数など)。停止中だけ入る */
  detail?: string[];
  version: string;
  date: string;
  heartbeat: string | null;
  notes: string[];
  decisions: LimitedDecision[];
  record: LimitedRecord | null;
};

export function useLimitedDecisions(date?: string) {
  return useQuery<LimitedDecisionsResponse, ErrorInfo>({
    queryKey: ["limited-decisions", date ?? "today"],
    queryFn: async () => {
      const qs = date ? `?date=${encodeURIComponent(date)}` : "";
      const res = await fetch(`${window.location.origin}/api/v1/limited/decisions${qs}`);
      const body: unknown = await res.json().catch(() => null);
      if (!res.ok) throw parseApiError(res.status, body);
      return body as LimitedDecisionsResponse;
    },
    refetchInterval: 60_000,
  });
}
