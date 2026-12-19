import { useQuery } from "@tanstack/react-query";

import { parseApiError, type ErrorInfo } from "./client";

/**
 * 合格した単勝の型の参考表示(限定運用 limited-v1・specs/207)。読み取りだけ。
 * 型は api/src/horseracing_api/limited.py と同じ。結線(openapi と schema の再生成)は非開催日に行い、
 * そのとき型付きクライアントへ寄せる。
 */
export type LimitedCandidate = {
  horse_number: number;
  odds: number;
  p: number;
  ev: number;
  /** 同じ期待値の帯の、過去の単勝の回収率(222・API が凍結した表から引く) */
  past_roi: number;
  past_roi_since_2019: number;
  /** オッズ 30 倍以上(1 レースごとの振れが特に大きい) */
  volatile: boolean;
};
export type LimitedDecision = {
  race_id: string;
  post_at: string;
  decided_at: string;
  tyb_acquired_at: string;
  field: number;
  candidates: LimitedCandidate[];
  /** 候補ではないが、過去の回収率が 90% 以上の帯に入る馬(期待値 0.9 以上) */
  near: LimitedCandidate[];
  /** 複勝の期待値 1.2 以上の馬(222 §11・判断のときの値)。使えないときは空で、理由が入る */
  place?: PlaceHorse[];
  place_reason?: PlaceReason | null;
};
/** 複勝の期待値 1.2 以上の馬(specs/222 §11)。値と帯は API が持つ */
export type PlaceHorse = {
  horse_number: number;
  /** 判断のときの複勝オッズ(払戻の下限) */
  place_odds_low: number;
  /** 3 着内(7 頭以下は 2 着内)に入る確率 */
  place_p: number;
  ev: number;
  past_roi: number;
  past_roi_lower95: number;
  past_roi_since_2019: number;
};
export type PlaceReason = "tyb_unavailable" | "tyb_mismatch" | "place_odds_missing";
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

export type LimitedHorse = LimitedCandidate & {
  /** 過去の回収率が 90% 以上の帯か */
  reference: boolean;
};
export type LiveRoiBand = {
  lower: number;
  upper: number | null;
  bets: number;
  hit_rate: number;
  roi: number;
  roi_lower95: number;
  roi_since_2019: number;
  roi_at_final_odds: number;
  reference: boolean;
};
export type CurrentReason = "after_post" | "field_changed" | "odds_missing" | "no_newer_odds";
export type LimitedRaceResponse = {
  status: "available" | "unavailable";
  reason: LimitedReason | "not_decided" | "auto_fetch_failed" | "awaiting_decision" | "acquisition_failed" | null;
  detail: string[];
  version: string;
  race_id: string;
  heartbeat: string | null;
  notes: string[];
  bands: LiveRoiBand[];
  post_at: string | null;
  decided_at: string | null;
  odds_at: string | null;
  decision_source?: "manual_refresh" | null;
  /** 判断に使ったオッズでの値(全頭) */
  horses: LimitedHorse[];
  current_at: string | null;
  /** 今のオッズで計算し直した値。使えないときは空で、理由が入る */
  current: LimitedHorse[];
  current_reason: CurrentReason | null;
  /** 複勝の期待値 1.2 以上の馬(判断のときの値だけ・今のオッズでは計算し直さない) */
  place?: PlaceHorse[];
  place_reason?: PlaceReason | null;
  place_notes?: string[];
  place_bands?: LiveRoiBand[];
};

/**
 * 1 レースの全頭の期待値と、その帯の過去の回収率(specs/222)。
 * variant="t30" は発走 30 分前の JRA 公式の馬体重とオッズで決めた版(specs/226)。形は同じ。
 */
export function useLimitedRace(raceId: string, enabled: boolean, variant: "tyb" | "t30" = "tyb") {
  return useQuery<LimitedRaceResponse, ErrorInfo>({
    queryKey: ["limited-race", raceId, variant],
    enabled,
    queryFn: async () => {
      const tail = variant === "t30" ? "/t30" : "";
      const res = await fetch(`${window.location.origin}/api/v1/limited/races/${encodeURIComponent(raceId)}${tail}`);
      const body: unknown = await res.json().catch(() => null);
      if (!res.ok) throw parseApiError(res.status, body);
      return body as LimitedRaceResponse;
    },
    refetchInterval: 60_000,
  });
}

/** 227 v2: いつ開いても、そのときある最新の補正 × 最新の単勝オッズで出す期待値(/limited/races/{id}/live)。 */
export type LiveEvStage = "tyb" | "t30" | "t60" | "prev";

export type LiveEvHorse = {
  horse_number: number;
  odds: number;
  p: number;
  ev: number;
  volatile: boolean;
};

export type LiveEvResponse = {
  status: "available" | "unavailable";
  reason: "not_decided" | "field_changed" | "invalid_race" | null;
  version: string;
  race_id: string;
  /** 使った補正の段(情報の多い順に 直前 > 30 分前 > 60 分前 > 前日) */
  stage: LiveEvStage | null;
  stage_decided_at: string | null;
  /** current = DB の今の単勝オッズ・decision = その判断のときのオッズ・kijun = JRDB の基準オッズ(前日の予想オッズ) */
  odds_source: "current" | "decision" | "kijun" | null;
  odds_at: string | null;
  post_at: string | null;
  horses: LiveEvHorse[];
  /** 補正を作ったときにはいて、今は出走しない馬(外して計算し直した) */
  excluded: number[];
  skipped: { stage: LiveEvStage; reason: string }[];
  notes: string[];
  bands: LiveRoiBand[];
};

export function useLiveEvRace(raceId: string, enabled: boolean) {
  return useQuery<LiveEvResponse, ErrorInfo>({
    queryKey: ["live-ev", raceId],
    enabled,
    queryFn: async () => {
      const res = await fetch(`${window.location.origin}/api/v1/limited/races/${encodeURIComponent(raceId)}/live`);
      const body: unknown = await res.json().catch(() => null);
      if (!res.ok) throw parseApiError(res.status, body);
      return body as LiveEvResponse;
    },
    refetchInterval: 60_000,
  });
}
