import { useQuery } from "@tanstack/react-query";

import { api, parseApiError, type ErrorInfo } from "./client";
import type {
  AttentionDayResponse,
  AttentionResponse,
  AttentionRulesResponse,
  CalibrationResponse,
  HorseHistoryPage,
  HorseProfile,
  ImportanceResponse,
  JockeyHistoryPage,
  JockeyProfile,
  MarketEvDayResponse,
  MarketEvProspectiveResponse,
  MarketEvResponse,
  MorningForecastResponse,
  OddsResponse,
  PredictionResponse,
  PurchaseComparisonResponse,
  PurchaseRecordsResponse,
  RaceChaosResponse,
  RaceDetail,
  RacePage,
  RacePurchaseCandidates,
  RecommendationResponse,
  WinRankDay,
} from "./types";

// openapi-fetch returns { data, error, response }. We normalize the error branch into ErrorInfo
// and throw it so react-query's `error` is always typed as ErrorInfo (never `unknown`).
function unwrap<T>(result: { data?: T; error?: unknown; response: Response }): T {
  if (result.error !== undefined || !result.response.ok) {
    throw parseApiError(result.response.status, result.error);
  }
  return result.data as T;
}

export function useRaces(
  params: {
    page?: number;
    page_size?: number;
    date?: string;
    venue?: string;
  },
  options?: { enabled?: boolean },
) {
  return useQuery<RacePage, ErrorInfo>({
    queryKey: ["races", params],
    enabled: options?.enabled ?? true,
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/races", {
          params: { query: params },
        }),
      ),
  });
}

export function useRace(raceId: string) {
  return useQuery<RaceDetail, ErrorInfo>({
    queryKey: ["race", raceId],
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/races/{race_id}", {
          params: { path: { race_id: raceId } },
        }),
      ),
  });
}

export function usePredictions(
  raceId: string,
  joint?: { bet_type: string; top: number },
  modelVersion?: string,
) {
  return useQuery<PredictionResponse, ErrorInfo>({
    // Feature 057: modelVersion is part of the key so switching refetches. Omitted → active model.
    queryKey: ["predictions", raceId, joint ?? null, modelVersion ?? null],
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/races/{race_id}/predictions", {
          params: {
            path: { race_id: raceId },
            query: {
              ...(joint ? { bet_type: joint.bet_type, top: joint.top } : {}),
              ...(modelVersion ? { model_version: modelVersion } : {}),
            },
          },
        }),
      ),
  });
}

export function useOdds(raceId: string, betType?: string) {
  return useQuery<OddsResponse, ErrorInfo>({
    queryKey: ["odds", raceId, betType ?? null],
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/races/{race_id}/odds", {
          params: {
            path: { race_id: raceId },
            query: betType ? { bet_type: betType } : {},
          },
        }),
      ),
  });
}

export function useCalibration(modelVersion: string | undefined, label = "win") {
  // Feature 021 US2: read-only walk-forward OOS reliability for a model_version. Disabled until the
  // model_version is known (it comes from the predictions run audit).
  return useQuery<CalibrationResponse, ErrorInfo>({
    queryKey: ["calibration", modelVersion, label],
    enabled: !!modelVersion,
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/models/{model_version}/calibration", {
          params: { path: { model_version: modelVersion as string }, query: { label } },
        }),
      ),
  });
}

export function useImportance(modelVersion: string | undefined) {
  // Feature 040 US2: read-only split-gain (gain) importance for a model_version. Disabled until
  // the model_version is known (it comes from the predictions run audit).
  return useQuery<ImportanceResponse, ErrorInfo>({
    queryKey: ["importance", modelVersion],
    enabled: !!modelVersion,
    // A typed 404 (importance_unavailable) is deterministic — retrying won't make it appear, and
    // retry backoff would leave the panel stuck on "loading". Settle immediately to the state.
    retry: false,
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/models/{model_version}/importance", {
          params: { path: { model_version: modelVersion as string } },
        }),
      ),
  });
}

export function useRecommendations(raceId: string) {
  // The 014 API returns ALL persisted recommendation rows for the race (no query filter);
  // bet-type filtering is done client-side so the read-only contract stays untouched.
  return useQuery<RecommendationResponse, ErrorInfo>({
    queryKey: ["recommendations", raceId],
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/races/{race_id}/recommendations", {
          params: { path: { race_id: raceId } },
        }),
      ),
  });
}

// --- Feature 137: market-aware expected return (期待回収率) ---------------------
// Independent of the win-model selection (the endpoint takes no model_version). Every non-error
// answer is a typed 200 (available / unavailable), so retrying cannot change the outcome.
export function useMarketEv(raceId: string, enabled = true) {
  return useQuery<MarketEvResponse, ErrorInfo>({
    queryKey: ["market-ev", raceId],
    enabled,
    retry: false,
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/races/{race_id}/market-ev", {
          params: { path: { race_id: raceId } },
        }),
      ),
  });
}

/** Feature 208: the saved stable forecast priced at the saved 08:00 quote. Display only — it is
 *  never a judgment record and feeds no candidates, purchases, attention or tallies. */
export function useMorningForecast(raceId: string, enabled: boolean) {
  return useQuery<MorningForecastResponse, ErrorInfo>({
    queryKey: ["morning-forecast", raceId],
    enabled,
    retry: false,
    queryFn: async () => unwrap(await api.GET("/api/v1/races/{race_id}/morning-forecast", {
      params: { path: { race_id: raceId } },
    })),
  });
}

export function usePurchaseCandidates(raceId: string, enabled: boolean) {
  return useQuery<RacePurchaseCandidates, ErrorInfo>({
    queryKey: ["purchase-candidates", raceId],
    enabled,
    retry: false,
    queryFn: async () => unwrap(await api.GET("/api/v1/races/{race_id}/purchase-candidates", {
      params: { path: { race_id: raceId } },
    })),
  });
}

export function useWinRankDay(date: string, enabled: boolean) {
  return useQuery<WinRankDay, ErrorInfo>({
    queryKey: ["win-rank-day", date],
    enabled,
    retry: false,
    refetchInterval: 30_000,
    queryFn: async () => unwrap(await api.GET("/api/v1/purchase-candidates/day", {
      params: { query: { date } },
    })),
  });
}

/** B7: the day's races that have a stored 期待回収率 (state + counts above the thresholds), in
 *  board order. `date` is required by the API (an empty one is a 422), so the query waits for it.
 *  Every non-error answer is a typed 200, so retrying cannot change the outcome. */
export function useMarketEvDay(date: string, refetchInterval: number | false = false) {
  return useQuery<MarketEvDayResponse, ErrorInfo>({
    queryKey: ["market-ev-day", date],
    enabled: !!date,
    retry: false,
    refetchInterval,
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/market-ev/day", {
          params: { query: { date } },
        }),
      ),
  });
}

/** B8: the 期待回収率 columns' prospective record — counts, pooled recovery at the official win
 *  payout and its race-day bootstrap interval, read-time. Facts only; the API decides nothing. */
export function useMarketEvProspective() {
  return useQuery<MarketEvProspectiveResponse, ErrorInfo>({
    queryKey: ["market-ev-prospective"],
    queryFn: async () => unwrap(await api.GET("/api/v1/market-ev/prospective", {})),
  });
}

// --- B9: Feature 084 chaos readout on its own endpoint ------------------------
// Market-only (frozen pre-race snapshot), independent of any prediction run, so the ROI view can
// show it without the legacy /predictions response. Typed 200 on every state → no retry.
export function useRaceChaos(raceId: string, enabled = true) {
  return useQuery<RaceChaosResponse, ErrorInfo>({
    queryKey: ["race-chaos", raceId],
    enabled,
    retry: false,
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/races/{race_id}/chaos", {
          params: { path: { race_id: raceId } },
        }),
      ),
  });
}

// --- Feature 138: 注目条件 (attention conditions S1–S5) ------------------------
// The chips are judgment-time (frozen at the race's first computation) and decided by the API;
// the front only renders them. Every non-error answer is a typed 200 (available / unavailable),
// so retrying cannot change the outcome — settle immediately (same as useMarketEv).
export function useAttention(raceId: string, enabled = true) {
  return useQuery<AttentionResponse, ErrorInfo>({
    queryKey: ["attention", raceId],
    enabled,
    retry: false,
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/races/{race_id}/attention", {
          params: { path: { race_id: raceId } },
        }),
      ),
  });
}

/** Frozen backtest + price-noise test + prospective tally for all 5 rules, in fixed rank order
 *  (never re-sorted by results). Shared by the expanded panel, the rules list and /attention. */
export function useAttentionRules() {
  return useQuery<AttentionRulesResponse, ErrorInfo>({
    queryKey: ["attention-rules"],
    queryFn: async () => unwrap(await api.GET("/api/v1/attention-rules", {})),
  });
}

/** The day's chip horses (S1–S4, judged at each race's first computation), post-time order.
 *  `date` is required by the API (an empty one is a 422), so the query waits for it. */
export function useAttentionDay(date: string) {
  return useQuery<AttentionDayResponse, ErrorInfo>({
    queryKey: ["attention-day", date],
    enabled: !!date,
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/attention/day", {
          params: { query: { date } },
        }),
      ),
  });
}

// --- Feature 029: horse profile (facts, not model features) -----------------
export function useHorseProfile(horseId: string) {
  return useQuery<HorseProfile, ErrorInfo>({
    queryKey: ["horse", horseId],
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/horses/{horse_id}", {
          params: { path: { horse_id: horseId } },
        }),
      ),
  });
}

export function useHorseHistory(
  horseId: string,
  params: { page?: number; page_size?: number } = {},
) {
  return useQuery<HorseHistoryPage, ErrorInfo>({
    queryKey: ["horse-history", horseId, params],
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/horses/{horse_id}/history", {
          params: { path: { horse_id: horseId }, query: params },
        }),
      ),
  });
}

export function useJockeyProfile(jockeyId: string) {
  return useQuery<JockeyProfile, ErrorInfo>({
    queryKey: ["jockey", jockeyId],
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/jockeys/{jockey_id}", {
          params: { path: { jockey_id: jockeyId } },
        }),
      ),
  });
}

export function useJockeyHistory(
  jockeyId: string,
  params: { page?: number; page_size?: number } = {},
) {
  return useQuery<JockeyHistoryPage, ErrorInfo>({
    queryKey: ["jockey-history", jockeyId, params],
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/jockeys/{jockey_id}/history", {
          params: { path: { jockey_id: jockeyId }, query: params },
        }),
      ),
  });
}

// Feature 106: purchase records (US1) + triple comparison (US2). Read-only GETs; the write
// path goes through opsClient.submitPurchaseRecord.
export function usePurchaseRecords(
  params: { from: string; to: string },
  options?: { enabled?: boolean },
) {
  return useQuery<PurchaseRecordsResponse, ErrorInfo>({
    queryKey: ["purchase-records", params],
    enabled: options?.enabled ?? true,
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/purchase-records", {
          params: { query: params },
        }),
      ),
  });
}

export function usePurchaseComparison(params: {
  from: string;
  to: string;
  scope?: "all" | "win_only";
  include_post_hoc?: boolean;
}) {
  return useQuery<PurchaseComparisonResponse, ErrorInfo>({
    queryKey: ["purchase-comparison", params],
    queryFn: async () =>
      unwrap(
        await api.GET("/api/v1/purchase-comparison", {
          params: { query: params },
        }),
      ),
  });
}
