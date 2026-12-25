import { useQuery } from "@tanstack/react-query";

import { api, parseApiError, type ErrorInfo } from "../api/client";
import type { components } from "../api/schema";
import type { EveForecastHorse, HorseEntry } from "../api/types";
import { raceRelativeDate } from "./eveForecast";

type StableForecast = components["schemas"]["StableForecast"];

/** 当日のオッズを使わない予測の 1 頭ぶん。前日予測と同じ形に、2着以内・3着以内を足したもの。 */
export type OddsFreeHorse = EveForecastHorse & { top2_probability: number; top3_probability: number };

const OBSTACLE_MODEL_PREFIX = "jrdb-stable-pl-obstacle-";

/** API は 勝率 × 単勝オッズ だけを返すので、割り戻してオッズにする(JRA の単勝は 0.1 倍刻み)。 */
function winOdds(product: number | null | undefined, win: number): number | null {
  if (product == null || !(win > 0)) return null;
  const odds = Math.round((product / win) * 10) / 10;
  return Number.isFinite(odds) && odds >= 1 ? odds : null;
}

/** 保存済みの障害の予測を、今の出走馬とちょうど一致するときだけ返す。合わなければ null。 */
export function pickObstacleHorses(
  saved: StableForecast | undefined, raceId: string, raceDate: string, entries: HorseEntry[],
): OddsFreeHorse[] | null {
  const horses = saved?.horses ?? [];
  const started = new Map(entries.filter((e) => e.entry_status === "started").map((e) => [e.horse_id, e]));
  if (saved?.status !== "ready" || saved.race_id !== raceId || saved.race_date !== raceDate
    || !saved.model_version?.startsWith(OBSTACLE_MODEL_PREFIX)
    || horses.length === 0 || horses.length !== started.size
    || new Set(horses.map((h) => h.horse_id)).size !== horses.length
    || !horses.every((h) => started.get(h.horse_id)?.horse_number === h.horse_number)) return null;
  return horses.map((h) => ({
    horse_id: h.horse_id,
    horse_number: h.horse_number,
    horse_name: started.get(h.horse_id)?.horse_name ?? h.horse_id,
    win_probability: h.win_probability,
    top2_probability: h.top2_probability,
    top3_probability: h.top3_probability,
    win_odds: winOdds(h.win_expected_return, h.win_probability),
  }));
}

export function useObstacleForecast(raceId: string, raceDate: string | null | undefined, entries: HorseEntry[]) {
  const today = raceRelativeDate(raceDate ?? null, Date.now()) === "race_day";
  const query = useQuery<StableForecast, ErrorInfo>({
    queryKey: ["stable-forecast", raceId],
    queryFn: async () => {
      const { data, error, response } = await api.GET("/api/v1/races/{race_id}/stable-forecast", {
        params: { path: { race_id: raceId } },
      });
      if (!data || !response.ok) throw parseApiError(response.status, error);
      return data;
    },
    enabled: !!raceDate,
    retry: false,
    refetchInterval: today ? 30_000 : false,
  });
  // 再取得に失敗したら、前に読めた値は使わない(古い値を出し続けない)
  const saved = query.isError ? undefined : query.data;
  const horses = raceDate ? pickObstacleHorses(saved, raceId, raceDate, entries) : null;
  let message: string | null = null;
  if (horses === null) {
    if (query.isLoading) message = "予測を読み込み中…";
    else if (query.isError) message = "予測を取得できませんでした。出走表と印付けは引き続き使えます。";
    else if (saved?.status === "ready" || saved?.reason === "field_changed") {
      message = "出走構成が変わったため、保存済みの予測を保留しています。";
    } else if (saved?.reason === "invalid_snapshot") message = "保存済みの予測を確認できませんでした。";
    else message = "このレースの予測はまだ保存されていません。障害レースの予測は開催日の朝に出ます。";
  }
  return { saved: horses === null ? null : saved!, horses, message };
}
