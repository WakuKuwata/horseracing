import { type ReactNode, useEffect, useState } from "react";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { api, parseApiError, type ErrorInfo } from "../api/client";
import { getJob, isTerminal, startEveForecast, type JobAccepted } from "../api/opsClient";
import { usePauseState } from "../api/opsStatus";
import type { components } from "../api/schema";
import type { EveForecastHorse, HorseEntry } from "../api/types";
import { eveReasonText, millisecondsUntilNextJstDay, raceRelativeDate } from "../lib/eveForecast";
import { formatJstDateTime, PLACEHOLDER } from "../lib/format";

type EveForecast = components["schemas"]["EveForecast"];

type Props = {
  raceId: string;
  raceDate: string | null;
  entries: HorseEntry[];
  currentRoiReady?: boolean;
  children: (horses: EveForecastHorse[] | null) => ReactNode;
};

export function EveForecastPanel(props: Props) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const untilNextDay = millisecondsUntilNextJstDay(Date.now());
    const timer = window.setTimeout(() => setNow(Date.now()), untilNextDay + 1);
    return () => window.clearTimeout(timer);
  }, [now]);
  const relativeDate = raceRelativeDate(props.raceDate, now);
  const hasCurrentOdds = props.entries.some((entry) => entry.entry_status === "started" && entry.odds != null);
  if (relativeDate === null) return props.children(null);
  const onEve = relativeDate === "eve";
  return (
    <EveForecastContent {...props} onEve={onEve} visible={onEve || !props.currentRoiReady || !hasCurrentOdds} />
  );
}

function EveForecastContent({
  raceId, raceDate, entries, children, onEve, visible,
}: Props & { onEve: boolean; visible: boolean }) {
  const client = useQueryClient();
  const { paused } = usePauseState();
  const forecast = useQuery<EveForecast, ErrorInfo>({
    queryKey: ["eve-forecast", raceId],
    queryFn: async () => {
      const result = await api.GET("/api/v1/races/{race_id}/eve-forecast", { params: { path: { race_id: raceId } } });
      if (result.error !== undefined || !result.response.ok) throw parseApiError(result.response.status, result.error);
      return result.data;
    },
    enabled: visible,
    retry: false,
    refetchInterval: onEve ? 30_000 : false,
  });
  const start = useMutation<JobAccepted, ErrorInfo>({
    mutationFn: () => startEveForecast(raceId),
  });
  const jobId = start.data?.job_id;
  const poll = useQuery({
    queryKey: ["opsJob", jobId],
    queryFn: () => getJob(jobId as string),
    enabled: jobId != null,
    refetchInterval: (q) => isTerminal(q.state.data?.status) ? false : 1500,
    refetchIntervalInBackground: true,
  });
  const jobStatus = poll.data?.status;
  useEffect(() => {
    if (jobStatus === "succeeded" || jobStatus === "partial") {
      void client.invalidateQueries({ queryKey: ["eve-forecast", raceId] });
    }
  }, [client, jobId, jobStatus, raceId]);

  const running = start.isPending || (jobId != null && !isTerminal(jobStatus));
  const saved = forecast.data?.status === "ready" ? forecast.data : null;
  const horses = saved?.horses ?? [];
  const active = entries.filter((entry) => entry.entry_status === "started");
  const numbersById = new Map(horses.map((horse) => [horse.horse_id, horse.horse_number]));
  const fieldMatches = saved?.race_id === raceId && saved.race_date === raceDate
    && active.length > 0 && horses.length === active.length && numbersById.size === active.length
    && new Set(active.map((entry) => entry.horse_id)).size === active.length
    && active.every((entry) => entry.horse_number != null
      && numbersById.get(entry.horse_id) === entry.horse_number);
  const oddsCount = horses.filter((horse) => horse.win_odds != null).length;
  const oddsKind = saved?.odds_kind === "prev_day_final" ? "前日最終" : "前日発売";
  const displayedAt = formatJstDateTime(saved?.odds_official_at) ?? saved?.odds_display_time;

  return (
    <>
      {visible && (
        <section aria-labelledby="eve-forecast-title">
          <div className="forecast-toolbar">
            <h3 id="eve-forecast-title">前日予測</h3>
            {onEve && (
              <button
                className="refresh__btn"
                type="button"
                disabled={running || paused}
                onClick={() => start.mutate()}
              >
                {running ? "予測中…" : saved ? "前日予測を更新" : "前日予測を計算"}
              </button>
            )}
          </div>
          <p className="note">前日時点のJRDB出馬表と履歴を使った暫定の1着率です。</p>
          <p className="note" data-testid="eve-model-note">
            当日の自動予測とは別のモデル(単勝のみ)で計算しているため、当日は数字が変わります。
          </p>
          {onEve && !saved && (
            <p className="note" data-testid="eve-auto-schedule">
              平地レースの前日予測は 19:00・20:00・21:30 に自動で計算します。
            </p>
          )}
          <div aria-live="polite">
            {onEve && paused && <p className="note">データ更新は一時停止中です。</p>}
            {forecast.isLoading && <p className="note">前日予測を読み込み中…</p>}
            {forecast.isError && <p className="note">保存済みの前日予測を確認できませんでした。</p>}
            {running && !poll.isError && (
              <p className="note">{jobStatus === "running" ? "前日予測を計算しています…" : "前日予測の計算を受け付けました…"}</p>
            )}
            {poll.isError && running && <p className="note">計算状況を確認できませんでした。再確認しています。</p>}
            {start.isError && <p className="note">{eveReasonText(start.error.code, "前日予測の計算を受け付けられませんでした。")}</p>}
            {(jobStatus === "failed" || jobStatus === "skipped") && (
              <p className="note">{eveReasonText(poll.data?.reason, "前日予測を計算できませんでした。")}</p>
            )}
            {forecast.data?.status === "unavailable" && !running && !isTerminal(jobStatus) && (
              <p className="note">{eveReasonText(forecast.data.reason, "前日予測は未計算です。")}</p>
            )}
          </div>
          {saved && (
            <>
              <p className="note">
                計算 {formatJstDateTime(saved.computed_at) ?? PLACEHOLDER}
                {saved.model_version && <> ／ モデル {saved.model_version}</>}
              </p>
              {oddsCount > 0 && (
                <p className="note">
                  JRA前日オッズで計算（{oddsCount} / {horses.length}頭、{oddsKind}、
                  {displayedAt && <>公式表示 {displayedAt}、</>}
                  取得 {formatJstDateTime(saved.odds_observed_at) ?? PLACEHOLDER}）
                </p>
              )}
              {saved.market_used === "jrdb_reference" && <p className="note">JRDB基準オッズで計算（推定オッズ）。</p>}
              {oddsCount === 0 && saved.market_used !== "jrdb_reference" && <p className="note">JRA前日オッズは未取得です。</p>}
              {!fieldMatches && (
                <p className="note">出走構成が変わったため、出走表への前日予測の表示を保留しています。</p>
              )}
            </>
          )}
        </section>
      )}
      {children(visible && fieldMatches ? horses : null)}
    </>
  );
}
