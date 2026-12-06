import { useQuery } from "@tanstack/react-query";

import { api, parseApiError } from "../api/client";
import type { HorseEntry } from "../api/types";
import { raceRelativeDate } from "../lib/eveForecast";
import { formatJstDateTime, formatPct, PLACEHOLDER } from "../lib/format";

export function StableForecastPanel({
  raceId,
  raceDate,
  entries,
  modelVersionPrefix,
}: {
  raceId: string;
  raceDate: string;
  entries: HorseEntry[];
  modelVersionPrefix?: string;
}) {
  const today = raceRelativeDate(raceDate, Date.now()) === "race_day";
  const forecast = useQuery({
    queryKey: ["stable-forecast", raceId],
    queryFn: async () => {
      const { data, error, response } = await api.GET("/api/v1/races/{race_id}/stable-forecast", {
        params: { path: { race_id: raceId } },
      });
      if (!data || !response.ok) throw parseApiError(response.status, error);
      return data;
    },
    retry: false,
    refetchInterval: today ? 30_000 : false,
  });
  const saved = forecast.data;
  const savedHorses = saved?.horses ?? [];
  const entriesById = new Map(entries.filter((horse) => horse.entry_status === "started")
    .map((horse) => [horse.horse_id, horse]));
  const fieldMatches = !forecast.isError && saved?.status === "ready"
    && saved.race_id === raceId && saved.race_date === raceDate
    && (!modelVersionPrefix || saved.model_version?.startsWith(modelVersionPrefix))
    && savedHorses.length > 0 && entriesById.size === savedHorses.length
    && savedHorses.every((horse) => entriesById.get(horse.horse_id)?.horse_number === horse.horse_number);
  if (!today && !fieldMatches) return null;
  const horses = fieldMatches ? [...savedHorses].sort((a, b) => a.horse_number - b.horse_number) : [];

  return (
    <section className="panel" aria-labelledby="stable-forecast-title">
      <h2 id="stable-forecast-title">JRDB予測（当日オッズなし）</h2>
      {horses.length > 0 && fieldMatches ? (
        <>
          <p className="note">
            入力時点 {formatJstDateTime(saved.input_as_of) ?? PLACEHOLDER}
            {saved.place_depth != null && <> ／ 複勝は{saved.place_depth}着以内</>}
            {saved.model_version && <> ／ モデル {saved.model_version}</>}
          </p>
          {saved.place_depth == null && horses.length >= 5 && (
            <p className="note">発売開始時の頭数を確認できないため、複勝率は保留しています。</p>
          )}
          <p className="note">
            {saved.odds_official_at
              ? <>JRAオッズの公式表示 {formatJstDateTime(saved.odds_official_at)}
                  {" ／ 取得 "}{formatJstDateTime(saved.odds_observed_at) ?? PLACEHOLDER}
                  {" ／ 複勝の期待回収率はオッズの下限〜上限から計算した目安です。"}</>
              : "照合できる発走前のJRAオッズがそろい次第、期待回収率を表示します。"}
          </p>
          <div className="table-scroll">
            <table aria-label="JRDB予測の出走表">
              <thead>
                <tr>
                  <th>馬番</th><th>馬名</th><th>勝率</th><th>連対率</th><th>3着以内率</th><th>複勝率</th>
                  <th>単勝期待回収率</th><th>複勝期待回収率</th>
                </tr>
              </thead>
              <tbody>
                {horses.map((horse) => (
                  <tr key={horse.horse_id}>
                    <td>{horse.horse_number}</td>
                    <td>{entriesById.get(horse.horse_id)?.horse_name ?? horse.horse_id}</td>
                    <td>{formatPct(horse.win_probability)}</td>
                    <td>{formatPct(horse.top2_probability)}</td>
                    <td>{formatPct(horse.top3_probability)}</td>
                    <td>{horse.place_probability == null ? PLACEHOLDER : formatPct(horse.place_probability)}</td>
                    <td>{formatPct(horse.win_expected_return)}</td>
                    <td>{horse.place_expected_return_low == null || horse.place_expected_return_high == null
                      ? PLACEHOLDER
                      : `${formatPct(horse.place_expected_return_low)}〜${formatPct(horse.place_expected_return_high)}`}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <p className="note" aria-live="polite">
          {forecast.isLoading ? "JRDB予測を読み込み中です。"
            : forecast.isError ? "JRDB予測を取得できませんでした。"
              : saved?.reason === "field_changed" || saved?.status === "ready"
                ? "出走構成が変わったため、保存済みのJRDB予測を保留しています。"
                : "JRDB予測の保存待ちです。"}
        </p>
      )}
    </section>
  );
}
