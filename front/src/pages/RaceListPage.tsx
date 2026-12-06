import { useSearchParams } from "react-router-dom";

import { useAttentionDay, useMarketEvDay, useRaces, useWinRankDay } from "../api/queries";
import { AttentionDayList } from "../components/AttentionDayList";
import { DayRefreshButton } from "../components/DayRefreshButton";
import { RaceDayBoard } from "../components/RaceDayBoard";
import { EmptyView, QueryStateView } from "../components/StateView";

// A JRA race day has at most ~36 races (3 venues × 12); 200 comfortably covers a single day.
const DAY_PAGE_SIZE = 200;

function todayInJapan(): string {
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone: "Asia/Tokyo", year: "numeric", month: "2-digit", day: "2-digit",
  }).formatToParts(new Date());
  const part = (name: Intl.DateTimeFormatPartTypes) => parts.find((p) => p.type === name)?.value ?? "";
  return `${part("year")}-${part("month")}-${part("day")}`;
}

export function RaceListPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const urlDate = searchParams.get("date") ?? "";

  const today = todayInJapan();
  // Look up today independently: a later meeting may already exist in the DB.
  const todayRaces = useRaces({ date: today, page_size: 1 }, { enabled: !urlDate });
  const recent = useRaces({ page_size: 1 }, { enabled: !urlDate });
  const latestDate = recent.data?.items[0]?.race_date ?? "";
  const todayExists = todayRaces.data?.items.some((race) => race.race_date === today) ?? false;

  // Wait for today's lookup so a prior/future meeting does not flash first.
  const effectiveDate = urlDate || (todayExists ? today : todayRaces.isSuccess ? latestDate : "");

  const day = useRaces(
    { date: effectiveDate, page_size: DAY_PAGE_SIZE },
    { enabled: !!effectiveDate },
  );
  // Feature 138: the day's 注目条件 horses (judged at each race's first computation), post order.
  const attentionDay = useAttentionDay(effectiveDate);
  // Each race's prediction state and when it was made (no expected-return values on the board).
  const forecastDay = useMarketEvDay(effectiveDate, effectiveDate === today ? 60_000 : false);
  const winRankDay = useWinRankDay(effectiveDate, effectiveDate === today);
  const liveCandidates = effectiveDate === today && !winRankDay.isError
    && winRankDay.data?.date === effectiveDate ? winRankDay.data : undefined;

  function selectDate(value: string) {
    const sp = new URLSearchParams(searchParams);
    if (value) sp.set("date", value);
    else sp.delete("date");
    setSearchParams(sp);
  }

  // Truly empty DB (no races at all): recent finished, no latest date, no explicit pick.
  const noData =
    !urlDate && todayRaces.isSuccess && !todayExists && !recent.isLoading && !recent.isError && !latestDate;

  const isLoading =
    (!urlDate && (todayRaces.isLoading || (!todayExists && todayRaces.isSuccess && recent.isLoading)))
    || (!!effectiveDate && day.isLoading);
  const error = day.error ?? (!urlDate ? todayRaces.error ?? (!todayExists ? recent.error : null) : null) ?? null;

  return (
    <section>
      <div className="toolbar">
        <label htmlFor="day-input">開催日</label>
        <input
          id="day-input"
          type="date"
          aria-label="開催日を選択"
          value={effectiveDate}
          onChange={(e) => selectDate(e.target.value)}
        />
        {effectiveDate && <DayRefreshButton key={effectiveDate} date={effectiveDate} />}
      </div>

      {!urlDate && todayRaces.isSuccess && !todayExists && effectiveDate && (
        <p role="status">本日のレースデータはまだありません。表示中: {effectiveDate}</p>
      )}

      {noData ? (
        <EmptyView message="レースデータがありません" />
      ) : (
        <QueryStateView
          isLoading={isLoading}
          error={error}
          data={day.data}
          isEmpty={(d) => d.items.length === 0}
          loadingLabel="レース一覧を読み込み中…"
          emptyMessage="この日のレースデータはありません"
        >
          {(d) => (
            <RaceDayBoard
              races={d.items}
              winRankDay={liveCandidates}
              forecastDay={forecastDay.data?.date === effectiveDate ? forecastDay.data : undefined}
            />
          )}
        </QueryStateView>
      )}

      {effectiveDate && (
        <AttentionDayList
          day={attentionDay.data}
          isLoading={attentionDay.isLoading}
          error={attentionDay.error ?? null}
        />
      )}
    </section>
  );
}
