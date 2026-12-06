import { useMemo } from "react";

import type { MarketEvDayItem, MarketEvDayResponse, RaceSummary, WinRankDay } from "../api/types";
import { venueName } from "../lib/venues";
import { RaceCard } from "./RaceCard";

type VenueGroup = { code: string; races: RaceSummary[] };

/** Group a single day's races by venue (sorted by venue code), races sorted by race number. */
function groupByVenue(races: RaceSummary[]): VenueGroup[] {
  const byCode = new Map<string, RaceSummary[]>();
  for (const r of races) {
    const code = r.venue_code ?? "—";
    const list = byCode.get(code) ?? [];
    list.push(r);
    byCode.set(code, list);
  }
  return [...byCode.entries()]
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([code, list]) => ({
      code,
      // explicit sort: do not rely on the API's incidental ordering inside a venue
      races: [...list].sort(
        (a, b) => (a.race_number ?? 0) - (b.race_number ?? 0),
      ),
    }));
}

export function RaceDayBoard({
  races,
  winRankDay,
  forecastDay,
}: {
  races: RaceSummary[];
  winRankDay?: WinRankDay;
  /** The day's `/market-ev/day` answer, read only for each race's prediction state and times;
   *  omit while unknown (cards then show nothing). */
  forecastDay?: MarketEvDayResponse;
}) {
  const groups = useMemo(() => groupByVenue(races), [races]);
  const candidatesByRace = useMemo(
    () => new Map(winRankDay?.items.map((item) => [item.race_id, item])),
    [winRankDay],
  );
  const forecastByRace = useMemo(() => {
    if (!forecastDay) return undefined;
    return new Map<string, MarketEvDayItem>(forecastDay.items.map((item) => [item.race_id, item]));
  }, [forecastDay]);

  return (
    <div className="day-board">
      {groups.map((g) => (
        <section key={g.code} className="venue-group">
          <h2 className="venue-group__title">
            {venueName(g.code)}
            <span className="venue-group__count">{g.races.length}R</span>
          </h2>
          <div className="venue-group__cards">
            {g.races.map((r) => (
              <RaceCard
                key={r.race_id}
                race={r}
                winRank={candidatesByRace.get(r.race_id)}
                forecast={forecastByRace === undefined ? undefined : (forecastByRace.get(r.race_id) ?? null)}
              />
            ))}
          </div>
        </section>
      ))}
    </div>
  );
}
