import { Link } from "react-router-dom";

import type { MarketEvDayItem, RaceSummary } from "../api/types";
import { formatJstDateTime, formatPostTime, PLACEHOLDER } from "../lib/format";

/** Race title: prefer the race name (e.g. ホープフルＳ); strip the JRA-VAN "*" suffix used for
 *  non-stakes rows (未勝利* → 未勝利). Fall back to race_class, then a placeholder. */
function raceTitle(race: RaceSummary): string {
  const name = race.race_name?.replace(/\*+$/, "").trim();
  return name || race.race_class || PLACEHOLDER;
}

/** JST "HH:MM" when `iso` falls on the race day (JST), else the full JST date-time. */
function jstLabel(iso: string | null | undefined, raceDate: string | null | undefined): string | null {
  const full = formatJstDateTime(iso ?? null);
  if (!full) return null;
  const [day, time] = full.split(" ");
  return raceDate && day === raceDate.replaceAll("-", "/") ? time : full;
}

/**
 * Whether this race has a stored prediction and when it was made, from its `/market-ev/day` row.
 * `undefined` = the day is not known yet (loading / failed) → nothing is drawn; `null` = known and
 * this race has none. State and times only: no expected-return value or count is shown here.
 */
export function forecastStatus(
  item: MarketEvDayItem | null | undefined,
  raceDate?: string | null,
): string | null {
  if (item === undefined) return null;
  if (item === null) return "予測なし";
  if (item.status !== "available") {
    if (item.reason === "field_changed") return "予測 再計算待ち(出走馬が変わりました)";
    if (item.reason === "odds_unavailable") return "予測なし(単勝オッズ未取得)";
    return "予測なし";
  }
  const computed = jstLabel(item.computed_at, raceDate);
  const odds = jstLabel(item.odds_observed_at, raceDate);
  const parts = [computed ? `予測 ${computed} 更新` : "予測あり"];
  if (odds) parts.push(`オッズ ${odds} 時点`);
  if (item.odds_changed_after_compute && !item.has_results) parts.push("更新後にオッズ変動");
  return parts.join(" · ");
}

/** A single race rendered as a clickable card: number, race title, class · course · distance. */
export function RaceCard({
  race,
  forecast,
}: {
  race: RaceSummary;
  /** This race's row of `/market-ev/day` (null = none; omit while the day is unknown). */
  forecast?: MarketEvDayItem | null;
}) {
  const meta = [
    race.race_class,
    race.track_type,
    race.distance != null ? `${race.distance}m` : null,
  ]
    .filter(Boolean)
    .join(" · ");

  const confirmed = race.has_results === true;
  const postTime = race.post_time ? formatPostTime(race.post_time) : null;
  const forecastLine = forecastStatus(forecast, race.race_date);

  return (
    <Link to={`/races/${race.race_id}`} className="race-card">
      <span className="race-card__no">{race.race_number ?? PLACEHOLDER}R</span>
      <span className="race-card__body">
        <span className="race-card__title">{raceTitle(race)}</span>
        <span className="race-card__meta">{meta || PLACEHOLDER}</span>
      </span>
      {postTime && (
        <span className="race-card__post" aria-label="発走時刻">
          発走 {postTime}
        </span>
      )}
      <span
        className={`race-status race-status--${confirmed ? "confirmed" : "pending"}`}
      >
        {confirmed ? "結果確定" : "結果待ち"}
      </span>
      {forecastLine && (
        <span className="race-card__forecast" aria-label="予測の状態" data-testid="race-card-forecast">
          {forecastLine}
        </span>
      )}
    </Link>
  );
}
