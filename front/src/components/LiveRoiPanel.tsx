import {
  useLimitedRace,
  type CurrentReason,
  type LimitedHorse,
  type LimitedRaceResponse,
  type LiveRoiBand,
  type PlaceHorse,
  type PlaceReason,
} from "../api/limited";
import { formatPct, formatPostTime, PLACEHOLDER } from "../lib/format";
import { formatEv, isStale, REASON_LABEL, reasonDetail, todayJst } from "../lib/limitedReason";
import { BUY_LINE, CORRECTED_WIN_LABEL, marketShares, TWO_RATES_NOTE } from "../lib/liveEv";
import { displayText } from "../lib/terms";

/**
 * 発走の数十分前の期待値から見る、過去の回収率(specs/222)。
 *
 * 値と帯の判定は API が持ち、ここは買う線(BUY_LINE)で分けて並べるだけ。判断に使ったオッズでの値と、今のオッズで計算し
 * 直した値を分けて出す。購入の導線は置かず、損益の色も使わない。
 */

const CURRENT_REASON: Record<CurrentReason, string> = {
  after_post: "発走時刻を過ぎたため、発走前に計算した値だけを出しています。",
  field_changed: "取消・除外などで出走馬が変わったため、今のオッズでは計算していません。下の値は変わる前の出走馬でのものです。",
  odds_missing: "今のオッズがそろっていないため、判断に使ったオッズでの値だけを出しています。",
  no_newer_odds: "判断より新しいオッズがまだないため、判断に使ったオッズでの値だけを出しています。",
};

const PLACE_REASON: Record<PlaceReason, string> = {
  tyb_unavailable: "判断に使った JRDB の直前情報のファイルを読めないため、複勝は出していません。",
  tyb_mismatch: "判断に使った JRDB の直前情報のファイルが判断の記録と合わないため、複勝は出していません。",
  place_odds_missing: "判断のときの複勝オッズがそろっていないため、複勝は出していません。",
};

function unavailableReason(reason: LimitedRaceResponse["reason"]): string {
  switch (reason) {
    case "not_decided":
      return "JRDB の直前情報を待っています(発走の 30〜3 分前が目安)。";
    case "acquisition_failed":
      return "締切までに判断に使える JRDB の直前情報がそろいませんでした。";
    case "auto_fetch_failed":
    case "awaiting_decision":
    case null:
      return REASON_LABEL.integrity_failed;
    default:
      return REASON_LABEL[reason] ?? REASON_LABEL.integrity_failed;
  }
}

type Entry = { horse_number?: number | null; horse_name?: string | null; entry_status?: string | null };


function bandLabel(b: LiveRoiBand): string {
  if (b.upper === null) return `${b.lower.toFixed(1)} 以上`;
  if (b.lower === 0) return `${b.upper.toFixed(1)} 未満`;
  return `${b.lower.toFixed(1)}〜${b.upper.toFixed(1)}`;
}

function HorseTable({ horses, market, recorded, entries, testId }: {
  horses: LimitedHorse[];
  /** 同じオッズから出した市場の確率(馬番ごと) */
  market: Map<number, number>;
  /** 今のオッズでの値を出しているときだけ、判断のときの値を並べる */
  recorded: LimitedHorse[] | null;
  entries: Entry[];
  testId: string;
}) {
  const entry = new Map(entries.map((e) => [e.horse_number, e]));
  const before = new Map(recorded?.map((h) => [h.horse_number, h]));
  return (
    <div className="table-scroll">
      <table className="live-roi-table">
        <thead>
          <tr>
            <th>馬</th>
            <th>オッズ</th>
            <th>期待値</th>
            <th>{CORRECTED_WIN_LABEL}</th>
            {recorded && <th>判断のとき</th>}
          </tr>
        </thead>
        <tbody>
          {horses.map((h) => {
            const e = entry.get(h.horse_number);
            const b = before.get(h.horse_number);
            const q = market.get(h.horse_number);
            return (
              <tr key={h.horse_number} data-testid={testId}>
                <td>
                  {h.horse_number} {e?.horse_name ?? PLACEHOLDER}
                  {e && e.entry_status !== "started" && <small>取消・除外</small>}
                  {h.volatile && <small>振れが大きい</small>}
                </td>
                <td>{h.odds.toFixed(1)}</td>
                <td>{formatEv(h.ev)}</td>
                <td>
                  {formatPct(h.p)}
                  {q !== undefined && <small>市場 {formatPct(q)}</small>}
                </td>
                {recorded && <td>{b ? `${b.odds.toFixed(1)} 倍・期待値 ${formatEv(b.ev)}` : PLACEHOLDER}</td>}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function PlaceTable({ horses, entries }: { horses: PlaceHorse[]; entries: Entry[] }) {
  const entry = new Map(entries.map((e) => [e.horse_number, e]));
  return (
    <div className="table-scroll">
      <table className="live-roi-table">
        <thead>
          <tr>
            <th>馬</th>
            <th>複勝オッズ(下限)</th>
            <th>期待値</th>
            <th>3 着内の確率</th>
          </tr>
        </thead>
        <tbody>
          {horses.map((h) => {
            const e = entry.get(h.horse_number);
            return (
              <tr key={h.horse_number} data-testid="live-roi-place">
                <td>
                  {h.horse_number} {e?.horse_name ?? PLACEHOLDER}
                  {e && e.entry_status !== "started" && <small>取消・除外</small>}
                </td>
                <td>{h.place_odds_low.toFixed(1)}</td>
                <td>{formatEv(h.ev)}</td>
                <td>{formatPct(h.place_p)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function BandTable({ bands, testId }: { bands: LiveRoiBand[]; testId: string }) {
  return (
    <div className="table-scroll">
      <table className="live-roi-table" data-testid={testId}>
        <thead>
          <tr>
            <th>期待値</th><th>回収率</th><th>下限(95%)</th><th>2019 年以降</th>
            <th>過去の点数</th><th>的中率</th><th>締切のオッズで計算した場合</th>
          </tr>
        </thead>
        <tbody>
          {bands.map((b) => (
            <tr key={b.lower}>
              <td>
                {bandLabel(b)}
                {b.reference && <small>過去 90% 以上</small>}
              </td>
              <td>{formatPct(b.roi)}</td>
              <td>{formatPct(b.roi_lower95)}</td>
              <td>{formatPct(b.roi_since_2019)}</td>
              <td>{b.bets.toLocaleString()}</td>
              <td>{formatPct(b.hit_rate)}</td>
              <td>{formatPct(b.roi_at_final_odds)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function LiveRoiPanel({ raceId, raceDate, entries }: {
  raceId: string;
  raceDate: string | null | undefined;
  entries: Entry[];
}) {
  const query = useLimitedRace(raceId, true);
  // 再取得に失敗したら、前に読めた値は描かない(古い値を出し続けない)
  const data = query.error ? undefined : query.data;
  if (query.isLoading || !raceDate) return null;
  const past = raceDate < todayJst();
  const stale = data?.status === "available" && isStale(raceDate, data.heartbeat);
  // 表示を始める前の日や、判断の無かった過去のレースには枠を出さない
  if (past && data?.status !== "available") return null;

  const usesCurrent = !!data && data.current.length > 0;
  const shown = [...(usesCurrent ? data.current : data?.horses ?? [])]
    .sort((a, b) => b.ev - a.ev || a.horse_number - b.horse_number);
  const over = shown.filter((h) => h.ev >= BUY_LINE);
  const rest = shown.filter((h) => h.ev < BUY_LINE);
  const recorded = usesCurrent ? data.horses : null;
  const market = marketShares(shown);

  return (
    <section className="panel" aria-labelledby="live-roi-title" data-testid="live-roi-panel">
      <h2 id="live-roi-title">直前の期待値(単勝)</h2>
      {query.error && <p className="note">読み込めませんでした(HTTP {query.error.status})。</p>}
      {data?.status === "unavailable" && (
        <p className="note" data-testid="live-roi-unavailable">
          {unavailableReason(data.reason)}
          {reasonDetail(data.detail) && `(${reasonDetail(data.detail)})`}
        </p>
      )}
      {stale && <p className="note" data-testid="live-roi-unavailable">{REASON_LABEL.stale}</p>}
      {data?.status === "available" && !stale && (
        <>
          <p className="note" data-testid="live-roi-time">
            {usesCurrent
              ? `${formatPostTime(data.current_at)} に取得したオッズでの値です(判断に使ったオッズは ${formatPostTime(data.odds_at)} に取得)。`
              : `${formatPostTime(data.odds_at)} に取得したオッズでの値です。`}
            {data.current_reason && CURRENT_REASON[data.current_reason]}
          </p>
          <p className="note" data-testid="live-roi-two-rates">{TWO_RATES_NOTE}</p>
          <h3>期待値 {BUY_LINE.toFixed(1)} 以上の馬</h3>
          {over.length === 0
            ? <p data-testid="live-roi-none">このレースに、期待値 {BUY_LINE.toFixed(1)} 以上の馬はいません。</p>
            : <HorseTable horses={over} market={market} recorded={recorded} entries={entries} testId="live-roi-horse" />}
          {rest.length > 0 && (
            <details>
              <summary>ほかの {rest.length} 頭(期待値 {BUY_LINE.toFixed(1)} 未満)</summary>
              <HorseTable horses={rest} market={market} recorded={recorded} entries={entries} testId="live-roi-rest" />
            </details>
          )}
          <details data-testid="live-roi-bands-details">
            <summary>期待値と呼んでよい根拠(過去の期待値の帯ごとの単勝の回収率)</summary>
            <BandTable bands={data.bands} testId="live-roi-bands" />
            <div data-testid="live-roi-notes">
              {data.notes.map((n) => <p className="note" key={n}>{displayText(n)}</p>)}
            </div>
          </details>
        </>
      )}
      {/* 複勝の欄の無い古い API の応答では、複勝の節ごと出さない */}
      {data?.status === "available" && !stale && data.place && data.place_bands && (
        <>
          <h3>複勝(期待値 1.2 以上だけ・{formatPostTime(data.odds_at)} の判断のときの値)</h3>
          {data.place_reason ? (
            <p className="note" data-testid="live-roi-place-unavailable">{PLACE_REASON[data.place_reason]}</p>
          ) : data.place.length === 0 ? (
            <p data-testid="live-roi-place-none">このレースに、複勝の期待値が 1.2 以上の馬はいません。</p>
          ) : (
            <PlaceTable horses={data.place} entries={entries} />
          )}
          <details>
            <summary>複勝の期待値と呼んでよい根拠(過去の期待値の帯ごとの複勝の回収率)</summary>
            <BandTable bands={data.place_bands} testId="live-roi-place-bands" />
            <div data-testid="live-roi-place-notes">
              {(data.place_notes ?? []).map((n) => (
                <p className="note" key={n}>{displayText(n)}</p>
              ))}
            </div>
          </details>
        </>
      )}
      {data?.status === "available" && !stale && (
        <p className="note">1 レースごとの結果は大きく振れ、利益を保証するものではありません。</p>
      )}
    </section>
  );
}
