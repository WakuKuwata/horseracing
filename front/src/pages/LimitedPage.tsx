import { Link, useSearchParams } from "react-router-dom";

import { useLimitedDecisions, type LimitedCandidate, type LimitedDecision, type LimitedRecord } from "../api/limited";
import { PLACEHOLDER } from "../lib/format";
import { formatEv, isStale, REASON_LABEL, reasonDetail } from "../lib/limitedReason";

/**
 * 参考候補(限定運用)`/limited`。過去データだけの検証で合格した単勝の型(limited-v1)が、
 * 発走 3〜30 分前のオッズ(JRDB 直前情報)で選んだ馬を、発走前に公開した分だけ並べる。
 * お金を動かす導線は置かない。注記は常に出す。停止中は理由だけを出し、候補は出さない。
 */

const time = (iso: string) =>
  new Date(iso).toLocaleTimeString("ja-JP", { hour: "2-digit", minute: "2-digit", timeZone: "Asia/Tokyo" });
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const yen = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(Math.round(v)).toLocaleString()} 円`;

function venueRace(raceId: string): string {
  return `${raceId.slice(4, 6)} 場 ${Number(raceId.slice(10, 12))}R`;
}

function Notes({ notes }: { notes: string[] }) {
  return (
    <div className="note" data-testid="limited-notes">
      {notes.map((n) => (
        <p key={n}>{n}</p>
      ))}
    </div>
  );
}

function RecordBox({ rec }: { rec: LimitedRecord }) {
  return (
    <section data-testid="limited-record">
      <h3>仮想記録(単勝 100 円・監視用)</h3>
      <p className="note">
        {rec.since} から {rec.bets.toLocaleString()} 点・的中 {rec.hits.toLocaleString()} 点・損益 {yen(rec.pnl)}
        {rec.roi !== null && `(回収率 ${pct(rec.roi)})`}・未精算 {rec.pending} 点。
      </p>
      <p className="note">
        この記録は監視のためだけのものです。採用・継続・停止の判断には使いません(過去のレースだけで判断します)。
      </p>
    </section>
  );
}

function Horses({ horses, testId }: { horses: LimitedCandidate[]; testId: string }) {
  if (horses.length === 0) return <>該当なし</>;
  return (
    <>
      {horses.map((c) => (
        <span key={c.horse_number} className="badge badge--history" data-testid={testId}>
          {c.horse_number} 番 {c.odds.toFixed(1)} 倍・補正後の勝率 {pct(c.p)}・期待値 {formatEv(c.ev)}・同じ帯の過去の回収率{" "}
          {Math.round(c.past_roi * 100)}%{c.volatile && "・30 倍以上で振れが大きい"}
        </span>
      ))}
    </>
  );
}

function PlaceHorses({ d }: { d: LimitedDecision }) {
  if (!d.place) return <>{PLACEHOLDER}</>;
  if (d.place_reason) return <>読めません</>;
  if (d.place.length === 0) return <>該当なし</>;
  return (
    <>
      {d.place.map((h) => (
        <span key={h.horse_number} className="badge badge--history" data-testid="limited-place">
          {h.horse_number} 番 複勝 {h.place_odds_low.toFixed(1)} 倍(下限)・期待値 {formatEv(h.ev)}・過去の回収率{" "}
          {Math.round(h.past_roi * 100)}%
        </span>
      ))}
    </>
  );
}

function DecisionRow({ d }: { d: LimitedDecision }) {
  return (
    <tr data-testid="limited-row">
      <td>
        <Link to={`/races/${d.race_id}`}>{venueRace(d.race_id)}</Link>
      </td>
      <td>{time(d.post_at)}</td>
      <td>
        {time(d.tyb_acquired_at)}({d.field} 頭)
      </td>
      <td>
        <Horses horses={d.candidates} testId="limited-candidate" />
      </td>
      <td>
        <Horses horses={d.near} testId="limited-near" />
      </td>
      <td>
        <PlaceHorses d={d} />
      </td>
    </tr>
  );
}

export function LimitedPage() {
  const [params] = useSearchParams();
  const q = useLimitedDecisions(params.get("date") ?? undefined);
  // 再取得に失敗したら、キャッシュの候補は描かない(古い候補を出し続けない)
  const data = q.error ? undefined : q.data;
  const stale = data?.status === "available" && isStale(data.date, data.heartbeat);
  return (
    <main className="page" data-testid="limited-page">
      <h2>参考候補(限定運用)</h2>
      {q.isLoading && <p className="note">読み込み中…</p>}
      {q.error && <p className="note">読み込めませんでした({q.error.detail})</p>}
      {data && <Notes notes={data.notes} />}
      {data?.status === "unavailable" && data.reason && (
        <p className="note" data-testid="limited-unavailable">
          {REASON_LABEL[data.reason] ?? REASON_LABEL.integrity_failed}
          {reasonDetail(data.detail) && `(${reasonDetail(data.detail)})`}
        </p>
      )}
      {stale && (
        <p className="note" data-testid="limited-unavailable">
          {REASON_LABEL.stale}
        </p>
      )}
      {data?.status === "available" &&
        !stale &&
        (data.decisions.length === 0 ? (
          <p className="note">{data.date} の判断はまだありません(発走 3〜30 分前のオッズが届いてから出ます)。</p>
        ) : (
          <>
            <p className="note" data-testid="limited-past-roi-note">
              「同じ帯の過去の回収率」は、期待値が近い多くの馬を 2003 年から 2026 年 11 月まで 100 円ずつ買った場合の平均です。
              1 レースごとの結果は大きく振れます。全頭の値はレースのページにあります。
              複勝は期待値 1.2 以上の帯だけが過去 90% 以上でした(判断のときの複勝オッズは払戻の下限で、締切までに大きく動きます)。
            </p>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>レース</th>
                    <th>発走</th>
                    <th>判断に使ったオッズ</th>
                    <th>期待値 1 を超えた馬</th>
                    <th>期待値 0.9〜1 の馬(過去に 90% 以上戻った帯)</th>
                    <th>複勝の期待値 1.2 以上の馬</th>
                  </tr>
                </thead>
                <tbody>
                  {data.decisions.map((d) => (
                    <DecisionRow key={d.race_id} d={d} />
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ))}
      {data?.record && <RecordBox rec={data.record} />}
    </main>
  );
}
