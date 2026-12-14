import { Link, useSearchParams } from "react-router-dom";

import { useLimitedDecisions, type LimitedDecision, type LimitedReason, type LimitedRecord } from "../api/limited";

/**
 * 参考候補(限定運用)`/limited`。過去データだけの検証で合格した単勝の型(limited-v1)が、
 * 発走 3〜30 分前のオッズ(JRDB 直前情報)で選んだ馬を、発走前に公開した分だけ並べる。
 * お金を動かす導線は置かない。注記は常に出す。停止中は理由だけを出し、候補は出さない。
 */

export const REASON_LABEL: Record<LimitedReason, string> = {
  not_generated: "まだ計算していません",
  invalid_file: "記録が読めないため表示を止めています",
  stale: "計算が止まっているため表示を止めています",
  integrity_failed: "モデルやコードが固定したものと一致しないため表示を止めています",
  input_incomplete: "当日の JRDB の出走馬データがそろっていないため、この日は表示を止めています",
  no_model_for_year: "この年のモデルがまだ登録されていないため表示を止めています(年替わりの準備中)",
  job_error: "計算の途中でエラーが起きたため表示を止めています",
};

/** 停止の内訳のうち、画面に添えてよいものだけを日本語にする(年と欠けの件数) */
export function reasonDetail(detail: string[] | undefined): string | null {
  const parts = (detail ?? []).flatMap((d) => {
    const year = /^NO_MODEL_FOR_YEAR:(\d{4})$/.exec(d);
    if (year) return [`${year[1]} 年`];
    const ukc = /^INPUT_UKC_INCOMPLETE:(\d+)\/(\d+)$/.exec(d);
    if (ukc) return [`馬の基本データが ${ukc[2]} 頭中 ${ukc[1]} 頭欠けています`];
    return [];
  });
  return parts.length ? parts.join("・") : null;
}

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
        {d.candidates.length === 0
          ? "該当なし"
          : d.candidates.map((c) => (
              <span key={c.horse_number} className="badge badge--history" data-testid="limited-candidate">
                {c.horse_number} 番 {c.odds.toFixed(1)} 倍・推定勝率 {pct(c.p)}・期待値 {c.ev.toFixed(2)}
              </span>
            ))}
      </td>
    </tr>
  );
}

const STALE_MS = 10 * 60 * 1000;

export function todayJst(now: Date = new Date()): string {
  return new Date(now.getTime() + 9 * 3600 * 1000).toISOString().slice(0, 10);
}

/** 当日の候補は、計算の heartbeat が 10 分以内のときだけ描く(API と同じ規則を画面でも守る)。 */
export function isStale(date: string, heartbeat: string | null, now: Date = new Date()): boolean {
  if (date < todayJst(now)) return false;
  return heartbeat === null || now.getTime() - new Date(heartbeat).getTime() > STALE_MS;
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
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>レース</th>
                  <th>発走</th>
                  <th>判断に使ったオッズ</th>
                  <th>期待値 1 を超えた馬</th>
                </tr>
              </thead>
              <tbody>
                {data.decisions.map((d) => (
                  <DecisionRow key={d.race_id} d={d} />
                ))}
              </tbody>
            </table>
          </div>
        ))}
      {data?.record && <RecordBox rec={data.record} />}
    </main>
  );
}
