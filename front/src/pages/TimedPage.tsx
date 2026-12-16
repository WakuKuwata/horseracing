import { Link, useSearchParams } from "react-router-dom";

import {
  isStale,
  racePicks,
  useTimedDecisions,
  type TimedDay,
  type TimedHistory,
  type TimedPick,
  type TimedRace,
  type TimedReason,
  type TimedRecord,
  type TimedSettlement,
} from "../api/timed";

/**
 * 参考の買い(前日)`/timed`(specs/211)。前日 23:30 の締切で、JRDB の前日の予想オッズと補正から選んだ馬を並べる。
 * 選び方はその年の規則(API の rule・注記)に従う。1 頭の規則なら 1 頭、全頭の規則なら条件を満たす馬をすべて。
 * お金を動かす導線は置かない。注記と過去の成績表は常に出す。停止中は理由だけを出し、判断は出さない。
 */

export const REASON_LABEL: Record<TimedReason, string> = {
  not_generated: "まだ計算していません",
  invalid_file: "記録が読めないため表示を止めています",
  stale: "整合の監視が止まっているため表示を止めています",
  integrity_failed: "モデルやコードが固定したものと一致しないため表示を止めています",
  no_model_for_year: "この年のモデルがまだ登録されていないため表示を止めています(年替わりの準備中)",
  job_error: "計算の途中でエラーが起きたため表示を止めています",
  lock_changed: "モデルの登録を切り替えている途中のため表示を止めています(次の監視で戻ります)",
};

const RACE_REASON: Record<string, string> = {
  O_MISSING: "予想オッズの欠けた馬がいる",
  UKC_MISSING: "馬の基本データが欠けている",
  FEATURE_INF: "入力に異常な値がある",
  F_NONFINITE: "補正が計算できない",
  FIELD_UNDER_5: "5 頭未満",
  KEYS_DUPLICATED: "馬番の重複",
  POST_UNKNOWN: "発走時刻が不明",
  KYI_MISSING_RACE: "このレースの JRDB データが無い",
  KYI_INCOMPLETE: "JRDB の出走予定馬がそろっていない",
  BAC_MISSING_RACE: "このレースの番組データが無い",
  MISSED_DECIDE_WINDOW: "締切(23:30)から 30 分の間に判断できなかった",
};

export function dayReason(r: string): string {
  const input = /^INPUT_MISSING:(\w+)$/.exec(r);
  if (input) return `前日 23:30 までに JRDB の ${input[1]} が届かなかった`;
  const sed = /^HISTORY_SED_MISSING:(.+)$/.exec(r);
  if (sed) return `過去走のデータ(${sed[1]})がそろっていない`;
  if (r.startsWith("HISTORY_CHECK_FAILED")) return "過去走のデータがそろっているか確かめられなかった";
  const nobet = /^NO_BET_YEAR:(\d+)$/.exec(r);
  if (nobet) return `${nobet[1]} 年は買いを出さない年`;
  return RACE_REASON[r] ?? r;
}

const time = (iso: string) =>
  new Date(iso).toLocaleTimeString("ja-JP", { hour: "2-digit", minute: "2-digit", timeZone: "Asia/Tokyo" });
const stamp = (iso: string) =>
  new Date(iso).toLocaleString("ja-JP", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit", timeZone: "Asia/Tokyo" });
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const yen = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(Math.round(v)).toLocaleString()} 円`;

function venueRace(raceId: string): string {
  return `${raceId.slice(4, 6)} 場 ${Number(raceId.slice(10, 12))}R`;
}

function Notes({ notes }: { notes: string[] }) {
  return (
    <div className="note" data-testid="timed-notes">
      {notes.map((n) => (
        <p key={n}>{n}</p>
      ))}
    </div>
  );
}

function HistoryBox({ h }: { h: TimedHistory }) {
  const years = h.by_year.length;
  return (
    <section data-testid="timed-history">
      <h3>過去の成績(研究の値・{h.period})</h3>
      <p className="note">
        毎年、その前の年までの成績だけで選んだ規則を当てた成績です。{h.bets.toLocaleString()} 点・的中{" "}
        {h.hits.toLocaleString()} 点(的中率 {pct(h.hits / h.bets)})・回収率 {pct(h.roi)}。
      </p>
      <p className="note">
        下限 {pct(h.lower)} は、再利用したデータでの参考の下限です。将来の最低の回収率ではありません。
      </p>
      <p className="note">
        損: 100 円あたり {h.loss_per_100.toFixed(1)} 円。{years} 年(2026 年は 11/8 までの途中の年)で 1 年あたり平均 約{" "}
        {Math.round((h.bets * h.loss_per_100) / years / 100) * 100} 円の損(年 約 {Math.round(h.bets / years / 100) * 100} 点)。
      </p>
      <p className="note">
        対照の回収率: 同じ年・同じオッズ上限の全馬 {pct(h.controls_roi.C1 ?? NaN)}/同じレースを人気順に同じ頭数{" "}
        {pct(h.controls_roi.C2 ?? NaN)}/補正なしの市場だけのモデル {pct(h.controls_roi.C3 ?? NaN)}。
      </p>
      <details>
        <summary>年別の回収率</summary>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>年</th>
                <th>点数</th>
                <th>的中</th>
                <th>回収率</th>
              </tr>
            </thead>
            <tbody>
              {h.by_year.map((y) => (
                <tr key={y.year}>
                  <td>{y.year}</td>
                  <td>{y.bets.toLocaleString()}</td>
                  <td>{y.hits.toLocaleString()}</td>
                  <td>{pct(y.roi)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

function RecordBox({ rec }: { rec: TimedRecord }) {
  return (
    <section data-testid="timed-record">
      <h3>仮想記録(単勝 100 円・監視用)</h3>
      <p className="note">
        {rec.since} から {rec.bets.toLocaleString()} 点・的中 {rec.hits.toLocaleString()} 点・損益 {yen(rec.pnl)}
        {rec.roi !== null && `(回収率 ${pct(rec.roi)})`}・返還 {rec.refunds} 点・未精算 {rec.pending} 点。
      </p>
      <p className="note">
        この記録は監視のためだけのものです。採用・継続・停止の判断には使いません(過去のレースだけで判断します)。
      </p>
    </section>
  );
}

function result(s: TimedSettlement | null | undefined): string {
  return s ? (s.refund ? "返還" : s.returned > 0 ? `的中 ${s.returned.toLocaleString()} 円` : "不的中") : "";
}

function PickBadge({ k }: { k: TimedPick }) {
  return (
    <span className="badge badge--history" data-testid="timed-pick">
      {k.horse_number} 番・予想オッズ {k.O.toFixed(1)} 倍・推定勝率 {pct(k.p)}・r̂ {k.r.toFixed(2)}・期待値 {k.ev.toFixed(2)}
    </span>
  );
}

function RaceRow({ r }: { r: TimedRace }) {
  const picks = racePicks(r);
  const many = picks.length > 1;
  return (
    <tr data-testid="timed-row">
      <td>
        <Link to={`/races/${r.race_id}`}>{venueRace(r.race_id)}</Link>
      </td>
      <td>{r.post_at ? time(r.post_at) : "—"}</td>
      <td>
        {r.status === "UNAVAILABLE" ? (
          <span data-testid="timed-race-unavailable">出せない({r.reasons.map(dayReason).join("・")})</span>
        ) : picks.length === 0 ? (
          "該当なし"
        ) : (
          picks.map((k) => (
            <div key={k.horse_number}>
              <PickBadge k={k} />
            </div>
          ))
        )}
      </td>
      <td>
        {many
          ? picks.map((k) => <div key={k.horse_number}>{`${k.horse_number} 番: ${result(k.settlement) || "未精算"}`}</div>)
          : result(picks[0]?.settlement)}
      </td>
    </tr>
  );
}

function DayHeader({ d, date }: { d: TimedDay; date: string }) {
  if (d.status === "NOT_DECIDED")
    return <p className="note">{date} の判断はまだありません(前日 23:30 の締切で一度だけ出ます)。</p>;
  if (d.status === "NO_BET_YEAR")
    return (
      <p className="note" data-testid="timed-day-nobet">
        {date} は買いを出しません(この年の規則を選ぶ条件を満たす買い方が、前の年までの成績で見つからなかったため)。
      </p>
    );
  if (d.status === "UNAVAILABLE")
    return (
      <p className="note" data-testid="timed-day-unavailable">
        {date} は出せません({d.reasons.map(dayReason).join("・")})。
      </p>
    );
  return (
    <p className="note" data-testid="timed-day">
      {d.decided_at && `${stamp(d.decided_at)} に判断`}
      {d.published_at && `・${stamp(d.published_at)} に公開`}
      {d.after_post && "(事後: この日の最終レースの発走を過ぎました)"}。判断の後に計算し直しません。
    </p>
  );
}

export function TimedPage() {
  const [params] = useSearchParams();
  const q = useTimedDecisions(params.get("date") ?? undefined);
  // 再取得に失敗したら、キャッシュの判断は描かない。開いたままで監視が止まったら、判断は描かない
  const raw = q.error ? undefined : q.data;
  const data =
    raw && raw.status === "available" && isStale(raw)
      ? { ...raw, status: "unavailable" as const, reason: "stale" as const, races: [], day: null }
      : raw;
  return (
    <main className="page" data-testid="timed-page">
      <h2>参考の買い(前日)</h2>
      {q.isLoading && <p className="note">読み込み中…</p>}
      {q.error && <p className="note">読み込めませんでした({q.error.detail})</p>}
      {data && <Notes notes={data.notes} />}
      {data?.status === "unavailable" && data.reason && (
        <p className="note" data-testid="timed-unavailable">
          {REASON_LABEL[data.reason] ?? REASON_LABEL.integrity_failed}
        </p>
      )}
      {data?.status === "available" && data.day && <DayHeader d={data.day} date={data.date} />}
      {data?.status === "available" && data.races.length > 0 && (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>レース</th>
                <th>発走</th>
                <th>{data.rule?.per_race === "all" ? "選んだ馬(判断時の値)" : "選んだ 1 頭(判断時の値)"}</th>
                <th>結果</th>
              </tr>
            </thead>
            <tbody>
              {data.races.map((r) => (
                <RaceRow key={r.race_id} r={r} />
              ))}
            </tbody>
          </table>
        </div>
      )}
      {data?.history && <HistoryBox h={data.history} />}
      {data?.record && <RecordBox rec={data.record} />}
    </main>
  );
}
