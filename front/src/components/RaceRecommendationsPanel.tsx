import { Link } from "react-router-dom";

import { useLimitedDecisions, useLimitedRace } from "../api/limited";
import { isStale as isTimedStale, useTimedDecisions } from "../api/timed";
import type { WinRankSelection } from "../api/types";
import { formatEv, isStale as isLimitedStale, todayJst } from "../lib/limitedReason";
import { formatPostTime, PLACEHOLDER } from "../lib/format";
import { BUY_LINE } from "../lib/liveEv";
import { dayReason } from "../pages/TimedPage";

/**
 * このレースの参考の買い・候補のまとめ(時点ごと)。
 *
 * 利用者は時刻に関係なくレースの画面を開くので、時点ごとに決まったものを、決まった時点から(発走後も)ここに並べる。
 * 値は各機能の API がそのまま返すものだけを使い、ここでは計算しない。まだ出ていない時点は、いつ決まるかを書く。
 * 詳しい値と注記は、それぞれの欄・画面にある(リンクで案内する)。
 */

type Entry = { horse_number?: number | null; horse_name?: string | null };

const whole = (v: number) => `${Math.round(v * 100)}%`;

function nameOf(entries: Entry[], n: number): string {
  return entries.find((e) => e.horse_number === n)?.horse_name ?? PLACEHOLDER;
}

function Row({ when, title, children, where }: { when: string; title: string; children: React.ReactNode; where: React.ReactNode }) {
  return (
    <tr data-testid="race-rec-row">
      <th scope="row">
        {title}
        <small>{when}</small>
      </th>
      <td>{children}</td>
      <td>{where}</td>
    </tr>
  );
}

function PrevDay({ raceId, raceDate, entries }: { raceId: string; raceDate: string; entries: Entry[] }) {
  const q = useTimedDecisions(raceDate);
  const d = q.error ? undefined : q.data;
  if (q.isLoading) return <>読み込み中…</>;
  if (!d) return <>読み込めませんでした</>;
  if (d.status === "unavailable" || isTimedStale(d)) return <>止まっています(「参考の買い(前日)」の画面に理由があります)</>;
  if (!d.day || d.day.status === "NOT_DECIDED")
    return raceDate < todayJst() ? <>この日は出ていません</> : <>まだ決まっていません(前日 23:30 に決まります)</>;
  if (d.day.status === "UNAVAILABLE") return <>この日は出せません({d.day.reasons.map(dayReason).join("・") || "理由不明"})</>;
  const r = d.races.find((x) => x.race_id === raceId);
  if (!r) return <>このレースは対象外です</>;
  if (r.status === "UNAVAILABLE") return <>このレースは出せません({r.reasons.map(dayReason).join("・")})</>;
  if (!r.pick) return <>該当なし</>;
  const s = r.settlement;
  return (
    <>
      <span className="badge badge--history" data-testid="race-rec-prev">
        単勝 {r.pick.horse_number} 番 {nameOf(entries, r.pick.horse_number)}・予想オッズ {r.pick.O.toFixed(1)} 倍・期待値{" "}
        {r.pick.ev.toFixed(2)}
      </span>
      {s && <small>結果: {s.refund ? "返還" : s.returned > 0 ? `的中(100 円あたり ${s.returned.toLocaleString()} 円)` : "不的中"}</small>}
    </>
  );
}

function NearPost({ raceId, raceDate, entries }: { raceId: string; raceDate: string; entries: Entry[] }) {
  const q = useLimitedRace(raceId, true);
  const day = useLimitedDecisions(raceDate);
  const d = q.error ? undefined : q.data;
  if (q.isLoading) return <>読み込み中…</>;
  if (!d) return <>読み込めませんでした</>;
  if (d.status === "unavailable" && d.reason === "not_decided")
    return raceDate < todayJst() ? <>このレースでは出ていません</> : <>JRDB の直前情報を待っています(発走 30〜3 分前に決まります)</>;
  if (d.status === "unavailable" && d.reason === "acquisition_failed")
    return <>締切までに判断に使える JRDB の直前情報がそろいませんでした</>;
  if (d.status === "unavailable" || isLimitedStale(raceDate, d.heartbeat)) return <>止まっています(下の「直前の期待値」に理由があります)</>;
  const picked = new Set(
    (day.error ? undefined : day.data)?.decisions.find((x) => x.race_id === raceId)?.candidates.map((c) => c.horse_number) ?? [],
  );
  const win = d.horses.filter((h) => h.ev >= BUY_LINE);
  const place = d.place ?? [];
  return (
    <>
      {d.decided_at && <small>{formatPostTime(d.decided_at)} の判断・そのときのオッズの値</small>}
      {win.length === 0 && place.length === 0 && <>期待値 {BUY_LINE.toFixed(1)} 以上の馬はいません</>}
      {win.map((h) => (
        <span key={`w${h.horse_number}`} className="badge badge--history" data-testid="race-rec-near-win">
          単勝 {h.horse_number} 番 {nameOf(entries, h.horse_number)}・{h.odds.toFixed(1)} 倍・期待値 {formatEv(h.ev)}
          {picked.has(h.horse_number) && "・限定運用の候補"}
          {h.volatile && "・30 倍以上で振れが大きい"}
        </span>
      ))}
      {place.map((h) => (
        <span key={`p${h.horse_number}`} className="badge badge--history" data-testid="race-rec-near-place">
          複勝 {h.horse_number} 番 {nameOf(entries, h.horse_number)}・{h.place_odds_low.toFixed(1)} 倍(下限)・期待値{" "}
          {formatEv(h.ev)}
        </span>
      ))}
    </>
  );
}

function ThirtyMin({ raceId, raceDate, entries }: { raceId: string; raceDate: string; entries: Entry[] }) {
  const q = useLimitedRace(raceId, true, "t30");
  const d = q.error ? undefined : q.data;
  if (q.isLoading) return <>読み込み中…</>;
  if (!d) return <>読み込めませんでした</>;
  if (d.status === "unavailable" && d.reason === "not_decided")
    return raceDate < todayJst() ? <>このレースでは出ていません</> : <>取得待ち(発走 30 分前の JRA 公式オッズが届くと決まります)</>;
  if (d.status === "unavailable" && d.reason === "auto_fetch_failed")
    return <>JRA 公式データの自動取得に失敗しました。発走 15 分前までに「データ更新」でオッズと馬体重がそろえば判断します</>;
  if (d.status === "unavailable" && d.reason === "awaiting_decision")
    return <>締切までに取得したデータを確認しています</>;
  if (d.status === "unavailable" && d.reason === "acquisition_failed")
    return <>発走 15 分前までに判断に使える JRA 公式オッズと馬体重がそろいませんでした</>;
  if (d.status === "unavailable" || isLimitedStale(raceDate, d.heartbeat)) return <>止まっています</>;
  // 決まった後に新しいオッズが入っていれば、そのオッズで計算し直した値を出す(無ければ判断のときの値)
  const now = d.current.length > 0;
  const win = (now ? d.current : d.horses).filter((h) => h.ev >= BUY_LINE);
  return (
    <>
      {d.odds_at && (
        <small>
          {d.decision_source === "manual_refresh" ? "手動更新で取得した " : ""}
          {formatPostTime(d.odds_at)} のオッズで判断
        </small>
      )}
      {now && d.current_at && <small>{formatPostTime(d.current_at)} のオッズで計算し直した値</small>}
      {win.length === 0 && <>期待値 {BUY_LINE.toFixed(1)} 以上の馬はいません</>}
      {win.map((h) => (
        <span key={`t${h.horse_number}`} className="badge badge--history" data-testid="race-rec-t30-win">
          単勝 {h.horse_number} 番 {nameOf(entries, h.horse_number)}・{h.odds.toFixed(1)} 倍・期待値 {formatEv(h.ev)}
          {h.volatile && "・30 倍以上で振れが大きい"}
        </span>
      ))}
      <small>補正は「発走 30〜3 分前」と同じで、使うオッズと馬体重の時点だけが早い版です</small>
    </>
  );
}

function Fifteen({ selection, loading, entries }: { selection: WinRankSelection | null | undefined; loading: boolean; entries: Entry[] }) {
  if (loading) return <>読み込み中…</>;
  if (!selection) return <>読み込めませんでした</>;
  if (selection.status === "pending") return <>まだ決まっていません(発走 15 分前に決まります)</>;
  if (selection.status === "unavailable") return <>このレースでは出せません</>;
  const c = selection.candidates ?? [];
  if (c.length === 0) return <>{selection.status === "expired" ? "判定の記録はもうありません" : "該当なし"}</>;
  return (
    <>
      {selection.observed_at && <small>{formatPostTime(selection.observed_at)} のオッズでの判定</small>}
      {c.map((h) => (
        <span key={h.horse_id} className="badge badge--history" data-testid="race-rec-15">
          単勝 {h.horse_number} 番 {nameOf(entries, h.horse_number)}・{h.official_win_odds.toFixed(1)} 倍・期待回収率{" "}
          {whole(h.expected_return)}
        </span>
      ))}
    </>
  );
}

export function RaceRecommendationsPanel({
  raceId,
  raceDate,
  entries,
  selection,
  selectionLoading,
}: {
  raceId: string;
  raceDate: string;
  entries: Entry[];
  selection: WinRankSelection | null | undefined;
  selectionLoading: boolean;
}) {
  return (
    <section className="panel race-recs" aria-labelledby="race-recs-title" data-testid="race-recs">
      <h2 id="race-recs-title">このレースの参考の買い・候補(時点ごと)</h2>
      <p className="note">
        時点ごとに決まった参考の買い・候補を、決まった後は発走後もここに並べます。値は、それぞれの判断のときのものです。
        発走 30 分前・30〜3 分前は、単勝は期待値 {BUY_LINE.toFixed(1)} 以上、複勝は 1.2 以上の馬だけを並べます。全頭の期待値は出走表の「期待値」の列にあります。利益は保証されません。朝(8 時・10 時)に決まるものはありません。
      </p>
      <div className="table-scroll">
        <table className="race-recs-table">
          <thead>
            <tr>
              <th>時点</th>
              <th>参考の買い・候補</th>
              <th>詳しく</th>
            </tr>
          </thead>
          <tbody>
            <Row title="前日" when="前日 23:30 に決まる" where={<Link to={`/timed?date=${raceDate}`}>参考の買い(前日)の画面</Link>}>
              <PrevDay raceId={raceId} raceDate={raceDate} entries={entries} />
            </Row>
            <Row title="発走 30 分前" when="JRA 公式の馬体重とオッズで決まる。自動取得に失敗したときは発走 15 分前まで手動更新で補えます" where={<a href="#live-roi-title">下の「直前の期待値」</a>}>
              <ThirtyMin raceId={raceId} raceDate={raceDate} entries={entries} />
            </Row>
            <Row title="発走 30〜3 分前" when="JRDB の直前情報で決まる" where={<a href="#live-roi-title">下の「直前の期待値」</a>}>
              <NearPost raceId={raceId} raceDate={raceDate} entries={entries} />
            </Row>
            <Row title="発走 15 分前" when="JRA 公式オッズで決まる" where={<a href="#purchase-candidates-title">下の「単勝候補」</a>}>
              <Fifteen selection={selection} loading={selectionLoading} entries={entries} />
            </Row>
          </tbody>
        </table>
      </div>
    </section>
  );
}
