import type { RaceDetail, WinRankSelection } from "../api/types";
import { formatNum, formatPct, formatPostTime } from "../lib/format";

const UNAVAILABLE: Record<string, string> = {
  evidence_invalid: "保存された予測とオッズを照合できませんでした。",
  field_changed: "出走馬が変わったため、購入候補を表示できません。",
  odds_changed: "判定後にオッズが変わったため、購入候補を表示できません。",
  post_time_changed: "発走時刻が変わったため、購入候補を表示できません。",
  outside_slot: "15分前の判定枠内に記録が保存されませんでした。",
  outside_scope: "このレースでは単勝15分前の判定を利用できません。",
};

export function PurchaseCandidatesPanel({
  race,
  selection,
  isActive,
  isLoading,
  failed,
}: {
  race: RaceDetail;
  selection: WinRankSelection | null | undefined;
  isActive: boolean;
  isLoading: boolean;
  failed: boolean;
}) {
  const entries = new Map(race.horses.filter((horse) => horse.entry_status === "started")
    .map((horse) => [horse.horse_id, horse]));
  const candidates = isActive ? (selection?.candidates ?? []).filter((horse) =>
    entries.get(horse.horse_id)?.horse_number === horse.horse_number,
  ) : [];
  const status = race.has_results || (selection?.status === "evaluated" && !isActive)
    ? "expired"
    : selection?.status;

  return (
    <section className="panel purchase-candidates" aria-labelledby="purchase-candidates-title">
      <div className="purchase-candidates__header">
        <h2 id="purchase-candidates-title">単勝候補</h2>
        <span className="note">発走15分前</span>
      </div>
      <div aria-live="polite">
        {status === "expired" ? (
          <p className="note">このレースの購入候補の表示は終了しました。</p>
        ) : isLoading ? (
          <p className="note">購入判定を読み込み中…</p>
        ) : failed || !selection ? (
          <p className="note">購入判定を取得できませんでした。</p>
        ) : status === "pending" ? (
          <p className="note">発走15分前から判定します。</p>
        ) : status === "unavailable" ? (
          <p className="note">{UNAVAILABLE[selection.reason ?? ""] ?? "判定に使えるJRA公式オッズと予測を確認できません。"}</p>
        ) : candidates.length === 0 ? (
          <p className="note">購入条件に該当する馬はありません。</p>
        ) : (
          <>
            <p className="purchase-candidates__count">{candidates.length}頭が条件に該当</p>
            <ul className="purchase-candidates__list" aria-label="単勝の候補馬">
              {candidates.map((horse) => (
                <li key={horse.horse_id} className="purchase-candidates__row">
                  <div className="purchase-candidates__horse">
                    <strong>{horse.horse_number}番 {entries.get(horse.horse_id)?.horse_name}</strong>
                  </div>
                  <dl className="purchase-candidates__metrics">
                    <div><dt>予測順位</dt><dd>{horse.model_rank}位</dd></div>
                    <div><dt>JRA単勝人気</dt><dd>{horse.market_rank}番人気</dd></div>
                    <div><dt>判定時オッズ</dt><dd>{formatNum(horse.official_win_odds, 1)}倍</dd></div>
                    <div><dt>期待回収率</dt><dd>{formatPct(horse.expected_return)}</dd></div>
                  </dl>
                </li>
              ))}
            </ul>
            <div className="purchase-candidates__timing">
              {selection.observed_at && <span>JRA公式オッズ取得 {formatPostTime(selection.observed_at)}</span>}
              {selection.expires_at && <span>表示期限 {formatPostTime(selection.expires_at)}</span>}
              <a href="#roi-purchase-title">購入記録へ</a>
            </div>
            <details className="purchase-candidates__evidence">
              <summary>購入条件と過去の検証結果</summary>
              <p className="note">予測勝率 × 判定時のJRA単勝オッズが120%超、予測勝率が全頭中3位以内、予測順位が単勝人気より3つ以上上位。</p>
              <p className="note">芝・ダートの過去検証での回収率は107.6%（2018〜2026年、JRDB、1,139点、95%区間85.9〜130.0%）。</p>
            </details>
          </>
        )}
      </div>
    </section>
  );
}
