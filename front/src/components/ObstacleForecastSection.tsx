import type { RaceDetail } from "../api/types";
import { formatJstDateTime, PLACEHOLDER } from "../lib/format";
import { MARKET_RATIO_DEFINITION } from "../lib/marketRatio";
import { useObstacleForecast } from "../lib/obstacleForecast";
import type { ForecastMark, ForecastMarks } from "../lib/useForecastMarks";
import { ForecastSummary } from "./ForecastSummary";
import { HorseEntriesTable } from "./HorseEntriesTable";

/**
 * 障害レースの「予想・出走表」(2026-12-26 利用者の依頼: 平地と同じ見た目にする)。
 *
 * 予測の表と出走表を分けず、平地と同じサマリーと出走表の部品に障害用モデルの値を入れる。
 * 期待値・参考の買いは平地だけで学習・検証したものなので、障害では出さない。
 */
export function ObstacleForecastSection({ race, marks, marksError, onMarkChange, marksNote }: {
  race: RaceDetail;
  marks: ForecastMarks;
  marksError: string | null;
  onMarkChange: (horseId: string, mark: ForecastMark) => void;
  marksNote: React.ReactNode;
}) {
  const { saved, horses, message } = useObstacleForecast(race.race_id, race.race_date, race.horses);
  return (
    <section className="panel roi-overview" aria-labelledby="roi-overview-title">
      <div className="roi-overview__heading">
        <h2 id="roi-overview-title">予想・出走表</h2>
        <span className="badge">市場との差は回収率ではありません</span>
      </div>
      <p className="note">
        JRDBの障害用モデルの勝率と、JRA公式オッズから出した市場の確率との差(市場との差)を表示します。連対率・3着以内率も同じモデルで計算しています。
        期待値と参考の買いは平地のレースだけで検証したものなので、障害レースでは出していません。
      </p>
      <div className="forecast-toolbar">
        <div className="forecast-model-status" aria-live="polite">
          {message && <p className="note" data-testid="obstacle-forecast-message">{message}</p>}
          {saved && (
            <p className="note" data-testid="forecast-model-info">
              予想勝率: {saved.model_version}
              {" ／ 計算日時: "}{formatJstDateTime(saved.computed_at) ?? PLACEHOLDER}
              {saved.odds_official_at && <>{" ／ オッズ: "}{formatJstDateTime(saved.odds_official_at) ?? PLACEHOLDER}時点</>}
            </p>
          )}
        </div>
      </div>
      {marksNote}
      {marksError && <p className="note" role="status">{marksError}</p>}
      {race.horses.length === 0 ? (
        <div className="state state--empty" data-state="empty">出走馬の情報がありません</div>
      ) : (
        <>
          {horses && (
            <>
              <ForecastSummary raceId={race.race_id} entries={race.horses} stableHorses={horses} />
              <details className="forecast-notes">
                <summary>市場との差の説明と計算時刻</summary>
                <p className="note">
                  {MARKET_RATIO_DEFINITION}
                  {saved?.odds_official_at
                    ? `ここでの市場の確率は、${formatJstDateTime(saved.odds_official_at) ?? PLACEHOLDER} のJRA公式単勝オッズから出しています。出走表の単勝欄は今のオッズです。`
                    : "照合できる発走前のJRA公式オッズがそろい次第、市場との差を表示します。"}
                </p>
              </details>
            </>
          )}
          <HorseEntriesTable
            variant="forecast"
            entries={race.horses}
            predictions={[]}
            stableHorses={horses ?? []}
            marks={marks}
            onMarkChange={onMarkChange}
          />
          <p className="table-hint">
            初期表示は表示中の単勝オッズの低い順（オッズがない場合は馬番順）です。
            列見出しで並び替えできます。勝率は最初のクリックで高い順に表示します。
            狭い画面では表を横にスクロールできます。
          </p>
        </>
      )}
    </section>
  );
}
