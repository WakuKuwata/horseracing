import { Link, useParams } from "react-router-dom";

import { useAttention, useMarketEv, useMorningForecast, usePurchaseCandidates, useRace, useRaceChaos } from "../api/queries";
import { AttentionNote } from "../components/AttentionNote";
import { AttentionRulesPanel } from "../components/AttentionRulesPanel";
import { EveForecastPanel } from "../components/EveForecastPanel";
import { ExpectedReturnNote } from "../components/ExpectedReturnNote";
import { ForecastSummary } from "../components/ForecastSummary";
import { HorseEntriesTable } from "../components/HorseEntriesTable";
import { LiveRoiPanel } from "../components/LiveRoiPanel";
import { OddsPanel } from "../components/OddsPanel";
import { PurchaseCandidatesPanel } from "../components/PurchaseCandidatesPanel";
import { RaceChaosPanel } from "../components/RaceChaosPanel";
import { RaceRecommendationsPanel } from "../components/RaceRecommendationsPanel";
import { RefreshButton } from "../components/RefreshButton";
import { RoiPurchaseRecord } from "../components/RoiPurchaseRecord";
import { StableForecastPanel } from "../components/StableForecastPanel";
import { QueryStateView } from "../components/StateView";
import { formatJstDateTime, PLACEHOLDER } from "../lib/format";
import type { MarketEvAvailable, MarketEvResponse, MorningForecastResponse } from "../api/types";
import { isMorning8, isStableForecast, bodyWeightReadAt } from "../lib/roiSource";
import { useBeforePurchaseCutoff } from "../lib/useBeforePurchaseCutoff";
import { useForecastMarks } from "../lib/useForecastMarks";
import { useForecastLiveRefresh } from "../lib/useForecastLiveRefresh";
import { venueName } from "../lib/venues";
import { MARKET_RATIO_NOTE } from "../lib/marketRatio";
import { useLiveEv } from "../lib/liveEv";

export function RaceDetailPage() {
  const { raceId = "" } = useParams();
  return <RaceDetailContent key={raceId} raceId={raceId} />;
}

/** A stored ROI prediction that belongs to this race and names exactly today's started horses
 *  (id and number, no duplicates). Anything else cannot be shown as the current prediction. */
function isCurrentForField(
  ev: MarketEvResponse | MorningForecastResponse | undefined,
  raceId: string,
  started: { horse_id: string; horse_number?: number | null }[],
): ev is MarketEvAvailable {
  if (ev?.status !== "available" || ev.race_id !== raceId || started.length === 0) return false;
  const byId = new Map(ev.horses.map((h) => [h.horse_id, h]));
  return ev.horses.length === started.length && byId.size === started.length
    && new Set(started.map((h) => h.horse_id)).size === started.length
    && started.every((h) => byId.has(h.horse_id)
      && (byId.get(h.horse_id)?.horse_number ?? null) === (h.horse_number ?? null));
}

/** Where the shown ROI prediction came from: an automatic time slot, the eight-o'clock view
 *  (Feature 208, display only), or the stored prediction. */
function roiSourceLabel(logicVersion: string): string {
  if (isMorning8(logicVersion)) return "自動予測(8時)";
  const slot = /^jrdb-stable-slot-v1;(ten_am|t(\d+));/.exec(logicVersion);
  if (!slot) return "保存済みの市場連動予測";
  return slot[1] === "ten_am" ? "自動予測(10時)" : `自動予測(発走${slot[2]}分前)`;
}

function RaceDetailContent({ raceId }: { raceId: string }) {
  const raceQuery = useRace(raceId);
  const track = raceQuery.data?.track_type;
  const obstacle = track === "障" || track === "障害";
  const flatReady = !!raceQuery.data && !obstacle;
  useForecastLiveRefresh(raceId, raceQuery.data);
  const purchaseCandidates = usePurchaseCandidates(raceId, flatReady);
  const selection = !purchaseCandidates.isError && purchaseCandidates.data?.race_id === raceId
    ? purchaseCandidates.data.win_rank_selection
    : undefined;
  const beforeCutoff = useBeforePurchaseCutoff(selection?.expires_at);
  const rankCandidatesActive = beforeCutoff && selection?.status === "evaluated" && !raceQuery.data?.has_results;
  const marketEvQuery = useMarketEv(raceId, flatReady);
  // 補正モデルの期待値(発走 30 分前・直前)。出走表の列とサマリーに出す
  const liveEv = useLiveEv(raceId, raceQuery.data?.race_date, flatReady);
  const started = raceQuery.data?.horses.filter((h) => h.entry_status === "started") ?? [];
  // Two candidates: the automatic time-slot record (10 o'clock / T-90…T-5) and the stored market
  // prediction (`/market-ev`, rewritten by データ更新). Each is checked against today's field before
  // choosing, so a missing or stale slot record no longer hides a valid stored prediction.
  const slotMarketEv = !purchaseCandidates.isError && purchaseCandidates.data?.race_id === raceId
    ? purchaseCandidates.data.market_ev ?? undefined : undefined;
  const storedMarketEv = !marketEvQuery.isError ? marketEvQuery.data : undefined;
  // Feature 208: the eight-o'clock view comes last — only when neither a slot record nor a stored
  // prediction is valid for today's field. It is display only and never a judgment record.
  const morningQuery = useMorningForecast(raceId, flatReady);
  const morningForecast = !morningQuery.isError ? morningQuery.data : undefined;
  const slotValid = isCurrentForField(slotMarketEv, raceId, started);
  const storedValid = isCurrentForField(storedMarketEv, raceId, started);
  const morningValid = isCurrentForField(morningForecast, raceId, started);
  const effectiveMarketEv: MarketEvResponse | undefined = slotValid ? slotMarketEv : storedValid ? storedMarketEv
    : morningValid ? morningForecast : (slotMarketEv ?? storedMarketEv);
  const marketEvError = slotValid || storedValid || morningValid ? null : (marketEvQuery.error ?? null);
  const marketEvLoading = !slotValid && !storedValid && !morningValid && !effectiveMarketEv
    && (marketEvQuery.isLoading || purchaseCandidates.isLoading || morningQuery.isLoading);
  const storedRoi = effectiveMarketEv?.status === "available" ? effectiveMarketEv : null;
  const fieldMatches = isCurrentForField(storedRoi ?? undefined, raceId, started);
  const currentRoi = !marketEvError && fieldMatches ? storedRoi : null;
  // The JRDB stable forecast (a sealed slot or the 8時 view): attention conditions come from another
  // prediction, so they are never laid over it.
  const stableRoi = isStableForecast(currentRoi?.logic_version);
  const morningRoi = isMorning8(currentRoi?.logic_version);
  const bodyWeightAt = bodyWeightReadAt(currentRoi?.logic_version);
  const attentionQuery = useAttention(raceId, flatReady);
  const { marks, error: marksError, setMark } = useForecastMarks(raceId);
  // B9: the 084 chaos readout (market-only) comes from its own endpoint, so the ROI view shows it
  // without touching the legacy /predictions response.
  const chaosQuery = useRaceChaos(raceId, flatReady);
  const marksNote = (
    <p className="note forecast-storage-note">
      自分の印はこのブラウザに自動保存されます。他の端末とは共有されません。
      ◎ 本命 ／ ○ 対抗 ／ ▲ 単穴 ／ △ 連下 ／ ☆ 注目 ／ 消 見送り
    </p>
  );

  return (
    <section>
      <div className="detail-topbar">
        <Link to="/">← レース一覧</Link>
        <div className="detail-actions">
          <RefreshButton raceId={raceId} raceDate={raceQuery.data?.race_date} disabled={raceQuery.isLoading} />
        </div>
      </div>

      <div className="panel">
        <QueryStateView
          isLoading={raceQuery.isLoading}
          error={raceQuery.error ?? null}
          data={raceQuery.data}
          loadingLabel="レース情報を読み込み中…"
        >
          {(r) => (
            <>
              <h2 className="race-title">
                {(r.race_name ?? "").replace(/\*+$/, "") || r.race_class || PLACEHOLDER}
              </h2>
              <div className="race-meta">
                <span>{r.race_date ?? PLACEHOLDER}</span>
                <span>{venueName(r.venue_code)} {r.race_number ?? ""}R</span>
                <span>{r.race_class ?? PLACEHOLDER}</span>
                <span>{r.track_type ?? ""}{r.distance != null ? ` ${r.distance}m` : ""}</span>
                <span>{r.horses.length}頭</span>
              </div>
            </>
          )}
        </QueryStateView>
      </div>

      {obstacle && raceQuery.data && (
        <>
          {raceQuery.data.race_date && (
            <StableForecastPanel raceId={raceId} raceDate={raceQuery.data.race_date}
              entries={raceQuery.data.horses} modelVersionPrefix="jrdb-stable-pl-obstacle-" />
          )}
          <section className="panel" aria-labelledby="obstacle-entries-title">
            <h2 id="obstacle-entries-title">出走表・自分の印</h2>
            {marksNote}
            {marksError && <p className="note" role="status">{marksError}</p>}
            <HorseEntriesTable variant="forecast" entriesOnly entries={raceQuery.data.horses}
              predictions={[]} marks={marks} onMarkChange={setMark} />
          </section>
        </>
      )}

      {/* 時点ごとの参考の買い・候補のまとめ: 決まった後は発走後も出す(利用者は時刻に関係なくレースを開く) */}
      {flatReady && raceQuery.data?.race_date && (
        <RaceRecommendationsPanel
          raceId={raceId}
          raceDate={raceQuery.data.race_date}
          entries={raceQuery.data.horses}
          selection={purchaseCandidates.isError || purchaseCandidates.data?.race_id !== raceId ? undefined : selection}
          selectionLoading={purchaseCandidates.isLoading}
        />
      )}

      {flatReady && raceQuery.data && (
        <PurchaseCandidatesPanel
          race={raceQuery.data}
          selection={selection}
          isActive={rankCandidatesActive}
          isLoading={purchaseCandidates.isLoading}
          failed={purchaseCandidates.isError}
        />
      )}

      {/* 222: 発走の数十分前のオッズと期待値で見る、過去の回収率 */}
      {flatReady && raceQuery.data && (
        <LiveRoiPanel raceId={raceId} raceDate={raceQuery.data.race_date} entries={raceQuery.data.horses} />
      )}

      {!obstacle && <section className="panel roi-overview" aria-labelledby="roi-overview-title">
        <div className="roi-overview__heading">
          <h2 id="roi-overview-title">予想・出走表</h2>
          <span className="badge">{stableRoi || (!currentRoi) ? "市場との差は回収率ではありません" : "期待回収率は検証中"}</span>
        </div>
        <p className="note">
          {morningRoi
            ? "発走前の自動予測がまだないため、JRDBモデルの勝率と、8時に取得したJRA公式オッズから出した市場の確率との差(市場との差)を表示します。連対率・3着以内率も同じモデルで計算しています。"
            : stableRoi
            ? "JRDBモデルの勝率と、判定時のJRA公式オッズから出した市場の確率との差(市場との差)を表示します。連対率・3着以内率も同じモデルで計算しています。"
            : "ROI勝率と単勝の期待回収率を見比べ、自分の印を付けて予想できます。2着以内・3着以内は、それぞれ別に学習した独立モデルの推定です。着内予測の回収率は検証中です。"}
        </p>
        <div className="forecast-toolbar">
          <div className="forecast-model-status" aria-live="polite">
            {marketEvLoading && <p className="note">ROI予測を読み込み中…</p>}
            {effectiveMarketEv?.status === "unavailable" && <p className="note">当日のROI予測は未計算または再計算待ちです。</p>}
            {marketEvError && (
              <p className="note">ROI予測を取得できませんでした（HTTP {marketEvError.status}）。出走表と印付けは引き続き使えます。</p>
            )}
            {currentRoi && (
              <p className="note" data-testid="forecast-model-info">
                {stableRoi ? "予想勝率" : "ROI勝率"}: {currentRoi.model_version}
                {" ／ 種別: "}{roiSourceLabel(currentRoi.logic_version)}
                {bodyWeightAt && <>{" ／ 馬体重: "}{formatJstDateTime(bodyWeightAt) ?? PLACEHOLDER}時点を反映</>}
                {" ／ 計算日時: "}{formatJstDateTime(currentRoi.computed_at) ?? PLACEHOLDER}
                {morningRoi && "odds_official_at" in currentRoi && typeof currentRoi.odds_official_at === "string"
                  && <>{" ／ オッズ: "}{formatJstDateTime(currentRoi.odds_official_at) ?? PLACEHOLDER}時点</>}
              </p>
            )}
            {currentRoi && bodyWeightAt && (
              <p className="note">勝率・連対率・3着以内率は、公表された馬体重を入れて計算し直した値です。購入候補は朝の予測で決めたままです。</p>
            )}
            {storedRoi && !marketEvError && !fieldMatches && <p className="note" data-testid="roi-field-pending">出走構成が変わったため、ROI予測の再計算待ちです。</p>}
          </div>
        </div>
        {marksNote}
        {marksError && <p className="note" role="status">{marksError}</p>}
        <QueryStateView
          isLoading={raceQuery.isLoading}
          error={raceQuery.error ?? null}
          data={raceQuery.data}
          isEmpty={(d) => d.horses.length === 0}
          loadingLabel="出走表を読み込み中…"
          emptyMessage="出走馬の情報がありません"
        >
          {(r) => (
            <>
              <EveForecastPanel
                raceId={raceId} raceDate={r.race_date ?? null} entries={r.horses}
                currentRoiReady={!!currentRoi}
              >
                {(eveHorses) => (
                  <>
                    <ForecastSummary
                      raceId={raceId}
                      entries={r.horses}
                      marketEv={effectiveMarketEv}
                      eveHorses={eveHorses}
                      marketEvLoading={marketEvLoading}
                      marketEvFailed={!!marketEvError}
                      liveEv={liveEv}
                    />
                    <details className="forecast-notes" open={effectiveMarketEv?.status !== "available" || !!marketEvError || !!attentionQuery.error}>
                      <summary>{stableRoi || (eveHorses && !currentRoi) ? "市場との差の説明と計算時刻" : "期待回収率・注目条件の説明と計算時刻"}</summary>
                      {eveHorses && !currentRoi ? (
                        <p className="note">
                          {eveHorses.some((horse) => horse.win_odds != null)
                            ? MARKET_RATIO_NOTE
                            : "市場との差は、JRA単勝オッズを使った予測の計算後に表示します。"}
                        </p>
                      ) : (
                        <ExpectedReturnNote
                          marketEv={storedRoi && !fieldMatches
                            ? { status: "unavailable", race_id: raceId, reason: "field_changed", threshold: storedRoi.threshold }
                            : effectiveMarketEv}
                          isLoading={marketEvLoading}
                          error={marketEvError ?? null}
                        />
                      )}
                      <p className="note" data-testid="prospective-link">
                        <Link to="/market-ev/prospective">発走前オッズでの前向き現況(公式払戻で精算)を見る</Link>
                        {morningRoi && "(8時の表示は集計の対象外です)"}
                      </p>
                      {!stableRoi && <AttentionNote error={attentionQuery.error ?? null} isLoading={attentionQuery.isLoading} />}
                    </details>
                    <HorseEntriesTable
                      variant="forecast"
                      entries={r.horses}
                      predictions={[]}
                      eveHorses={eveHorses}
                      marketEv={currentRoi}
                      attention={stableRoi ? undefined : attentionQuery.data}
                      winRankCandidates={rankCandidatesActive ? selection.candidates : undefined}
                      marks={marks}
                      onMarkChange={setMark}
                      liveEv={liveEv}
                    />
                  </>
                )}
              </EveForecastPanel>
              <p className="table-hint">
                初期表示は表示中の単勝オッズの低い順（オッズがない場合は馬番順）です。
                列見出しで並び替えできます。勝率・期待回収率は最初のクリックで高い順に表示します。
                狭い画面では表を横にスクロールできます。
                {!stableRoi && attentionQuery.data?.status === "available" && "注目条件の「▸」で注目条件の内訳を表示。"}
              </p>
              {!stableRoi && <AttentionRulesPanel />}
              {/* B9: 上位3着の荒れ度(084・市場 q のみ)— 予測モデルとは無関係なので主画面に置く。
                  注目条件の一覧は表のヒントの直後(138 FR)なので、その後ろに置く。 */}
              <RaceChaosPanel
                chaos={chaosQuery.data?.race_chaos}
                isLoading={chaosQuery.isLoading}
                error={chaosQuery.error ?? null}
              />
              <p className="table-hint" data-testid="roi-odds-context">
                期待回収率は{morningRoi ? "8時に取得したJRA公式単勝オッズ" : stableRoi ? "判定枠で取得したJRA公式単勝オッズ" : "予測に使った単勝オッズ"}が基準です。
                計算済みの場合、使用したオッズの取得時刻と計算時刻を上の注記に表示しています。
              </p>
            </>
          )}
        </QueryStateView>
      </section>}

      {/* B6: record the actual purchase/skip from the ROI view (106 stream; no recommendation). */}
      {raceQuery.data && (
        <RoiPurchaseRecord
          raceId={raceId}
          raceDate={raceQuery.data.race_date ?? undefined}
          horseNumbers={raceQuery.data.horses
            .map((h) => h.horse_number)
            .filter((n): n is number => typeof n === "number")}
          hasResults={raceQuery.data.has_results === true}
        />
      )}

      <section aria-label="オッズ">
        <OddsPanel raceId={raceId} />
      </section>
    </section>
  );
}
