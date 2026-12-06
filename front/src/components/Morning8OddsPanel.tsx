import { useQuery } from "@tanstack/react-query";
import { api, parseApiError } from "../api/client";
import { formatJstDateTime, formatOdds, PLACEHOLDER } from "../lib/format";

function unavailableReason(reason: string | null | undefined): string {
  if (reason === "PREVIOUS_DAY_FINAL") return "前日最終オッズのみ表示されていました";
  if (reason === "NOT_ON_SALE_OR_NO_PRICES" || reason === "NOT_CURRENT") return "価格がまだ公開されていませんでした";
  if (reason === "PRICE_WINDOW_CLOSED_FOR_90M") return "発走前の予測処理を優先しました";
  if (reason === "OFFICIAL_COLLECTION_REFUSED") return "公式データを取得できませんでした";
  if (reason === "invalid_snapshot") return "保存データを確認できませんでした";
  return "";
}

/** A frozen morning snapshot; never treated as current odds or prediction input. */
export function Morning8OddsPanel({ raceId, raceDate }: { raceId: string; raceDate: string | null }) {
  const today = new Intl.DateTimeFormat("sv-SE", { timeZone: "Asia/Tokyo", year: "numeric", month: "2-digit", day: "2-digit" }).format(new Date());
  const query = useQuery({
    queryKey: ["morning8-odds", raceId],
    queryFn: async () => {
      const result = await api.GET("/api/v1/races/{race_id}/morning8-odds", { params: { path: { race_id: raceId } } });
      if (result.error !== undefined || !result.response.ok) throw parseApiError(result.response.status, result.error);
      return result.data;
    },
    refetchInterval: (state) => raceDate === today && state.state.data?.status === "unavailable" ? 30_000 : false,
  });
  return (
    <details className="panel" open>
      <summary>朝8時台に保存したJRA公式オッズ</summary>
      <p className="note">保存時点の単勝・複勝です。現在のオッズや予測の入力とは別に表示します。</p>
      {query.isLoading && <p className="note">読み込み中…</p>}
      {query.isError && <p className="note">保存済みオッズを確認できませんでした。</p>}
      {query.data?.status === "unavailable" && <p className="note">8時台のオッズは未取得です{unavailableReason(query.data.reason) ? `（${unavailableReason(query.data.reason)}）` : ""}。</p>}
      {query.data && query.data.status !== "unavailable" && (
        <>
          <p className="note">
            公式表示: {formatJstDateTime(query.data.official_at) ?? PLACEHOLDER} ／
            取得: {formatJstDateTime(query.data.observed_at) ?? PLACEHOLDER} ／
            {query.data.status === "partial" ? " 一部未取得" : " 取得済み"}
          </p>
          <p className="note">出走 {query.data.active_horses}頭 · 単勝 {query.data.win_quoted_horses}頭 · 複勝 {query.data.place_quoted_horses}頭</p>
          <table>
            <thead><tr><th>馬番</th><th>単勝</th><th>複勝</th><th>馬体重</th><th>増減</th><th>斤量</th><th>状態</th></tr></thead>
            <tbody>{query.data.rows.map((row) => (
              <tr key={row.horse_id}>
                <td>{row.horse_number}</td><td>{formatOdds(row.win_odds)}</td>
                <td>{row.place_low === null || row.place_high === null ? PLACEHOLDER : `${formatOdds(row.place_low)}〜${formatOdds(row.place_high)}`}</td>
                <td>{row.weight == null ? PLACEHOLDER : `${row.weight}kg`}</td>
                <td>{row.weight_diff == null ? PLACEHOLDER : row.weight_diff > 0 ? `+${row.weight_diff}` : row.weight_diff}</td>
                <td>{row.jockey_weight == null ? PLACEHOLDER : `${row.jockey_weight}kg`}</td>
                <td>{row.entry_status === "started" ? "出走" : row.entry_status === "cancelled" ? "取消" : "除外"}</td>
              </tr>
            ))}</tbody>
          </table>
        </>
      )}
    </details>
  );
}
