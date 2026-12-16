import type { LimitedReason } from "../api/limited";

/** 直前の期待値(limited-v1)の表示を止めた理由。一覧(/limited)とレース詳細の枠で同じ文言を使う。 */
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

const STALE_MS = 10 * 60 * 1000;

export function todayJst(now: Date = new Date()): string {
  return new Date(now.getTime() + 9 * 3600 * 1000).toISOString().slice(0, 10);
}

/** 当日の候補は、計算の heartbeat が 10 分以内のときだけ描く(API と同じ規則を画面でも守る)。 */
export function isStale(date: string, heartbeat: string | null, now: Date = new Date()): boolean {
  if (date < todayJst(now)) return false;
  return heartbeat === null || now.getTime() - new Date(heartbeat).getTime() > STALE_MS;
}

/** 期待値を小数 2 桁で切り捨てて書く。四捨五入だと 0.998 が「1.00」になり、並べて出す帯の回収率
 *  (0.9〜1.0 の帯)と食い違って見える。 */
export function formatEv(ev: number): string {
  return (Math.floor(ev * 100 + 1e-9) / 100).toFixed(2);
}
