/**
 * 市場との差(2026-12-19 利用者の定義)。
 *
 * - オッズを使わない予測モデル(安定予測・8 時・前日の暫定)の勝率 × オッズは、過去の結果で回収率の見込みとして
 *   確かめていないので期待値と呼ばない。代わりに、予想勝率 ÷ 市場の確率 を「市場との差」として倍率で出す。
 * - 市場の確率 = 単勝オッズの逆数を、レースで合計 1 にしたもの。
 * - p × オッズ(保存の値)に Σ(1/オッズ) を掛けると p ÷ 市場の確率 になる(レース内の並びは変わらない)。
 * - 過去(2024〜2026 年の 10 時・30 分前のオッズ)では、市場との差が 2 倍以上の馬も単勝の回収率は 73〜75% で、
 *   0.5 倍未満の馬は 53〜67% だった(docs/roi-loop-20261211/stable-ev-bands-20261219.md)。
 */
export const MARKET_RATIO_LABEL = "市場との差";

export const MARKET_RATIO_TITLE =
  "予想勝率 ÷ 単勝オッズから出した市場の確率。1 倍より大きいほど、モデルが市場より高く評価しています。" +
  "モデルと市場の意見の差で、回収率の見込みではありません";

export const MARKET_RATIO_DEFINITION =
  "「市場との差」は、オッズを使わない予測モデルの勝率を、単勝オッズから出した市場の確率で割った倍率です。" +
  "モデルと市場の意見の差を示すもので、回収率の見込みではありません。";

/** 過去の数字は平地のレースで測ったもの。障害レースには MARKET_RATIO_DEFINITION だけを使う。 */
export const MARKET_RATIO_NOTE =
  MARKET_RATIO_DEFINITION +
  "過去(2024〜2026 年)には、市場との差が 2 倍以上の馬も単勝の回収率は 73〜75% でした。";

/** Σ(1/オッズ)。1 頭でもオッズが使えなければ null(比べる相手の市場の確率が作れない)。 */
export function marketScale(odds: ReadonlyArray<number | null | undefined>): number | null {
  if (odds.length === 0) return null;
  let s = 0;
  for (const o of odds) {
    if (o == null || !Number.isFinite(o) || o < 1) return null;
    s += 1 / o;
  }
  return s;
}

/** 予想勝率 × オッズ(保存の値)を、市場との差(倍率)にする。 */
export function marketRatio(probabilityTimesOdds: number | null | undefined, scale: number | null): number | null {
  if (probabilityTimesOdds == null || scale == null || !Number.isFinite(probabilityTimesOdds)) return null;
  const r = probabilityTimesOdds * scale;
  return Number.isFinite(r) && r >= 0 ? r : null;
}

export function formatRatio(r: number | null | undefined): string {
  return r == null ? "—" : `${r.toFixed(2)}倍`;
}
