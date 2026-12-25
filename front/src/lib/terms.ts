/**
 * 画面の言葉(2026-12-26 利用者の決定): 「期待回収率」という語は画面に出さない。
 *
 * - 過去の結果で帯ごとに確かめた値だけを「期待値」と呼ぶ(lib/liveEv.ts)。
 * - オッズを使わない予測と市場の比べは「市場との差」(lib/marketRatio.ts)。
 * - それ以外の、確かめていない 勝率 × オッズ は、計算のとおり「勝率×オッズ」と書く。
 *
 * API から届く文(注目条件の定義など)にはまだ古い語がある。定義の文は判定のコードと一緒に固定されていて
 * 書き換えられないので、出す直前にここで読み替える。
 */
const RETIRED_TERM = "期待回収率";

export function displayText(text: string): string {
  return text.replaceAll(RETIRED_TERM, "勝率×オッズ");
}
