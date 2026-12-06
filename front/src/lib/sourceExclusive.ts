export const SOURCE_UNAVAILABLE_TEXT =
  "JRDB・JRA公式の入力または検証済みモデルがそろわないため表示していません";

export const LEGACY_HISTORICAL_SOURCE_TEXT =
  "切替前の保存予測です。この履歴をJRDB・JRA公式限定として再認定していません。";

export function isNative180Version(version: string): boolean {
  return version.startsWith("mev-ens15-native180-") ||
    version === "mev-ens15-native183-t2m1t1-v1" ||
    version === "mev-ens15-native187-b50-v1" ||
    version === "mev-ens15-native191-clr-v1" ||
    version === "mev-ens15-native201-sk-v1" ||
    version === "mev-ens15-native203-sk10-v1" ||
    version === "mev-ens15-native204-sk-market-v1";
}

/** Native heads qualify separately; compare every known raw pair without filling a missing head. */
export function native180PlaceHeads(
  win: number | null,
  top2: number | null | undefined,
  top3: number | null | undefined,
  reason: string | null | undefined,
): { top2: number | null; top3: number | null } {
  const hidden = { top2: null, top3: null };
  const probability = (value: unknown): value is number =>
    typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1;
  if (!probability(win)) return hidden;
  if (reason && reason !== "top2_quality_not_pass" && reason !== "top3_quality_not_pass") {
    return hidden;
  }
  const second = reason === "top2_quality_not_pass" ? null : top2 ?? null;
  const third = reason === "top3_quality_not_pass" ? null : top3 ?? null;
  if ((second !== null && !probability(second)) || (third !== null && !probability(third))) {
    return hidden;
  }
  if ((second !== null && win > second) || (third !== null && win > third) ||
      (second !== null && third !== null && second > third)) {
    return hidden;
  }
  return { top2: second, top3: third };
}
