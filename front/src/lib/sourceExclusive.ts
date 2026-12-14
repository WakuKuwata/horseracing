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

/** 210: top2's registered quality gate says FAIL; the user chose to show this exact model's value. */
export const TOP2_USER_AUTHORIZED = "top2_quality_fail_user_authorized";

/** Replaces the top2 value's "adopted for accuracy" tooltip, which would be false here. */
export const TOP2_USER_AUTHORIZED_TITLE =
  "2着以内を正解として別に学習した独立モデルの推定。既存の検証基準では不合格で、利用者の判断で表示しています。回収率の改善は未確認です";

/** 210: the authorized top2 broke 1着 ≤ 2着以内 ≤ 3着以内 in this race and is withheld alone. */
export const TOP2_ORDER_WITHHELD = "top2_authorized_order_invalid";

export const TOP2_ORDER_WITHHELD_TEXT =
  "2着以内は、このレースでは1着・3着以内の値と大小関係が合わないため表示していません。3着以内は検証を通過した保存値です。";

export const TOP2_USER_AUTHORIZED_TEXT =
  "2着以内は既存の検証基準では不合格です。利用者の判断で値を表示しています(品質合格ではなく、回収率の改善も未確認です)。";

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
  if (reason && reason !== "top2_quality_not_pass" && reason !== "top3_quality_not_pass"
      && reason !== TOP2_USER_AUTHORIZED && reason !== TOP2_ORDER_WITHHELD) {
    return hidden;
  }
  const second = reason === "top2_quality_not_pass" || reason === TOP2_ORDER_WITHHELD
    ? null : top2 ?? null;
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
