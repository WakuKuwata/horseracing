import type { ReactNode } from "react";

/**
 * SINGLE render path for any value that is pseudo / estimated / double-pseudo.
 *
 * CONSTITUTION V + 015 invariant: a pseudo value MUST NEVER reach the screen without a badge.
 * Every estimated odd, pseudo_odds, pseudo_roi, or double-pseudo figure renders through
 * <PseudoValue>, which stamps `data-pseudo="true"` and an adjacent <PseudoBadge>. The test helper
 * `assertPseudoLabelCoverage` asserts coverage by scanning for `data-pseudo` nodes — so this is the
 * ONLY component allowed to display such values. Do not format pseudo numbers inline elsewhere.
 */

export type PseudoKind =
  | "estimated"
  | "pseudo"
  | "double_pseudo"
  | "market_q"
  // Feature 137: 勝率×オッズ = market-aware model p × win odds (a model estimate, never realized)
  | "expected_return"
  // Feature 141: the market-mixed parallel value of 勝率×オッズ (still an estimate)
  | "expected_return_mix"
  | "roi_win_prob"
  | "roi_win_prob_mix"
  | "independent_top2_prob"
  | "independent_top3_prob"
  // 2026-12-19: 市場との差 = オッズを使わないモデルの勝率 ÷ 市場の確率(回収率の見込みではない)
  | "market_ratio";

const LABELS: Record<PseudoKind, string> = {
  estimated: "推定",
  pseudo: "疑似",
  double_pseudo: "二重疑似",
  market_q: "市場推定",
  expected_return: "推定",
  expected_return_mix: "推定",
  roi_win_prob: "推定",
  roi_win_prob_mix: "推定",
  independent_top2_prob: "推定",
  independent_top3_prob: "推定",
  market_ratio: "推定",
};

const TITLES: Record<PseudoKind, string> = {
  estimated: "推定市場オッズ(PL外挿・実オッズではない)",
  pseudo: "疑似値(モデル確率の逆数・実績ではない)",
  double_pseudo: "二重疑似(推定オッズ + PL外挿・実現ROIではない)",
  market_q: "市場推定確率(オッズ由来 vote-share・FL bias 含む・真の確率でもモデル p でもない)",
  expected_return: "市場連動モデルの推定(勝率×単勝オッズ)。実績ではありません",
  expected_return_mix:
    "推定勝率を市場の評価と混ぜ直して、単勝オッズを掛けた推定。実績ではありません",
  roi_win_prob:
    "単勝を対象にしたモデルの推定勝率。全頭合計は100%に調整していません",
  roi_win_prob_mix:
    "市場混合後の推定勝率(「勝率×オッズ(市場混合)」÷計算時の単勝オッズ)。全頭合計が100%になるよう調整しています",
  independent_top2_prob: "2着以内を正解として別に学習した独立モデルの推定。予測精度の改善で表示に採用し、回収率は検証中です",
  independent_top3_prob: "3着以内を正解として別に学習した独立モデルの推定。予測精度の改善で表示に採用し、回収率は検証中です",
  market_ratio: "オッズを使わない予測モデルの勝率 ÷ 単勝オッズから出した市場の確率。意見の差で、回収率の見込みではありません",
};

export function PseudoBadge({ kind, title }: { kind: PseudoKind; title?: string }) {
  return (
    <span className="badge badge--pseudo" data-pseudo-badge={kind} title={title ?? TITLES[kind]}>
      {LABELS[kind]}
    </span>
  );
}

/** Wraps a value that is NOT real — always marks it and shows a badge. */
export function PseudoValue({
  kind,
  title,
  children,
}: {
  kind: PseudoKind;
  /** Only where the kind's standard explanation would be false for this value. */
  title?: string;
  children: ReactNode;
}) {
  return (
    <span className="pseudo-value" data-pseudo="true" data-pseudo-kind={kind}>
      {children} <PseudoBadge kind={kind} title={title} />
    </span>
  );
}

/**
 * Feature 049: marks a REALIZED backtest fact (real result × real win odds) — the opposite of a
 * pseudo value. Distinct from SourceBadge so "予測時(疑似)" and "結果(実績)" never blur together.
 */
export function ResultBadge() {
  return (
    <span className="badge badge--result" data-source="result"
          title="実績(公式結果 × 実オッズの事後回収・予測時の疑似ROIとは別物)">
      実績
    </span>
  );
}

/** Real/observed odds source badge (win=real, real_exotic=real). Distinct from pseudo. */
export function SourceBadge({
  source,
  coverageScope,
}: {
  source: "real" | "estimated";
  coverageScope?: string | null;
}) {
  if (source === "estimated") return <PseudoBadge kind="estimated" />;
  return (
    <span className="badge badge--real" data-source="real" title="実オッズ(netkeiba配当)">
      実{coverageScope ? `・${coverageScope}` : ""}
    </span>
  );
}
