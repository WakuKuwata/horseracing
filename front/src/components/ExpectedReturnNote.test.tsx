import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { MarketEvAvailable, MarketEvUnavailable } from "../api/types";
import {
  EXPECTED_RETURN_SCOPE,
  PROFIT_COLOUR_SELECTOR,
  UNMEASURED_CLAIMS,
} from "../lib/forbiddenPhrases";
import { ExpectedReturnNote } from "./ExpectedReturnNote";

const AVAILABLE: MarketEvAvailable = {
  status: "available",
  race_id: "202609270511",
  model_version: "mev-ens15-v1",
  logic_version: "mev-v1",
  // JST 09:10 / 09:15 — the note reads in the race-time zone, like OddsFreshness
  odds_observed_at: "2026-09-27T00:10:00Z",
  computed_at: "2026-09-27T00:15:00Z",
  odds_changed_after_compute: false,
  result_pending_at_compute: true,
  threshold: 1.2,
  is_pseudo: true,
  mix: { status: "unavailable", reason: "model_mismatch", threshold: 1.0 },
  horses: [
    { horse_id: "h1", horse_number: 1, expected_return: 1.3, odds_used: 5.0,
      exceeds_threshold: true, expected_return_mix: null,
      exceeds_mix_threshold: null },
  ],
};

const unavailable = (reason: MarketEvUnavailable["reason"]): MarketEvUnavailable => ({
  status: "unavailable", race_id: "202609270511", reason, threshold: 1.2,
});

describe("JRDB/JRA exclusive source presentation", () => {
  it.each(["mev-ens15-jrdb-v5", "mev-ens15-native180-77-v1"])(
    "identifies historical stored predictions without current quality claims: %s", (modelVersion) => {
      render(<ExpectedReturnNote marketEv={{ ...AVAILABLE, model_version: modelVersion,
        source: { status: "legacy_historical", source_contract_version: null, allowed_sources: [],
          effective_model_version: modelVersion, reason: "BEFORE_SOURCE_ONLY_CUTOVER_NOT_REQUALIFIED" } }}
        isLoading={false} error={null} />);
      expect(screen.getByTestId("legacy-historical-source")).toHaveTextContent("切替前の保存予測です");
      expect(screen.getByTestId("legacy-historical-source")).toHaveTextContent("再認定していません");
      expect(screen.getByTestId("expected-return-definition")).toHaveTextContent(modelVersion);
      expect(screen.getByTestId("expected-return-times")).toHaveTextContent("2026/09/27");
      expect(screen.queryByTestId("native180-source")).toBeNull();
      expect(screen.queryByTestId("expected-return-validation")).toBeNull();
      expect(screen.queryByTestId("expected-return-mix-validation")).toBeNull();
      expect(screen.queryByTestId("jrdb179-adoption")).toBeNull();
      expect(screen.getByTestId("expected-return-note")).not.toHaveTextContent("BEFORE_SOURCE_ONLY_CUTOVER");
    },
  );
  it("explains the rejected top2 while retaining independently qualified top3", () => {
    render(<ExpectedReturnNote marketEv={{ ...AVAILABLE, model_version: "mev-ens15-native180-t2m1-v1",
      independent_heads: { status: "partial", reason: "top2_quality_not_pass", model_version: "native180-independent-place-v1",
        computed_at: AVAILABLE.computed_at, basis: "accuracy_display", roi_validation: "not_confirmed", activation_sha256: "native-proof" } }}
      isLoading={false} error={null} />);
    expect(screen.getByTestId("independent-heads-note")).toHaveTextContent("2着以内は検証基準を満たしていない");
    expect(screen.getByTestId("independent-heads-note")).toHaveTextContent("3着以内は検証を通過した保存値だけ");
    expect(screen.getByTestId("expected-return-note")).not.toHaveTextContent("top2_quality_not_pass");
  });
  it("says the authorized top2 was withheld for this race and why", () => {
    render(<ExpectedReturnNote marketEv={{ ...AVAILABLE, model_version: "mev-ens15-native204-sk-market-v1",
      independent_heads: { status: "partial", reason: "top2_authorized_order_invalid", model_version: "native180-independent-place-v1",
        computed_at: AVAILABLE.computed_at, basis: "accuracy_display", roi_validation: "not_confirmed", activation_sha256: "native-proof" } }}
      isLoading={false} error={null} />);
    const note = screen.getByTestId("independent-heads-note");
    expect(note).toHaveTextContent("大小関係が合わないため表示していません");
    expect(note).not.toHaveTextContent("利用者の判断で値を表示");
    expect(screen.getByTestId("expected-return-note")).not.toHaveTextContent("top2_authorized_order_invalid");
  });
  it("says a shown top2 failed its quality gate and is displayed by the user's choice", () => {
    render(<ExpectedReturnNote marketEv={{ ...AVAILABLE, model_version: "mev-ens15-native204-sk-market-v1",
      independent_heads: { status: "available", reason: "top2_quality_fail_user_authorized", model_version: "native180-independent-place-v1",
        computed_at: AVAILABLE.computed_at, basis: "accuracy_display", roi_validation: "not_confirmed", activation_sha256: "native-proof" } }}
      isLoading={false} error={null} />);
    const note = screen.getByTestId("independent-heads-note");
    expect(note).toHaveTextContent("2着以内は既存の検証基準では不合格です");
    expect(note).toHaveTextContent("利用者の判断で値を表示");
    expect(note).toHaveTextContent("品質合格ではなく、回収率の改善も未確認");
    expect(note).not.toHaveTextContent("検証基準を満たしていないため表示していません");
    expect(screen.getByTestId("expected-return-note")).not.toHaveTextContent("top2_quality_fail_user_authorized");
  });
  it.each([
    ["mev-ens15-native180-t2m1-v1", "調教・入厩休養を含む100特徴量"],
    ["mev-ens15-native180-77-v1", "77特徴量"],
  ])("shows the actual native head %s without legacy validation figures", (modelVersion, label) => {
    render(<ExpectedReturnNote marketEv={{ ...AVAILABLE, model_version: modelVersion,
      source: { status: "exclusive", effective_model_version: modelVersion,
        source_contract_version: "jrdb-jra-native180-v1", allowed_sources: ["jrdb", "jra_official"],
        history_through: "2026-11-15", reason: "INTERNAL_REASON_NOT_FOR_DISPLAY" } }}
      isLoading={false} error={null} />);
    expect(screen.getByTestId("native180-source")).toHaveTextContent("JRDB・JRA公式だけ");
    expect(screen.getByTestId("native180-source")).toHaveTextContent("既存DBの対応表は使用していません");
    expect(screen.getByTestId("native180-feature-head")).toHaveTextContent(label);
    expect(screen.getByTestId("native180-feature-head")).toHaveTextContent("追加入力と取得証跡");
    expect(screen.getByTestId("native180-history-through")).toHaveTextContent("2026/11/15");
    const note = screen.getByTestId("expected-return-note");
    expect(note).not.toHaveTextContent("101.1%");
    expect(note).not.toHaveTextContent("105.0%");
    expect(note).not.toHaveTextContent("INTERNAL_REASON_NOT_FOR_DISPLAY");
    expect(screen.queryByTestId("expected-return-mix-validation")).toBeNull();
    expect(screen.queryByTestId("jrdb179-adoption")).toBeNull();
    expect(note.textContent).not.toMatch(EXPECTED_RETURN_SCOPE);
  });

  it("maps source unavailability to a public explanation and hides internal reasons", () => {
    render(<ExpectedReturnNote marketEv={{ ...unavailable("source_unavailable"),
      source: { status: "unavailable", reason: "PRIVATE_RUNTIME_SOURCE_DETAIL",
        source_contract_version: "jrdb-jra-native180-v1", allowed_sources: ["jrdb", "jra_official"] } }}
      isLoading={false} error={null} />);
    expect(screen.getByTestId("expected-return-unavailable")).toHaveTextContent(
      "JRDB・JRA公式の入力または検証済みモデルがそろわないため表示していません",
    );
    expect(screen.getByTestId("expected-return-note")).not.toHaveTextContent("PRIVATE_RUNTIME_SOURCE_DETAIL");
    expect(screen.queryByTestId("expected-return-validation")).toBeNull();
  });
});

describe("JRDB179 production adoption provenance", () => {
  const preferred = "mev-ens15-jrdb179-t2m1-v1";
  it("shows the actual V5 fallback without presenting it as a 179 calculation", () => {
    render(<ExpectedReturnNote marketEv={{ ...AVAILABLE, model_version: "mev-ens15-jrdb-v5",
      adoption: { preferred_model_version: preferred, effective_model_version: "mev-ens15-jrdb-v5",
        status: "fallback", reason: "qualified_input_unavailable", basis: "user_exception",
        prospective_validation: "pending" } }} isLoading={false} error={null} />);
    expect(screen.getByTestId("jrdb179-adoption")).toHaveTextContent("従来のV5モデルで表示");
    expect(screen.getByTestId("expected-return-definition")).toHaveTextContent("mev-ens15-jrdb-v5");
    expect(screen.queryByText("このレースは179モデルで計算しています。", { exact: false })).toBeNull();
  });
  it("does not attribute V5 validation or mixed coefficients to the adopted 179 output", () => {
    render(<ExpectedReturnNote marketEv={{ ...AVAILABLE, model_version: preferred,
      adoption: { preferred_model_version: preferred, effective_model_version: preferred,
        status: "adopted", reason: null, basis: "user_exception", prospective_validation: "pending" } }}
      isLoading={false} error={null} />);
    expect(screen.getByTestId("jrdb179-adoption")).toHaveTextContent("前向き検証と回収率改善の確認は未完了");
    expect(screen.getByTestId("expected-return-validation")).not.toHaveTextContent("101.1%");
    expect(screen.queryByTestId("expected-return-mix-validation")).toBeNull();
    expect(screen.getByTestId("independent-heads-note")).toHaveTextContent("未確認のため表示していません");
  });
});

// Feature 138 (T038): the column is the 15-seed average — the summary is the refrozen S3 values
// (2026-11-10: refrozen for mev-ens15-jrdb-v5).
const VALIDATION =
  "過去検証(2010〜2026 年、各年を前年までのデータで学習): 「勝率×オッズ」が 120% 超の馬の単勝回収率は 101.1%(95% 区間 94〜108%)、2019 年以降は 105.0%。参考として全馬は 72%。120% を超えても利益は確認できていません。";

describe("ExpectedReturnNote (137)", () => {
  it("available: says it is a separate model, when the odds/compute were taken, and the record", () => {
    render(<ExpectedReturnNote marketEv={AVAILABLE} isLoading={false} error={null} />);

    const note = screen.getByTestId("expected-return-note");
    expect(note).toHaveTextContent("「勝率×オッズ」について");
    expect(screen.getByTestId("expected-return-definition").textContent).toBe(
      "「勝率×オッズ」は、出走表のROI勝率を推定する市場連動モデル(mev-ens15-v1)の推定勝率 × 計算時の単勝オッズです。",
    );
    expect(screen.getByTestId("expected-return-times").textContent).toBe(
      "オッズ取得 2026/09/27 09:10 ・計算 2026/09/27 09:15",
    );
    expect(screen.getByTestId("expected-return-validation").textContent).toBe(VALIDATION);
    expect(screen.getByTestId("expected-return-series").textContent).toBe(
      "2026 年 11 月 11 日から、JRDB のデータで学習したモデル(15 seed 平均)に切り替えました。精度は以前のモデルと同じ程度ですが、選ばれる馬は一部変わるため、それ以前の表示や注目条件の記録とは比較できません(2026 年 10 月の単 seed からの切替も同様です)。",
    );
    expect(screen.getByTestId("expected-return-uncertainty").textContent).toBe(
      "2025〜26 年は保存オッズに発走前の値が混ざるため検証の精度が落ちます。発走前オッズでの前向きの検証はまだ行っていません。",
    );
    // 137's 「120%超の目印」 is merged into the 注目条件 chip (138) — the note no longer mentions it,
    // and still says plainly that no profit is confirmed.
    expect(note.textContent).not.toMatch(/目印/);
    expect(note.textContent).not.toMatch(/120%超/);
    expect(note).toHaveTextContent("利益は確認できていません");
    expect(screen.getByTestId("expected-return-disclaimer").textContent).toBe(
      "的中や利益を保証するものではありません。",
    );
    // pending at compute + unchanged odds → neither conditional sentence
    expect(screen.queryByTestId("expected-return-odds-changed")).toBeNull();
    expect(screen.queryByTestId("expected-return-post-result")).toBeNull();
    // always visible: never folded away in a <details>
    expect(note.closest("details")).toBeNull();
    expect(note.querySelector("details")).toBeNull();
  });

  it("says the odds changed after the compute (display stays on the compute-time odds)", () => {
    render(
      <ExpectedReturnNote
        marketEv={{ ...AVAILABLE, odds_changed_after_compute: true }}
        isLoading={false}
        error={null}
      />,
    );
    expect(screen.getByTestId("expected-return-odds-changed").textContent).toBe(
      "計算後に単勝オッズが変わっています(表示は計算時のオッズ基準)",
    );
  });

  it("marks a value computed after the result as an after-the-fact reference", () => {
    render(
      <ExpectedReturnNote
        marketEv={{ ...AVAILABLE, result_pending_at_compute: false }}
        isLoading={false}
        error={null}
      />,
    );
    expect(screen.getByTestId("expected-return-post-result").textContent).toBe(
      "結果確定後のオッズで計算した事後の参考値です",
    );
  });

  it.each([
    ["not_computed", "このレースの「勝率×オッズ」はまだ計算されていません"],
    ["field_changed", "出走馬が変わったため再計算待ちです"],
    ["odds_unavailable", "単勝オッズがそろっていないため表示していません"],
  ] as const)("unavailable(%s) shows its typed reason only", (reason, text) => {
    render(
      <ExpectedReturnNote marketEv={unavailable(reason)} isLoading={false} error={null} />,
    );
    expect(screen.getByTestId("expected-return-unavailable").textContent).toBe(text);
    expect(screen.queryByTestId("expected-return-definition")).toBeNull();
    expect(screen.queryByTestId("expected-return-times")).toBeNull();
  });

  it("shows loading and errors neutrally (no alert role, no error colour)", () => {
    const { container, rerender } = render(
      <ExpectedReturnNote marketEv={undefined} isLoading={true} error={null} />,
    );
    expect(screen.getByTestId("expected-return-loading")).toHaveTextContent("読み込み中");

    rerender(
      <ExpectedReturnNote
        marketEv={undefined}
        isLoading={false}
        error={{ status: 503, code: "error", detail: "boom" }}
      />,
    );
    expect(screen.getByTestId("expected-return-error")).toHaveTextContent(
      "「勝率×オッズ」を取得できませんでした",
    );
    expect(screen.queryByRole("alert")).toBeNull();
    expect(container.querySelector(".state--error")).toBeNull();
  });

  it.each([
    ["available", AVAILABLE],
    ["available (changed, post-result)", {
      ...AVAILABLE, odds_changed_after_compute: true, result_pending_at_compute: false,
    }],
    ["not_computed", unavailable("not_computed")],
    ["field_changed", unavailable("field_changed")],
    ["odds_unavailable", unavailable("odds_unavailable")],
  ])("%s: no scoped forbidden phrase, no buy wording, no controls, no P/L colour", (_l, ev) => {
    const { container } = render(
      <ExpectedReturnNote marketEv={ev} isLoading={false} error={null} />,
    );
    expect(container.textContent).not.toMatch(EXPECTED_RETURN_SCOPE);
    expect(container.textContent).not.toMatch(UNMEASURED_CLAIMS);
    expect(container.textContent).not.toMatch(/買/);
    expect(container.querySelector("button, [role='button'], a, input, select")).toBeNull();
    expect(container.querySelector(`${PROFIT_COLOUR_SELECTOR}, .up, .down`)).toBeNull();
  });
});

// Feature 141: the 市場混合 paragraphs (fixed text, frozen values) and the per-reason unavailable text.
describe("ExpectedReturnNote 市場混合 (141)", () => {
  const MIXED: MarketEvAvailable = {
    ...AVAILABLE,
    mix: {
      status: "available", version: "mix-ens15-v1", source_model_version: "mev-ens15-v1",
      coef_year: 2026, fit_through_year: 2025, a: 0.2785, b: 0.7321, threshold: 1.0,
    },
    horses: [{ ...AVAILABLE.horses[0], expected_return_mix: 1.08, exceeds_mix_threshold: true }],
  };

  it("available: defines the mixed value, gives the ratio (not a return) and the limits", () => {
    render(<ExpectedReturnNote marketEv={MIXED} isLoading={false} error={null} />);
    const note = screen.getByTestId("expected-return-note");
    expect(screen.getByTestId("expected-return-mix-definition").textContent).toMatch(
      /^『勝率×オッズ\(市場混合\)』は、/,
    );
    const validation = screen.getByTestId("expected-return-mix-validation").textContent ?? "";
    expect(validation).toContain("比が 0.97");
    expect(validation).toContain("以前のモデルの検証の結果を見て決めました");
    // the in-sample return of the selected set is NOT shown (the boundary was chosen on it)
    expect(validation).not.toMatch(/106|回収率は/);
    // 2026-11-10: the held-out check was v1's; v5's coefficients were not checked (said plainly)
    expect(screen.getByTestId("expected-return-mix-heldout").textContent).toContain(
      "この確認はしていません",
    );
    expect(screen.queryByTestId("expected-return-mix-unavailable")).toBeNull();
    expect(note.textContent).not.toMatch(EXPECTED_RETURN_SCOPE);
    expect(note.textContent).not.toMatch(/目印|同等以上/);
    expect(screen.getByTestId("expected-return-disclaimer").textContent).toBe(
      "的中や利益を保証するものではありません。",
    );
  });

  it.each([
    ["no_coefficients", "混ぜる比率がまだ決まっていない"],
    ["invalid_inputs", "計算に必要な値がそろわない"],
    ["model_mismatch", "市場混合を計算していません"],
    ["disabled", "停止中"],
  ] as const)("unavailable(%s) says why the column is empty", (reason, text) => {
    const marketEv: MarketEvAvailable = {
      ...AVAILABLE,
      mix: { status: "unavailable", reason, threshold: 1.0 },
    };
    render(<ExpectedReturnNote marketEv={marketEv} isLoading={false} error={null} />);
    const msg = screen.getByTestId("expected-return-mix-unavailable").textContent ?? "";
    expect(msg).toContain(text);
    expect(msg).not.toMatch(EXPECTED_RETURN_SCOPE);
  });
});
