import { screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { HorseEntry, MarketEvAvailable } from "../api/types";
import { marketEvAvailable } from "../tests/fixtures";
import { assertPseudoLabelCoverage } from "../tests/pseudo";
import { renderWithProviders } from "../tests/utils";
import { ForecastSummary } from "./ForecastSummary";

const RACE = "200806010111";
const entries: HorseEntry[] = [
  { horse_id: "h4", horse_number: 4, horse_name: "ヨン", entry_status: "started", odds: 2 },
  { horse_id: "h2", horse_number: 2, horse_name: "ニ", entry_status: "started", odds: 2 },
  { horse_id: "h5", horse_number: 5, horse_name: "取消馬", entry_status: "scratched", odds: 2 },
  { horse_id: "h1", horse_number: 1, horse_name: "イチ", entry_status: "started", odds: 2 },
  { horse_id: "h3", horse_number: 3, horse_name: "サン", entry_status: "started", odds: 2 },
];
const market: MarketEvAvailable = {
  ...marketEvAvailable,
  independent_heads: {
    status: "available", model_version: "independent-heads-test", reason: null,
    computed_at: "2026-09-27T00:15:00Z", basis: "accuracy_display",
    roi_validation: "not_confirmed", activation_sha256: null,
  },
  horses: [
    { ...marketEvAvailable.horses[0], horse_id: "h4", horse_number: 4, expected_return: 1.5, odds_used: 30,
      top2_prob: .3, top3_prob: .5, heads_reason: null },
    { ...marketEvAvailable.horses[0], horse_id: "h2", horse_number: 2, expected_return: 1.1, odds_used: 5,
      top2_prob: .5, top3_prob: .8, heads_reason: null },
    { ...marketEvAvailable.horses[0], horse_id: "h1", horse_number: 1, expected_return: .8, odds_used: 2,
      top2_prob: .55, top3_prob: .65, heads_reason: null },
    { ...marketEvAvailable.horses[0], horse_id: "h3", horse_number: 3, expected_return: .95, odds_used: 5,
      top2_prob: .6, top3_prob: .9, heads_reason: null },
  ],
};

const names = (region: string) => within(screen.getByRole("region", { name: region }))
  .getAllByRole("link").map((link) => link.textContent);

describe("ForecastSummary ROI display", () => {
  it("ranks ROI win by stored odds and independent top3 without probability-mass normalization", () => {
    // Raw sums .86 / 1.95 / 2.85 deliberately differ from joint-model masses 1 / 2 / 3.
    const { container } = renderWithProviders(<ForecastSummary raceId={RACE} entries={entries} marketEv={market} />);
    expect(names("勝利候補")).toEqual(["1番 イチ", "2番 ニ", "3番 サン"]);
    expect(names("上位入着候補")).toEqual(["3番 サン", "2番 ニ", "1番 イチ"]);
    expect(screen.getByRole("region", { name: "勝利候補" })).toHaveTextContent("ROI勝率 40.0%");
    expect(screen.getByRole("region", { name: "上位入着候補" })).toHaveTextContent("3着以内率（独立モデル） 90.0%");
    expect(screen.queryByText(/取消馬/)).toBeNull();
    expect(screen.queryByRole("button")).toBeNull();
    expect(within(screen.getByRole("region", { name: "勝利候補" })).getByRole("link", { name: "1番 イチ" }))
      .toHaveAttribute("href", "/horses/h1");
    assertPseudoLabelCoverage(container, ["40.0%", "22.0%", "19.0%", "90.0%", "80.0%", "65.0%", "150.0%"]);
  });

  it("uses the same ROI snapshot for rank and return comparisons", () => {
    renderWithProviders(<ForecastSummary raceId={RACE} entries={entries} marketEv={market} />);
    expect(names("配当との比較")).toEqual(["1番 イチ", "4番 ヨン"]);
    const comparison = screen.getByRole("region", { name: "配当との比較" });
    expect(within(comparison).getByTitle("ROI勝率上位3頭・「勝率×オッズ」100%以下のうちROI勝率が最も高い馬")).toBeInTheDocument();
    expect(within(comparison).getByTitle("ROI勝率上位3頭以外・「勝率×オッズ」100%超のうち「勝率×オッズ」が最も高い馬")).toBeInTheDocument();
    expect(comparison).toHaveTextContent("ROI勝率 5.0%");
    expect(screen.getByRole("region", { name: "自動予想サマリー" })).toHaveTextContent("着内予測は精度改善で表示採用・回収率は検証中");
    expect(screen.getByRole("region", { name: "自動予想サマリー" })).toHaveTextContent("購入推奨ではありません");
  });

  it("orders ties by horse number rather than input order", () => {
    renderWithProviders(<ForecastSummary raceId={RACE} entries={entries} marketEv={{
      ...market, horses: market.horses.map((horse) => ({ ...horse, expected_return: .5, odds_used: 2, top2_prob: .6, top3_prob: .75 })),
    }} />);
    for (const region of ["勝利候補", "上位入着候補"]) {
      expect(names(region)).toEqual(["1番 イチ", "2番 ニ", "3番 サン"]);
    }
  });

  it.each([
    { name: "no metadata", change: { independent_heads: null } },
    { name: "unavailable metadata", change: { independent_heads: { ...market.independent_heads!, status: "unavailable" as const, reason: "not_computed" } } },
    { name: "missing top3", change: { horses: market.horses.map((horse) => ({ ...horse, top3_prob: null })) } },
  ])("keeps ROI visible but withholds independent candidates for $name", ({ change }) => {
    renderWithProviders(<ForecastSummary raceId={RACE} entries={entries} marketEv={{ ...market, ...change }} />);
    expect(names("勝利候補")).toEqual(["1番 イチ", "2番 ニ", "3番 サン"]);
    expect(within(screen.getByRole("region", { name: "上位入着候補" })).queryByRole("link")).toBeNull();
    expect(screen.getByRole("region", { name: "配当との比較" })).toHaveTextContent("150.0%");
  });

  it.each([
    { name: "crossed heads", mutate: { top2_prob: .95, top3_prob: .9 } },
    { name: "top2 below winner", mutate: { top2_prob: .1, top3_prob: .9 } },
    { name: "invalid top3", mutate: { top3_prob: 1.1 } },
    { name: "reason from API", mutate: { heads_reason: "inconsistent_probabilities" } },
  ])("withholds top3 ranking for $name without hiding valid ROI win", ({ mutate }) => {
    renderWithProviders(<ForecastSummary raceId={RACE} entries={entries} marketEv={{
      ...market, independent_heads: { ...market.independent_heads!, status: "partial" },
      horses: market.horses.map((horse) => horse.horse_id === "h1" ? { ...horse, ...mutate } : horse),
    }} />);
    expect(names("勝利候補")).toEqual(["1番 イチ", "2番 ニ", "3番 サン"]);
    const top3 = screen.getByRole("region", { name: "上位入着候補" });
    expect(within(top3).queryByRole("link")).toBeNull();
    expect(top3).toHaveTextContent("整合性を確認できないため");
  });

  it.each([
    { name: "missing horse", horses: market.horses.slice(1) },
    { name: "duplicate horse", horses: [...market.horses, market.horses[0]] },
    { name: "cancelled surplus", horses: [...market.horses, { ...market.horses[0], horse_id: "h5", horse_number: 5 }] },
    { name: "horse-number mismatch", horses: market.horses.map((horse) => ({ ...horse, horse_number: 99 })) },
  ])("suppresses all rankings for a stale $name field", ({ horses }) => {
    renderWithProviders(<ForecastSummary raceId={RACE} entries={entries} marketEv={{ ...market, horses }} />);
    expect(screen.queryByRole("link")).toBeNull();
    expect(screen.getByRole("region", { name: "勝利候補" })).toHaveTextContent("出走構成に対応するROI予測の再計算待ち");
  });

  it.each([0, Number.NaN, Infinity])("does not turn invalid calculation odds %s into a win candidate", (odds) => {
    renderWithProviders(<ForecastSummary raceId={RACE} entries={entries} marketEv={{
      ...market, horses: market.horses.map((horse) => ({ ...horse, odds_used: odds })),
    }} />);
    expect(within(screen.getByRole("region", { name: "勝利候補" })).queryByRole("link")).toBeNull();
    expect(within(screen.getByRole("region", { name: "上位入着候補" })).queryByRole("link")).toBeNull();
  });

  it("does not use another race or stale failed data and distinguishes loading from missing", () => {
    const view = renderWithProviders(<ForecastSummary raceId="another" entries={entries} marketEv={market} />);
    expect(screen.queryByRole("link")).toBeNull();
    view.rerender(<ForecastSummary raceId={RACE} entries={entries} marketEv={market} marketEvFailed />);
    expect(screen.queryByRole("link")).toBeNull();
    expect(screen.getAllByText("ROI予測を取得できませんでした。")).toHaveLength(3);
    view.rerender(<ForecastSummary raceId={RACE} entries={entries} marketEvLoading />);
    expect(screen.getAllByText("ROI予測を読み込み中です。")).toHaveLength(3);
    view.rerender(<ForecastSummary raceId={RACE} entries={entries} />);
    expect(screen.getAllByText("ROI予測は未計算または再計算待ちです。")).toHaveLength(3);
  });

  it("shows ROI snapshot provenance and changed-odds note", () => {
    renderWithProviders(<ForecastSummary raceId={RACE} entries={entries} marketEv={{ ...market, odds_changed_after_compute: true }} />);
    const timing = screen.getByTestId("forecast-summary-timing");
    expect(timing).toHaveTextContent("ROI予測計算:");
    expect(timing).toHaveTextContent("オッズ取得:");
    expect(timing).toHaveTextContent("着内予測計算:");
    expect(timing).toHaveTextContent("計算後に単勝オッズが更新されています");
    expect(timing).not.toHaveTextContent("同時点の評価ではありません");
  });

  it("ranks native top3 alone when top2 failed its separate quality gate", () => {
    const native: MarketEvAvailable = { ...market, model_version: "mev-ens15-native180-t2m1-v1",
      independent_heads: { ...market.independent_heads!, status: "partial", reason: "top2_quality_not_pass" },
      horses: market.horses.map((horse) => ({ ...horse, top2_prob: null, heads_reason: "top2_quality_not_pass" })),
    };
    renderWithProviders(<ForecastSummary raceId={RACE} entries={entries} marketEv={native} />);
    expect(names("上位入着候補")).toEqual(["3番 サン", "2番 ニ", "1番 イチ"]);
    expect(names("勝利候補")).toEqual(["1番 イチ", "2番 ニ", "3番 サン"]);
    expect(screen.getByTestId("native180-top2-quality")).toHaveTextContent("2着以内は検証基準を満たしていない");
    expect(screen.getByRole("region", { name: "上位入着候補" })).toHaveTextContent("90.0%");
  });

  it("says a shown top2 failed its quality gate and is displayed by the user's choice", () => {
    const native: MarketEvAvailable = { ...market, model_version: "mev-ens15-native204-sk-market-v1",
      independent_heads: { ...market.independent_heads!, status: "available",
        reason: "top2_quality_fail_user_authorized" },
      horses: market.horses.map((horse) => ({ ...horse, heads_reason: "top2_quality_fail_user_authorized" })),
    };
    renderWithProviders(<ForecastSummary raceId={RACE} entries={entries} marketEv={native} />);
    const note = screen.getByTestId("native180-top2-authorized");
    expect(note).toHaveTextContent("既存の検証基準では不合格");
    expect(note).toHaveTextContent("利用者の判断で値を表示");
    expect(note).toHaveTextContent("回収率の改善も未確認");
    expect(screen.queryByTestId("native180-top2-quality")).toBeNull();
    expect(names("上位入着候補")).toEqual(["3番 サン", "2番 ニ", "1番 イチ"]);
    expect(document.body).not.toHaveTextContent("2着以内・3着以内は、それぞれ検証を通過した保存値だけ");
    expect(document.body).not.toHaveTextContent("top2_quality_fail_user_authorized");
  });

  it("ranks top3 alone and says why when the authorized top2 was withheld for the race", () => {
    const reason = "top2_authorized_order_invalid";
    const native: MarketEvAvailable = { ...market, model_version: "mev-ens15-native204-sk-market-v1",
      independent_heads: { ...market.independent_heads!, status: "partial", reason },
      horses: market.horses.map((horse) => ({ ...horse, top2_prob: null, heads_reason: reason })),
    };
    renderWithProviders(<ForecastSummary raceId={RACE} entries={entries} marketEv={native} />);
    expect(names("上位入着候補")).toEqual(["3番 サン", "2番 ニ", "1番 イチ"]);
    expect(screen.getByTestId("native180-top2-order")).toHaveTextContent("大小関係が合わないため表示していません");
    expect(screen.queryByTestId("native180-top2-authorized")).toBeNull();
    expect(screen.queryByTestId("native180-top2-quality")).toBeNull();
    expect(document.body).not.toHaveTextContent(reason);
  });

  it("withholds native top3 rankings when a known top3 is below the corresponding win", () => {
    renderWithProviders(<ForecastSummary raceId={RACE} entries={entries} marketEv={{ ...market,
      model_version: "mev-ens15-native180-77-v1",
      independent_heads: { ...market.independent_heads!, status: "partial", reason: "top2_quality_not_pass" },
      horses: market.horses.map((horse) => ({ ...horse, top2_prob: null,
        top3_prob: horse.horse_id === "h1" ? .1 : horse.top3_prob, heads_reason: "top2_quality_not_pass" })),
    }} />);
    expect(within(screen.getByRole("region", { name: "上位入着候補" })).queryByRole("link")).toBeNull();
    expect(names("勝利候補")).toEqual(["1番 イチ", "2番 ニ", "3番 サン"]);
  });

  it("retains the paired legacy rule when only top3 exists", () => {
    renderWithProviders(<ForecastSummary raceId={RACE} entries={entries} marketEv={{ ...market,
      horses: market.horses.map((horse) => ({ ...horse, top2_prob: null })),
    }} />);
    expect(within(screen.getByRole("region", { name: "上位入着候補" })).queryByRole("link")).toBeNull();
  });
});
