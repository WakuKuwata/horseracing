import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import type { LiveEvHorse, LiveEvResponse, LiveEvStage } from "../api/limited";
import type { HorseEntry } from "../api/types";
import { EXPECTED_RETURN_SCOPE, PROFIT_COLOUR_SELECTOR } from "../lib/forbiddenPhrases";
import { marketShares, pickLiveEv } from "../lib/liveEv";
import { renderWithProviders } from "../tests/utils";
import { ForecastSummary } from "./ForecastSummary";
import { HorseEntriesTable } from "./HorseEntriesTable";

const entries: HorseEntry[] = [
  { horse_id: "h1", horse_name: "イチ", horse_number: 1, entry_status: "started", odds: 3.0 },
  { horse_id: "h2", horse_name: "ニ", horse_number: 2, entry_status: "started", odds: 12.0 },
  { horse_id: "h3", horse_name: "サン", horse_number: 3, entry_status: "cancelled", odds: null },
];

const horse = (n: number, odds: number, ev: number): LiveEvHorse => ({ horse_number: n, odds, p: ev / odds, ev, volatile: false });

const live = (stage: LiveEvStage, source: LiveEvResponse["odds_source"], horses: LiveEvHorse[]): LiveEvResponse => ({
  status: "available", reason: null, version: "live-ev-v1", race_id: "202607040508", stage,
  stage_decided_at: "2026-12-19T04:00:00Z", odds_source: source, odds_at: "2026-12-19T04:30:00Z", post_at: null,
  horses, excluded: [], skipped: [], notes: [], bands: [],
});
const PREV = live("prev", "kijun", [horse(1, 3.0, 0.82), horse(2, 12.0, 1.05), horse(3, 20, 1.3)]);
const TYB = live("tyb", "current", [horse(1, 3.1, 0.91), horse(2, 11.5, 0.99), horse(3, 20, 1.3)]);

describe("期待値の列(補正モデル・全頭)", () => {
  it("使った補正とオッズを書く・使えない応答は出さない", () => {
    expect(pickLiveEv(TYB)).toMatchObject({ label: "直前の補正", odds: "13:30 のオッズ" });
    expect(pickLiveEv(PREV)).toMatchObject({ label: "前日の補正", odds: "前日の予想オッズ" });
    expect(pickLiveEv({ ...TYB, stage: "t60" })).toMatchObject({ label: "60 分前の補正", odds: "13:30 のオッズ" });
    expect(pickLiveEv({ ...PREV, status: "unavailable", stage: null, horses: [] })).toBeNull();
    expect(pickLiveEv(undefined)).toBeNull();
  });

  it("市場の確率は全頭のオッズの逆数を合計 1 にし、1 頭でもオッズが使えなければ出さない", () => {
    const q = marketShares([{ horse_number: 1, odds: 2 }, { horse_number: 2, odds: 4 }, { horse_number: 3, odds: 4 }]);
    expect([...q]).toEqual([[1, 0.5], [2, 0.25], [3, 0.25]]);
    expect(marketShares([{ horse_number: 1, odds: 2 }, { horse_number: 2, odds: 0 }]).size).toBe(0);
    expect(marketShares([]).size).toBe(0);
  });

  it("全頭の値を出し(過去の回収率は出さない)、取消馬は —、1.0 以上は印だけ・損益の色は使わない", async () => {
    const liveEv = pickLiveEv(PREV);
    const { container } = renderWithProviders(
      <HorseEntriesTable variant="forecast" entries={entries} predictions={[]} liveEv={liveEv} />);
    const table = screen.getByRole("table", { name: "予想の出走表" });
    expect(within(table).getByRole("columnheader", { name: /^期待値/ })).toHaveTextContent("前日の補正・前日の予想オッズ");
    const cells = within(table).getAllByTestId("live-ev-cell").map((c) => c.textContent);
    expect(cells).toEqual(["0.82補正後の勝率 27.3%", "1.05補正後の勝率 8.8%1.0 以上", "—"]);
    expect(table.textContent).not.toMatch(/過去|回収率/);
    expect(table.textContent).not.toMatch(EXPECTED_RETURN_SCOPE);
    expect(container.querySelector(PROFIT_COLOUR_SELECTOR)).toBeNull();
    await userEvent.click(within(table).getByRole("button", { name: "期待値" }));
    expect(within(within(table).getAllByRole("row")[1]).getByText("ニ")).toBeInTheDocument();
  });

  it("まだ値が無いときも列は出し、いつから出るかを書く", () => {
    renderWithProviders(<HorseEntriesTable variant="forecast" entries={entries} predictions={[]} liveEv={null} />);
    const table = screen.getByRole("table", { name: "予想の出走表" });
    expect(within(table).getByRole("columnheader", { name: /^期待値/ })).toHaveTextContent("前日 23:30 ごろから");
    expect(within(table).getAllByTestId("live-ev-cell").every((c) => c.textContent === "—")).toBe(true);
  });

  it("サマリーの 3 枚目は期待値の高い順(取消馬は外す)", () => {
    renderWithProviders(<ForecastSummary raceId="202607040508" entries={entries} liveEv={pickLiveEv(TYB)} />);
    const card = screen.getByRole("region", { name: "期待値" });
    expect(card).toHaveTextContent("期待値(直前の補正・13:30 のオッズ)");
    const items = within(within(card).getByTestId("live-ev-top")).getAllByRole("listitem").map((li) => li.textContent);
    expect(items).toEqual([
      "2番 ニ期待値 0.99・11.5倍・補正後の勝率 8.6%",
      "1番 イチ期待値 0.91・3.1倍・補正後の勝率 29.4%",
    ]);
    expect(card).toHaveTextContent("「予想勝率」とは別の値です");
    expect(card.textContent).not.toMatch(/過去|回収率/);
    expect(card.textContent).not.toMatch(EXPECTED_RETURN_SCOPE);
  });
});
