import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import type { LimitedHorse, LimitedRaceResponse } from "../api/limited";
import type { HorseEntry } from "../api/types";
import { EXPECTED_RETURN_SCOPE, PROFIT_COLOUR_SELECTOR } from "../lib/forbiddenPhrases";
import { pickLiveEv } from "../lib/liveEv";
import { renderWithProviders } from "../tests/utils";
import { ForecastSummary } from "./ForecastSummary";
import { HorseEntriesTable } from "./HorseEntriesTable";

const entries: HorseEntry[] = [
  { horse_id: "h1", horse_name: "イチ", horse_number: 1, entry_status: "started", odds: 3.0 },
  { horse_id: "h2", horse_name: "ニ", horse_number: 2, entry_status: "started", odds: 12.0 },
  { horse_id: "h3", horse_name: "サン", horse_number: 3, entry_status: "cancelled", odds: null },
];

const horse = (n: number, odds: number, ev: number, past: number): LimitedHorse => ({
  horse_number: n, odds, p: ev / odds, ev, past_roi: past, past_roi_since_2019: past, volatile: false, reference: past >= 0.9,
});

const NOW = new Date("2999-12-19T05:00:00Z");
const race = (version: string, at: string, horses: LimitedHorse[]): LimitedRaceResponse => ({
  status: "available", reason: null, detail: [], version, race_id: "202607040508",
  heartbeat: NOW.toISOString(), notes: [], bands: [], post_at: null, decided_at: null,
  odds_at: at, horses, current_at: null, current: [], current_reason: null,
});
const T30 = race("limited-t30-v1", "2999-12-19T04:30:00Z", [horse(1, 3.0, 0.82, 0.84), horse(2, 12.0, 1.05, 1.04), horse(3, 20, 1.3, 1.19)]);
const TYB = race("limited-v1", "2999-12-19T04:48:00Z", [horse(1, 3.1, 0.91, 0.94), horse(2, 11.5, 0.99, 0.94), horse(3, 20, 1.3, 1.19)]);

describe("期待値の列(補正モデル・全頭)", () => {
  it("直前があれば直前、無ければ 30 分前を使う", () => {
    expect(pickLiveEv(TYB, T30, "2999-12-19", NOW)?.label).toBe("直前");
    expect(pickLiveEv(undefined, T30, "2999-12-19", NOW)?.label).toBe("発走 30 分前");
    expect(pickLiveEv({ ...TYB, status: "unavailable", horses: [] }, T30, "2999-12-19", NOW)?.stage).toBe("t30");
    expect(pickLiveEv(undefined, { ...T30, heartbeat: "2999-12-19T04:00:00Z" }, "2999-12-19", NOW)).toBeNull();
  });

  it("全頭の値を出し(過去の回収率は出さない)、取消馬は —、1.0 以上は印だけ・損益の色は使わない", async () => {
    const liveEv = pickLiveEv(undefined, T30, "2999-12-19", NOW);
    const { container } = renderWithProviders(
      <HorseEntriesTable variant="forecast" entries={entries} predictions={[]} liveEv={liveEv} />);
    const table = screen.getByRole("table", { name: "予想の出走表" });
    expect(within(table).getByRole("columnheader", { name: /^期待値/ })).toHaveTextContent("発走 30 分前");
    const cells = within(table).getAllByTestId("live-ev-cell").map((c) => c.textContent);
    expect(cells).toEqual(["0.82", "1.051.0 以上", "—"]);
    expect(table.textContent).not.toMatch(/過去|回収率/);
    expect(table.textContent).not.toMatch(EXPECTED_RETURN_SCOPE);
    expect(container.querySelector(PROFIT_COLOUR_SELECTOR)).toBeNull();
    await userEvent.click(within(table).getByRole("button", { name: "期待値" }));
    expect(within(within(table).getAllByRole("row")[1]).getByText("ニ")).toBeInTheDocument();
  });

  it("まだ値が無いときも列は出し、いつから出るかを書く", () => {
    renderWithProviders(<HorseEntriesTable variant="forecast" entries={entries} predictions={[]} liveEv={null} />);
    const table = screen.getByRole("table", { name: "予想の出走表" });
    expect(within(table).getByRole("columnheader", { name: /^期待値/ })).toHaveTextContent("30 分前から");
    expect(within(table).getAllByTestId("live-ev-cell").every((c) => c.textContent === "—")).toBe(true);
  });

  it("サマリーの 3 枚目は期待値の高い順(取消馬は外す)", () => {
    renderWithProviders(<ForecastSummary raceId="202607040508" entries={entries} liveEv={pickLiveEv(TYB, T30, "2999-12-19", NOW)} />);
    const card = screen.getByRole("region", { name: "期待値" });
    expect(card).toHaveTextContent("期待値(直前・");
    const items = within(within(card).getByTestId("live-ev-top")).getAllByRole("listitem").map((li) => li.textContent);
    expect(items).toEqual([
      "2番 ニ期待値 0.99・11.5倍",
      "1番 イチ期待値 0.91・3.1倍",
    ]);
    expect(card.textContent).not.toMatch(/過去|回収率/);
    expect(card.textContent).not.toMatch(EXPECTED_RETURN_SCOPE);
  });
});
