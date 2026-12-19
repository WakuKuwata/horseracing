import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { HorseEntry, MarketEvAvailable } from "../api/types";
import { http, HttpResponse } from "../tests/fixtures";
import { server } from "../tests/server";
import { renderWithProviders } from "../tests/utils";
import { EveForecastPanel } from "./EveForecastPanel";
import { ForecastSummary } from "./ForecastSummary";
import { HorseEntriesTable } from "./HorseEntriesTable";

const RACE = "202605050812";
const DATE = "2026-11-29";
const READ = `*/api/v1/races/${RACE}/eve-forecast`;
const WRITE = `*/ops/v1/races/${RACE}/eve-forecast`;
const JOB = "e3a44f4f-2d67-4f86-86df-c931e976901a";

const ready = {
  status: "ready",
  race_id: RACE,
  race_date: DATE,
  computed_at: "2026-11-28T22:34:00+09:00",
  odds_observed_at: "2026-11-28T22:33:00+09:00",
  odds_official_at: "2026-11-28T22:29:00+09:00",
  odds_kind: "advance",
  market_used: "jra_official",
  model_version: "test-model",
  reason: null,
  horses: [
    { horse_id: "2021000002", horse_number: 2, horse_name: "ニ", win_probability: 0.2, win_odds: 4.5 },
    { horse_id: "2021000001", horse_number: 1, horse_name: "イチ", win_probability: 0.8, win_odds: 2.3 },
  ],
};

const entries: HorseEntry[] = [
  { horse_id: "2021000001", horse_number: 1, horse_name: "イチ", entry_status: "started", odds: 3.5 },
  { horse_id: "2021000002", horse_number: 2, horse_name: "ニ", entry_status: "started", odds: 2.5 },
];

const beforeOdds = entries.map((entry) => ({ ...entry, odds: null }));

const raceDayRoi: MarketEvAvailable = {
  status: "available",
  race_id: RACE,
  model_version: "race-day-model",
  logic_version: "mev-v1",
  computed_at: "2026-11-29T10:00:00+09:00",
  odds_observed_at: "2026-11-29T09:59:00+09:00",
  odds_changed_after_compute: false,
  result_pending_at_compute: true,
  threshold: 1.2,
  is_pseudo: true,
  mix: { status: "unavailable", reason: "model_mismatch", threshold: 1 },
  horses: entries.map((entry, i) => ({
    horse_id: entry.horse_id,
    horse_number: entry.horse_number ?? null,
    expected_return: i === 0 ? 0.6 : 1.4,
    odds_used: 2,
    exceeds_threshold: i === 1,
    expected_return_mix: null,
    exceeds_mix_threshold: null,
  })),
};

function entriesWithEve(horses: HorseEntry[] = beforeOdds, marketEv?: MarketEvAvailable) {
  return (
    <EveForecastPanel raceId={RACE} raceDate={DATE} entries={horses} currentRoiReady={marketEv != null}>
      {(eveHorses) => (
        <>
          <ForecastSummary raceId={RACE} entries={horses} marketEv={marketEv} eveHorses={eveHorses} />
          <HorseEntriesTable variant="forecast" entries={horses} predictions={[]} eveHorses={eveHorses} marketEv={marketEv} />
        </>
      )}
    </EveForecastPanel>
  );
}

afterEach(() => vi.restoreAllMocks());

describe("EveForecastPanel", () => {
  it("calculates separately and reads the completed forecast while still on the eve in JST", async () => {
    vi.spyOn(Date, "now").mockReturnValue(Date.parse("2026-11-28T14:59:00Z"));
    let calculated = false;
    server.use(
      http.get("*/ops/v1/status", () => HttpResponse.json({ collection_paused: false })),
      http.get(READ, () => HttpResponse.json(calculated ? ready : { status: "unavailable", reason: "not_saved" })),
      http.post(WRITE, () => HttpResponse.json({ job_id: JOB }, { status: 202 })),
      http.get(`*/ops/v1/jobs/${JOB}`, () => {
        calculated = true;
        return HttpResponse.json({ status: "succeeded" });
      }),
    );
    const { rerender } = renderWithProviders(entriesWithEve());
    expect(await screen.findByText("前日予測は未計算です。")).toBeInTheDocument();
    expect(calculated).toBe(false);
    await userEvent.click(screen.getByRole("button", { name: "前日予測を計算" }));

    const table = screen.getByRole("table", { name: "予想の出走表" });
    // オッズを使わない前日の暫定は、勝率×オッズ を列にせず、予想勝率の下に「市場との差」を添える
    await within(table).findByRole("button", { name: "予想勝率" });
    expect(within(table).queryByRole("columnheader", { name: "市場との差" })).not.toBeInTheDocument();
    const eveSort = within(table).getByRole("button", { name: "予想勝率" });
    expect(within(table).getByRole("button", { name: /単勝.*▲/ })).toBeInTheDocument();
    expect(within(table).getAllByRole("columnheader")).toHaveLength(7);
    await userEvent.click(eveSort);
    const first = within(table).getAllByRole("row")[1];
    expect(within(first).getByRole("link", { name: "イチ" })).toBeInTheDocument();
    expect(within(first).getByText("80.0%")).toBeInTheDocument();
    expect(within(first).getByText("2.3")).toBeInTheDocument();
    // 0.8 × 2.3 = 1.84 を、市場の確率との比 0.8 ÷ ((1/2.3) ÷ (1/2.3 + 1/4.5)) = 1.21 倍で出す
    expect(within(first).getByText("1.21倍")).toBeInTheDocument();
    expect(within(first).queryByText("184.0%")).not.toBeInTheDocument();
    expect(within(screen.getByRole("region", { name: "勝利候補" })).getByText("80.0%")).toBeInTheDocument();
    expect(within(table).queryByRole("columnheader", { name: /市場混合/ })).not.toBeInTheDocument();

    // Live odds on only one horse and race-day probabilities arrive without mixing the sorts.
    rerender(entriesWithEve([{ ...entries[0], odds: null }, entries[1]], raceDayRoi));
    expect(within(table).getByRole("columnheader", { name: /ROI勝率.*▼/ })).toBeInTheDocument();
    const newFirst = within(table).getAllByRole("row")[1];
    expect(within(newFirst).getByRole("link", { name: "ニ" })).toBeInTheDocument();
    expect(within(newFirst).getByText("70.0%")).toBeInTheDocument();
    expect(within(newFirst).queryByText(/20.0%/)).not.toBeInTheDocument();
    expect(within(newFirst).getByText("140.0%")).toBeInTheDocument();
    expect(within(newFirst).getByText("2.5")).toBeInTheDocument();
    expect(within(newFirst).queryByText(/4.5/)).not.toBeInTheDocument();
    await userEvent.click(within(table).getByRole("button", { name: "単勝" }));
    expect(within(within(table).getAllByRole("row")[1]).getByRole("link", { name: "ニ" })).toBeInTheDocument();
    expect(screen.getByText(/JRA前日オッズで計算/)).toHaveTextContent("22:29");
    expect(screen.getByText(/JRA前日オッズで計算/)).toHaveTextContent("22:33");
  });

  it("explains the different model and the automatic schedule only while nothing is saved on the eve", async () => {
    vi.spyOn(Date, "now").mockReturnValue(Date.parse("2026-11-28T10:30:00Z"));
    let saved = false;
    server.use(
      http.get("*/ops/v1/status", () => HttpResponse.json({ collection_paused: false })),
      http.get(READ, () => HttpResponse.json(saved ? ready : { status: "unavailable", reason: "not_saved" })),
    );
    const first = renderWithProviders(entriesWithEve());
    expect(await screen.findByText("前日予測は未計算です。")).toBeInTheDocument();
    expect(screen.getByTestId("eve-model-note")).toHaveTextContent("当日の自動予測とは別のモデル(単勝のみ)");
    expect(screen.getByTestId("eve-auto-schedule")).toHaveTextContent("19:00・20:00・21:30");
    first.unmount();

    saved = true;
    renderWithProviders(entriesWithEve());
    expect(await screen.findByText(/JRA前日オッズで計算/)).toBeInTheDocument();
    expect(screen.getByTestId("eve-model-note")).toBeInTheDocument();
    expect(screen.queryByTestId("eve-auto-schedule")).not.toBeInTheDocument();
  });

  it("keeps the saved JRDB reference preview available on race day without showing JRA prices", async () => {
    vi.spyOn(Date, "now").mockReturnValue(Date.parse("2026-11-28T15:00:00Z"));
    server.use(
      http.get("*/ops/v1/status", () => HttpResponse.json({ collection_paused: false })),
      http.get(READ, () => HttpResponse.json({
        ...ready, odds_kind: null, odds_observed_at: null, market_used: "jrdb_reference",
        horses: ready.horses.map((horse) => ({ ...horse, win_odds: null })),
      })),
    );
    const { rerender } = renderWithProviders(entriesWithEve());
    expect(await screen.findByText("JRDB基準オッズで計算（推定オッズ）。")).toBeInTheDocument();
    const table = screen.getByRole("table", { name: "予想の出走表" });
    expect(within(table).getByText("80.0%")).toBeInTheDocument();
    expect(within(table).getByRole("button", { name: "単勝" })).toBeInTheDocument();
    expect(within(table).queryByRole("columnheader", { name: "市場との差" })).not.toBeInTheDocument();
    expect(within(table).queryByText("184.0%")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /前日予測/ })).not.toBeInTheDocument();
    await userEvent.click(within(table).getByRole("button", { name: "予想勝率" }));
    rerender(entriesWithEve(entries, raceDayRoi));
    expect(screen.queryByRole("region", { name: "前日予測" })).not.toBeInTheDocument();
    expect(within(table).getByRole("columnheader", { name: /ROI勝率.*▼/ })).toBeInTheDocument();
    expect(within(table).getByText("70.0%")).toBeInTheDocument();
    expect(within(table).queryByText("80.0%")).not.toBeInTheDocument();
  });

  it("withholds saved preview values when the active field changes after calculation", async () => {
    vi.spyOn(Date, "now").mockReturnValue(Date.parse("2026-11-28T15:00:00Z"));
    server.use(
      http.get("*/ops/v1/status", () => HttpResponse.json({ collection_paused: false })),
      http.get(READ, () => HttpResponse.json(ready)),
    );
    const { rerender } = renderWithProviders(entriesWithEve());
    const table = screen.getByRole("table", { name: "予想の出走表" });
    await within(table).findByText("80.0%");
    await userEvent.click(within(table).getByRole("button", { name: "予想勝率" }));
    rerender(entriesWithEve([{ ...entries[0], entry_status: "cancelled" }, entries[1]]));
    expect(await screen.findByText(/出走構成が変わったため/)).toBeInTheDocument();
    expect(within(table).queryByText("80.0%")).not.toBeInTheDocument();
    expect(screen.getByRole("table", { name: "予想の出走表" })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: /ROI勝率.*▼/ })).toHaveAttribute("aria-sort", "descending");
  });
});
