import { screen, waitFor, within } from "@testing-library/react";
import { it, expect } from "vitest";

import { http, HttpResponse, raceDetail } from "../tests/fixtures";
import { server } from "../tests/server";
import { renderWithProviders } from "../tests/utils";
import { StableForecastPanel } from "./StableForecastPanel";

it("displays the saved probabilities with no current odds and hides a changed field", async () => {
  const raceDate = raceDetail.race_date!;
  const entries = [{ ...raceDetail.horses[0], entry_status: "started" as const, odds: null }];
  server.use(http.get("*/api/v1/races/:id/stable-forecast", ({ params }) => HttpResponse.json({
    status: "ready", race_id: String(params.id), race_date: raceDate,
    input_as_of: `${raceDate}T08:00:00+09:00`, place_depth: 3,
    odds_official_at: `${raceDate}T10:00:00+09:00`,
    odds_observed_at: `${raceDate}T10:01:00+09:00`,
    horses: [{
      horse_id: entries[0].horse_id, horse_number: entries[0].horse_number,
      win_probability: .25, top2_probability: .5, top3_probability: .75, place_probability: .75,
      win_expected_return: 1, place_expected_return_low: .9, place_expected_return_high: 1.2,
    }],
  })));
  const view = renderWithProviders(
    <StableForecastPanel raceId={raceDetail.race_id} raceDate={raceDate} entries={entries} />,
  );
  const table = await screen.findByRole("table", { name: "JRDB予測の出走表" });
  expect(within(table).getByText("25.0%")).toBeInTheDocument();
  expect(within(table).getByText("50.0%")).toBeInTheDocument();
  expect(within(table).getAllByText("75.0%")).toHaveLength(2);
  expect(within(table).getByText("100.0%")).toBeInTheDocument();
  expect(within(table).getByText("90.0%〜120.0%")).toBeInTheDocument();
  view.rerender(<StableForecastPanel raceId={raceDetail.race_id} raceDate={raceDate} entries={[]} />);
  await waitFor(() => expect(screen.queryByRole("table")).toBeNull());
});
