import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { HttpResponse, http } from "../tests/fixtures";
import { server } from "../tests/server";
import { renderWithProviders } from "../tests/utils";
import { Morning8OddsPanel } from "./Morning8OddsPanel";

const PATH = "*/api/v1/races/202605050801/morning8-odds";

describe("Morning8OddsPanel", () => {
  it("separately shows captured and official times, prices and missing coverage", async () => {
    server.use(http.get(PATH, () => HttpResponse.json({
      race_id: "202605050801", status: "partial", reason: null,
      official_at: "2026-11-29T07:58:00+09:00", observed_at: "2026-11-29T08:01:00+09:00",
      scheduled_post_at: "2026-11-29T10:00:00+09:00", active_horses: 2, win_quoted_horses: 1, place_quoted_horses: 1,
      rows: [
        { horse_id: "2023000001", horse_number: 1, entry_status: "started", win_odds: 3.1, place_low: 1.2, place_high: 1.5, weight: 478, weight_diff: -2, jockey_weight: 56 },
        { horse_id: "2023000002", horse_number: 2, entry_status: "started", win_odds: null, place_low: null, place_high: null },
      ],
    })));
    renderWithProviders(<Morning8OddsPanel raceId="202605050801" raceDate="2026-11-29" />);
    expect(await screen.findByText(/一部未取得/)).toHaveTextContent("07:58");
    expect(screen.getByText(/一部未取得/)).toHaveTextContent("08:01");
    expect(screen.getByText("出走 2頭 · 単勝 1頭 · 複勝 1頭")).toBeInTheDocument();
    expect(screen.getByText("×3.1")).toBeInTheDocument();
    expect(screen.getByText("×1.2〜×1.5")).toBeInTheDocument();
    expect(screen.getByText("478kg")).toBeInTheDocument();
    expect(screen.getByText("-2")).toBeInTheDocument();
    expect(screen.getByText("56kg")).toBeInTheDocument();
  });
  it("shows that no snapshot has been captured", async () => {
    server.use(http.get(PATH, () => HttpResponse.json({ race_id: "202605050801", status: "unavailable", reason: "not_saved" })));
    renderWithProviders(<Morning8OddsPanel raceId="202605050801" raceDate="2026-11-29" />);
    expect(await screen.findByText("8時台のオッズは未取得です。" )).toBeInTheDocument();
  });
});
