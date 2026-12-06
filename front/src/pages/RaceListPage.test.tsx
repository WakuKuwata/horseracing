import { screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { server } from "../tests/server";
import {
  HttpResponse,
  attentionDayFixture,
  attentionDayItemFixture,
  http,
  racePage,
  stageDetail,
} from "../tests/fixtures";
import { renderWithProviders } from "../tests/utils";
import { RaceListPage } from "./RaceListPage";

const BASE = "*/api/v1";

// Feature 138: the page also reads the day's 注目条件 list; default = an empty day (echoes date).
beforeEach(() => {
  server.use(
    http.get(`${BASE}/purchase-candidates/day`, ({ request }) =>
      HttpResponse.json({ date: new URL(request.url).searchParams.get("date"), items: [] }),
    ),
    http.get(`${BASE}/market-ev/day`, ({ request }) =>
      HttpResponse.json({
        date: new URL(request.url).searchParams.get("date"), model_version: "native180-unavailable",
        threshold: 1.2, mix_threshold: 1.0, n_races: 0, n_computed: 0, n_available: 0, items: [],
      }),
    ),
    http.get(`${BASE}/attention/day`, ({ request }) =>
      HttpResponse.json(
        attentionDayFixture(new URL(request.url).searchParams.get("date") ?? "", []),
      ),
    ),
  );
});
afterEach(() => vi.useRealTimers());

describe("RaceListPage", () => {
  it("defaults to the Japanese current date even when a later meeting is registered", async () => {
    // The browser's UTC day is still the 27th, but the Japanese day is the 28th.
    vi.setSystemTime(new Date("2026-11-27T16:00:00Z"));
    const pageFor = (date: string, raceNumber: number) => ({
      ...racePage,
      items: [{ ...racePage.items[0], race_date: date, race_number: raceNumber }],
    });
    server.use(http.get(`${BASE}/races`, ({ request }) => {
      const date = new URL(request.url).searchParams.get("date");
      return HttpResponse.json(date === "2026-11-28" ? pageFor(date, 1) : pageFor("2026-11-29", 12));
    }));
    renderWithProviders(<RaceListPage />);
    expect(await screen.findByDisplayValue("2026-11-28")).toBeInTheDocument();
    expect(await screen.findByRole("link", { name: /1R/ })).toBeInTheDocument();
    expect(screen.queryByText("12R")).not.toBeInTheDocument();
    expect(screen.queryByText(/本日のレースデータはまだありません/)).not.toBeInTheDocument();
  });

  it("falls back to the latest meeting when there are no races today", async () => {
    vi.setSystemTime(new Date("2026-11-27T16:00:00Z"));
    server.use(http.get(`${BASE}/races`, ({ request }) => {
      const date = new URL(request.url).searchParams.get("date");
      return HttpResponse.json(date === "2026-11-28"
        ? { ...racePage, items: [], total: 0 }
        : { ...racePage, items: [{ ...racePage.items[0], race_date: "2026-11-29" }] });
    }));
    renderWithProviders(<RaceListPage />);
    expect(await screen.findByDisplayValue("2026-11-29")).toBeInTheDocument();
    expect(await screen.findByText("本日のレースデータはまだありません。表示中: 2026-11-29")).toBeInTheDocument();
  });

  it("prioritizes the explicitly selected date over the Japanese current date", async () => {
    vi.setSystemTime(new Date("2026-11-27T16:00:00Z"));
    const requested: string[] = [];
    server.use(http.get(`${BASE}/races`, ({ request }) => {
      const date = new URL(request.url).searchParams.get("date");
      if (date) requested.push(date);
      return HttpResponse.json({ ...racePage, items: [{ ...racePage.items[0], race_date: date ?? "2026-11-29" }] });
    }));
    renderWithProviders(<RaceListPage />, { route: "/?date=2026-11-27" });
    expect(await screen.findByDisplayValue("2026-11-27")).toBeInTheDocument();
    expect(await screen.findByText("11R")).toBeInTheDocument();
    expect(requested).toEqual(["2026-11-27"]);
    expect(screen.queryByText(/本日のレースデータはまだありません/)).not.toBeInTheDocument();
  });

  it("renders the day board (venue group + race card) on success", async () => {
    server.use(http.get(`${BASE}/races`, () => HttpResponse.json(racePage)));
    renderWithProviders(<RaceListPage />);
    // venue 05 -> 東京, race_number 11 -> "11R"
    expect(await screen.findByText("東京")).toBeInTheDocument();
    expect(screen.getByText("11R")).toBeInTheDocument();
    // card links to the race detail
    expect(screen.getByRole("link", { name: /11R/ })).toHaveAttribute(
      "href",
      "/races/200806010111",
    );
    // result-status badge: fixture has_results=true -> 結果確定
    expect(screen.getByText("結果確定")).toBeInTheDocument();
  });

  it("marks a result-pending race as 結果待ち", async () => {
    const pending = {
      ...racePage,
      items: [{ ...racePage.items[0], has_results: false }],
    };
    server.use(http.get(`${BASE}/races`, () => HttpResponse.json(pending)));
    renderWithProviders(<RaceListPage />);
    expect(await screen.findByText("結果待ち")).toBeInTheDocument();
  });

  it("shows the empty state (distinct from error) on 200 with no rows", async () => {
    server.use(
      http.get(`${BASE}/races`, () =>
        HttpResponse.json({ ...racePage, items: [], total: 0 }),
      ),
    );
    renderWithProviders(<RaceListPage />);
    expect(await screen.findByText("レースデータがありません")).toBeInTheDocument();
  });

  it("shows a typed error state on 500", async () => {
    server.use(
      http.get(`${BASE}/races`, () =>
        HttpResponse.json({ status: 500, code: "internal", detail: "boom" }, { status: 500 }),
      ),
    );
    renderWithProviders(<RaceListPage />);
    await waitFor(() => expect(screen.getByRole("alert")).toBeInTheDocument());
    expect(screen.getByText(/エラー 500/)).toBeInTheDocument();
    expect(screen.getByText(/boom/)).toBeInTheDocument();
  });

  it("lists the day's 注目条件 horses below the board, in the API's post order (138)", async () => {
    const dates: string[] = [];
    server.use(
      http.get(`${BASE}/races`, () => HttpResponse.json(racePage)),
      http.get(`${BASE}/attention/day`, ({ request }) => {
        const date = new URL(request.url).searchParams.get("date") ?? "";
        dates.push(date);
        return HttpResponse.json(
          attentionDayFixture(date, [
            attentionDayItemFixture({ horse_id: "h1", horse_number: 1, horse_name: "イチ" }),
            attentionDayItemFixture({
              race_id: "200806010112", race_number: 12, post_time: null,
              horse_id: "h9", horse_number: 9, horse_name: "キュウ",
              chip_rule: "S4", chip_stage: stageDetail("failed", 300),
            }),
          ]),
        );
      }),
    );
    renderWithProviders(<RaceListPage />);
    const list = await screen.findByTestId("attention-day-list");
    await within(list).findByText("イチ");
    // the effective date (latest race day) is what the list asks for
    expect(dates).toContain("2008-06-01");
    const rows = Array.from(list.querySelectorAll("tbody tr"));
    expect(rows.map((r) => r.getAttribute("data-testid"))).toEqual([
      "attention-day-row-200806010111-h1",
      "attention-day-row-200806010112-h9",
    ]);
    expect(within(list).getByRole("note", { name: "注目条件 S1・研究中" })).toBeInTheDocument();
    expect(within(list).getByRole("note", { name: "注目条件 S4・300 点不通過" })).toBeInTheDocument();
    expect(within(rows[1] as HTMLElement).getByText("発走時刻不明")).toBeInTheDocument();
    expect(within(list).getByRole("link", { name: "東京 11R" })).toHaveAttribute(
      "href",
      "/races/200806010111",
    );
    // the board stays the primary content above the list
    const board = screen.getByText("東京", { selector: ".venue-group__title *, .venue-group__title" });
    expect(board.compareDocumentPosition(list) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("an empty attention day reads 「該当なし」 without an error state (138)", async () => {
    server.use(http.get(`${BASE}/races`, () => HttpResponse.json(racePage)));
    renderWithProviders(<RaceListPage />);
    expect(await screen.findByTestId("attention-day-empty")).toHaveTextContent("該当なし");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("does not show the attention list when there is no race day at all (138)", async () => {
    server.use(
      http.get(`${BASE}/races`, () => HttpResponse.json({ ...racePage, items: [], total: 0 })),
    );
    renderWithProviders(<RaceListPage />);
    expect(await screen.findByText("レースデータがありません")).toBeInTheDocument();
    expect(screen.queryByTestId("attention-day-list")).toBeNull();
  });

  it("marks only a race with a live single-win candidate, leaving race order intact", async () => {
    vi.setSystemTime(new Date("2026-11-27T16:00:00Z"));
    const date = "2026-11-28";
    const first = { ...racePage.items[0], race_date: date, has_results: false };
    const second = { ...first, race_id: "202611280112", race_number: 12 };
    server.use(
      http.get(`${BASE}/races`, () => HttpResponse.json({ ...racePage, items: [first, second], total: 2 })),
      http.get(`${BASE}/purchase-candidates/day`, ({ request }) =>
        HttpResponse.json({
          date: new URL(request.url).searchParams.get("date"),
          items: [{ race_id: second.race_id, expires_at: "2026-11-27T16:05:00Z", horse_numbers: [8] }],
        }),
      ),
      http.get(`${BASE}/market-ev/day`, ({ request }) =>
        HttpResponse.json({
          date: new URL(request.url).searchParams.get("date"),
          model_version: "m", threshold: 1.2, mix_threshold: 1.0,
          n_races: 2, n_computed: 1, n_available: 1,
          items: [{
            race_id: second.race_id, venue_code: "01", race_number: 12, post_time: null, has_results: false,
            model_version: "m", status: "available", reason: null,
            computed_at: "2026-11-27T15:52:00Z", odds_observed_at: "2026-11-27T15:51:30Z",
            odds_changed_after_compute: false, result_pending_at_compute: true,
            n_horses: 16, n_exceeds_threshold: 4, mix_status: "unavailable", n_exceeds_mix_threshold: null,
          }],
        }),
      ),
    );
    renderWithProviders(<RaceListPage />);
    const badge = await screen.findByText("単勝候補 8番");
    const [race11, race12] = screen.getAllByRole("link", { name: /(?:11|12)R/ });
    expect(race11).toHaveAttribute("href", `/races/${first.race_id}`);
    expect(race12).toContainElement(badge);
    // Each race still says whether a prediction exists and when; no old expected-return counts.
    expect(within(race12).getByTestId("race-card-forecast")).toHaveTextContent("予測 00:52 更新 · オッズ 00:51 時点");
    expect(within(race11).getByTestId("race-card-forecast")).toHaveTextContent("予測なし");
    expect(screen.queryByText(/120%超/)).toBeNull();
  });
});
