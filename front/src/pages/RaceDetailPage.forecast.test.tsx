import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Link, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { MarketEvAvailable } from "../api/types";
import {
  happyHandlers, http, HttpResponse, marketEvAvailable, marketEvNotComputed, predictionResponse, raceDetail,
} from "../tests/fixtures";
import { server } from "../tests/server";
import { renderWithProviders } from "../tests/utils";
import { RaceDetailPage } from "./RaceDetailPage";

const RACE = "200806010111";
const KEY = `horseracing:forecast-marks:v1:${RACE}`;
const forecastMarket: MarketEvAvailable = {
  ...marketEvAvailable,
  independent_heads: {
    status: "available", model_version: "independent-place-test", reason: null,
    computed_at: marketEvAvailable.computed_at, basis: "accuracy_display",
    roi_validation: "not_confirmed", activation_sha256: null,
  },
  horses: [...marketEvAvailable.horses].reverse().map((horse) => ({
    ...horse, top2_prob: horse.horse_id === "h1" ? .55 : .65,
    top3_prob: horse.horse_id === "h1" ? .7 : .8, heads_reason: null,
  })),
};

function renderForecast() {
  return renderWithProviders(<>
    <Link to="/races/200806010112">次のレース</Link>
    <Link to={`/races/${RACE}`}>元のレース</Link>
    <Routes><Route path="/races/:raceId" element={<RaceDetailPage />} /></Routes>
  </>, { route: `/races/${RACE}` });
}

beforeEach(() => {
  // Node 25's native Web Storage shadows jsdom's implementation in this Vitest version.
  // Keep a working Storage scoped to this suite, as in the existing budget tests.
  const store = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => { store.set(key, String(value)); },
    removeItem: (key: string) => { store.delete(key); },
    clear: () => store.clear(),
    key: (index: number) => [...store.keys()][index] ?? null,
    get length() { return store.size; },
  } satisfies Storage);
  server.use(
    http.get("*/api/v1/purchase-records", () => HttpResponse.json({ records: [] })),
    http.get("*/api/v1/races/:id", ({ params }) => HttpResponse.json({
      ...raceDetail,
      race_id: String(params.id),
      horses: [
        { horse_id: "h2", horse_number: 2, entry_status: "started", horse_name: "ニ", odds: 1 },
        { horse_id: "h1", horse_number: 1, entry_status: "started", horse_name: "イチ", odds: 2 },
        { horse_id: "h3", horse_number: 3, entry_status: "scratched", horse_name: "取消馬" },
      ],
    })),
    http.get("*/api/v1/races/:id/market-ev", ({ params }) => HttpResponse.json({ ...forecastMarket, race_id: String(params.id) })),
    http.get("*/api/v1/races/:id/predictions", () => HttpResponse.json({
      ...predictionResponse,
      horses: [
        { ...predictionResponse.horses[1], top2: 0.65, top3: 0.8 },
        predictionResponse.horses[0],
        { ...predictionResponse.horses[0], horse_id: "h3", horse_number: 3, win: 0.9 },
      ],
    })),
    ...happyHandlers,
  );
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("main forecast table", () => {
  it("uses the stable time-slot ROI when the legacy endpoint also has a prediction", async () => {
    const version = "jrdb-stable-pl-600-pace-workout-v2";
    server.use(http.get("*/api/v1/races/:id/purchase-candidates", ({ params }) => HttpResponse.json({
      race_id: String(params.id), slots: [],
      market_ev: {
        ...forecastMarket, race_id: String(params.id), model_version: version,
        logic_version: "jrdb-stable-slot-v1;t30;oddsobs=quote",
      },
    })));
    renderForecast();
    await waitFor(() => expect(screen.getByTestId("forecast-model-info")).toHaveTextContent(version));
    expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("種別: 自動予測(発走30分前)");
    expect(screen.getByTestId("forecast-model-info")).not.toHaveTextContent("馬体重");
    expect(screen.getByText(/連対率・3着以内率も同じモデル/)).toBeInTheDocument();
  });

  it("says when the published body weights are included, and only then", async () => {
    server.use(http.get("*/api/v1/races/:id/purchase-candidates", ({ params }) => HttpResponse.json({
      race_id: String(params.id), slots: [],
      market_ev: {
        ...forecastMarket, race_id: String(params.id), model_version: "jrdb-stable-pl-flat-body-weight-v37",
        logic_version: "jrdb-stable-slot-v1;t60;oddsobs=quote;bodyweight=2026-12-20T08:50:41+09:00",
      },
    })));
    renderForecast();
    await waitFor(() => expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("馬体重: "));
    expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("08:50時点を反映");
    expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("種別: 自動予測(発走60分前)");
    expect(screen.getByText(/公表された馬体重を入れて計算し直した値です/)).toBeInTheDocument();
  });

  it("shows the stored prediction, labelled, when the time-slot record is missing", async () => {
    server.use(http.get("*/api/v1/races/:id/purchase-candidates", ({ params }) => HttpResponse.json({
      race_id: String(params.id), slots: [],
      market_ev: { ...marketEvNotComputed, race_id: String(params.id), source: { status: "unavailable" } },
    })));
    renderForecast();
    await waitFor(() => expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("mev-binary-v2"));
    expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("種別: 保存済みの市場連動予測");
    expect(screen.queryByText("当日のROI予測は未計算または再計算待ちです。")).toBeNull();
    expect(await within(screen.getByRole("table", { name: "予想の出走表" })).findByText("123.7%")).toBeInTheDocument();
  });

  it("a time-slot record for another field does not hide a valid stored prediction", async () => {
    server.use(http.get("*/api/v1/races/:id/purchase-candidates", ({ params }) => HttpResponse.json({
      race_id: String(params.id), slots: [],
      market_ev: {
        ...forecastMarket, race_id: String(params.id), model_version: "jrdb-stable-old-field",
        logic_version: "jrdb-stable-slot-v1;t60;oddsobs=quote", horses: forecastMarket.horses.slice(0, 1),
      },
    })));
    renderForecast();
    await waitFor(() => expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("mev-binary-v2"));
    expect(screen.getByTestId("forecast-model-info")).not.toHaveTextContent("jrdb-stable-old-field");
    expect(screen.queryByTestId("roi-field-pending")).toBeNull();
  });

  it("データ更新 brings the rewritten stored prediction onto the page while no slot record exists", async () => {
    const job = "11111111-1111-1111-1111-111111111111";
    let refreshed = false;
    server.use(
      http.get("*/api/v1/races/:id/purchase-candidates", ({ params }) => HttpResponse.json({
        race_id: String(params.id), slots: [],
        market_ev: { ...marketEvNotComputed, race_id: String(params.id), source: { status: "unavailable" } },
      })),
      http.get("*/api/v1/races/:id/market-ev", ({ params }) => HttpResponse.json(refreshed
        ? { ...forecastMarket, race_id: String(params.id), model_version: "mev-after-refresh" }
        : { ...marketEvNotComputed, race_id: String(params.id) })),
      http.post("*/ops/v1/races/:id/refresh", ({ params }) => {
        refreshed = true;
        return HttpResponse.json({ job_id: job, status: "queued", reused: false, scope: "race",
          scope_value: String(params.id), poll_url: `/ops/v1/jobs/${job}` }, { status: 202 });
      }),
      http.get(`*/ops/v1/jobs/${job}`, () => HttpResponse.json({ job_id: job, job_type: "refresh_race",
        status: "succeeded", scope: "race", scope_value: RACE, retry_count: 0 })),
    );
    renderForecast();
    expect(await screen.findByText("当日のROI予測は未計算または再計算待ちです。")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "データ更新" }));
    await waitFor(() => expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("mev-after-refresh"));
    expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("種別: 保存済みの市場連動予測");
    expect(screen.queryByText("当日のROI予測は未計算または再計算待ちです。")).toBeNull();
  });

  it("uses stored ROI probabilities and independent heads by identity, sorts win descending and keeps marks attached", async () => {
    renderForecast();
    const table = await screen.findByRole("table", { name: "予想の出走表" });
    await within(table).findByText("39.9%");
    const firstHorse = within(table).getByRole("link", { name: "イチ" }).closest("tr")!;
    // Both independent heads share the ROI win cell; probabilities use saved odds, not current odds.
    const winCell = firstHorse.querySelector('[data-pseudo-kind="roi_win_prob"]')!.closest("td")!;
    expect(winCell.querySelector('[data-pseudo-kind="independent_top2_prob"]')).toHaveTextContent("55.0%");
    expect(winCell.querySelector('[data-pseudo-kind="independent_top3_prob"]')).toHaveTextContent("70.0%");
    expect(within(table).queryByRole("columnheader", { name: /^(2着以内|3着以内)/ })).toBeNull();
    expect(await within(firstHorse).findByText("123.7%")).toBeInTheDocument();
    expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("mev-binary-v2");
    expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("計算日時");
    expect(within(table).queryByText(/市場評価|市場との差|寄与/)).toBeNull();

    await userEvent.selectOptions(within(firstHorse).getByRole("combobox"), "◎");
    await userEvent.click(within(table).getByRole("button", { name: /^ROI勝率/ }));
    expect(within(within(table).getAllByRole("row")[1]).getByRole("link", { name: "イチ" })).toBeInTheDocument();
    expect(within(table).getByRole("columnheader", { name: /^ROI勝率/ })).toHaveAttribute("aria-sort", "descending");
    expect(within(table).getByRole("combobox", { name: "1番 イチの自分の印" })).toHaveValue("◎");
    expect(within(table).getByRole("combobox", { name: "3番 取消馬の自分の印" })).toBeDisabled();
    const cancelled = within(table).getByRole("link", { name: "取消馬" }).closest("tr")!;
    expect(cancelled.querySelector('[data-pseudo-kind="roi_win_prob"]')).toBeNull();
    expect(cancelled.querySelector('[data-pseudo-kind="independent_top3_prob"]')).toBeNull();
    expect(within(table).queryByText("90.0%")).toBeNull();
  });

  it("restores marks on reload, isolates races and removes a cleared mark", async () => {
    const view = renderForecast();
    await userEvent.selectOptions(await screen.findByRole("combobox", { name: "1番 イチの自分の印" }), "◎");
    expect(JSON.parse(window.localStorage.getItem(KEY)!).marks).toEqual({ h1: "◎" });
    await userEvent.click(screen.getByRole("link", { name: "次のレース" }));
    expect(await screen.findByRole("combobox", { name: "1番 イチの自分の印" })).toHaveValue("");
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "1番 イチの自分の印" }), "○");
    await userEvent.click(screen.getByRole("link", { name: "元のレース" }));
    expect(await screen.findByRole("combobox", { name: "1番 イチの自分の印" })).toHaveValue("◎");
    view.unmount();
    renderForecast();
    expect(await screen.findByRole("combobox", { name: "1番 イチの自分の印" })).toHaveValue("◎");
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "1番 イチの自分の印" }), "");
    expect(JSON.parse(window.localStorage.getItem(KEY)!).marks).toEqual({});
  });

  it.each([404, 503])("never requests the retired prediction API even if it would return %i", async (status) => {
    const legacyRequest = vi.fn(() => HttpResponse.json(
      { status, code: "prediction_unavailable", detail: "unavailable" }, { status },
    ));
    server.use(http.get("*/api/v1/races/:id/predictions", legacyRequest));
    renderForecast();
    const table = await screen.findByRole("table", { name: "予想の出走表" });
    expect(await within(table).findByText("123.7%")).toBeInTheDocument();
    expect(within(table).getByText("39.9%")).toBeInTheDocument();
    expect(within(table).getByRole("columnheader", { name: /^ROI勝率/ })).toBeInTheDocument();
    expect(screen.queryByTestId("model-select")).toBeNull();
    expect(screen.queryByRole("button", { name: "予測する" })).toBeNull();
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "1番 イチの自分の印" }), "☆");
    expect(JSON.parse(window.localStorage.getItem(KEY)!).marks.h1).toBe("☆");
    expect(legacyRequest).not.toHaveBeenCalled();
  });

  it("preserves the user's mark when refreshed ROI probabilities and independent heads change", async () => {
    const { queryClient } = renderForecast();
    await userEvent.selectOptions(await screen.findByRole("combobox", { name: "1番 イチの自分の印" }), "▲");
    server.use(http.get("*/api/v1/races/:id/market-ev", () => HttpResponse.json({
      ...forecastMarket,
      horses: forecastMarket.horses.map((horse) => horse.horse_id === "h1"
        ? { ...horse, expected_return: 1.395, top2_prob: .6, top3_prob: .75 } : horse),
    })));
    await queryClient.invalidateQueries({ queryKey: ["market-ev", RACE] });
    const table = screen.getByRole("table", { name: "予想の出走表" });
    await within(table).findByText("45.0%");
    const row = within(table).getByRole("link", { name: "イチ" }).closest("tr")!;
    expect(row.querySelector('[data-pseudo-kind="independent_top2_prob"]')).toHaveTextContent("60.0%");
    expect(row.querySelector('[data-pseudo-kind="independent_top3_prob"]')).toHaveTextContent("75.0%");
    expect(screen.getByRole("combobox", { name: "1番 イチの自分の印" })).toHaveValue("▲");
  });

  it("retains a cancelled horse's saved mark without allowing edits", async () => {
    window.localStorage.setItem(KEY, JSON.stringify({ version: 1, marks: { h3: "△" } }));
    renderForecast();
    const mark = await screen.findByRole("combobox", { name: "3番 取消馬の自分の印" });
    expect(mark).toHaveValue("△");
    expect(mark).toBeDisabled();
    expect(JSON.parse(window.localStorage.getItem(KEY)!).marks.h3).toBe("△");
  });

  it("handles invalid stored data and recovers after a new selection", async () => {
    window.localStorage.setItem(KEY, JSON.stringify({ version: 1, marks: { h1: "invalid" } }));
    renderForecast();
    await screen.findByText(/保存した印を読み込めませんでした/);
    await userEvent.selectOptions(await screen.findByRole("combobox", { name: "1番 イチの自分の印" }), "△");
    expect(screen.queryByText(/保存した印を読み込めませんでした/)).toBeNull();
    expect(JSON.parse(window.localStorage.getItem(KEY)!).marks).toEqual({ h1: "△" });
  });

  it("keeps the current mark visible and explains persistence failure", async () => {
    const write = vi.spyOn(window.localStorage, "setItem").mockImplementation(() => { throw new Error("quota"); });
    renderForecast();
    await userEvent.selectOptions(await screen.findByRole("combobox", { name: "1番 イチの自分の印" }), "◎");
    expect(screen.getByRole("combobox", { name: "1番 イチの自分の印" })).toHaveValue("◎");
    expect(screen.getByRole("status")).toHaveTextContent("再読み込みすると失われます");
    write.mockRestore();
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "2番 ニの自分の印" }), "○");
    await waitFor(() => expect(screen.queryByText(/印をこのブラウザに保存できませんでした/)).toBeNull());
    expect(JSON.parse(window.localStorage.getItem(KEY)!).marks).toEqual({ h1: "◎", h2: "○" });
  });
});

// Feature 208: the saved stable forecast × the saved 08:00 quote, shown whenever no sealed slot is valid.
describe("eight-o'clock view", () => {
  const MORNING_VERSION = "jrdb-stable-pl-flat-annual-exposure-specialist-v24";
  const morning = (raceId: string, horses = forecastMarket.horses) => ({
    ...forecastMarket, race_id: raceId, model_version: MORNING_VERSION,
    logic_version: "jrdb-stable-morning8-v1;morning8;oddsobs=quote",
    computed_at: "2008-05-31T22:34:00Z", odds_observed_at: "2008-05-31T23:03:00Z",
    odds_official_at: "2008-05-31T22:59:00Z",
    mix: { status: "unavailable", reason: "disabled", threshold: 1.0 }, horses,
  });
  const noSlot = http.get("*/api/v1/races/:id/purchase-candidates", ({ params }) => HttpResponse.json({
    race_id: String(params.id), slots: [],
    market_ev: { ...marketEvNotComputed, race_id: String(params.id), source: { status: "unavailable" } },
  }));
  const noStored = http.get("*/api/v1/races/:id/market-ev", ({ params }) =>
    HttpResponse.json({ ...marketEvNotComputed, race_id: String(params.id) }));
  const morningHandler = (horses = forecastMarket.horses) =>
    http.get("*/api/v1/races/:id/morning-forecast", ({ params }) => HttpResponse.json(morning(String(params.id), horses)));

  it("shows the 8時 view, labelled, with no attention conditions, when no slot or stored prediction exists", async () => {
    const attention = vi.fn(() => HttpResponse.json({ status: "unavailable", race_id: RACE, reason: "not_computed" }));
    server.use(noSlot, noStored, morningHandler(), http.get("*/api/v1/races/:id/attention", attention));
    renderForecast();
    await waitFor(() => expect(screen.getByTestId("forecast-model-info")).toHaveTextContent(MORNING_VERSION));
    const info = screen.getByTestId("forecast-model-info");
    expect(info).toHaveTextContent("種別: 自動予測(8時)");
    expect(info).toHaveTextContent("オッズ: 2008/06/01 07:59時点");
    expect(screen.getByText(/発走前の自動予測がまだないため/)).toBeInTheDocument();
    expect(screen.getByTestId("morning8-scope")).toHaveTextContent("前向き集計の対象外");
    expect(screen.getByTestId("morning8-timing")).toHaveTextContent("オッズ公式時刻 2008/06/01 07:59");
    expect(screen.getByText(/8時に取得したJRA公式オッズの市場との差を表示します/)).toBeInTheDocument();
    expect(screen.getByTestId("prospective-link")).toHaveTextContent("8時の表示は集計の対象外です");
    expect(screen.getByTestId("roi-odds-context")).toHaveTextContent("8時に取得したJRA公式単勝オッズ");
    expect(screen.queryByTestId("attention-note")).toBeNull();
    expect(screen.queryByTestId("attention-rules-panel")).toBeNull();
    const table = screen.getByRole("table", { name: "予想の出走表" });
    // オッズを使わないモデルの 勝率 × オッズ は勝率×オッズと呼ばず、市場との差(予想勝率 ÷ 市場の確率)で出す
    // 1.237 × (1/3.1 + 1/5.4) = 0.63 倍
    expect(await within(table).findByText("0.63倍")).toBeInTheDocument();
    expect(within(table).queryByText("123.7%")).toBeNull();
    expect(within(table).queryByRole("columnheader", { name: /^市場との差/ })).toBeNull();
    expect(within(table).getAllByTestId("market-ratio").map((e) => e.textContent)).toContain("市場との差 0.63倍 推定");
    expect(within(table).getByRole("columnheader", { name: /^予想勝率/ })).toHaveTextContent("当日のオッズを使わない予想");
    // 補正モデルの期待値はまだ無い(前日 23:30 ごろから)。列は出し、値は —
    expect(within(table).getByRole("columnheader", { name: /^期待値/ })).toHaveTextContent("前日 23:30 ごろから");
    expect(screen.getByRole("region", { name: "期待値" })).toHaveTextContent("期待値は前日 23:30 ごろから出ます");
    expect(screen.queryByRole("region", { name: "配当との比較" })).toBeNull();
  });

  it("a sealed time-slot record wins over the 8時 view", async () => {
    server.use(
      http.get("*/api/v1/races/:id/purchase-candidates", ({ params }) => HttpResponse.json({
        race_id: String(params.id), slots: [],
        market_ev: { ...forecastMarket, race_id: String(params.id), model_version: "jrdb-stable-slot-model",
          logic_version: "jrdb-stable-slot-v1;t90;oddsobs=quote" },
      })),
      noStored, morningHandler(),
    );
    renderForecast();
    await waitFor(() => expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("jrdb-stable-slot-model"));
    expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("種別: 自動予測(発走90分前)");
    expect(screen.queryByTestId("morning8-scope")).toBeNull();
  });

  it("the 8時 view wins over a prediction stored by the refresh button (2026-12-26)", async () => {
    server.use(noSlot, morningHandler());
    renderForecast();
    await waitFor(() => expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("種別: 自動予測(8時)"));
    const table = screen.getByRole("table", { name: "予想の出走表" });
    expect(within(table).getAllByTestId("market-ratio").length).toBeGreaterThan(0);
    expect(within(table).queryByRole("columnheader", { name: /勝率×オッズ/ })).toBeNull();
  });

  it("a race without an 8時 view (past days, after the start) shows the stored prediction", async () => {
    server.use(noSlot, http.get("*/api/v1/races/:id/morning-forecast", ({ params }) => HttpResponse.json(
      { status: "unavailable", race_id: String(params.id), reason: "post_passed", threshold: 1.2 })));
    renderForecast();
    await waitFor(() => expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("mev-binary-v2"));
    expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("種別: 保存済みの市場連動予測");
  });

  it("does not flash the stored prediction while the 8時 view is still loading", async () => {
    let release = () => {};
    const gate = new Promise<void>((resolve) => { release = resolve; });
    const storedServed = vi.fn();
    server.use(noSlot,
      http.get("*/api/v1/races/:id/market-ev", ({ params }) => {
        storedServed();
        return HttpResponse.json({ ...forecastMarket, race_id: String(params.id) });
      }),
      http.get("*/api/v1/races/:id/morning-forecast", async ({ params }) => {
        await gate;
        return HttpResponse.json(morning(String(params.id)));
      }));
    renderForecast();
    await waitFor(() => expect(storedServed).toHaveBeenCalled());
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(screen.queryByTestId("forecast-model-info")).toBeNull();
    expect(screen.getByText("ROI予測を読み込み中…")).toBeInTheDocument();
    release();
    await waitFor(() => expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("種別: 自動予測(8時)"));
  });

  it("a failing stored-prediction request does not hide a valid 8時 view", async () => {
    server.use(noSlot, morningHandler(), http.get("*/api/v1/races/:id/market-ev", () => HttpResponse.json(
      { status: 503, code: "unavailable", detail: "down" }, { status: 503 })));
    renderForecast();
    await waitFor(() => expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("種別: 自動予測(8時)"));
    expect(screen.queryByTestId("expected-return-error")).toBeNull();
  });

  it("an 8時 view for another field is not shown", async () => {
    server.use(noSlot, noStored, morningHandler(forecastMarket.horses.slice(0, 1)));
    renderForecast();
    expect(await screen.findByText("当日のROI予測は未計算または再計算待ちです。")).toBeInTheDocument();
    expect(screen.queryByText(MORNING_VERSION)).toBeNull();
    expect(screen.queryByTestId("morning8-scope")).toBeNull();
  });
});
