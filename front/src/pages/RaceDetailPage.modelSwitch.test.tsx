import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it } from "vitest";

import type { PredictionResponse, RaceDetail } from "../api/types";
import { LegacyPredictionComparison } from "../components/LegacyPredictionComparison";
import { happyHandlers, http, HttpResponse, marketEvAvailable, raceDetail } from "../tests/fixtures";
import { server } from "../tests/server";
import { renderWithProviders } from "../tests/utils";
import { RaceDetailPage } from "./RaceDetailPage";

const AVAIL = [
  { model_version: "m-active", display_name: "意思決定支援", purpose: "独立予測",
    adoption_status: "active", is_selected: true },
  { model_version: "m-acc", display_name: "精度最優先", purpose: "オッズ込み",
    adoption_status: "candidate", is_selected: false },
];

const activeResp: PredictionResponse = {
  race_id: "200806010111",
  horses: [{ horse_id: "h1", horse_number: 1, win: 0.32, top2: 0.5, top3: 0.7,
             market_win_prob: null, prior_starts_band: "many", divergence: null, explanation: null }],
  joint: null, joint_bet_type: null, joint_logic_version: null,
  market_prob_source: "win_odds_vote_share", canonical_consistent: true,
  odds_as_of: "2008-06-01T05:00:00Z", odds_source: "final",
  run: { prediction_run_id: "run-active", logic_version: "lv", model_version: "m-active",
         computed_at: "2008-05-31T22:00:00Z" },
  available_models: AVAIL,
};

const accResp: PredictionResponse = {
  ...activeResp,
  horses: [{ ...activeResp.horses[0], win: 0.5 }],  // different value to detect the switch
  run: { ...activeResp.run!, prediction_run_id: "run-acc", model_version: "m-acc" },
  available_models: AVAIL.map((m) => ({ ...m, is_selected: m.model_version === "m-acc" })),
};

function predictionsHandler(onModel: (mv: string | null) => Response) {
  return http.get("*/api/v1/races/:id/predictions", ({ request }) =>
    onModel(new URL(request.url).searchParams.get("model_version")),
  );
}

const comparisonRace: RaceDetail = {
  ...raceDetail,
  horses: [{ horse_id: "h1", horse_number: 1, entry_status: "started", horse_name: "イチ" }],
};

function renderComparison() {
  return renderWithProviders(<LegacyPredictionComparison raceId={comparisonRace.race_id} race={comparisonRace} />);
}

function renderDetail() {
  return renderWithProviders(
    <Routes>
      <Route path="/races/:raceId" element={<RaceDetailPage />} />
    </Routes>,
    { route: "/races/200806010111" },
  );
}

beforeEach(() => {
  server.use(http.get("*/api/v1/purchase-records", () => HttpResponse.json({ records: [] })));
});

describe("retired model switching boundary", () => {
  it("keeps the old model selector and its requests off the main ROI page", async () => {
    const predictionUrls: string[] = [];
    const marketUrls: string[] = [];
    server.use(
      http.get("*/api/v1/races/:id", () => HttpResponse.json({
        ...comparisonRace,
        horses: [...comparisonRace.horses, { horse_id: "h2", horse_number: 2, entry_status: "started" }],
      })),
      http.get("*/api/v1/races/:id/market-ev", ({ request }) => {
        marketUrls.push(request.url);
        return HttpResponse.json(marketEvAvailable);
      }),
      http.get("*/api/v1/races/:id/predictions", ({ request }) => {
        predictionUrls.push(request.url);
        return HttpResponse.json(activeResp);
      }),
      ...happyHandlers,
    );
    renderDetail();
    const table = await screen.findByRole("table", { name: "予想の出走表" });
    expect(await within(table).findByText("123.7%")).toBeInTheDocument();
    expect(within(table).getByRole("columnheader", { name: /^ROI勝率/ })).toBeInTheDocument();
    expect(screen.queryByTestId("model-select")).toBeNull();
    expect(screen.queryByRole("tab", { name: "予測モデルとの比較" })).toBeNull();
    expect(screen.queryByRole("button", { name: "予測する" })).toBeNull();
    expect(predictionUrls).toEqual([]);
    expect(marketUrls.length).toBeGreaterThan(0);
    expect(marketUrls.every((url) => new URL(url).search === "")).toBe(true);
  });

  it("keeps archived model details lazy and sends the selected model to joint probabilities", async () => {
    const predictionUrls: string[] = [];
    server.use(
      http.get("*/api/v1/races/:id/predictions", ({ request }) => {
        predictionUrls.push(request.url);
        return HttpResponse.json(new URL(request.url).searchParams.get("model_version") === "m-acc" ? accResp : activeResp);
      }),
      ...happyHandlers,
    );
    renderComparison();
    await screen.findByTestId("model-select");
    await userEvent.selectOptions(screen.getByTestId("model-select"), "m-acc");
    await screen.findByTestId("viewing-non-adopted");
    expect(predictionUrls.every((url) => !new URL(url).searchParams.has("bet_type"))).toBe(true);
    await userEvent.click(screen.getByText("モデル情報・結合確率", { selector: "summary" }));
    await waitFor(() => expect(predictionUrls.some((url) => {
      const params = new URL(url).searchParams;
      return params.get("model_version") === "m-acc" && params.get("bet_type") === "quinella";
    })).toBe(true));
    expect(screen.getByTestId("model-select")).toHaveValue("m-acc");
  });

  it("defaults to the adopted model with an adopted badge and marks it in the selector", async () => {
    server.use(...happyHandlers);
    server.use(predictionsHandler((mv) => HttpResponse.json(mv === "m-acc" ? accResp : activeResp)));
    renderComparison();

    expect(await screen.findByTestId("model-select")).toBeInTheDocument();
    expect(screen.getByTestId("viewing-adopted")).toHaveTextContent("採用モデルを表示中");
    // adopted model marked "（採用）" in its option
    expect(screen.getByRole("option", { name: /意思決定支援（採用）/ })).toBeInTheDocument();
    expect((await screen.findAllByText("32.0%")).length).toBeGreaterThan(0);
  });

  it("switching to a non-adopted model refetches and flips the badge; adopted stays marked", async () => {
    server.use(...happyHandlers);
    server.use(predictionsHandler((mv) => HttpResponse.json(mv === "m-acc" ? accResp : activeResp)));
    renderComparison();

    await screen.findByTestId("model-select");
    await userEvent.selectOptions(screen.getByTestId("model-select"), "m-acc");

    // refetched m-acc's prediction (0.5) and now viewing a non-adopted model
    expect((await screen.findAllByText("50.0%")).length).toBeGreaterThan(0);
    expect(screen.getByTestId("viewing-non-adopted")).toBeInTheDocument();
    // C1: the adopted model is still marked "（採用）" even though a non-adopted one is selected
    expect(screen.getByRole("option", { name: /意思決定支援（採用）/ })).toBeInTheDocument();
  });

  it("shows a distinct 未生成 state (not an alert) when the selected model has no run (404)", async () => {
    server.use(...happyHandlers);
    server.use(
      predictionsHandler((mv) =>
        mv === "m-acc"
          ? HttpResponse.json(
              { status: 404, code: "prediction_unavailable", detail: "no run" },
              { status: 404 },
            )
          : HttpResponse.json(activeResp),
      ),
    );
    renderComparison();

    await screen.findByTestId("model-select");
    await userEvent.selectOptions(screen.getByTestId("model-select"), "m-acc");

    expect(await screen.findByTestId("model-unavailable")).toBeInTheDocument();
    // distinct from the generic error alert
    expect(within(screen.getByRole("region", { name: "予測モデルとの比較" })).queryByRole("alert")).toBeNull();
    expect(within(screen.getByRole("table", { name: "予測モデルの出走表" })).queryByRole("alert")).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "採用モデルの表示へ戻る" }));
    expect(await screen.findByTestId("viewing-adopted")).toBeInTheDocument();
    expect(screen.queryByTestId("model-unavailable")).toBeNull();
  });

  // B10: the role wording comes from model_versions (display_name / purpose), not from the front.
  it("labels the comparison with the selected model and the slip with the adopted model (B10)", async () => {
    server.use(...happyHandlers);
    server.use(
      predictionsHandler((mv) => HttpResponse.json(mv === "m-acc" ? accResp : activeResp)),
      http.get("*/api/v1/races/:id/recommendations", () =>
        HttpResponse.json({ race_id: "200806010111", items: [], win_policy_status: "no_bet",
          favorite_baseline: null }),
      ),
    );
    renderComparison();
    await screen.findByTestId("model-select");
    expect(screen.getByTestId("legacy-comparison-note")).toHaveTextContent(
      "意思決定支援の勝率・判断要因と",
    );
    expect(screen.getByTestId("model-purpose")).toHaveTextContent("独立予測");
    expect(screen.getByRole("heading", { name: "意思決定支援の買い目（比較用）" })).toBeInTheDocument();
    expect(screen.queryByText(/旧予測モデル/)).toBeNull();

    await userEvent.selectOptions(screen.getByTestId("model-select"), "m-acc");
    await screen.findByTestId("viewing-non-adopted");
    // the note follows the model on screen; the slip keeps the ADOPTED model's label (FR-024)
    expect(screen.getByTestId("legacy-comparison-note")).toHaveTextContent("精度最優先の勝率・判断要因と");
    expect(screen.getByRole("heading", { name: "意思決定支援の買い目（比較用）" })).toBeInTheDocument();
  });
});
