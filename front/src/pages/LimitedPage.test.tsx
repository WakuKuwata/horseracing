import { screen } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import type { LimitedDecisionsResponse } from "../api/limited";
import { EXPECTED_RETURN_SCOPE } from "../lib/forbiddenPhrases";
import { server } from "../tests/server";
import { renderWithProviders } from "../tests/utils";
import { isStale, todayJst } from "../lib/limitedReason";
import { LimitedPage } from "./LimitedPage";

const NOTES = ["過去データだけの検証で合格した型です。", "今後の利益を保証するものではありません。"];
const base: LimitedDecisionsResponse = {
  status: "available",
  reason: null,
  version: "limited-v1",
  date: "2026-12-19",
  heartbeat: "2026-12-19T12:00:00+09:00",
  notes: NOTES,
  decisions: [
    {
      race_id: "202606050411",
      post_at: "2026-12-19T15:25:00+09:00",
      decided_at: "2026-12-19T15:14:00+09:00",
      tyb_acquired_at: "2026-12-19T15:13:10+09:00",
      field: 16,
      candidates: [{ horse_number: 7, odds: 12.3, p: 0.095, ev: 1.17, past_roi: 1.1412, past_roi_since_2019: 1.0364, volatile: false }],
      near: [{ horse_number: 3, odds: 35.1, p: 0.0268, ev: 0.94, past_roi: 0.9432, past_roi_since_2019: 0.9466, volatile: true }],
      place: [{ horse_number: 5, place_odds_low: 3.4, place_p: 0.373, ev: 1.268, past_roi: 0.9407, past_roi_lower95: 0.905, past_roi_since_2019: 0.9784 }],
      place_reason: null,
    },
  ],
  record: {
    since: "2026-12-19", bets: 3, hits: 1, stake: 300, pnl: 50, pending: 1, roi: 1.1667,
  },
};

const serve = (body: LimitedDecisionsResponse) =>
  server.use(http.get("*/api/v1/limited/decisions", () => HttpResponse.json(body)));

describe("LimitedPage", () => {
  it("候補・注記・仮想記録を出し、購入の導線はない", async () => {
    serve(base);
    renderWithProviders(<LimitedPage />);
    expect(await screen.findByTestId("limited-candidate")).toHaveTextContent("7 番 12.3 倍");
    expect(screen.getByTestId("limited-candidate")).toHaveTextContent("過去の回収率 114%");
    // 期待値 0.9〜1 の馬は候補と別の列に出す
    expect(screen.getByTestId("limited-near")).toHaveTextContent("3 番 35.1 倍");
    expect(screen.getByTestId("limited-near")).toHaveTextContent("過去の回収率 94%・30 倍以上で振れが大きい");
    expect(screen.getByTestId("limited-candidate")).not.toHaveTextContent("振れが大きい");
    expect(screen.getByTestId("limited-past-roi-note")).toHaveTextContent("大きく振れます");
    // 複勝の期待値 1.2 以上は別の列
    expect(screen.getByTestId("limited-place")).toHaveTextContent("5 番 複勝 3.4 倍(下限)・期待値 1.26・過去の回収率 94%");
    expect(screen.getByTestId("limited-past-roi-note")).toHaveTextContent("複勝は期待値 1.2 以上の馬だけ");
    expect(screen.getByTestId("limited-notes")).toHaveTextContent("保証するものではありません");
    expect(screen.getByTestId("limited-record")).toHaveTextContent("判断には使いません");
    expect(screen.queryByRole("button", { name: /購入|買/ })).toBeNull();
    expect(screen.getByTestId("limited-page").textContent ?? "").not.toMatch(EXPECTED_RETURN_SCOPE);
  });

  it("複勝の欄の無い古い API の応答でも落ちない", async () => {
    const old = { ...base.decisions[0]! };
    delete old.place;
    delete old.place_reason;
    serve({ ...base, decisions: [old] });
    renderWithProviders(<LimitedPage />);
    expect(await screen.findByTestId("limited-candidate")).toHaveTextContent("7 番 12.3 倍");
    expect(screen.queryByTestId("limited-place")).toBeNull();
  });

  it("停止中は理由と注記だけを出し、候補は出さない", async () => {
    serve({ ...base, status: "unavailable", reason: "stale", decisions: [] });
    renderWithProviders(<LimitedPage />);
    expect(await screen.findByTestId("limited-unavailable")).toHaveTextContent("計算が止まっている");
    expect(screen.getByTestId("limited-notes")).toBeInTheDocument();
    expect(screen.queryByTestId("limited-candidate")).toBeNull();
  });

  it("整合の停止を出す", async () => {
    serve({ ...base, status: "unavailable", reason: "integrity_failed", decisions: [], record: null });
    renderWithProviders(<LimitedPage />);
    expect(await screen.findByTestId("limited-unavailable")).toHaveTextContent("一致しない");
  });

  it("停止の理由ごとに文言を分ける", async () => {
    serve({ ...base, status: "unavailable", reason: "no_model_for_year", detail: ["NO_MODEL_FOR_YEAR:2027"], decisions: [] });
    renderWithProviders(<LimitedPage />);
    const el = await screen.findByTestId("limited-unavailable");
    expect(el).toHaveTextContent("この年のモデルがまだ登録されていない");
    expect(el).toHaveTextContent("2027 年");
    expect(el).not.toHaveTextContent("一致しない");
    expect(screen.queryByTestId("limited-candidate")).toBeNull();
  });

  it("入力の欠けは件数を添える", async () => {
    serve({
      ...base,
      status: "unavailable",
      reason: "input_incomplete",
      detail: ["INPUT_UKC_INCOMPLETE:370/499"],
      decisions: [],
    });
    renderWithProviders(<LimitedPage />);
    const el = await screen.findByTestId("limited-unavailable");
    expect(el).toHaveTextContent("出走馬データがそろっていない");
    expect(el).toHaveTextContent("499 頭中 370 頭欠けています");
  });

  it("知らない理由と内訳は安全側の文言にして、内訳は出さない", async () => {
    serve({ ...base, status: "unavailable", reason: "brand_new" as never, detail: ["SECRET:x"], decisions: [] });
    renderWithProviders(<LimitedPage />);
    const el = await screen.findByTestId("limited-unavailable");
    expect(el).toHaveTextContent("一致しない");
    expect(el).not.toHaveTextContent("SECRET");
  });

  it("API がエラーなら候補を描かない", async () => {
    server.use(http.get("*/api/v1/limited/decisions", () => HttpResponse.json({ detail: "x" }, { status: 500 })));
    renderWithProviders(<LimitedPage />);
    expect(await screen.findByText(/読み込めませんでした/)).toBeInTheDocument();
    expect(screen.queryByTestId("limited-candidate")).toBeNull();
  });

  it("当日の heartbeat が古ければ候補を描かない", async () => {
    const old = new Date(Date.now() - 11 * 60 * 1000).toISOString();
    serve({ ...base, date: todayJst(), heartbeat: old });
    renderWithProviders(<LimitedPage />);
    expect(await screen.findByTestId("limited-unavailable")).toHaveTextContent("計算が止まっている");
    expect(screen.queryByTestId("limited-candidate")).toBeNull();
  });

  it("isStale は過去の日を問わない", () => {
    const now = new Date("2026-12-20T03:00:00Z");
    expect(isStale("2026-12-19", "2026-12-19T06:00:00Z", now)).toBe(false);
    expect(isStale("2026-12-20", "2026-12-20T02:40:00Z", now)).toBe(true);
    expect(isStale("2026-12-20", "2026-12-20T02:55:00Z", now)).toBe(false);
  });
});
