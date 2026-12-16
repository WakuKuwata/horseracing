import { screen, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import type { LimitedHorse, LimitedRaceResponse } from "../api/limited";
import { EXPECTED_RETURN_SCOPE, PROFIT_COLOUR_SELECTOR } from "../lib/forbiddenPhrases";
import { formatEv, todayJst } from "../lib/limitedReason";
import { LIMITED_RACE_NOT_DECIDED, server } from "../tests/server";
import { renderWithProviders } from "../tests/utils";
import { LiveRoiPanel } from "./LiveRoiPanel";

const DAY = "2026-12-19";
const horse = (horse_number: number, odds: number, ev: number, past_roi: number, over: Partial<LimitedHorse> = {}): LimitedHorse => ({
  horse_number, odds, p: ev / odds, ev, past_roi, past_roi_since_2019: past_roi + 0.01,
  reference: ev >= 0.9, volatile: odds >= 30, ...over,
});
const recorded = [horse(1, 2.0, 0.84, 0.8427), horse(2, 35.0, 1.24, 1.1938), horse(3, 5.0, 0.93, 0.9432)];
const base: LimitedRaceResponse = {
  status: "available", reason: null, detail: [], version: "limited-v1", race_id: "202606050411",
  heartbeat: "2026-12-19T15:20:00+09:00",
  notes: ["1 レースごとの結果は大きく振れます。", "利益を保証するものではありません。"],
  bands: [
    { lower: 0, upper: 0.7, bets: 440229, hit_rate: 0.026, roi: 0.5211, roi_lower95: 0.504, roi_since_2019: 0.542, roi_at_final_odds: 0.528, reference: false },
    { lower: 0.9, upper: 1.0, bets: 111275, hit_rate: 0.102, roi: 0.9432, roi_lower95: 0.92, roi_since_2019: 0.9466, roi_at_final_odds: 0.945, reference: true },
    { lower: 1.2, upper: null, bets: 9816, hit_rate: 0.076, roi: 1.1938, roi_lower95: 1.093, roi_since_2019: 1.1556, roi_at_final_odds: 1.196, reference: true },
  ],
  post_at: "2026-12-19T15:25:00+09:00", decided_at: "2026-12-19T15:14:00+09:00",
  odds_at: "2026-12-19T15:13:10+09:00", horses: recorded,
  current_at: null, current: [], current_reason: "no_newer_odds",
};
const entries = [
  { horse_number: 1, horse_name: "イチ", entry_status: "started" },
  { horse_number: 2, horse_name: "ニ", entry_status: "started" },
  { horse_number: 3, horse_name: "サン", entry_status: "started" },
];

function show(body: unknown, { day = DAY, status = 200, rows = entries } = {}) {
  server.use(http.get("*/api/v1/limited/races/:id", () => HttpResponse.json(body as object, { status })));
  return renderWithProviders(<LiveRoiPanel raceId="202606050411" raceDate={day} entries={rows} />);
}

describe("LiveRoiPanel", () => {
  it("期待値は切り捨てで書き、帯の境目をまたがせない", () => {
    expect([0.998, 1.0, 1.005, 0.9, 0.8999, 1.1, 1.2, 1.17].map(formatEv))
      .toEqual(["0.99", "1.00", "1.00", "0.90", "0.89", "1.10", "1.20", "1.17"]);
  });

  it("期待値 0.9 以上の馬を高い順に、過去の回収率つきで並べる", async () => {
    const { container } = show(base);
    const rows = await screen.findAllByTestId("live-roi-horse");
    expect(rows.map((r) => within(r).getAllByRole("cell")[0]?.textContent?.slice(0, 3))).toEqual(["2 ニ", "3 サ"]);
    expect(rows[0]).toHaveTextContent("119%2019 年〜 120%");
    expect(rows[0]).toHaveTextContent("振れが大きい");
    expect(rows[1]).toHaveTextContent("94%");
    expect(rows[1]).not.toHaveTextContent("振れが大きい");
    expect(screen.getByTestId("live-roi-rest")).toHaveTextContent("イチ");
    expect(screen.getByTestId("live-roi-notes")).toHaveTextContent("保証するものではありません");
    expect(screen.getByTestId("live-roi-bands")).toHaveTextContent("0.9〜1.0過去 90% 以上94.3%92.0%");
    // 買う導線・煽る語・損益の色を置かない
    expect(screen.queryByRole("button")).toBeNull();
    expect(screen.queryByRole("link")).toBeNull();
    expect(container.textContent ?? "").not.toMatch(EXPECTED_RETURN_SCOPE);
    expect(container.querySelector(PROFIT_COLOUR_SELECTOR)).toBeNull();
  });

  it("今のオッズがあれば計算し直した値で並べ、判断のときの値を添える", async () => {
    show({
      ...base, current_reason: null, current_at: "2026-12-19T15:19:30+09:00",
      current: [horse(1, 2.3, 0.91, 0.9432), horse(2, 33.0, 1.34, 1.1938), horse(3, 4.0, 0.89, 0.8427)],
    });
    const rows = await screen.findAllByTestId("live-roi-horse");
    expect(rows.map((r) => within(r).getAllByRole("cell")[0]?.textContent?.slice(0, 3))).toEqual(["2 ニ", "1 イ"]);
    expect(rows[1]).toHaveTextContent("2.30.91");
    expect(rows[1]).toHaveTextContent("2.0 倍・期待値 0.84");
    expect(screen.getByTestId("live-roi-time")).toHaveTextContent("15:19 に取得したオッズ");
    expect(screen.getByTestId("live-roi-time")).toHaveTextContent("15:13 に取得");
  });

  it("取消が出たら、今の値を出さない理由と取消の馬を示す", async () => {
    show({ ...base, current_reason: "field_changed" }, {
      rows: entries.map((e) => (e.horse_number === 2 ? { ...e, entry_status: "cancelled" } : e)),
    });
    expect((await screen.findAllByTestId("live-roi-horse"))[0]).toHaveTextContent("取消・除外");
    expect(screen.getByTestId("live-roi-time")).toHaveTextContent("出走馬が変わった");
  });

  it("該当する馬がいなければ、そう書く", async () => {
    show({ ...base, horses: [recorded[0]] });
    expect(await screen.findByTestId("live-roi-none")).toHaveTextContent("90% 以上の馬はいません");
    expect(screen.queryByTestId("live-roi-horse")).toBeNull();
  });

  it("停止中・計算が古いとき・読めないときは、馬を出さない", async () => {
    const { unmount } = show({ ...base, status: "unavailable", reason: "integrity_failed", horses: [] }, { day: "2999-01-01" });
    expect(await screen.findByTestId("live-roi-unavailable")).toHaveTextContent("一致しない");
    unmount();
    const old = show({ ...base, heartbeat: new Date(Date.now() - 11 * 60_000).toISOString() }, { day: todayJst() });
    expect(await screen.findByTestId("live-roi-unavailable")).toHaveTextContent("計算が止まっている");
    expect(screen.queryByTestId("live-roi-horse")).toBeNull();
    old.unmount();
    show({ status: 500, code: "x", detail: "x" }, { status: 500 });
    expect(await screen.findByText(/読み込めませんでした/)).toBeInTheDocument();
    expect(screen.queryByTestId("live-roi-horse")).toBeNull();
  });

  it("判断の前は出る時刻の目安を書き、判断の無い過去のレースには枠を出さない", async () => {
    const { unmount } = show(LIMITED_RACE_NOT_DECIDED, { day: todayJst() });
    expect(await screen.findByTestId("live-roi-unavailable")).toHaveTextContent("30〜3 分前");
    unmount();
    const { queryClient } = show(LIMITED_RACE_NOT_DECIDED, { day: "2020-01-01" });
    await expect.poll(() => queryClient.isFetching()).toBe(0);
    expect(screen.queryByTestId("live-roi-panel")).toBeNull();
  });
});
