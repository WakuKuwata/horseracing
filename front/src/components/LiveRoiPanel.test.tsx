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
const recorded = [horse(1, 2.0, 0.84, 0.8427), horse(2, 35.0, 1.24, 1.1938), horse(3, 5.0, 1.0, 1.0419), horse(4, 6.0, 0.99, 0.9432)];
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
  place: [], place_reason: null,
  place_notes: ["複勝は、期待値 1.2 以上の馬だけを出しています。", "判断時の複勝オッズは払戻の下限です。"],
  place_bands: [
    { lower: 0.9, upper: 1.0, bets: 61276, hit_rate: 0.3, roi: 0.8882, roi_lower95: 0.879, roi_since_2019: 0.8699, roi_at_final_odds: 0.917, reference: false },
    { lower: 1.2, upper: null, bets: 8915, hit_rate: 0.3015, roi: 0.9407, roi_lower95: 0.905, roi_since_2019: 0.9784, roi_at_final_odds: 1.055, reference: true },
  ],
};
const placeHorse = { horse_number: 3, place_odds_low: 3.4, place_p: 0.373, ev: 1.268, past_roi: 0.9407, past_roi_lower95: 0.905, past_roi_since_2019: 0.9784 };
const entries = [
  { horse_number: 1, horse_name: "イチ", entry_status: "started" },
  { horse_number: 2, horse_name: "ニ", entry_status: "started" },
  { horse_number: 3, horse_name: "サン", entry_status: "started" },
  { horse_number: 4, horse_name: "ヨン", entry_status: "started" },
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

  it("期待値 1.0 以上の馬を高い順に並べ(0.9 台はほかの馬に入れ)、過去の回収率は帯の表(折りたたみ)にだけ出す", async () => {
    const { container } = show(base);
    const rows = await screen.findAllByTestId("live-roi-horse");
    expect(rows.map((r) => within(r).getAllByRole("cell")[0]?.textContent?.slice(0, 3))).toEqual(["2 ニ", "3 サ"]);
    expect(rows[0]).not.toHaveTextContent(/119%|2019 年/);
    expect(rows[0]).toHaveTextContent("振れが大きい");
    // 馬の表には過去の回収率の列を置かない(帯の表の見出しにだけある)
    expect(within(rows[0].closest("table")!).queryByRole("columnheader", { name: "過去の回収率" })).toBeNull();
    expect(rows[1]).not.toHaveTextContent("振れが大きい");
    // 補正後の勝率と、全頭のオッズから出した市場の確率を並べる(1/2+1/35+1/5+1/6 = 0.8952)
    expect(within(rows[1]).getAllByRole("cell")[3]).toHaveTextContent("20.0%市場 22.3%");
    expect(within(rows[0].closest("table")!).getByRole("columnheader", { name: "補正後の勝率" })).toBeInTheDocument();
    expect(screen.getByTestId("live-roi-two-rates")).toHaveTextContent("期待値の計算には使っていません");
    expect(screen.getAllByTestId("live-roi-rest").map((r) => r.textContent?.slice(0, 3))).toEqual(["4 ヨ", "1 イ"]);
    expect(screen.getByText("ほかの 2 頭(期待値 1.0 未満)")).toBeInTheDocument();
    expect(screen.getByTestId("live-roi-notes")).toHaveTextContent("保証するものではありません");
    expect(screen.getByTestId("live-roi-bands")).toHaveTextContent("0.9〜1.0過去 90% 以上94.3%92.0%");
    expect(screen.getByTestId("live-roi-bands-details")).not.toHaveAttribute("open");
    expect(screen.getByTestId("live-roi-bands-details")).toContainElement(screen.getByTestId("live-roi-notes"));
    // 買う導線・煽る語・損益の色を置かない
    expect(screen.queryByRole("button")).toBeNull();
    expect(screen.queryByRole("link")).toBeNull();
    expect(container.textContent ?? "").not.toMatch(EXPECTED_RETURN_SCOPE);
    expect(container.querySelector(PROFIT_COLOUR_SELECTOR)).toBeNull();
  });

  it("複勝は期待値 1.2 以上の馬だけを、判断のときの値で出す", async () => {
    const { container } = show({ ...base, place: [placeHorse] });
    const rows = await screen.findAllByTestId("live-roi-place");
    expect(rows).toHaveLength(1);
    expect(rows[0]).toHaveTextContent("3 サン3.41.26");
    expect(rows[0]).not.toHaveTextContent(/下限|2019 年/);
    expect(rows[0]).toHaveTextContent("37.3%");
    expect(screen.getByRole("heading", { name: "複勝(期待値 1.2 以上だけ・15:13 の判断のときの値)" })).toBeInTheDocument();
    expect(screen.getByTestId("live-roi-place-bands")).toHaveTextContent("1.2 以上過去 90% 以上94.1%90.5%97.8%");
    expect(screen.getByTestId("live-roi-place-notes")).toHaveTextContent("払戻の下限");
    expect(container.querySelector(PROFIT_COLOUR_SELECTOR)).toBeNull();
    expect(screen.queryByRole("button")).toBeNull();
  });

  it("複勝の該当が無いとき・読めないときは、そう書く", async () => {
    show(base);
    expect(await screen.findByTestId("live-roi-place-none")).toHaveTextContent("1.2 以上の馬はいません");
    expect(screen.queryByTestId("live-roi-place")).toBeNull();
  });

  it("複勝を読めないときは理由を書き、単勝はそのまま出す", async () => {
    show({ ...base, place_reason: "tyb_mismatch" });
    expect(await screen.findByTestId("live-roi-place-unavailable")).toHaveTextContent("判断の記録と合わない");
    expect(screen.getAllByTestId("live-roi-horse")).toHaveLength(2);
    expect(screen.queryByTestId("live-roi-place")).toBeNull();
  });

  it("複勝の欄の無い古い API の応答では、複勝の節を出さず単勝はそのまま出す", async () => {
    const old: Partial<LimitedRaceResponse> = { ...base };
    for (const k of ["place", "place_reason", "place_notes", "place_bands"] as const) delete old[k];
    show(old);
    expect(await screen.findAllByTestId("live-roi-horse")).toHaveLength(2);
    expect(screen.queryByRole("heading", { name: /複勝/ })).toBeNull();
    expect(screen.queryByTestId("live-roi-place-notes")).toBeNull();
  });

  it("今のオッズがあれば計算し直した値で並べ、判断のときの値を添える", async () => {
    show({
      ...base, current_reason: null, current_at: "2026-12-19T15:19:30+09:00",
      current: [horse(1, 2.3, 1.01, 1.0419), horse(2, 33.0, 1.34, 1.1938), horse(3, 4.0, 0.95, 0.9432), horse(4, 5.0, 0.8, 0.8427)],
    });
    const rows = await screen.findAllByTestId("live-roi-horse");
    expect(rows.map((r) => within(r).getAllByRole("cell")[0]?.textContent?.slice(0, 3))).toEqual(["2 ニ", "1 イ"]);
    expect(rows[1]).toHaveTextContent("2.31.01");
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
    show({ ...base, horses: [recorded[0], recorded[3]] });
    expect(await screen.findByTestId("live-roi-none")).toHaveTextContent("期待値 1.0 以上の馬はいません");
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
    show({ status: 500, code: "x", detail: "x" }, { status: 500, day: todayJst() }); // 過去の日は枠ごと出さない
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
