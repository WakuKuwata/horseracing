import { screen } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import { isStale, type TimedDecisionsResponse } from "../api/timed";
import { EXPECTED_RETURN_SCOPE } from "../lib/forbiddenPhrases";
import { server } from "../tests/server";
import { renderWithProviders } from "../tests/utils";
import { dayReason, TimedPage } from "./TimedPage";

const history = {
  period: "2003-01-01〜2026-11-08",
  bets: 74410,
  hits: 10906,
  roi: 0.9658,
  lower: 0.9251,
  loss_per_100: 3.42,
  controls_roi: { C1: 0.803, C2: 0.769, C3: 0.764 },
  by_year: [{ year: 2026, bets: 2585, hits: 401, roi: 0.9685 }],
  replay_races: 2585,
  replay_changed: 18,
};
const base: TimedDecisionsResponse = {
  status: "available",
  reason: null,
  version: "timed-v1",
  time_point: "prev",
  date: "2026-12-19",
  heartbeat: new Date(Date.now() - 60_000).toISOString(),
  notes: ["損は出ます。過去の回収率は 96.6% で、100% を下回ります。利益は保証しません。"],
  history,
  day: {
    status: "PUBLISHED",
    cutoff: "2026-12-18T23:30:00+09:00",
    decided_at: "2026-12-18T23:31:00+09:00",
    published_at: "2026-12-18T23:31:40+09:00",
    valid_until: "2026-12-19T16:25:00+09:00",
    after_post: false,
    reasons: [],
  },
  races: [
    {
      race_id: "202606050101", status: "OK", reasons: [], post_at: "2026-12-19T10:05:00+09:00", field: 16,
      pick: { horse_number: 7, O: 8.2, p: 0.14, r: 1.02, ev: 1.17 }, settlement: null,
    },
    {
      race_id: "202606050102", status: "OK", reasons: [], post_at: "2026-12-19T10:35:00+09:00", field: 12,
      pick: null, settlement: null,
    },
    { race_id: "202606050103", status: "UNAVAILABLE", reasons: ["O_MISSING"], post_at: null, field: null, pick: null, settlement: null },
  ],
  record: { since: "2026-12-19", bets: 0, hits: 0, stake: 0, pnl: 0, pending: 1, refunds: 0, roi: null },
};

const serve = (body: TimedDecisionsResponse) =>
  server.use(http.get("*/api/v1/timed/decisions", () => HttpResponse.json(body)));

describe("TimedPage", () => {
  it("選んだ 1 頭・出せない理由・過去の成績・注記・仮想記録を出し、購入の導線はない", async () => {
    serve(base);
    renderWithProviders(<TimedPage />);
    expect(await screen.findByTestId("timed-pick")).toHaveTextContent("7 番・予想オッズ 8.2 倍");
    expect(screen.getByTestId("timed-race-unavailable")).toHaveTextContent("予想オッズの欠けた馬がいる");
    expect(screen.getByText("該当なし")).toBeInTheDocument();
    expect(screen.getByTestId("timed-history")).toHaveTextContent("将来の最低の回収率ではありません");
    expect(screen.getByTestId("timed-history")).toHaveTextContent("回収率 96.6%");
    expect(screen.getByTestId("timed-notes")).toHaveTextContent("利益は保証しません");
    expect(screen.getByTestId("timed-record")).toHaveTextContent("判断には使いません");
    expect(screen.queryByRole("button", { name: /購入|買/ })).toBeNull();
    expect(screen.getByTestId("timed-page").textContent ?? "").not.toMatch(EXPECTED_RETURN_SCOPE);
  });

  it("停止中は理由・注記・過去の成績だけを出し、判断は出さない", async () => {
    serve({ ...base, status: "unavailable", reason: "integrity_failed", day: null, races: [] });
    renderWithProviders(<TimedPage />);
    expect(await screen.findByTestId("timed-unavailable")).toHaveTextContent("一致しない");
    expect(screen.queryByTestId("timed-pick")).toBeNull();
    expect(screen.getByTestId("timed-history")).toBeInTheDocument();
  });

  it("その日が出せないときは理由を出す", async () => {
    serve({ ...base, day: { ...base.day!, status: "UNAVAILABLE", reasons: ["INPUT_MISSING:KYI"] }, races: [] });
    renderWithProviders(<TimedPage />);
    expect(await screen.findByTestId("timed-day-unavailable")).toHaveTextContent("JRDB の KYI が届かなかった");
  });

  it("理由の文言", () => {
    expect(dayReason("HISTORY_SED_MISSING:2026-12-12")).toContain("2026-12-12");
    expect(dayReason("UNKNOWN_X")).toBe("UNKNOWN_X");
  });

  it("開いたままで監視が 15 分止まったら判断を描かない", async () => {
    serve({ ...base, date: "2099-01-01", heartbeat: new Date(Date.now() - 16 * 60_000).toISOString() });
    renderWithProviders(<TimedPage />);
    expect(await screen.findByTestId("timed-unavailable")).toHaveTextContent("整合の監視が止まっている");
    expect(screen.queryByTestId("timed-pick")).toBeNull();
    expect(screen.getByTestId("timed-history")).toBeInTheDocument();
  });

  it("鮮度は当日・翌日だけ見る", () => {
    const now = Date.parse("2026-12-19T12:00:00+09:00");
    const hb = (m: number) => new Date(now - m * 60_000).toISOString();
    expect(isStale({ ...base, date: "2026-12-19", heartbeat: hb(14) }, now)).toBe(false);
    expect(isStale({ ...base, date: "2026-12-19", heartbeat: hb(16) }, now)).toBe(true);
    expect(isStale({ ...base, date: "2026-12-20", heartbeat: null }, now)).toBe(true);
    expect(isStale({ ...base, date: "2026-12-18", heartbeat: hb(600) }, now)).toBe(false);
  });
  it("全頭の規則では選んだ馬を並べ、精算を馬ごとに出す", async () => {
    const k = (n: number, settlement: { refund: boolean; returned: number } | null) => ({
      horse_number: n, O: 6.1, p: 0.2, r: 1.0, ev: 1.22, settlement,
    });
    serve({
      ...base,
      date: "2027-01-05",
      predict_year: 2027,
      rule: { thr: 0.9, cap: null, payout_adjust: true, per_race: "all" },
      races: [
        {
          race_id: "202706010101", status: "OK", reasons: [], post_at: "2027-01-05T10:05:00+09:00", field: 14,
          pick: null, settlement: null,
          picks: [k(2, { refund: false, returned: 800 }), k(5, null), k(9, { refund: true, returned: 0 })],
        },
      ],
    });
    renderWithProviders(<TimedPage />);
    expect(await screen.findAllByTestId("timed-pick")).toHaveLength(3);
    expect(screen.getByText("選んだ馬(判断時の値)")).toBeInTheDocument();
    const row = screen.getByTestId("timed-row");
    expect(row).toHaveTextContent("2 番: 的中 800 円");
    expect(row).toHaveTextContent("5 番: 未精算");
    expect(row).toHaveTextContent("9 番: 返還");
  });

  it("買わない年は、その旨を出して判断の表を出さない", async () => {
    serve({
      ...base,
      date: "2027-01-05",
      predict_year: 2027,
      rule: null,
      day: { ...base.day!, status: "NO_BET_YEAR", reasons: ["NO_BET_YEAR:2027"] },
      races: [],
    });
    renderWithProviders(<TimedPage />);
    expect(await screen.findByTestId("timed-day-nobet")).toHaveTextContent("買いを出しません");
    expect(screen.queryByTestId("timed-row")).toBeNull();
  });

  it("lock の世代が切り替わっている間は理由だけを出す", async () => {
    serve({ ...base, status: "unavailable", reason: "lock_changed", day: null, races: [] });
    renderWithProviders(<TimedPage />);
    expect(await screen.findByTestId("timed-unavailable")).toHaveTextContent("切り替えている途中");
    expect(screen.queryByTestId("timed-pick")).toBeNull();
  });

  it("年の理由の文言", () => {
    expect(dayReason("NO_BET_YEAR:2027")).toBe("2027 年は買いを出さない年");
  });
});
