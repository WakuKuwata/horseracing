import { screen, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import type { LimitedRaceResponse } from "../api/limited";
import type { TimedDecisionsResponse } from "../api/timed";
import type { WinRankSelection } from "../api/types";
import { EXPECTED_RETURN_SCOPE, PROFIT_COLOUR_SELECTOR } from "../lib/forbiddenPhrases";
import { LIMITED_DAY_EMPTY, LIMITED_RACE_NOT_DECIDED, server } from "../tests/server";
import { renderWithProviders } from "../tests/utils";
import { RaceRecommendationsPanel } from "./RaceRecommendationsPanel";

const RACE = "202606050411";
const DAY = "2999-12-19"; // 未来の日(過去の日は「出ていません」と出す)
const entries = [
  { horse_number: 1, horse_name: "イチ" },
  { horse_number: 2, horse_name: "ニ" },
  { horse_number: 3, horse_name: "サン" },
];
const timed = (over: Partial<TimedDecisionsResponse> = {}): TimedDecisionsResponse => ({
  status: "available", reason: null, version: "timed-v1", time_point: "prev", date: DAY,
  heartbeat: new Date().toISOString(), notes: [],
  history: { period: "2003〜2026-11-08", bets: 74000, hits: 9000, roi: 0.966, lower: 0.925, loss_per_100: 3.4,
    controls_roi: {}, by_year: [], replay_races: 0, replay_changed: 0 },
  day: { status: "PUBLISHED", cutoff: null, decided_at: null, published_at: null, valid_until: null, after_post: false, reasons: [] },
  races: [{ race_id: RACE, status: "OK", reasons: [], post_at: null, field: 3,
    pick: { horse_number: 2, O: 6.8, p: 0.16, r: 1.0, ev: 1.12 }, settlement: null }],
  record: null, ...over,
});
const live: LimitedRaceResponse = {
  ...(LIMITED_RACE_NOT_DECIDED as LimitedRaceResponse),
  status: "available", reason: null, race_id: RACE, heartbeat: new Date().toISOString(),
  decided_at: "2026-12-19T15:14:00+09:00",
  horses: [
    { horse_number: 1, odds: 2.0, p: 0.42, ev: 0.95, past_roi: 0.94, past_roi_since_2019: 0.95, reference: true, volatile: false },
    { horse_number: 3, odds: 5.0, p: 0.21, ev: 1.05, past_roi: 1.04, past_roi_since_2019: 1.05, reference: true, volatile: false },
  ],
  place: [{ horse_number: 1, place_odds_low: 1.4, place_p: 0.9, ev: 1.26, past_roi: 0.94, past_roi_lower95: 0.9, past_roi_since_2019: 0.97 }],
};
const evaluated: WinRankSelection = {
  status: "expired", observed_at: "2026-12-19T15:10:00+09:00", expires_at: "2026-12-19T15:25:00+09:00",
  candidates: [{ horse_id: "h3", horse_number: 3, official_win_odds: 5.2, expected_return: 1.31, model_rank: 2, market_rank: 5, win_probability: 0.25 }],
};

function show(selection: WinRankSelection | undefined = undefined) {
  renderWithProviders(
    <RaceRecommendationsPanel raceId={RACE} raceDate={DAY} entries={entries} selection={selection} selectionLoading={false} />,
  );
}

describe("RaceRecommendationsPanel", () => {
  it("過去の日に判断が無ければ、出ていないと出す", async () => {
    renderWithProviders(
      <RaceRecommendationsPanel raceId={RACE} raceDate="2026-12-13" entries={entries} selection={undefined} selectionLoading={false} />,
    );
    expect(await screen.findByText("この日は出ていません")).toBeInTheDocument();
    // 30 分前と 30〜3 分前の 2 行とも
    expect(await screen.findAllByText("このレースでは出ていません")).toHaveLength(2);
  });

  it("決まっていない時点は、いつ決まるかを出す", async () => {
    show({ status: "pending", candidates: [] });
    expect(await screen.findByText(/前日 23:30 に決まります/)).toBeInTheDocument();
    expect(await screen.findByText(/発走 30〜3 分前に決まります/)).toBeInTheDocument();
    expect(await screen.findByText(/発走 30 分前の JRA 公式オッズが届くと決まります/)).toBeInTheDocument();
  });

  it("決まった時点は発走後も並べ、15 分前の単勝候補は出さない", async () => {
    server.use(
      http.get("*/api/v1/timed/decisions", () => HttpResponse.json(timed())),
      http.get("*/api/v1/limited/races/:id", () => HttpResponse.json(live)),
      http.get("*/api/v1/limited/decisions", () =>
        HttpResponse.json({ ...LIMITED_DAY_EMPTY, date: DAY, decisions: [{ race_id: RACE, candidates: [{ horse_number: 3 }] }] })),
    );
    show(evaluated);
    const prev = await screen.findByTestId("race-rec-prev");
    expect(prev).toHaveTextContent("単勝 2 番 ニ・予想オッズ 6.8 倍・期待値 1.12");
    // 過去の回収率は、この表には出さない(2026-12-19 利用者の判断)
    expect(screen.getByTestId("race-recs").textContent).not.toMatch(/過去の回収率/);
    const near = await screen.findByTestId("race-rec-near-win");
    expect(near).toHaveTextContent("単勝 3 番 サン・5.0 倍");
    expect(near).toHaveTextContent("期待値");
    expect(await screen.findByText(/限定運用の候補/)).toBeInTheDocument();
    expect(screen.getAllByTestId("race-rec-near-win")).toHaveLength(1); // 期待値 1.0 未満の馬は(過去 90% 以上の帯でも)出さない
    expect(screen.getByTestId("race-rec-near-place")).toHaveTextContent("複勝 1 番 イチ・1.4 倍(下限)");
    // 15 分前の単勝候補(前の決まり)は、記録があっても出さない
    expect(screen.queryByText(/5\.2 倍|131%/)).toBeNull();
    expect(screen.queryByRole("rowheader", { name: /^発走 15 分前/ })).toBeNull();
    expect(screen.queryByRole("link", { name: /単勝候補/ })).toBeNull();
    const panel = screen.getByTestId("race-recs");
    expect(panel.textContent ?? "").not.toMatch(EXPECTED_RETURN_SCOPE);
    expect(panel.querySelector(PROFIT_COLOUR_SELECTOR)).toBeNull();
    expect(within(panel).getByRole("link", { name: /参考の買い\(前日\)の画面/ })).toHaveAttribute("href", `/timed?date=${DAY}`);
  });

  it("30 分前の版は、新しいオッズがあればそれで計算し直した値を出す", async () => {
    const t30: LimitedRaceResponse = {
      ...live, version: "limited-t30-v1", place: [], odds_at: "2026-12-19T14:57:00+09:00", decision_source: "manual_refresh",
      current_at: "2026-12-19T15:05:00+09:00",
      current: [
        { horse_number: 1, odds: 2.2, p: 0.42, ev: 1.0, past_roi: 1.04, past_roi_since_2019: 1.02, reference: true, volatile: false },
        { horse_number: 3, odds: 4.0, p: 0.21, ev: 0.92, past_roi: 0.94, past_roi_since_2019: 0.95, reference: true, volatile: false },
      ],
      current_reason: null,
    };
    server.use(http.get("*/api/v1/limited/races/:id/t30", () => HttpResponse.json(t30)));
    show();
    const win = await screen.findByTestId("race-rec-t30-win");
    expect(win).toHaveTextContent("単勝 1 番 イチ・2.2 倍・期待値");
    expect(win).not.toHaveTextContent("過去の回収率");
    expect(screen.getAllByTestId("race-rec-t30-win")).toHaveLength(1);
    expect(screen.getByText(/計算し直した値/)).toBeInTheDocument();
    expect(screen.getByText(/手動更新で取得した/)).toBeInTheDocument();
  });

  it("期待値 1.0 以上の馬がいない時点は、そう出す", async () => {
    const none: LimitedRaceResponse = { ...live, horses: [live.horses[0]], place: [] };
    server.use(
      http.get("*/api/v1/limited/races/:id", () => HttpResponse.json(none)),
      http.get("*/api/v1/limited/races/:id/t30", () => HttpResponse.json(none)),
    );
    show();
    await expect.poll(() => screen.queryAllByText(/期待値 1\.0 以上の馬はいません/).length).toBe(2);
    expect(screen.queryByTestId("race-rec-near-win")).toBeNull();
    expect(screen.queryByTestId("race-rec-t30-win")).toBeNull();
  });

  it("JRA の自動取得失敗と JRDB の取得待ちを区別する", async () => {
    server.use(http.get("*/api/v1/limited/races/:id/t30", () =>
      HttpResponse.json({ ...LIMITED_RACE_NOT_DECIDED, version: "limited-t30-v1", reason: "auto_fetch_failed" })));
    show();
    expect(await screen.findByText(/自動取得に失敗しました。発走 15 分前までに「データ更新」/)).toBeInTheDocument();
    expect(screen.getByText(/JRDB の直前情報を待っています/)).toBeInTheDocument();
  });

  it("適格なデータが締切に間に合わなかったときは取得待ちと区別する", async () => {
    server.use(
      http.get("*/api/v1/limited/races/:id", () =>
        HttpResponse.json({ ...LIMITED_RACE_NOT_DECIDED, reason: "acquisition_failed" })),
      http.get("*/api/v1/limited/races/:id/t30", () =>
        HttpResponse.json({ ...LIMITED_RACE_NOT_DECIDED, version: "limited-t30-v1", reason: "acquisition_failed" })),
    );
    show();
    expect(await screen.findByText(/発走 15 分前までに判断に使える JRA/)).toBeInTheDocument();
    expect(await screen.findByText(/締切までに判断に使える JRDB/)).toBeInTheDocument();
  });

  it("30 分前の版が止まっているときは、止まっていると出す", async () => {
    server.use(http.get("*/api/v1/limited/races/:id/t30", () =>
      HttpResponse.json({ ...LIMITED_RACE_NOT_DECIDED, version: "limited-t30-v1", reason: "stale" })));
    show();
    expect(await screen.findByText("止まっています")).toBeInTheDocument();
  });

  it("前日の判断が止まっているときは、止まっていると出す", async () => {
    server.use(http.get("*/api/v1/timed/decisions", () =>
      HttpResponse.json(timed({ status: "unavailable", reason: "stale", day: null, races: [] }))));
    show();
    expect(await screen.findByText(/止まっています\(「参考の買い\(前日\)」/)).toBeInTheDocument();
  });

  it("このレースが前日の対象外なら、そう出す", async () => {
    server.use(http.get("*/api/v1/timed/decisions", () => HttpResponse.json(timed({ races: [] }))));
    show();
    expect(await screen.findByText("このレースは対象外です")).toBeInTheDocument();
  });
});
