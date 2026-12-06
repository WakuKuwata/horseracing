import { act, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";

import type { MarketEvDayItem, RaceSummary, WinRankDayItem } from "../api/types";
import { forecastStatus, RaceCard } from "./RaceCard";

const base: RaceSummary = {
  race_id: "202505040301",
  race_date: "2025-10-11",
  venue_code: "05",
  race_number: 1,
  race_name: "２歳未勝利",
  race_class: "未勝利",
  track_type: "芝",
  distance: 1600,
  has_results: true,
};

function renderCard(race: RaceSummary, winRank?: WinRankDayItem) {
  return render(
    <MemoryRouter>
      <RaceCard race={race} winRank={winRank} />
    </MemoryRouter>,
  );
}

describe("RaceCard post time", () => {
  it("shows 発走 time in JST when post_time is present", () => {
    renderCard({ ...base, post_time: "2025-10-11T10:05:00+09:00" });
    expect(screen.getByLabelText("発走時刻")).toHaveTextContent("発走 10:05");
  });

  it("omits the post-time chip for JRA-VAN-only races (no post_time)", () => {
    renderCard({ ...base, post_time: null });
    expect(screen.queryByLabelText("発走時刻")).toBeNull();
  });
});

describe("RaceCard 単勝候補", () => {
  it("shows candidate horse numbers and hides them at the cutoff without a reload", () => {
    vi.useFakeTimers();
    try {
      const expires = Date.parse("2025-10-11T01:00:00Z");
      vi.setSystemTime(expires - 1000);
      renderCard({ ...base, has_results: false }, {
        race_id: base.race_id, horse_numbers: [2, 8], expires_at: new Date(expires).toISOString(),
      });
      expect(screen.getByText("単勝候補 2番・8番")).toBeInTheDocument();
      act(() => vi.advanceTimersByTime(1000));
      expect(screen.queryByText("単勝候補 2番・8番")).not.toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("hides candidates for a completed race", () => {
    renderCard(base, {
      race_id: base.race_id, horse_numbers: [2], expires_at: new Date(Date.now() + 10_000).toISOString(),
    });
    expect(screen.queryByText(/単勝候補/)).not.toBeInTheDocument();
  });
});

describe("RaceCard 予測の状態", () => {
  const item: MarketEvDayItem = {
    race_id: base.race_id,
    venue_code: "05",
    race_number: 1,
    post_time: "2025-10-11T01:05:00Z",
    has_results: false,
    model_version: "m",
    status: "available",
    reason: null,
    computed_at: "2025-10-11T00:22:03Z",
    odds_observed_at: "2025-10-11T00:21:48Z",
    odds_changed_after_compute: false,
    result_pending_at_compute: true,
    n_horses: 16,
    n_exceeds_threshold: 3,
    mix_status: "available",
    n_exceeds_mix_threshold: 2,
  };

  it("shows when the prediction and its odds were made, without expected-return counts", () => {
    render(
      <MemoryRouter>
        <RaceCard race={{ ...base, has_results: false }} forecast={item} />
      </MemoryRouter>,
    );
    const line = screen.getByTestId("race-card-forecast");
    expect(line).toHaveTextContent("予測 09:22 更新 · オッズ 09:21 時点");
    expect(line.textContent).not.toMatch(/120%|混合|頭/);
  });

  it("names the other states and draws nothing while the day is unknown", () => {
    expect(forecastStatus(undefined, base.race_date)).toBeNull();
    expect(forecastStatus(null, base.race_date)).toBe("予測なし");
    const missing: MarketEvDayItem = { ...item, status: "unavailable", computed_at: null, odds_observed_at: null };
    expect(forecastStatus({ ...missing, reason: "field_changed" }, base.race_date)).toBe(
      "予測 再計算待ち(出走馬が変わりました)",
    );
    expect(forecastStatus({ ...missing, reason: "odds_unavailable" }, base.race_date)).toBe(
      "予測なし(単勝オッズ未取得)",
    );
    expect(forecastStatus({ ...missing, reason: "source_unavailable" }, base.race_date)).toBe("予測なし");
  });

  it("flags an odds move after the prediction only before the result, and dates another day", () => {
    const moved = { ...item, odds_changed_after_compute: true };
    expect(forecastStatus(moved, base.race_date)).toContain("更新後にオッズ変動");
    expect(forecastStatus({ ...moved, has_results: true }, base.race_date)).not.toContain("オッズ変動");
    expect(forecastStatus(item, "2025-10-12")).toBe("予測 2025/10/11 09:22 更新 · オッズ 2025/10/11 09:21 時点");
  });
});
