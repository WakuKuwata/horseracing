import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { WinRankSelection } from "../api/types";
import { raceDetail } from "../tests/fixtures";
import { PurchaseCandidatesPanel } from "./PurchaseCandidatesPanel";

const race = {
  ...raceDetail,
  has_results: false,
  horses: raceDetail.horses.map((horse, i) => ({
    ...horse, entry_status: "started", horse_name: ["イチ", "ニ"][i],
  })),
};

const selection: WinRankSelection = {
  status: "evaluated",
  observed_at: "2099-12-01T05:46:00Z",
  expires_at: "2099-12-01T05:55:00Z",
  candidates: [{
    horse_id: "h2", horse_number: 2, win_probability: 0.15, official_win_odds: 12.3,
    expected_return: 1.845, model_rank: 2, market_rank: 7,
  }],
};

describe("単勝候補", () => {
  it("shows the matched horse with its quote and separates it from the historical return", () => {
    render(<PurchaseCandidatesPanel race={race} selection={selection} isActive isLoading={false} failed={false} />);
    const list = screen.getByRole("list", { name: "単勝の候補馬" });
    expect(list).toHaveTextContent("2番 ニ");
    expect(list).toHaveTextContent("2位");
    expect(list).toHaveTextContent("7番人気");
    expect(list).toHaveTextContent("12.3倍");
    expect(list).toHaveTextContent("184.5%");
    expect(screen.getByText(/芝・ダートの過去検証での回収率は107.6%/)).toBeInTheDocument();
    expect(list).not.toHaveTextContent("107.6%");
    expect(screen.queryByRole("button", { name: "朝10時" })).not.toBeInTheDocument();
    expect(screen.queryByText("90分前・複勝")).not.toBeInTheDocument();
  });

  it.each([
    ["pending", false, null, "発走15分前から判定します。"],
    ["unavailable", false, "odds_changed", "判定後にオッズが変わったため、購入候補を表示できません。"],
    ["evaluated", true, null, "購入条件に該当する馬はありません。"],
    ["evaluated", false, null, "このレースの購入候補の表示は終了しました。"],
  ] as const)("shows the state for %s and active=%s", (status, isActive, reason, label) => {
    render(<PurchaseCandidatesPanel race={race} selection={{ ...selection, status, reason, candidates: [] }}
      isActive={isActive} isLoading={false} failed={false} />);
    expect(screen.getByText(label)).toBeInTheDocument();
    expect(screen.queryByRole("list", { name: "単勝の候補馬" })).not.toBeInTheDocument();
  });
});
