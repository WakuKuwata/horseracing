import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { marketEvDayFixture, marketEvDayItemFixture } from "../tests/fixtures";
import { MarketEvDaySummary } from "./MarketEvDaySummary";

describe("native source day summary", () => {
  it("labels pre-cutover stored history without claiming exclusive sources", () => {
    const day = marketEvDayFixture("2026-11-15");
    day.model_version = "mev-ens15-native180-77-v1";
    day.source = { status: "legacy_historical", source_contract_version: null, allowed_sources: [],
      reason: "BEFORE_SOURCE_ONLY_CUTOVER_NOT_REQUALIFIED" };
    render(<MarketEvDaySummary day={day} isLoading={false} error={null} />);
    const note = screen.getByTestId("market-ev-day-summary");
    expect(note).toHaveTextContent("切替前の保存予測です");
    expect(note).toHaveTextContent("再認定していません");
    expect(note).not.toHaveTextContent("JRDB・JRA公式だけを使用しています");
    expect(note).not.toHaveTextContent("BEFORE_SOURCE_ONLY_CUTOVER");
  });
  it("describes mixed native heads without claiming a single effective model", () => {
    const day = marketEvDayFixture("2026-11-21", [
      marketEvDayItemFixture({ model_version: "mev-ens15-native180-77-v1" }),
      marketEvDayItemFixture({ race_id: "202605050702", model_version: "mev-ens15-native180-t2m1-v1" }),
    ]);
    day.model_version = "native180-mixed";
    day.source = { status: "exclusive", effective_model_version: null,
      source_contract_version: "jrdb-jra-native180-v1", allowed_sources: ["jrdb", "jra_official"] };
    render(<MarketEvDaySummary day={day} isLoading={false} error={null} />);
    expect(screen.getByTestId("market-ev-day-summary")).toHaveTextContent("JRDB・JRA公式だけ");
    expect(screen.getByTestId("market-ev-day-summary")).toHaveTextContent("レースごとに確認");
    expect(screen.getByTestId("market-ev-day-summary")).not.toHaveTextContent("101.1%");
  });

  it("does not expose unavailable source details or interpret them as zero computed races", () => {
    const day = marketEvDayFixture("2026-11-21");
    day.source = { status: "unavailable", reason: "PRIVATE_SOURCE_RUNTIME_DETAIL",
      source_contract_version: "jrdb-jra-native180-v1", allowed_sources: ["jrdb", "jra_official"] };
    render(<MarketEvDaySummary day={day} isLoading={false} error={null} />);
    expect(screen.getByTestId("market-ev-day-unavailable")).toHaveTextContent(
      "JRDB・JRA公式の入力または検証済みモデルがそろわないため表示していません",
    );
    expect(screen.queryByTestId("market-ev-day-summary")).toBeNull();
    expect(screen.getByTestId("market-ev-day-unavailable")).not.toHaveTextContent("PRIVATE_SOURCE_RUNTIME_DETAIL");
  });
});
