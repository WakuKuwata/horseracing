import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { MarketEvAvailable } from "../api/types";
import { isNative180Version } from "../lib/sourceExclusive";
import { ExpectedReturnNote } from "./ExpectedReturnNote";

function value(version: string): MarketEvAvailable {
  return {
    status: "available", race_id: "202605050101", model_version: version,
    logic_version: "native-source", odds_observed_at: "2026-11-21T00:40:00Z",
    computed_at: "2026-11-21T00:41:00Z", odds_changed_after_compute: false,
    result_pending_at_compute: true, threshold: 1.2, is_pseudo: true,
    mix: { status: "unavailable", reason: "model_mismatch", threshold: 1.0 },
    horses: [], source: { status: "exclusive", effective_model_version: version,
      source_contract_version: "jrdb-jra-native180-v1", allowed_sources: ["jrdb", "jra_official"] },
  };
}

describe("adopted native model presentation", () => {
  it.each(["mev-ens15-native183-t2m1t1-v1", "mev-ens15-native187-b50-v1", "mev-ens15-native191-clr-v1"])(
    "keeps %s in the native source contract", (version) => {
      expect(isNative180Version(version)).toBe(true);
      render(<ExpectedReturnNote marketEv={value(version)} isLoading={false} error={null} />);
      expect(screen.getByTestId("native180-source")).toHaveTextContent("JRDB・JRA公式だけ");
      expect(screen.getByTestId("expected-return-note")).not.toHaveTextContent("101.1%");
      expect(screen.queryByTestId("expected-return-mix-validation")).toBeNull();
    },
  );
  it("describes the actual model blend and input fallback", () => {
    render(<ExpectedReturnNote marketEv={value("mev-ens15-native191-clr-v1")} isLoading={false} error={null} />);
    const note=screen.getByTestId("native180-feature-head");
    expect(note).toHaveTextContent("112特徴量モデル");
    expect(note).toHaveTextContent("146特徴量モデル");
    expect(note).toHaveTextContent("50%ずつ");
    expect(note).toHaveTextContent("112・128特徴量の混合モデル");
  });
  it("describes the 10am-trained early S+K version", () => {
    const version = "mev-ens15-native203-sk10-v1";
    expect(isNative180Version(version)).toBe(true);
    render(<ExpectedReturnNote marketEv={value(version)} isLoading={false} error={null} />);
    const note = screen.getByTestId("native180-feature-head");
    expect(note).toHaveTextContent("発走まで60分を超える");
    expect(note).toHaveTextContent("35.2%");
    expect(note).toHaveTextContent("10時オッズで再学習した234特徴量モデルを64.8%");
  });
  it("describes the long-history market-corrected S+K version", () => {
    const version = "mev-ens15-native204-sk-market-v1";
    expect(isNative180Version(version)).toBe(true);
    render(<ExpectedReturnNote marketEv={value(version)} isLoading={false} error={null} />);
    const note = screen.getByTestId("native180-feature-head");
    expect(note).toHaveTextContent("2010〜2023年の10時オッズ");
    expect(note).toHaveTextContent("オッズ変化補正を加えたモデルを64.8%");
  });
  it("does not label an unknown future version as qualified", () => {
    expect(isNative180Version("mev-ens15-native999-test-v1")).toBe(false);
  });
});
