// @vitest-environment node
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

const root = fileURLToPath(new URL("../../", import.meta.url));

function sortKeysDeep(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortKeysDeep);
  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.keys(value as Record<string, unknown>)
        .sort()
        .map((k) => [k, sortKeysDeep((value as Record<string, unknown>)[k])]),
    );
  }
  return value;
}

describe("openapi snapshot", () => {
  const raw = readFileSync(`${root}openapi.json`, "utf8");
  const spec = JSON.parse(raw) as Record<string, unknown>;

  it("is committed in deterministic key-sorted form (no spurious drift on re-save)", () => {
    const resorted = `${JSON.stringify(sortKeysDeep(spec), null, 2)}\n`;
    expect(raw).toBe(resorted);
  });

  it("exposes exactly the read-only endpoints the SPA consumes", () => {
    const paths = Object.keys((spec.paths as Record<string, unknown>) ?? {}).sort();
    expect(paths).toEqual(
      [
        "/api/v1/health",
        "/api/v1/races",
        "/api/v1/races/{race_id}",
        "/api/v1/races/{race_id}/odds",
        "/api/v1/races/{race_id}/morning8-odds",
        "/api/v1/races/{race_id}/eve-forecast",
        "/api/v1/races/{race_id}/stable-forecast",
        // Feature 208: saved stable forecast × saved 08:00 quote (display only)
        "/api/v1/races/{race_id}/morning-forecast",
        "/api/v1/races/{race_id}/predictions",
        "/api/v1/races/{race_id}/recommendations",
        // Feature 137: market-aware expected return (read-only, separate from the win model)
        "/api/v1/races/{race_id}/market-ev",
        "/api/v1/races/{race_id}/purchase-candidates",
        // B7 (2026-10-28): the race day's 勝率×オッズ at a glance
        "/api/v1/market-ev/day",
        "/api/v1/purchase-candidates/day",
        // B8 (2026-10-28): the columns' prospective record
        "/api/v1/market-ev/prospective",
        // B9 (2026-10-28): the 084 chaos readout on its own path
        "/api/v1/races/{race_id}/chaos",
        // feature 138: 注目条件(判断時点の該当・凍結表と前向き現況・当日一覧)
        "/api/v1/races/{race_id}/attention",
        "/api/v1/attention-rules",
        "/api/v1/attention/day",
        // Feature 065: prospective shadow-betting log (read-only honest instrument)
        "/api/v1/shadow-log",
        "/api/v1/models/{model_version}/calibration",
        // Feature 040: split-gain importance (read-only)
        "/api/v1/models/{model_version}/importance",
        // Feature 051: model registry list (read-only; consumed by the admin SPA)
        "/api/v1/models",
        // Feature 052: coverage + job history (read-only; consumed by the admin SPA)
        "/api/v1/coverage",
        "/api/v1/jobs",
        // Feature 054: persisted diagnostics (read-only; consumed by the admin SPA)
        "/api/v1/diagnostics/segment-edge",
        // Feature 083: 082 segment-accuracy verification instrument (read-only, admin SPA)
        "/api/v1/diagnostics/segment-accuracy",
        // Feature 106: purchase records + triple comparison (read-only; writes go via ops)
        "/api/v1/purchase-records",
        "/api/v1/purchase-comparison",
        // Feature 029: horse + jockey profile + paged history (read-only)
        "/api/v1/horses/{horse_id}",
        "/api/v1/horses/{horse_id}/history",
        "/api/v1/jockeys/{jockey_id}",
        "/api/v1/jockeys/{jockey_id}/history",
      ].sort(),
    );
  });

  it("contract is read-only: every operation is a GET (no write verbs)", () => {
    const writeVerbs = ["post", "put", "patch", "delete"];
    for (const [path, ops] of Object.entries(spec.paths as Record<string, object>)) {
      for (const verb of Object.keys(ops)) {
        expect(
          writeVerbs.includes(verb.toLowerCase()),
          `${verb.toUpperCase()} ${path} is a write verb — the SPA contract must stay read-only`,
        ).toBe(false);
      }
    }
  });

  it("includes the native source contract and typed source-unavailable state", () => {
    const components = spec.components as { schemas: Record<string, { properties: Record<string, { enum?: string[] }> }> };
    for (const name of ["SourceMarketEvAvailable", "SourceMarketEvUnavailable", "SourceMarketEvDayResponse", "SourceMarketEvDayItem", "ExclusiveSourceInfo"]) {
      expect(components.schemas[name]).toBeDefined();
    }
    expect(components.schemas.SourceMarketEvUnavailable.properties.reason.enum).toContain("source_unavailable");
  });
});
