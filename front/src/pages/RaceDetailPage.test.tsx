import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Link, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it } from "vitest";

import { ATTENTION_NOTE_TEXT } from "../components/AttentionNote";
import { server } from "../tests/server";
import { assertAttentionDiscipline, assertRoiBasisCoverage } from "../tests/attentionDiscipline";
import { assertRoiBasisLabels } from "../tests/attentionScope";
import {
  attentionAvailableFixture,
  happyHandlers,
  http,
  HttpResponse,
  marketEvAvailable,
  raceDetail,
} from "../tests/fixtures";
import { assertPseudoLabelCoverage } from "../tests/pseudo";
import { renderWithProviders } from "../tests/utils";
import { RaceDetailPage } from "./RaceDetailPage";

function renderDetail() {
  return renderWithProviders(
    <Routes>
      <Route path="/races/:raceId" element={<RaceDetailPage />} />
    </Routes>,
    { route: "/races/200806010111" },
  );
}

beforeEach(() => {
  server.use(http.get("*/api/v1/purchase-records", () => HttpResponse.json({ records: [] })));
});

describe("RaceDetailPage", () => {
  it("shows the dedicated JRDB forecast for an obstacle race", async () => {
    let flatRequests = 0;
    const horses = [1, 2, 3].map((number) => ({
      ...raceDetail.horses[0], horse_id: `h${number}`, horse_number: number,
      entry_status: "started" as const,
    }));
    server.use(
      http.get("*/api/v1/races/:id", () => HttpResponse.json({ ...raceDetail, track_type: "障", horses })),
      http.get("*/api/v1/races/:id/stable-forecast", ({ params }) => HttpResponse.json({
        status: "ready", race_id: String(params.id), race_date: raceDetail.race_date,
        model_version: "jrdb-stable-pl-obstacle-v1", place_depth: null,
        horses: horses.map(({ horse_id, horse_number }) => ({
          horse_id, horse_number, win_probability: 1 / 3, top2_probability: 2 / 3,
          top3_probability: 1, place_probability: null,
        })),
      })),
      http.get("*/api/v1/races/:id/market-ev", () => {
        flatRequests++;
        return HttpResponse.json(marketEvAvailable);
      }),
      http.get("*/api/v1/races/:id/purchase-candidates", () => {
        flatRequests++;
        return HttpResponse.json({ slots: [] });
      }),
      ...happyHandlers,
    );
    renderDetail();
    const panel = await screen.findByRole("region", { name: "JRDB予測（当日オッズなし）" });
    expect(within(panel).getByText(/jrdb-stable-pl-obstacle-v1/)).toBeInTheDocument();
    expect(within(panel).getByRole("table", { name: "JRDB予測の出走表" })).toBeInTheDocument();
    const entries = screen.getByRole("region", { name: "出走表・自分の印" });
    expect(within(entries).getAllByRole("combobox")).toHaveLength(3);
    expect(within(entries).queryByRole("columnheader", { name: /ROI勝率/ })).toBeNull();
    expect(screen.queryByRole("region", { name: "予想・出走表" })).toBeNull();
    expect(flatRequests).toBe(0);
  });

  it("shows the qualifying T15 horse above and in the entries table", async () => {
    let hiddenPanelRequests = 0;
    server.use(
      http.get("*/api/v1/races/:id", () => HttpResponse.json({ ...raceDetail, has_results: false,
        horses: raceDetail.horses.map((horse) => ({ ...horse, entry_status: "started" })),
      })),
      http.get("*/api/v1/races/:id/morning8-odds", () => {
        hiddenPanelRequests++;
        return HttpResponse.json({});
      }),
      http.get("*/api/v1/races/:id/stable-forecast", () => {
        hiddenPanelRequests++;
        return HttpResponse.json({});
      }),
      http.get("*/api/v1/races/:id/purchase-candidates", ({ params }) => HttpResponse.json({
        race_id: String(params.id),
        slots: [{ slot: "ten_am", status: "historical", reason: "race_started",
          official_at: "2008-06-01T10:00:00+09:00", decided_at: "2008-06-01T10:02:00+09:00",
          candidates: [{ horse_id: "h1", horse_number: 1, morning_rank: 5, win_probability: 0.3,
            official_win_odds: 4.2, estimated_payout_yen: 470, score: 1.41, threshold: 1.2 }],
        }],
        win_rank_selection: {
          status: "evaluated", expires_at: new Date(Date.now() + 60_000).toISOString(),
          candidates: [{ horse_id: "h1", horse_number: 1, win_probability: 0.15,
            official_win_odds: 10, expected_return: 1.5, model_rank: 2, market_rank: 6 }],
        },
      })),
      ...happyHandlers,
    );
    renderDetail();
    const panel = await screen.findByRole("region", { name: "単勝候補" });
    expect(await within(panel).findByText("150.0%")).toBeInTheDocument();
    expect(within(panel).queryByText("470円")).not.toBeInTheDocument();
    expect(within(panel).getByRole("link", { name: "購入記録へ" })).toHaveAttribute("href", "#roi-purchase-title");
    const forecast = screen.getByRole("region", { name: "予想・出走表" });
    expect(panel.compareDocumentPosition(forecast) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(within(forecast).getByText("単勝候補").closest("tr")).toHaveTextContent("h1");
    expect(screen.queryByText("朝8時台に保存したJRA公式オッズ")).not.toBeInTheDocument();
    expect(screen.queryByText("JRDB予測（当日オッズなし）")).not.toBeInTheDocument();
    expect(hiddenPanelRequests).toBe(0);
  });

  it("uses ROI probabilities and independent heads without fetching the retired model", async () => {
    let legacyRequests = 0;
    server.use(
      http.get("*/api/v1/races/:id", () => HttpResponse.json({ ...raceDetail,
        horses: [
          { horse_id: "h2", horse_number: 2, entry_status: "started", horse_name: "ニ", odds: 2 },
          { horse_id: "h1", horse_number: 1, entry_status: "started", horse_name: "イチ", odds: 1 },
        ],
      })),
      http.get("*/api/v1/races/:id/market-ev", () => HttpResponse.json({ ...marketEvAvailable,
        independent_heads: { status: "available", model_version: "place-independent-v1",
          reason: null, computed_at: marketEvAvailable.computed_at, basis: "accuracy_display",
          roi_validation: "not_confirmed", activation_sha256: "abc" },
        horses: marketEvAvailable.horses.map((h) => ({ ...h,
          top2_prob: 0.55, top3_prob: 0.7, heads_reason: null })),
      })),
      http.get("*/api/v1/races/:id/predictions", () => { legacyRequests++; return HttpResponse.json({}); }),
      http.get("*/api/v1/races/:id/recommendations", () => { legacyRequests++; return HttpResponse.json({}); }),
      ...happyHandlers,
    );
    renderDetail();
    const table = await screen.findByRole("table", { name: "予想の出走表" });
    await within(table).findByText("123.7%");
    expect(within(table).getByRole("columnheader", { name: /ROI勝率/ })).toBeInTheDocument();
    expect(within(table).queryByRole("columnheader", { name: /モデル勝率/ })).toBeNull();
    const row = within(table).getByText("イチ").closest("tr")!;
    expect(row.querySelector('[data-pseudo-kind="roi_win_prob"]')).toHaveTextContent("39.9%");
    expect(row.querySelector('[data-pseudo-kind="independent_top2_prob"]')).toHaveTextContent("55.0%");
    expect(row.querySelector('[data-pseudo-kind="independent_top3_prob"]')).toHaveTextContent("70.0%");
    expect(screen.queryByRole("button", { name: "予測する" })).toBeNull();
    expect(screen.queryByRole("tab", { name: "予測モデルとの比較" })).toBeNull();
    expect(legacyRequests).toBe(0);
    expect(screen.getByTestId("forecast-model-info")).toHaveTextContent("mev-binary-v2");
    expect(screen.getByText(/着内予測の回収率は検証中/)).toBeInTheDocument();
    const record = screen.getByTestId("roi-purchase-record");
    expect(within(record).getByRole("button", { name: "見送りを記録" })).toBeInTheDocument();
    expect(within(record).getByRole("button", { name: "買い目を追加" })).toBeInTheDocument();
  });

  it("keeps race navigation independent of the retired prediction API", async () => {
    let legacyRequests = 0;
    server.use(
      http.get("*/api/v1/races/:id/predictions", () => { legacyRequests++; return HttpResponse.json({}); }),
      ...happyHandlers,
    );
    renderWithProviders(<>
      <Link to="/races/200806010112">次のレースへ</Link>
      <Routes><Route path="/races/:raceId" element={<RaceDetailPage />} /></Routes>
    </>, { route: "/races/200806010111" });
    await screen.findByRole("table", { name: "予想の出走表" });
    await userEvent.click(screen.getByRole("link", { name: "次のレースへ" }));
    await screen.findByRole("columnheader", { name: /ROI勝率/ });
    expect(legacyRequests).toBe(0);
    expect(screen.getByRole("button", { name: "データ更新" })).toBeInTheDocument();
  });

  it("keeps entries and marks available when ROI fetching fails", async () => {
    server.use(
      http.get("*/api/v1/races/:id/market-ev", () => HttpResponse.json(
        { status: 503, code: "market_ev_unavailable", detail: "down" }, { status: 503 })),
      ...happyHandlers,
    );
    renderDetail();
    await screen.findByText(/出走表と印付けは引き続き使えます/);
    const table = screen.getByRole("table", { name: "予想の出走表" });
    expect(within(table).getByText("h1")).toBeInTheDocument();
    expect(within(table).getByRole("columnheader", { name: /ROI勝率/ })).toBeInTheDocument();
    expect(table.querySelector('[data-pseudo-kind="roi_win_prob"]')).toBeNull();
    expect(within(table).getAllByRole("combobox").length).toBeGreaterThan(0);
  });

  it("withholds a cached ROI snapshot after field changes or a failed refetch", async () => {
    let failRoi = false;
    const startedRace = { ...raceDetail, horses: raceDetail.horses.map((h) => ({ ...h, entry_status: "started" as const })) };
    server.use(
      http.get("*/api/v1/races/:id", () => HttpResponse.json(startedRace)),
      http.get("*/api/v1/races/:id/market-ev", () => failRoi
        ? HttpResponse.json({ code: "unavailable", detail: "down" }, { status: 503 })
        : HttpResponse.json(marketEvAvailable)),
      ...happyHandlers,
    );
    const { queryClient } = renderDetail();
    const table = await screen.findByRole("table", { name: "予想の出走表" });
    await within(table).findByText("123.7%");
    await act(async () => { queryClient.setQueryData(["race", raceDetail.race_id], {
      ...startedRace, horses: startedRace.horses.map((h) => h.horse_id === "h2" ? { ...h, horse_number: 3 } : h),
    }); });
    await waitFor(() => expect(table.querySelector('[data-pseudo-kind="roi_win_prob"]')).toBeNull());
    expect(screen.getByTestId("roi-field-pending")).toBeInTheDocument();
    expect(screen.queryByTestId("forecast-model-info")).toBeNull();
    expect(screen.getByTestId("expected-return-note")).toHaveTextContent("出走馬が変わったため再計算待ち");
    await act(async () => { queryClient.setQueryData(["race", raceDetail.race_id], startedRace); });
    await within(table).findByText("123.7%");
    failRoi = true;
    await act(async () => { await queryClient.refetchQueries({ queryKey: ["market-ev", raceDetail.race_id] }); });
    await waitFor(() => expect(table.querySelector('[data-pseudo-kind="roi_win_prob"]')).toBeNull());
    expect(screen.queryByTestId("forecast-model-info")).toBeNull();
    expect(table.querySelector('[data-pseudo-kind="expected_return"]')).toBeNull();
  });

  // Feature 137: the page fetches the market-aware expected return on its own (no model_version),
  // puts the note right before the entries table and passes the value into the table column.
  // Feature 138 (FR-010): the 137 「120%超」 chip and the API-flagged row highlight are gone — the
  // emphasis is the 注目条件 chip now (attention state below), never `exceeds_threshold`.
  it("wires 期待回収率: note before the table, badged column, no 137 highlight", async () => {
    const marketEvUrls: string[] = [];
    server.use(
      http.get("*/api/v1/races/:id", () =>
        HttpResponse.json({
          ...raceDetail,
          horses: [
            { horse_id: "h1", horse_number: 1, entry_status: "started", horse_name: "イチ" },
            { horse_id: "h2", horse_number: 2, entry_status: "started", horse_name: "ニ" },
          ],
        }),
      ),
      http.get("*/api/v1/races/:id/market-ev", ({ request }) => {
        marketEvUrls.push(request.url);
        return HttpResponse.json(marketEvAvailable);
      }),
      // overrides FIRST — MSW resolves handlers first-match-wins
      ...happyHandlers,
    );
    const { container } = renderDetail();

    // distinct values (1.237 / 0.864) so no other test's percentage lookup collides
    const mainTable = await screen.findByRole("table", { name: "予想の出走表" });
    expect(await within(mainTable).findByText("123.7%")).toBeInTheDocument();
    expect(within(mainTable).getByText("86.4%")).toBeInTheDocument();
    assertPseudoLabelCoverage(container, ["123.7%", "86.4%"]);

    const note = screen.getByTestId("expected-return-note");
    expect(note).toHaveTextContent("市場連動モデル(mev-binary-v2)");
    const table = container.querySelector("table.entries-table")!;
    // the note sits BEFORE the entries table
    expect(note.compareDocumentPosition(table) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    // h1 is flagged by the API (exceeds_threshold) but 138 removed the 137 chip/highlight: no
    // 「120%超」, no framed row (the attention state is the default not_computed here).
    expect(container.querySelectorAll("tr.entry--ev-over")).toHaveLength(0);
    expect(screen.queryByText("120%超")).toBeNull();
    expect(container.querySelector(".attn-chip")).toBeNull();

    // independent of the win-model selection: no model_version (or any) query parameter
    expect(marketEvUrls.length).toBeGreaterThan(0);
    for (const u of marketEvUrls) expect(new URL(u).search).toBe("");
  });

  it("default (not computed): reason in the note, no 期待回収率 column", async () => {
    server.use(...happyHandlers);
    renderDetail();
    expect(
      await screen.findByText("このレースの期待回収率はまだ計算されていません"),
    ).toBeInTheDocument();
    expect(screen.queryByText("期待回収率", { selector: "th" })).toBeNull();
  });

  // Feature 138 (T039): the page reads /races/{id}/attention on its own (no query parameter),
  // passes it to the table (chips are judgment-time values from the API), shows the FR-011 note
  // right after the 期待回収率 note and the rules list (closed) right after the table hint.
  it("wires 注目条件: chip from the API, note after the 期待回収率 note, rules list after the hint", async () => {
    const attentionUrls: string[] = [];
    server.use(
      // started entries (a non-started entry is a cancelled row, which never gets a chip)
      http.get("*/api/v1/races/:id", () =>
        HttpResponse.json({
          ...raceDetail,
          horses: [
            { horse_id: "h1", horse_number: 1, entry_status: "started", horse_name: "イチ" },
            { horse_id: "h2", horse_number: 2, entry_status: "started", horse_name: "ニ" },
          ],
        }),
      ),
      http.get("*/api/v1/races/:id/attention", ({ request }) => {
        attentionUrls.push(request.url);
        return HttpResponse.json(attentionAvailableFixture());
      }),
      // overrides FIRST — MSW resolves handlers first-match-wins
      ...happyHandlers,
    );
    const { container } = renderDetail();

    // h1 (S1 chip horse) gets exactly one chip; h2 (no applicable rule) none
    const chip = await screen.findByRole("note", { name: "注目条件 S1・研究中" });
    expect(chip).toHaveTextContent("注目条件 S1・研究中");
    expect(container.querySelectorAll(".attn-chip")).toHaveLength(1);
    const rows = Array.from(container.querySelectorAll<HTMLTableRowElement>("tr.entry-row"));
    expect(rows).toHaveLength(2);
    expect(within(rows[0]).getByText("イチ")).toBeInTheDocument();
    expect(rows[0].contains(chip)).toBe(true);
    expect(rows[1].querySelector(".attn-chip")).toBeNull();
    // the API says this race has results → freshness 発走後 → level 1; never the 137 frame
    expect(chip).toHaveClass("attn-chip--1");
    expect(container.querySelectorAll("tr.entry--ev-over")).toHaveLength(0);
    // the response landed: neither the failure nor the loading line of the note remains
    expect(screen.queryByTestId("attention-error")).toBeNull();
    expect(screen.queryByTestId("attention-loading")).toBeNull();

    // independent of the win-model selection: no query parameter at all
    expect(attentionUrls.length).toBeGreaterThan(0);
    for (const u of attentionUrls) expect(new URL(u).search).toBe("");

    // FR-011 note: verbatim, after the 期待回収率 note and before the entries table
    const evNote = screen.getByTestId("expected-return-note");
    const note = screen.getByTestId("attention-note");
    expect(note).toHaveTextContent(ATTENTION_NOTE_TEXT);
    const table = container.querySelector("table.entries-table")!;
    expect(evNote.compareDocumentPosition(note) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(note.compareDocumentPosition(table) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    // rules list: right after the table hint, closed by default
    const rules = screen.getByTestId("attention-rules-panel") as HTMLDetailsElement;
    expect(rules.previousElementSibling).toHaveClass("table-hint");
    expect(table.compareDocumentPosition(rules) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(rules.open).toBe(false);
    expect(rules.previousElementSibling).toHaveTextContent("注目条件の内訳");

    // open everything the page can fold (087 lesson), then check the attention scope only
    await userEvent.click(within(rules).getByText(/注目条件の一覧/, { selector: "summary" }));
    expect(rules.open).toBe(true);
    await within(rules).findByTestId("attention-rule-S1");
    await userEvent.click(within(rows[0]).getByRole("button", { name: "注目条件の内訳" }));
    const panel = await screen.findByTestId("attention-panel");
    await within(panel).findByText(/通算\(2010〜26\)/);

    const chipGroups = Array.from(container.querySelectorAll('[data-testid="attention-chips"]'));
    assertAttentionDiscipline([...chipGroups, note, rules, panel]);
    expect(assertRoiBasisCoverage(panel)).toBeGreaterThan(0);
    assertRoiBasisLabels(panel);
    assertRoiBasisLabels(rules);
  });

  it("attention not computed: no chip, but the note and the rules list stay", async () => {
    server.use(...happyHandlers);
    const { container } = renderDetail();
    expect(await screen.findByTestId("attention-rules-panel")).toBeInTheDocument();
    expect(screen.getByTestId("attention-note")).toHaveTextContent(ATTENTION_NOTE_TEXT);
    expect(container.querySelector(".attn-chip")).toBeNull();
    // no 期待回収率 column either (both states are not_computed) and no 内訳 hint
    expect(screen.queryByText("期待回収率", { selector: "th" })).toBeNull();
    expect(container.querySelector("p.table-hint")).not.toHaveTextContent("注目条件の内訳");
  });

  it("attention fetch error: neutral (no alert), the race entries stay", async () => {
    server.use(
      http.get("*/api/v1/races/:id/attention", () =>
        HttpResponse.json(
          { status: 503, code: "attention_unavailable", detail: "down" },
          { status: 503 },
        ),
      ),
      ...happyHandlers,
    );
    const { container } = renderDetail();
    expect(await within(await screen.findByRole("table", { name: "予想の出走表" })).findByText("h1")).toBeInTheDocument();
    // the failure is SAID (a table without chips alone reads exactly like "no horse matches"),
    // neutrally: inside the note, no alert role, no error colour
    const err = await screen.findByTestId("attention-error");
    expect(err.textContent).toBe("注目条件を取得できませんでした(HTTP 503 attention_unavailable)");
    expect(screen.getByTestId("attention-note")).toContainElement(err);
    expect(screen.queryByTestId("attention-loading")).toBeNull();
    expect(container.querySelector(".attn-chip")).toBeNull();
    expect(container.querySelector(".attn-toggle")).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(err.closest(".state--error")).toBeNull();
  });
});
