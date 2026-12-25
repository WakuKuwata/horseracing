import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import type {
  AttentionAvailable,
  AttentionHorse,
  HorseEntry,
  HorsePrediction,
  MarketEvAvailable,
  MarketEvUnavailable,
} from "../api/types";
import { EXPECTED_RETURN_SCOPE, PROFIT_COLOUR_SELECTOR } from "../lib/forbiddenPhrases";
import {
  assertAttentionDiscipline,
  assertRoiBasisCoverage,
} from "../tests/attentionDiscipline";
import { assertRoiBasisLabels } from "../tests/attentionScope";
import {
  attentionAvailableFixture,
  attentionHorseFixture,
  attentionNoChipHorseFixture,
  attentionNotComputed,
  attentionRulesFixture,
  evSnapshotFixture,
  http,
  HttpResponse,
  pickStatusFor,
  stageDetail,
  stagesFor,
} from "../tests/fixtures";
import { assertPseudoLabelCoverage } from "../tests/pseudo";
import { server } from "../tests/server";
import { renderWithProviders } from "../tests/utils";
import { HorseEntriesTable } from "./HorseEntriesTable";

const entries: HorseEntry[] = [
  { horse_id: "2020000001", horse_name: "本登録馬", horse_number: 1, entry_status: "started",
    jockey_id: "05339", jockey_name: "本登録騎手" },
  // surrogate (nk:) entities still resolve to a profile -> linked too (colon kept in the path)
  { horse_id: "nk:99999", horse_name: "サロゲート馬", horse_number: 2, entry_status: "started",
    jockey_id: "nk:88", jockey_name: "サロゲート騎手" },
  // a missing jockey_id -> plain text, no link
  { horse_id: "2020000003", horse_name: "騎手なし馬", horse_number: 3, entry_status: "started",
    jockey_name: "未定" },
];

const predictions: HorsePrediction[] = [
  { horse_id: "2020000001", horse_number: 1, win: 0.32, top2: 0.55, top3: 0.7,
    market_win_prob: 0.3, prior_starts_band: "many", divergence: "model_higher",
    explanation: null },
  { horse_id: "nk:99999", horse_number: 2, win: 0.18, top2: 0.4, top3: 0.58,
    market_win_prob: 0.2, prior_starts_band: "few", divergence: null, explanation: null },
  // top2/top3 absent -> the 連対/複勝 sub-line is omitted entirely (no placeholder noise)
  { horse_id: "2020000003", horse_number: 3, win: 0.05, market_win_prob: null,
    prior_starts_band: null, divergence: null, explanation: null },
];

describe("HorseEntriesTable profile links (029)", () => {
  it("links horse/jockey names (incl. nk: surrogates) and skips only null ids", () => {
    renderWithProviders(<HorseEntriesTable entries={entries} predictions={[]} />);
    // canonical ids -> links
    expect(screen.getByRole("link", { name: "本登録馬" })).toHaveAttribute(
      "href", "/horses/2020000001",
    );
    expect(screen.getByRole("link", { name: "本登録騎手" })).toHaveAttribute(
      "href", "/jockeys/05339",
    );
    // surrogate ids -> also linked (they resolve to a profile)
    expect(screen.getByRole("link", { name: "サロゲート馬" })).toHaveAttribute(
      "href", "/horses/nk:99999",
    );
    expect(screen.getByRole("link", { name: "サロゲート騎手" })).toHaveAttribute(
      "href", "/jockeys/nk:88",
    );
    // null jockey_id -> plain text, no link
    expect(screen.queryByRole("link", { name: "未定" })).toBeNull();
    expect(screen.getByText("未定")).toBeInTheDocument();
  });

  it("hides prediction columns/sub-lines entirely when no prediction run exists", () => {
    renderWithProviders(<HorseEntriesTable entries={entries} predictions={[]} />);
    expect(screen.queryByText("モデル勝率")).toBeNull();
    expect(screen.queryByText(/市場評価/)).toBeNull();
    expect(screen.queryByText("市場との差")).toBeNull();
  });
});

// Ported from PQCompare (021 SC-001/002/007) when the p/q comparison merged into this table.
describe("HorseEntriesTable p/q presentation (021 invariants)", () => {
  it("shows 市場評価 INSIDE the 単勝 cell (labelled sub-line, tooltip disclosure); p unbadged", () => {
    const { container } = renderWithProviders(
      <HorseEntriesTable
        entries={entries}
        predictions={predictions}
        canonicalConsistent={true}
      />,
    );
    expect(screen.getByText("32.0%")).toBeInTheDocument();
    // q renders as a labelled sub-line of the 単勝 cell (same column as its source odds)
    const qLine = screen.getByText("市場評価 30.0%");
    const oddsHeader = screen.getByText(/^単勝/).closest("th");
    // the pseudo disclosure lives in the 単勝 header tooltip (user decision 2026-07-02:
    // badges stretched the column) + the always-visible note under the table (RaceDetailPage)
    expect(oddsHeader?.getAttribute("title")).toMatch(/市場評価/);
    expect(oddsHeader?.getAttribute("title")).toMatch(/実測ではありません/);
    expect(qLine).toBeInTheDocument();
    // model p column carries no pseudo wording in its tooltip
    const pHeader = screen.getByText(/^モデル勝率/).closest("th");
    expect(pHeader?.getAttribute("title") ?? "").not.toMatch(/推定値/);
    expect(screen.getByText("32.0%").closest('[data-pseudo="true"]')).toBeNull();
    // no separate 市場評価 column header — it lives in the 単勝 cell
    const headers = Array.from(container.querySelectorAll("thead th")).map(
      (th) => th.textContent?.replace(/ [▲▼]$/, "") ?? "",
    );
    expect(headers).not.toContain("市場評価");
    const oddsIdx = headers.indexOf("単勝");
    expect(headers[oddsIdx + 1]).toBe("モデル勝率");
    // q missing (horse 3) -> the 市場評価 sub-line is omitted entirely, never 0
    const rows = container.querySelectorAll("tbody tr");
    expect(rows[2].textContent).not.toContain("市場評価");
  });

  it("stacks 連対/複勝 vertically as separate sub-lines under モデル勝率", () => {
    renderWithProviders(
      <HorseEntriesTable
        entries={entries}
        predictions={predictions}
        canonicalConsistent={true}
      />,
    );
    // horse 1: win 32%, top2 55%, top3 70% — each cumulative prob on its own line
    const top2 = screen.getByText("連対 55%");
    const top3 = screen.getByText("複勝 70%");
    expect(top2).toBeInTheDocument();
    expect(top3).toBeInTheDocument();
    expect(top2.closest("td")).toBe(top3.closest("td"));
    // sub-lines are block elements (vertical stack), not one combined line
    expect(top2.className).toContain("cell-sub");
    expect(top3.className).toContain("cell-sub");
    // horse 3 has no top2/top3 -> no placeholder noise
    expect(screen.queryByText(/連対 —/)).toBeNull();
  });

  it("shows 市場との差 as a NON-sortable column with divergence-band colour, neutral wording", () => {
    const { container } = renderWithProviders(
      <HorseEntriesTable
        entries={entries}
        predictions={predictions}
        canonicalConsistent={true}
      />,
    );
    const diffHeader = screen.getByText("市場との差");
    // the diff column must not participate in sorting (edge-sort prohibition, 021 R3)
    expect(diffHeader.closest("th")?.className).not.toContain("sortable");
    expect(diffHeader.closest("th")?.getAttribute("aria-sort")).toBeNull();
    const diffCell = screen.getByText("+2.0pt"); // 0.32-0.30
    // divergence band drives a neutral categorical colour class on the value
    expect(diffCell.closest("td")?.className).toContain("diff--model_higher");
    // the tooltip keeps the factual sentence + non-guarantee disclaimer
    expect(diffCell.closest("td")?.getAttribute("title")).toMatch(/保証するものではありません/);
    // no buy/profit wording in the table
    const table = container.querySelector("table");
    expect(table?.textContent).not.toMatch(/買い|お買い得|おすすめ|妙味/);
    // no win/loss colour classes
    expect(container.querySelector(".profit, .good, .bad, .up, .down")).toBeNull();
  });

  it("suppresses 市場との差 when populations differ (canonical_consistent=false)", () => {
    renderWithProviders(
      <HorseEntriesTable
        entries={entries}
        predictions={predictions}
        canonicalConsistent={false}
      />,
    );
    expect(screen.queryByText("市場との差")).toBeNull();
    // p/q columns still shown — only the mathematically incomparable diff is hidden
    expect(screen.getByText(/^モデル勝率/)).toBeInTheDocument();
  });

  it("sorts by 単勝 ASC by default whenever odds are present (人気順; user decision 2026-10-31)", async () => {
    const withOdds: HorseEntry[] = [
      { ...entries[0], odds: 12.5 },
      { ...entries[1], odds: 2.1 },
      { ...entries[2], odds: null }, // no price yet → last, regardless of direction
    ];
    const { container, rerender } = renderWithProviders(
      <HorseEntriesTable entries={withOdds} predictions={predictions} canonicalConsistent={true} />,
    );
    const names = () =>
      Array.from(container.querySelectorAll("tbody tr.entry-row td:nth-child(2) .cell-main"))
        .map((n) => n.textContent);
    expect(screen.getByRole("columnheader", { name: /^単勝/ })).toHaveAttribute("aria-sort", "ascending");
    expect(screen.getByText(/^モデル勝率/).closest("th")?.getAttribute("aria-sort")).toBe("none");
    expect(names()).toEqual(["サロゲート馬", "本登録馬", "騎手なし馬"]);
    // the ROI overview follows the same rule (odds beat starter order)
    rerender(<HorseEntriesTable entries={withOdds} predictions={[]} variant="roi" />);
    const roiTable = screen.getByRole("table", { name: "勝率×オッズの出走表" });
    expect(within(roiTable).getByRole("columnheader", { name: /^単勝/ })).toHaveAttribute("aria-sort", "ascending");
    expect(names()).toEqual(["サロゲート馬", "本登録馬", "騎手なし馬"]);
    // a header click is the user's choice and survives a data refresh
    await userEvent.click(within(roiTable).getByRole("columnheader", { name: /枠\/馬番/ }));
    expect(names()).toEqual(["本登録馬", "サロゲート馬", "騎手なし馬"]);
    rerender(<HorseEntriesTable entries={withOdds.map((e) => ({ ...e, odds: 3.0 }))} predictions={[]} variant="roi" />);
    expect(names()).toEqual(["本登録馬", "サロゲート馬", "騎手なし馬"]);
  });

  it("switches from starter order to 単勝 when odds arrive after a refresh (no click yet)", () => {
    const { container, rerender } = renderWithProviders(
      <HorseEntriesTable entries={[entries[1], entries[0], entries[2]]} predictions={[]} variant="roi" />,
    );
    const names = () =>
      Array.from(container.querySelectorAll("tbody tr.entry-row td:nth-child(2) .cell-main"))
        .map((n) => n.textContent);
    expect(names()).toEqual(["本登録馬", "サロゲート馬", "騎手なし馬"]);
    rerender(
      <HorseEntriesTable
        entries={[{ ...entries[1], odds: 8.0 }, { ...entries[0], odds: 1.9 }, { ...entries[2], odds: 4.4 }]}
        predictions={[]}
        variant="roi"
      />,
    );
    expect(names()).toEqual(["本登録馬", "騎手なし馬", "サロゲート馬"]);
  });

  it("sorts by モデル勝率 DESC by default when there are predictions but no odds (comparison tab)", () => {
    const { container } = renderWithProviders(
      <HorseEntriesTable
        entries={entries}
        predictions={[
          // deliberately NOT in win order relative to entries
          { horse_id: "2020000001", horse_number: 1, win: 0.05, market_win_prob: 0.1 },
          { horse_id: "nk:99999", horse_number: 2, win: 0.32, market_win_prob: 0.2 },
          { horse_id: "2020000003", horse_number: 3, win: 0.18, market_win_prob: 0.15 },
        ]}
        canonicalConsistent={true}
      />,
    );
    const winHeader = screen.getByText(/^モデル勝率/).closest("th");
    expect(winHeader?.getAttribute("aria-sort")).toBe("descending");
    // rows ordered 0.32 → 0.18 → 0.05, not entry order
    const names = Array.from(
      container.querySelectorAll("tbody tr td:nth-child(2) .cell-main"),
    ).map((n) => n.textContent);
    expect(names).toEqual(["サロゲート馬", "騎手なし馬", "本登録馬"]);
  });

  it("shows the prior-starts band as a neutral fact next to the horse", () => {
    renderWithProviders(
      <HorseEntriesTable
        entries={entries}
        predictions={predictions}
        canonicalConsistent={true}
      />,
    );
    expect(screen.getByText("出走歴 多")).toBeInTheDocument();
    expect(screen.getByText("出走歴 少")).toBeInTheDocument();
  });
});

// Feature 137: 勝率×オッズ column (separate market-aware model, pseudo, API-flagged highlight).
describe("HorseEntriesTable 勝率×オッズ (137)", () => {
  const evEntries: HorseEntry[] = [
    ...entries,
    // a cancelled horse — even with a (stale) stored row it must show "—", never a value
    { horse_id: "2020000004", horse_name: "取消馬", horse_number: 4, entry_status: "cancelled",
      jockey_name: "騎手D" },
  ];

  const marketEv: MarketEvAvailable = {
    status: "available",
    race_id: "202609270511",
    model_version: "mev-binary-v2",
    logic_version: "mev-v1",
    computed_at: "2026-09-27T00:15:00Z",
    odds_observed_at: "2026-09-27T00:10:00Z",
    odds_changed_after_compute: false,
    result_pending_at_compute: true,
    threshold: 1.2,
    is_pseudo: true,
    mix: { status: "unavailable", reason: "model_mismatch", threshold: 1.0 },
    horses: [
      { horse_id: "2020000001", horse_number: 1, expected_return: 1.243, odds_used: 3.9,
        exceeds_threshold: true, expected_return_mix: null,
      exceeds_mix_threshold: null },
      // exactly the threshold: the API says NOT exceeding (strict >) → no highlight
      { horse_id: "nk:99999", horse_number: 2, expected_return: 1.2, odds_used: 6.0,
        exceeds_threshold: false, expected_return_mix: null,
      exceeds_mix_threshold: null },
      // horse 3 (2020000003) has no stored row → "—"
      { horse_id: "2020000004", horse_number: 4, expected_return: 1.5, odds_used: 12.0,
        exceeds_threshold: true, expected_return_mix: null,
      exceeds_mix_threshold: null },
    ],
  };

  const notComputed: MarketEvUnavailable = {
    status: "unavailable", race_id: "202609270511", reason: "not_computed", threshold: 1.2,
  };

  function rowOf(container: HTMLElement, name: string): HTMLTableRowElement {
    const row = Array.from(container.querySelectorAll<HTMLTableRowElement>("tbody tr")).find(
      (tr) => tr.querySelector("td .cell-main")?.textContent?.startsWith(name),
    );
    if (!row) throw new Error(`row ${name} not found`);
    return row;
  }

  function headerTexts(container: HTMLElement): string[] {
    return Array.from(container.querySelectorAll("thead th")).map(
      (th) => th.textContent?.replace(/ [▲▼]$/, "") ?? "",
    );
  }

  function evCell(row: HTMLTableRowElement): HTMLTableCellElement {
    const cell = row.querySelector<HTMLTableCellElement>("td.ev-cell");
    if (!cell) throw new Error("ev cell not found");
    return cell;
  }

  it("154 ROI variant orders by horse number (no odds), excludes legacy predictions, and sorts by 勝率×オッズ on click", async () => {
    const { container } = renderWithProviders(
      <HorseEntriesTable entries={[evEntries[2], evEntries[0], evEntries[3], evEntries[1]]}
        predictions={[...predictions].reverse()} canonicalConsistent={true} marketEv={marketEv} variant="roi" />,
    );
    const table = screen.getByRole("table", { name: "勝率×オッズの出走表" });
    const names = () => Array.from(table.querySelectorAll("tbody tr.entry-row td:nth-child(2) .cell-main"))
      .map((cell) => cell.textContent);
    const before = names();
    expect(before).toEqual(["本登録馬", "サロゲート馬", "騎手なし馬", "取消馬cancelled"]);
    expect(within(table).getByRole("columnheader", { name: /枠\/馬番/ })).toHaveAttribute("aria-sort", "ascending");
    expect(within(table).queryByRole("columnheader", { name: /モデル勝率|市場との差|寄与/ })).toBeNull();
    expect(within(table).queryByText("32.0%")).toBeNull();
    const evHeaders = within(table).getAllByRole("columnheader", { name: /勝率×オッズ/ });
    expect(evHeaders).toHaveLength(2);
    // 2026-10-31: both 勝率×オッズ columns are sortable; a first click shows the largest first and
    // rows without a value (no stored row / cancelled) go last.
    await userEvent.click(evHeaders[0]);
    expect(evHeaders[0]).toHaveAttribute("aria-sort", "descending");
    expect(names()).toEqual(["本登録馬", "サロゲート馬", "騎手なし馬", "取消馬cancelled"]);
    await userEvent.click(evHeaders[0]);
    expect(evHeaders[0]).toHaveAttribute("aria-sort", "ascending");
    expect(names()).toEqual(["サロゲート馬", "本登録馬", "騎手なし馬", "取消馬cancelled"]);
    assertPseudoLabelCoverage(container, ["124.3%", "120.0%"]);
  });

  it("shows stored ROI win and independent heads in one sortable probability column", async () => {
    const withHeads: MarketEvAvailable = { ...marketEv,
      independent_heads: { status: "available", model_version: "independent-place-v1",
        reason: null, computed_at: marketEv.computed_at, basis: "accuracy_display",
        roi_validation: "not_confirmed", activation_sha256: "abc" },
      horses: marketEv.horses.map((h) => ({ ...h, top2_prob: 0.5, top3_prob: 0.7, heads_reason: null })),
    };
    const { container } = renderWithProviders(<HorseEntriesTable
      entries={evEntries.map((e) => ({ ...e, odds: 1.5 }))} predictions={predictions}
      variant="forecast" marketEv={withHeads} />);
    const row = rowOf(container, "本登録馬");
    const win = row.querySelector('[data-pseudo-kind="roi_win_prob"]');
    expect(win).toHaveTextContent("31.9%");
    const cell = win?.closest("td");
    expect(cell).toContainElement(row.querySelector('[data-pseudo-kind="independent_top2_prob"]'));
    expect(cell).toContainElement(row.querySelector('[data-pseudo-kind="independent_top3_prob"]'));
    expect(cell).toHaveTextContent("2着以内");
    expect(cell).toHaveTextContent("3着以内");
    expect(row.querySelector(".ev-cell .ev-win")).toBeNull();
    expect(rowOf(container, "取消馬").querySelector('[data-pseudo-kind="roi_win_prob"]')).toBeNull();
    const header = screen.getByRole("columnheader", { name: /ROI勝率/ });
    await userEvent.click(header);
    expect(header).toHaveAttribute("aria-sort", "descending");
    await userEvent.click(header);
    expect(header).toHaveAttribute("aria-sort", "ascending");
    expect(container.querySelectorAll('tbody tr.entry-row')[0]).toHaveTextContent("サロゲート馬");
    expect(screen.queryByRole("columnheader", { name: /モデル勝率/ })).toBeNull();
  });

  it("withholds inconsistent or unavailable heads without substituting legacy probabilities", () => {
    const withHeads: MarketEvAvailable = { ...marketEv,
      independent_heads: { status: "partial", model_version: "independent-place-v1",
        reason: null, computed_at: marketEv.computed_at, basis: "accuracy_display",
        roi_validation: "not_confirmed", activation_sha256: "abc" },
      horses: marketEv.horses.map((h) => ({ ...h, top2_prob: 0.8, top3_prob: 0.7, heads_reason: null })),
    };
    const { container, rerender } = renderWithProviders(<HorseEntriesTable
      entries={evEntries} predictions={predictions} variant="forecast" marketEv={withHeads} />);
    expect(container.querySelector('[data-pseudo-kind="independent_top2_prob"]')).toBeNull();
    expect(container.querySelector('[data-pseudo-kind="independent_top3_prob"]')).toBeNull();
    expect(rowOf(container, "本登録馬")).toHaveTextContent("着内率 —");
    expect(rowOf(container, "本登録馬")).toHaveTextContent("31.9%");
    rerender(<HorseEntriesTable entries={evEntries} predictions={predictions}
      variant="forecast" marketEv={marketEv} />);
    expect(container.querySelector('[data-pseudo-kind="independent_top2_prob"]')).toBeNull();
    expect(screen.queryByText("連対 55%")).toBeNull();
  });

  it("shows qualified native top3 without the separately rejected top2", () => {
    const native: MarketEvAvailable = { ...marketEv, model_version: "mev-ens15-native180-t2m1-v1",
      independent_heads: { status: "partial", model_version: "native180-independent-place-v1",
        reason: "top2_quality_not_pass", computed_at: marketEv.computed_at, basis: "accuracy_display",
        roi_validation: "not_confirmed", activation_sha256: "native-proof" },
      horses: marketEv.horses.map((h) => ({ ...h, top2_prob: null, top3_prob: .7, heads_reason: "top2_quality_not_pass" })),
    };
    const { container, rerender } = renderWithProviders(<HorseEntriesTable entries={evEntries}
      predictions={predictions} variant="forecast" marketEv={native} />);
    const row = rowOf(container, "本登録馬");
    expect(row.querySelector('[data-pseudo-kind="independent_top2_prob"]')).toBeNull();
    expect(row.querySelector('[data-pseudo-kind="independent_top3_prob"]')).toHaveTextContent("70.0%");
    expect(row).not.toHaveTextContent("着内率 —");
    expect(row.querySelector('[data-pseudo-kind="roi_win_prob"]')).toHaveTextContent("31.9%");

    rerender(<HorseEntriesTable entries={evEntries} predictions={predictions} variant="forecast"
      marketEv={{ ...native, horses: native.horses.map((h) => ({ ...h, top3_prob: .1 })) }} />);
    expect(rowOf(container, "本登録馬").querySelector('[data-pseudo-kind="independent_top3_prob"]')).toBeNull();
    expect(rowOf(container, "本登録馬")).toHaveTextContent("着内率 —");
    expect(rowOf(container, "本登録馬")).toHaveTextContent("31.9%");
  });

  it("shows a user-authorized native top2 and says its quality gate failed", () => {
    const reason = "top2_quality_fail_user_authorized";
    const native: MarketEvAvailable = { ...marketEv, model_version: "mev-ens15-native204-sk-market-v1",
      independent_heads: { status: "available", model_version: "native180-independent-place-v1",
        reason, computed_at: marketEv.computed_at, basis: "accuracy_display",
        roi_validation: "not_confirmed", activation_sha256: "native-proof" },
      horses: marketEv.horses.map((h) => ({ ...h, top2_prob: .55, top3_prob: .7, heads_reason: reason })),
    };
    const { container, rerender } = renderWithProviders(<HorseEntriesTable entries={evEntries}
      predictions={predictions} variant="forecast" marketEv={native} />);
    const row = rowOf(container, "本登録馬");
    expect(row.querySelector('[data-pseudo-kind="independent_top2_prob"]')).toHaveTextContent("55.0%");
    expect(row.querySelector('[data-pseudo-kind="independent_top3_prob"]')).toHaveTextContent("70.0%");
    const top2Title = row.querySelector('[data-pseudo-badge="independent_top2_prob"]')?.getAttribute("title");
    expect(top2Title).toContain("既存の検証基準では不合格");
    expect(top2Title).toContain("利用者の判断で表示");
    expect(top2Title).not.toContain("予測精度の改善で表示に採用");
    expect(row.querySelector('[data-pseudo-badge="independent_top3_prob"]')?.getAttribute("title"))
      .toContain("予測精度の改善で表示に採用");
    expect(row.querySelector('[data-pseudo-kind="roi_win_prob"]')).toHaveTextContent("31.9%");

    // 1 着 ≤ 2 着以内 ≤ 3 着以内 is still required: a violation hides both, authorized or not.
    rerender(<HorseEntriesTable entries={evEntries} predictions={predictions} variant="forecast"
      marketEv={{ ...native, horses: native.horses.map((h) => ({ ...h, top2_prob: .1 })) }} />);
    expect(rowOf(container, "本登録馬").querySelector('[data-pseudo-kind="independent_top2_prob"]')).toBeNull();
    expect(rowOf(container, "本登録馬").querySelector('[data-pseudo-kind="independent_top3_prob"]')).toBeNull();
  });

  it("keeps top3 when the authorized top2 alone was withheld for the race", () => {
    const reason = "top2_authorized_order_invalid";
    const native: MarketEvAvailable = { ...marketEv, model_version: "mev-ens15-native204-sk-market-v1",
      independent_heads: { status: "partial", model_version: "native180-independent-place-v1",
        reason, computed_at: marketEv.computed_at, basis: "accuracy_display",
        roi_validation: "not_confirmed", activation_sha256: "native-proof" },
      horses: marketEv.horses.map((h) => ({ ...h, top2_prob: null, top3_prob: .7, heads_reason: reason })),
    };
    const { container } = renderWithProviders(<HorseEntriesTable entries={evEntries}
      predictions={predictions} variant="forecast" marketEv={native} />);
    const row = rowOf(container, "本登録馬");
    expect(row.querySelector('[data-pseudo-kind="independent_top2_prob"]')).toBeNull();
    expect(row.querySelector('[data-pseudo-kind="independent_top3_prob"]')).toHaveTextContent("70.0%");
    expect(row).not.toHaveTextContent("着内率 —");
  });

  it("keeps the standard top2 explanation when the head passed its gate", () => {
    const native: MarketEvAvailable = { ...marketEv, model_version: "mev-ens15-native204-sk-market-v1",
      independent_heads: { status: "available", model_version: "native180-independent-place-v1",
        reason: null, computed_at: marketEv.computed_at, basis: "accuracy_display",
        roi_validation: "not_confirmed", activation_sha256: "native-proof" },
      horses: marketEv.horses.map((h) => ({ ...h, top2_prob: .55, top3_prob: .7, heads_reason: null })),
    };
    const { container } = renderWithProviders(<HorseEntriesTable entries={evEntries}
      predictions={predictions} variant="forecast" marketEv={native} />);
    expect(rowOf(container, "本登録馬").querySelector('[data-pseudo-badge="independent_top2_prob"]')
      ?.getAttribute("title")).toContain("予測精度の改善で表示に採用");
  });

  it("does not extend native single-head permission to a legacy model", () => {
    const { container } = renderWithProviders(<HorseEntriesTable entries={evEntries}
      predictions={predictions} variant="forecast" marketEv={{ ...marketEv,
        independent_heads: { status: "partial", model_version: "legacy-place-v1", reason: "top2_quality_not_pass",
          computed_at: marketEv.computed_at, basis: "accuracy_display", roi_validation: "not_confirmed", activation_sha256: "legacy-proof" },
        horses: marketEv.horses.map((h) => ({ ...h, top2_prob: null, top3_prob: .7, heads_reason: "top2_quality_not_pass" })),
      }} />);
    expect(container.querySelector('[data-pseudo-kind="independent_top3_prob"]')).toBeNull();
  });

  it("renders every value as a badged pseudo 推定 figure (coverage, not a spot-check)", () => {
    const { container } = renderWithProviders(
      <HorseEntriesTable entries={evEntries.map((e) => ({ ...e, odds: 2.0 }))} predictions={predictions}
        canonicalConsistent={true} marketEv={marketEv} />,
    );
    // ROI probabilities use the stored 3.9/6.0 odds, not the current 2.0 or model 32%/18%.
    assertPseudoLabelCoverage(container, ["124.3%", "120.0%", "31.9%", "20.0%"]);
    expect(rowOf(container, "本登録馬").querySelector(".ev-cell .ev-win"))
      .toHaveTextContent("31.9%");
    expect(rowOf(container, "サロゲート馬").querySelector(".ev-cell .ev-win"))
      .toHaveTextContent("20.0%");
    const nodes = container.querySelectorAll('[data-pseudo-kind="expected_return"]');
    expect(nodes).toHaveLength(2);
    nodes.forEach((n) => expect(n.querySelector("[data-pseudo-badge]")).toHaveTextContent("推定"));
  });

  // Feature 138 (FR-010): 137's 「120%超」 text chip and its exceeds_threshold-driven outline are
  // gone — the 注目条件 chip replaces them and the outline fires only at emphasis level 3.
  it("no longer marks exceeds_threshold rows: no 「120%超」 chip, no outline (138)", () => {
    const { container } = renderWithProviders(
      <HorseEntriesTable entries={evEntries} predictions={predictions}
        canonicalConsistent={true} marketEv={marketEv} />,
    );
    const flagged = rowOf(container, "本登録馬"); // exceeds_threshold: true in the API row
    expect(evCell(flagged)).toHaveTextContent("124.3%");
    expect(evCell(flagged).textContent).not.toMatch(/超/);
    expect(flagged.className).not.toContain("entry--ev-over");
    expect(container.querySelectorAll("tr.entry--ev-over")).toHaveLength(0);
    expect(container.querySelector(".ev-chip")).toBeNull();
    expect(screen.queryByLabelText(/を超えています/)).toBeNull();
    expect(screen.queryByText("120%超")).toBeNull();
  });

  it("shows — for a cancelled horse and a horse without a stored row (never 0/NaN)", () => {
    const { container } = renderWithProviders(
      <HorseEntriesTable entries={evEntries} predictions={predictions}
        canonicalConsistent={true} marketEv={marketEv} />,
    );
    const cancelled = rowOf(container, "取消馬");
    expect(evCell(cancelled).textContent).toBe("—");
    expect(cancelled.querySelector(".ev-win, .ev-win-mix")).toBeNull();
    expect(cancelled.className).not.toContain("entry--ev-over");
    expect(evCell(cancelled).querySelector("[data-pseudo]")).toBeNull();

    const missing = rowOf(container, "騎手なし馬");
    expect(evCell(missing).textContent).toBe("—");
    expect(missing.querySelector(".ev-win, .ev-win-mix")).toBeNull();
    container.querySelectorAll("td.ev-cell").forEach((td) => {
      expect(td.textContent).not.toMatch(/NaN|undefined/);
      expect(td.textContent).not.toMatch(/^0\.0%/);
    });
  });

  it("is sortable (largest first on the first click) and sits right after モデル勝率", async () => {
    const { container } = renderWithProviders(
      <HorseEntriesTable entries={evEntries} predictions={predictions}
        canonicalConsistent={true} marketEv={marketEv} />,
    );
    const headers = headerTexts(container);
    expect(headers[headers.indexOf("モデル勝率") + 1]).toBe("勝率×オッズ");
    const evHeader = screen.getByText("勝率×オッズ").closest("th");
    expect(evHeader?.className).toContain("sortable");
    expect(evHeader?.getAttribute("aria-sort")).toBe("none");
    expect(evHeader?.getAttribute("title")).toMatch(/ROI勝率 × 計算時の単勝オッズ/);
    // the default (no odds in this fixture) is still モデル勝率 DESC, not 勝率×オッズ
    const winHeader = screen.getByText(/^モデル勝率/).closest("th");
    expect(winHeader?.getAttribute("aria-sort")).toBe("descending");

    await userEvent.click(evHeader!);
    expect(evHeader?.getAttribute("aria-sort")).toBe("descending");
    expect(winHeader?.getAttribute("aria-sort")).toBe("none");
    const names = Array.from(
      container.querySelectorAll("tbody tr.entry-row td:nth-child(2) .cell-main"),
    ).map((n) => n.textContent);
    // 124.3% → 120.0% → no stored row → cancelled (its stale row is ignored, like the cell)
    expect(names).toEqual(["本登録馬", "サロゲート馬", "騎手なし馬", "取消馬cancelled"]);
  });

  it("is shown without predictions (right after 単勝) — independent of the win model", () => {
    const { container } = renderWithProviders(
      <HorseEntriesTable entries={entries} predictions={[]} marketEv={marketEv} />,
    );
    const headers = headerTexts(container);
    expect(headers).not.toContain("モデル勝率");
    expect(headers[headers.indexOf("単勝") + 1]).toBe("勝率×オッズ");
    expect(headers.slice(-2)).toEqual([
      "勝率×オッズ", "勝率×オッズ(市場混合)",
    ]);
    expect(screen.getByText("124.3%")).toBeInTheDocument();
  });

  it("141: shows the market-mixed value next to 勝率×オッズ with a neutral >100% mark", () => {
    const mixed: MarketEvAvailable = {
      ...marketEv,
      model_version: "mev-ens15-v1",
      mix: {
        status: "available", version: "mix-ens15-v1", source_model_version: "mev-ens15-v1",
        coef_year: 2026, fit_through_year: 2025, a: 0.2785, b: 0.7321, threshold: 1.0,
      },
      horses: [
        { ...marketEv.horses[0], expected_return_mix: 1.087, exceeds_mix_threshold: true },
        { ...marketEv.horses[1], expected_return_mix: 1.0, exceeds_mix_threshold: false },
        { ...marketEv.horses[2], expected_return_mix: 0.912, exceeds_mix_threshold: false },
      ],
    };
    const { container } = renderWithProviders(
      <HorseEntriesTable entries={entries} predictions={[]} marketEv={mixed} />,
    );
    const cells = Array.from(container.querySelectorAll('[data-testid="ev-mix-cell"]'));
    expect(cells.map((c) => c.querySelector(".cell-main")?.textContent?.replace(/\s*推定$/, "")))
      .toEqual(["108.7%", "100.0%", undefined]);
    // horse 3 has no stored row → "—"
    expect(cells[2].textContent).toBe("—");
    expect(cells.map((c) => c.querySelector('.ev-win-mix [data-pseudo-kind="roi_win_prob_mix"]')
      ?.textContent?.replace(/\s*推定$/, "")))
      .toEqual(["27.9%", "16.7%", undefined]);
    // the mark only where the API says so (strict > 1.0), plain text, no emphasis classes
    const marks = container.querySelectorAll(".mix-mark");
    expect(marks).toHaveLength(1);
    expect(marks[0].textContent).toBe("100%超");
    expect(marks[0].className).toBe("cell-sub mix-mark");
    // every mixed value carries the pseudo badge
    for (const c of cells) {
      if (c.textContent !== "—") {
        expect(c.querySelector('[data-pseudo-kind="expected_return_mix"]')).not.toBeNull();
      }
    }
    // the 勝率×オッズ column is untouched
    expect(screen.getByText("124.3%")).toBeInTheDocument();
    // the same display discipline as 137 on the mixed column (text, titles, colours) — review L4
    const table = container.querySelector("table") as HTMLElement;
    expect(table.textContent).not.toMatch(EXPECTED_RETURN_SCOPE);
    const attrs = Array.from(table.querySelectorAll("[title], [aria-label]")).flatMap((el) => [
      el.getAttribute("title") ?? "",
      el.getAttribute("aria-label") ?? "",
    ]);
    for (const a of attrs) {
      expect(a).not.toMatch(/買/);
      expect(a).not.toMatch(EXPECTED_RETURN_SCOPE);
    }
    expect(container.querySelector(`${PROFIT_COLOUR_SELECTOR}, .up, .down`)).toBeNull();
    assertPseudoLabelCoverage(container, ["108.7%", "100.0%", "124.3%", "27.9%", "16.7%"]);
  });

  it("141: mix unavailable → the column shows — for every horse (never the unmixed value)", () => {
    const { container } = renderWithProviders(
      <HorseEntriesTable entries={entries} predictions={[]} marketEv={marketEv} />,
    );
    const cells = Array.from(container.querySelectorAll('[data-testid="ev-mix-cell"]'));
    expect(cells.length).toBeGreaterThan(0);
    expect(cells.every((c) => c.textContent === "—")).toBe(true);
    expect(container.querySelector(".ev-win-mix")).toBeNull();
  });

  it.each([
    ["unavailable", notComputed],
    ["undefined", undefined],
    ["null", null],
  ])("hides the column entirely when marketEv is %s", (_label, value) => {
    const { container } = renderWithProviders(
      <HorseEntriesTable entries={entries} predictions={predictions}
        canonicalConsistent={true} marketEv={value} />,
    );
    expect(screen.queryByText("勝率×オッズ")).toBeNull();
    expect(container.querySelector("td.ev-cell")).toBeNull();
    expect(container.querySelector(".ev-win, .ev-win-mix")).toBeNull();
    expect(container.querySelector("tr.entry--ev-over")).toBeNull();
  });

  it("widens the expansion row colSpan to cover the new column", async () => {
    const { container } = renderWithProviders(
      <HorseEntriesTable entries={evEntries} predictions={predictions}
        canonicalConsistent={true} marketEv={marketEv} />,
    );
    const nHeaders = container.querySelectorAll("thead th").length;
    await userEvent.click(within(rowOf(container, "本登録馬")).getByRole("button",
      { name: "スコア寄与" }));
    const expansion = container.querySelector<HTMLTableCellElement>("tr.explanation-row td");
    expect(expansion?.colSpan).toBe(nHeaders);
    // every body row has exactly as many cells as there are headers
    container.querySelectorAll("tbody tr.entry-row").forEach((tr) =>
      expect(tr.querySelectorAll("td")).toHaveLength(nHeaders),
    );
  });

  it("uses no buy wording, no scoped forbidden phrase and no profit/loss colour", () => {
    const { container } = renderWithProviders(
      <HorseEntriesTable entries={evEntries} predictions={predictions}
        canonicalConsistent={true} marketEv={marketEv} />,
    );
    const table = container.querySelector("table")!;
    expect(table.textContent).not.toMatch(/買/);
    expect(table.textContent).not.toMatch(EXPECTED_RETURN_SCOPE);
    const attrs = Array.from(table.querySelectorAll("[title], [aria-label]")).flatMap((el) => [
      el.getAttribute("title") ?? "",
      el.getAttribute("aria-label") ?? "",
    ]);
    for (const a of attrs) {
      expect(a).not.toMatch(/買/);
      expect(a).not.toMatch(EXPECTED_RETURN_SCOPE);
    }
    expect(container.querySelector(`${PROFIT_COLOUR_SELECTOR}, .up, .down`)).toBeNull();
  });
});

// Feature 138: 注目条件 chips (judgment-time, from the API) + the breakdown in the expansion row.
describe("HorseEntriesTable 注目条件 (138)", () => {
  const MIN = 60 * 1000;
  // A race that has not started yet: post 15:25 JST, rendered 3 h 10 min before the post.
  const POST = "2026-10-03T06:25:00Z";
  const NOW = new Date(POST).getTime() - (3 * 60 + 10) * MIN;
  const iso = (ms: number) => new Date(ms).toISOString();

  const raceEntries: HorseEntry[] = [
    ...entries,
    { horse_id: "2020000004", horse_name: "取消馬", horse_number: 4, entry_status: "cancelled",
      jockey_name: "騎手D" },
  ];

  const marketEv: MarketEvAvailable = {
    status: "available",
    race_id: "202610030511",
    model_version: "mev-ens15-v1",
    logic_version: "mev-ens15-v1;seeds=1-15",
    computed_at: iso(NOW - 40 * MIN),
    odds_observed_at: iso(NOW - 42 * MIN),
    odds_changed_after_compute: false,
    result_pending_at_compute: true,
    threshold: 1.2,
    is_pseudo: true,
    mix: { status: "unavailable", reason: "model_mismatch", threshold: 1.0 },
    horses: [
      { horse_id: "2020000001", horse_number: 1, expected_return: 1.246, odds_used: 30.8,
        exceeds_threshold: true, expected_return_mix: null,
      exceeds_mix_threshold: null },
      { horse_id: "nk:99999", horse_number: 2, expected_return: 0.864, odds_used: 5.4,
        exceeds_threshold: false, expected_return_mix: null,
      exceeds_mix_threshold: null },
      { horse_id: "2020000003", horse_number: 3, expected_return: 1.31, odds_used: 25.0,
        exceeds_threshold: true, expected_return_mix: null,
      exceeds_mix_threshold: null },
    ],
  };

  const fieldChanged: MarketEvUnavailable = {
    status: "unavailable", race_id: "202610030511", reason: "field_changed", threshold: 1.2,
  };

  /** An S1 chip horse (S1, S3, S4 + control S5), 研究中, current row 42 min old (freshness 2). */
  function chipHorse(id: string, n: number, overrides: Partial<AttentionHorse> = {}) {
    return attentionHorseFixture({
      horse_id: id,
      horse_number: n,
      current: evSnapshotFixture({
        ens_expected_return: 1.246, odds: 30.8, odds_observed_at: iso(NOW - 42 * MIN),
        computed_at: iso(NOW - 40 * MIN),
      }),
      ...overrides,
    });
  }

  function race(horses: AttentionHorse[]): AttentionAvailable {
    return attentionAvailableFixture({
      race_id: "202610030511",
      post_time: POST,
      has_results: false,
      judged_at: iso(NOW - 6 * 60 * MIN),
      horses,
    });
  }

  function rowOf(container: HTMLElement, name: string): HTMLTableRowElement {
    const row = Array.from(container.querySelectorAll<HTMLTableRowElement>("tbody tr")).find(
      (tr) => tr.querySelector("td .cell-main")?.textContent?.startsWith(name),
    );
    if (!row) throw new Error(`row ${name} not found`);
    return row;
  }

  function evCell(row: HTMLTableRowElement): HTMLTableCellElement {
    const cell = row.querySelector<HTMLTableCellElement>("td.ev-cell");
    if (!cell) throw new Error("ev cell not found");
    return cell;
  }

  function mainChips(root: ParentNode): HTMLElement[] {
    return Array.from(root.querySelectorAll<HTMLElement>(".attn-chip:not(.attn-chip--sub)"));
  }

  function renderTable(
    attention: AttentionAvailable | typeof attentionNotComputed | null,
    ev: MarketEvAvailable | MarketEvUnavailable | null = marketEv,
  ) {
    return renderWithProviders(
      <HorseEntriesTable entries={raceEntries} predictions={predictions}
        canonicalConsistent={true} marketEv={ev} attention={attention} now={NOW} />,
    );
  }

  function useRules() {
    server.use(
      http.get("*/api/v1/attention-rules", () => HttpResponse.json(attentionRulesFixture())),
    );
  }

  it("one chip 「注目条件 S1・研究中」 on the chip horse, nothing on the others (SC-002)", () => {
    const { container } = renderTable(
      race([chipHorse("2020000001", 1), attentionNoChipHorseFixture({ horse_id: "nk:99999" })]),
    );
    const cell = evCell(rowOf(container, "本登録馬"));
    const chips = mainChips(cell);
    expect(chips).toHaveLength(1);
    const chip = chips[0];
    expect(chip.textContent).toBe("注目条件 S1・研究中");
    expect(chip.getAttribute("role")).toBe("note");
    expect(chip.getAttribute("aria-label")).toBe("注目条件 S1・研究中");
    // levels {backtest 3, prospective 1, price noise 2} + freshness 2 → min = 1 (text only)
    expect(chip.className).toContain("attn-chip--1");
    // no threshold figure (visible text AND accessible names), no sub chip, no 「判断時点のみ該当」
    // while the current values match (177 FR-008: thresholds only in the expanded table)
    const chipGroup = within(cell).getByTestId("attention-chips");
    expect(chipGroup.textContent).not.toMatch(/\d\s*(%|倍|日|超)/);
    for (const el of [chipGroup, ...Array.from(chipGroup.querySelectorAll("*"))]) {
      expect(el.getAttribute("aria-label") ?? "").not.toMatch(/\d\s*(%|倍|日|超)/);
      expect(el.getAttribute("title") ?? "").not.toMatch(/\d\s*(%|倍|日|超)/);
      const labelledBy = el.getAttribute("aria-labelledby");
      if (labelledBy) {
        expect(document.getElementById(labelledBy)?.textContent ?? "").not.toMatch(/\d\s*(%|倍|日|超)/);
      }
    }
    expect(cell.querySelector(".attn-chip--sub")).toBeNull();
    expect(cell.querySelector(".attn-now")).toBeNull();
    // the value column keeps the latest (ens15) market-ev with its 推定 badge
    expect(cell).toHaveTextContent("124.6%");
    assertPseudoLabelCoverage(container, ["124.6%"]);

    expect(mainChips(rowOf(container, "サロゲート馬"))).toHaveLength(0);
    expect(mainChips(container.querySelector("table")!)).toHaveLength(1);
  });

  it("adds the sub chip 「S2」 only when the API says chip_s2 (US1 scenario 2)", () => {
    const applicable = ["S1", "S2", "S3", "S4", "S5"] as AttentionHorse["applicable"];
    const { container } = renderTable(
      race([
        chipHorse("2020000001", 1, {
          applicable, chip_s2: true, stages: stagesFor(applicable),
          pick_status: pickStatusFor(applicable),
        }),
        chipHorse("nk:99999", 2),
      ]),
    );
    const s2 = evCell(rowOf(container, "本登録馬"));
    expect(mainChips(s2).map((c) => c.textContent)).toEqual(["注目条件 S1・研究中"]);
    const sub = s2.querySelectorAll(".attn-chip--sub");
    expect(sub).toHaveLength(1);
    expect(sub[0].textContent).toBe("S2");
    expect(evCell(rowOf(container, "サロゲート馬")).querySelector(".attn-chip--sub")).toBeNull();
  });

  it("main chip S2 (S1 failed) → 「注目条件 S2・観察中」 without a sub chip (US1 scenario 10)", () => {
    const applicable = ["S1", "S2", "S3", "S4", "S5"] as AttentionHorse["applicable"];
    const stages = { S1: stageDetail("failed", 300), S2: stageDetail("observing") };
    const { container } = renderTable(
      race([
        chipHorse("2020000001", 1, {
          applicable, chip_rule: "S2", chip_stage: stages.S2, chip_s2: false,
          stages: stagesFor(applicable, stages), pick_status: pickStatusFor(applicable),
        }),
      ]),
    );
    const cell = evCell(rowOf(container, "本登録馬"));
    expect(mainChips(cell).map((c) => c.textContent)).toEqual(["注目条件 S2・観察中"]);
    expect(cell.querySelector(".attn-chip--sub")).toBeNull();
  });

  it("a horse whose chip rule failed keeps the chip, stage name as the label, level 1", () => {
    const applicable = ["S4"] as AttentionHorse["applicable"];
    const { container } = renderTable(
      race([
        chipHorse("2020000001", 1, {
          applicable, chip_rule: "S4", chip_stage: stageDetail("failed", 300),
          stages: stagesFor(applicable, { S4: stageDetail("failed", 300) }),
          pick_status: pickStatusFor(applicable),
          // every other axis at 3 and the current row 5 min old: only the closed stage pins it
          levels: { backtest: 3, prospective: 3, price_noise: 3 },
          current: evSnapshotFixture({ odds_observed_at: iso(NOW - 5 * MIN) }),
        }),
      ]),
    );
    const row = rowOf(container, "本登録馬");
    const chips = mainChips(evCell(row));
    expect(chips.map((c) => c.textContent)).toEqual(["注目条件 S4・300 点不通過"]);
    expect(chips[0].className).toContain("attn-chip--1");
    expect(row.className).not.toContain("entry--ev-over");
  });

  it.each([
    ["no_longer", "判断時点のみ該当", evSnapshotFixture({ odds: 45.0,
      odds_observed_at: iso(NOW - 5 * MIN) })],
    ["unknown", "現在値なし", null],
  ] as const)("chip_now=%s → 「%s」 and the weakest emphasis (US1 scenarios 8/11)", (chipNow, text, current) => {
    const { container } = renderTable(
      race([
        chipHorse("2020000001", 1, {
          chip_now: chipNow,
          current,
          levels: { backtest: 3, prospective: 3, price_noise: 3 },
        }),
      ]),
    );
    const row = rowOf(container, "本登録馬");
    const cell = evCell(row);
    const chips = mainChips(cell);
    expect(chips.map((c) => c.textContent)).toEqual(["注目条件 S1・研究中"]);
    expect(chips[0].className).toContain("attn-chip--1");
    expect(cell.querySelector(".attn-now")?.textContent).toBe(text);
    expect(row.className).not.toContain("entry--ev-over");
  });

  it("emphasis level 3 (synthetic: all axes 3, 5 min fresh) → filled chip + the white-frame row only there", () => {
    const top = { backtest: 3, prospective: 3, price_noise: 3 } as const;
    const { container } = renderTable(
      race([
        chipHorse("2020000001", 1, {
          levels: top, current: evSnapshotFixture({ odds_observed_at: iso(NOW - 5 * MIN) }),
        }),
        // same axes but the latest odds are 42 min old → freshness 2 → outline only, no frame
        chipHorse("nk:99999", 2, { levels: top }),
      ]),
    );
    const framed = rowOf(container, "本登録馬");
    expect(framed.className).toContain("entry--ev-over");
    expect(mainChips(evCell(framed))[0].className).toContain("attn-chip--3");

    const outlined = rowOf(container, "サロゲート馬");
    expect(outlined.className).not.toContain("entry--ev-over");
    expect(mainChips(evCell(outlined))[0].className).toContain("attn-chip--2");
    expect(container.querySelectorAll("tr.entry--ev-over")).toHaveLength(1);
  });

  it("S5 only → no chip; the breakdown says 「対照 S5 に該当」 (US1 scenario 7)", async () => {
    const applicable = ["S5"] as AttentionHorse["applicable"];
    const { container } = renderTable(
      race([
        chipHorse("2020000001", 1, {
          applicable, chip_rule: null, chip_stage: null, chip_now: null, levels: null,
          stages: stagesFor(applicable), pick_status: pickStatusFor(applicable),
        }),
      ]),
    );
    const row = rowOf(container, "本登録馬");
    expect(row.querySelector(".attn-chip")).toBeNull();
    expect(row.className).not.toContain("entry--ev-over");
    await userEvent.click(within(row).getByRole("button", { name: "注目条件の内訳" }));
    expect(screen.getByTestId("attention-panel").textContent).toBe("対照 S5 に該当");
  });

  it("a cancelled horse shows no chip", () => {
    const { container } = renderTable(race([chipHorse("2020000004", 4)]));
    const row = rowOf(container, "取消馬");
    expect(row.querySelector(".attn-chip")).toBeNull();
    expect(row.className).not.toContain("entry--ev-over");
  });

  it("a cancelled horse's breakdown (pick not voided yet) shows the scratch, never the chip header", async () => {
    // scratched after its pick, before the next computation appends the void: the API still
    // returns the S1 chip — the race table's entry status wins (spec「取消馬: チップなし」).
    useRules();
    const { container } = renderTable(race([chipHorse("2020000004", 4)]));
    const row = rowOf(container, "取消馬");
    await userEvent.click(within(row).getByRole("button", { name: "注目条件の内訳" }));
    const panel = screen.getByTestId("attention-panel");
    await waitFor(() =>
      expect(within(panel).getByTestId("attention-cancelled").textContent).toBe(
        "出走取消(判断時点の該当: S1, S3, S4, 対照 S5)",
      ),
    );
    expect(within(panel).queryByTestId("attention-panel-title")).toBeNull();
    expect(within(panel).queryByTestId("attention-badge-posthoc")).toBeNull();
    expect(within(panel).queryByTestId("attention-badge-unconfirmed")).toBeNull();
    expect(within(panel).queryByTestId("attention-progress")).toBeNull();
    expect(panel.querySelector(".attn-chip")).toBeNull();
    expect(panel.textContent).not.toMatch(/注目条件 S1・/);
  });

  it("adds no column: the same headers with and without the attention state", () => {
    const without = renderTable(null);
    const nWithout = without.container.querySelectorAll("thead th").length;
    without.unmount();
    const { container } = renderTable(race([chipHorse("2020000001", 1)]));
    expect(container.querySelectorAll("thead th")).toHaveLength(nWithout);
    container.querySelectorAll("tbody tr.entry-row").forEach((tr) =>
      expect(tr.querySelectorAll("td")).toHaveLength(nWithout),
    );
  });

  it("not computed → no chip and no breakdown toggle", () => {
    const { container } = renderTable(attentionNotComputed);
    expect(container.querySelector(".attn-chip")).toBeNull();
    expect(screen.queryByRole("button", { name: "注目条件の内訳" })).toBeNull();
    // without market-ev either, the 勝率×オッズ column stays hidden (137)
    const bare = renderTable(attentionNotComputed, null);
    expect(within(bare.container).queryByText("勝率×オッズ")).toBeNull();
  });

  it("keeps the chip with 「現在値なし」 while market-ev is 再計算待ち (US1 scenario 11)", async () => {
    useRules();
    const { container } = renderTable(
      race([
        chipHorse("2020000001", 1, {
          chip_now: "unknown", current: null, field_changed_after_pick: true,
        }),
      ]),
      fieldChanged,
    );
    // the column shows (values "—") so the judgment-time chip is not lost
    expect(screen.getByText("勝率×オッズ").closest("th")).not.toBeNull();
    const row = rowOf(container, "本登録馬");
    const cell = evCell(row);
    expect(cell.querySelector("[data-pseudo]")).toBeNull();
    expect(cell.textContent).toMatch(/^—/);
    expect(mainChips(cell).map((c) => c.textContent)).toEqual(["注目条件 S1・研究中"]);
    expect(cell.querySelector(".attn-now")?.textContent).toBe("現在値なし");
    await userEvent.click(within(row).getByRole("button", { name: "注目条件の内訳" }));
    expect(await screen.findByTestId("attention-field-changed")).toHaveTextContent(
      "出走馬がその後変わっています",
    );
  });

  it("the breakdown opens in the expansion row (内訳 toggle; 寄与 opens the same row)", async () => {
    useRules();
    const { container } = renderTable(race([chipHorse("2020000001", 1)]));
    const row = rowOf(container, "本登録馬");
    const toggle = within(row).getByRole("button", { name: "注目条件の内訳" });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    const panel = await screen.findByTestId("attention-panel");
    expect(await within(panel).findByText(/通算\(2010〜26\)/)).toBeInTheDocument();
    const expansion = container.querySelector<HTMLTableCellElement>("tr.explanation-row td");
    // the entries table's own header only (the reason table inside the expansion has a thead too)
    expect(expansion?.colSpan).toBe(
      container.querySelector("table")!.querySelectorAll(":scope > thead > tr > th").length,
    );
    // 177: the reason table opens with the breakdown; thresholds appear there and nowhere above
    expect(within(panel).getByTestId("attention-reason-table")).toHaveTextContent("120% 超");
    // the score-contribution panel shares the row (predictions exist)
    expect(within(expansion!).getByText(/スコア寄与/)).toBeInTheDocument();

    // closing and reopening via 寄与 shows the same breakdown
    await userEvent.click(toggle);
    expect(screen.queryByTestId("attention-panel")).toBeNull();
    await userEvent.click(within(row).getByRole("button", { name: "スコア寄与" }));
    expect(screen.getByTestId("attention-panel")).toBeInTheDocument();
  });

  it("scoped display discipline + ROI basis labels over the chips and every opened panel (SC-007)", async () => {
    useRules();
    const applicable = ["S1", "S2", "S3", "S4", "S5"] as AttentionHorse["applicable"];
    const { container } = renderTable(
      race([
        chipHorse("2020000001", 1, {
          applicable, chip_s2: true, stages: stagesFor(applicable),
          pick_status: pickStatusFor(applicable),
        }),
        chipHorse("nk:99999", 2, { chip_now: "no_longer" }),
        chipHorse("2020000003", 3, {
          applicable: ["S4"], chip_rule: "S4", chip_stage: stageDetail("failed", 300),
          stages: stagesFor(["S4"], { S4: stageDetail("failed", 300) }),
          pick_status: pickStatusFor(["S4"]), chip_now: "unknown", current: null,
        }),
      ]),
    );
    // expand every breakdown first (a closed panel would make the checks vacuous)
    for (const btn of screen.getAllByRole("button", { name: "注目条件の内訳" })) {
      await userEvent.click(btn);
    }
    const panels = await screen.findAllByTestId("attention-panel");
    expect(panels).toHaveLength(3);
    await screen.findAllByText(/通算\(2010〜26\)/);
    // 177: open every 「検証の根拠」 fold too (closed content is still DOM, but be explicit)
    for (const d of Array.from(container.querySelectorAll<HTMLDetailsElement>('[data-testid="attention-evidence"]'))) {
      await userEvent.click(d.querySelector("summary")!);
      expect(d.open).toBe(true);
    }
    const chipGroups = Array.from(container.querySelectorAll('[data-testid="attention-chips"]'));
    expect(chipGroups).toHaveLength(3);
    assertAttentionDiscipline([...chipGroups, ...panels]);
    for (const p of panels) {
      expect(assertRoiBasisCoverage(p)).toBeGreaterThanOrEqual(8);
      assertRoiBasisLabels(p); // no percentage outside a labelled node
    }
    // the toggles are inside the attention scope too: their labels stay neutral
    for (const btn of screen.getAllByRole("button", { name: "注目条件の内訳" })) {
      expect(btn.getAttribute("aria-label")).not.toMatch(/印|推奨|おすすめ/);
    }
  });
});
