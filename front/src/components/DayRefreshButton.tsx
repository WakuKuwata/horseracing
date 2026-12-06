import { useEffect, useMemo, useState } from "react";

import { useMutation, useQueries, useQuery, useQueryClient } from "@tanstack/react-query";

import type { ErrorInfo } from "../api/client";
import {
  getBatch,
  getJob,
  isBatchDone,
  isTerminal,
  refreshDay,
  type Batch,
  type BatchAccepted,
  type Job,
} from "../api/opsClient";
import { useCaptureWindowState, usePauseState } from "../api/opsStatus";
import { CaptureWindowNotice, OpsPauseNotice } from "./OpsPauseNotice";

// US2: refresh every race on the selected day (ops write service). The display stays on 014 — on a
// batch with any progress we invalidate the races query so the list (and its 結果確定 badges)
// refetch. "失敗を再実行" re-enqueues the day; fresh successes are reused, only failed races re-run.
//
// The status line reports every terminal bucket, not just succeeded/failed. On a race day most
// children legitimately end PARTIAL (a race that has not run yet has no result table), and those
// used to appear nowhere — 「完了 12/36 成功・0 失敗」 with 24 races unaccounted for reads exactly
// like "it silently did nothing". `total` covers the whole day (a race whose job was reused is
// still one of the day's races), so `enqueued` is what distinguishes "already up to date" from
// "your click did nothing" and gates the forced-refresh escape hatch.
export function DayRefreshButton({
  date,
  pollMs = 2000,
}: {
  date: string;
  pollMs?: number;
}) {
  const qc = useQueryClient();
  const [traceId, setTraceId] = useState<string | null>(null);
  const [invalidated, setInvalidated] = useState(false);
  const [followupsInvalidated, setFollowupsInvalidated] = useState(false);

  const start = useMutation<BatchAccepted, ErrorInfo, boolean | void>({
    mutationFn: (force) => refreshDay(date, force === true),
    onSuccess: (b) => {
      setInvalidated(false);
      setFollowupsInvalidated(false);
      setTraceId(b.trace_id);
    },
  });

  const poll = useQuery<Batch, ErrorInfo>({
    queryKey: ["opsBatch", traceId],
    queryFn: () => getBatch(traceId as string),
    enabled: traceId != null,
    refetchInterval: (q) => (isBatchDone(q.state.data?.status) ? false : pollMs),
    // Keep polling while the tab is hidden (default pauses the interval — see RefreshButton).
    refetchIntervalInBackground: true,
  });

  const b = poll.data;
  const done = isBatchDone(b?.status);
  const succeeded = b?.succeeded ?? 0;
  const partial = b?.partial ?? 0;
  const failed = b?.failed ?? 0;
  const skipped = b?.skipped ?? 0;
  const total = b?.total ?? 0;
  const enqueued = b?.enqueued ?? null;
  // races of this day that the click did NOT re-fetch because their job was reused. `total` now
  // reports the whole day (a reused race is still one of its races), so the only thing that can
  // say whether the click did any work is how many it actually enqueued.
  const reused = enqueued != null ? Math.max(total - enqueued, 0) : 0;
  const refetchedNothing = done && total > 0 && enqueued === 0;
  // A day job can stop after committing some races. Keep those updates visible.
  const parentFailed = b?.status === "failed" && (b.children ?? []).length === 0;
  const parentSkipped = b?.status === "skipped" && total === 0;
  const parentImported = b?.status === "succeeded" && total === 0 && (b.discovered ?? 0) > 0;
  // The batch trace ID doubles as the parent job ID. The parent records why it stopped
  // before making any child jobs (for example, a missing JRDB entry registration).
  const parent = useQuery<Job, ErrorInfo>({
    queryKey: ["opsJob", traceId],
    queryFn: () => getJob(traceId as string),
    enabled: traceId != null && (parentSkipped || parentFailed || parentImported),
  });

  // On a batch with progress, refetch the day's race list and the 138 注目条件 day list (its chips
  // come from each race's first computation and its 最新の計算 time from the latest ens15 row) and
  // the rules list (prospective tallies and checkpoint records are read-time over the results).
  useEffect(() => {
    if (!invalidated && done && b && (parentImported || succeeded + partial > 0)) {
      void qc.invalidateQueries({ queryKey: ["races"] });
      void qc.invalidateQueries({ queryKey: ["win-rank-day", date] });
      void qc.invalidateQueries({ queryKey: ["attention-day", date] });
      void qc.invalidateQueries({ queryKey: ["attention-rules"] });
      setInvalidated(true);
    }
  }, [done, b, invalidated, parentImported, qc, succeeded, partial, date]);

  // 137/138: each refresh_race child that wrote new odds enqueues the 期待回収率 recompute
  // (`followup_job_id`, one per date and reused while QUEUED). That job — not the refresh — writes
  // each race's first computation (scan + picks) and the latest ens15 row the day list reads, and
  // it runs in the CPU lane AFTER the batch. Refetching only at the batch's end would leave the
  // day list on 「該当なし」/old times until a reload, so poll the distinct follow-ups (same
  // pattern as RefreshButton) and refetch again once every one of them is terminal.
  const followupIds = useMemo(
    () =>
      done && b
        ? [
            ...new Set(
              (b.children ?? [])
                .map((c) => c.followup_job_id)
                .filter((id): id is string => id != null),
            ),
          ].sort()
        : [],
    [done, b],
  );
  const followups = useQueries({
    queries: followupIds.map((id) => ({
      queryKey: ["opsJob", id],
      queryFn: (): Promise<Job> => getJob(id),
      refetchInterval: (q: { state: { data?: Job } }) =>
        isTerminal(q.state.data?.status) ? false : pollMs,
      refetchIntervalInBackground: true,
    })),
  });
  const followupsDone =
    followupIds.length > 0 && followups.every((q) => isTerminal(q.data?.status));
  useEffect(() => {
    if (!followupsInvalidated && followupsDone) {
      void qc.invalidateQueries({ queryKey: ["attention-day", date] });
      void qc.invalidateQueries({ queryKey: ["attention-rules"] });
      setFollowupsInvalidated(true);
    }
  }, [followupsDone, followupsInvalidated, qc, date]);

  const running = start.isPending || (traceId != null && !done);
  const nothingRun = done && total === 0 && !parentImported;
  const tone = !done
    ? "pending"
    : parentFailed
      ? "error"
      : failed || partial || nothingRun || refetchedNothing
        ? "warn"
        : "ok";

  function statusText(): string {
    if (parentFailed && parent.data?.reason === "NATIVE_DAY_ENTRY_COMMIT_UNCONFIRMED") {
      return "更新失敗: 出馬表が保存されたか確認できませんでした";
    }
    if (parentFailed) {
      const reason = parent.data?.reason;
      const pageError = reason === "OFFICIAL_PAGE_PARSE_FAILED" || reason === "OFFICIAL_RACE_BLOCK_NOT_UNIQUE";
      const prefix = pageError ? "更新中断: JRA公式ページの読み取りに失敗しました" : "更新失敗: 日次更新を完了できませんでした";
      return succeeded ? `${prefix}（${succeeded}レース確認済み）` : prefix;
    }
    if (!done) {
      const settled = succeeded + partial + failed + skipped;
      return `取得中 ${settled}/${total}`;
    }
    if (parentImported) {
      if (parent.data?.kind === "entries_reused") return `出馬表は登録済みです（${b.discovered}レース）`;
      if (parent.data?.kind === "entries") return `出馬表を取り込みました（${b.discovered}レース）`;
      return `出馬表を確認しました（${b.discovered}レース）`;
    }
    if (parentSkipped) {
      if (parent.isLoading) return "更新を保留した理由を確認中…";
      switch (parent.data?.reason) {
        case "NATIVE_ENTRY_RECEIPT_NOT_REGISTERED":
        case "no_races_in_db":
          return "更新保留: この日の出馬表データが未登録です";
        case "LIVE_PRICE_REQUIRES_CURRENT_DAY":
          return "更新保留: オッズなどの当日データは開催日に取得できます";
        case "ENTRY_SOURCE_NOT_PUBLISHED":
          return "更新保留: JRDBの出馬表はまだ公開されていません";
        case "ENTRY_SOURCE_REQUEST_REFUSED":
          return "更新保留: JRDBの出馬表を取得できませんでした";
        case "NATIVE_DAY_ENTRY_IMPORT_IN_PROGRESS":
          return "更新保留: 出馬表は別の更新で取り込み中です";
        case "NATIVE_DAY_ENTRY_REGISTRATION_PENDING":
          return "更新保留: 出馬表を登録できませんでした。もう一度更新できます";
        case "NATIVE_DAY_ENTRY_DATABASE_DIFFERS":
          return "更新保留: 登録済みの出馬表と保存されたレースデータが一致しません";
        case "NATIVE_NEXT_DAY_ENTRIES_ONLY":
          return "更新保留: 出馬表は開催前日から取り込めます";
        case "NATIVE_NEXT_DAY_NOT_SCHEDULED":
          return "更新対象なし: この日の開催予定はありません";
        case "SOURCE_SCHEDULED_HISTORY_MISSING":
          return "更新保留: 前開催日までの結果データを準備中です";
        default:
          return "更新保留: この日のデータをまだ更新できません";
      }
    }
    if (nothingRun) return "更新対象なし: このレース日には対象レースがありません";
    if (refetchedNothing) {
      return `${total} レースはいずれも直近に取得済みのため、再取得していません`;
    }
    const parts = [`完了 ${succeeded}/${total} 成功`];
    if (partial) parts.push(`${partial} 一部`);
    if (failed) parts.push(`${failed} 失敗`);
    if (skipped) parts.push(`${skipped} ${(b?.children ?? []).length ? "対象なし" : "保留"}`);
    let text = parts.join("・");
    if (reused) text += `(うち ${reused} レースは直近取得済みのため再取得なし)`;
    return text;
  }

  const { paused } = usePauseState(); // B5: 172 pause → disabled with the reason
  const { active: capturing } = useCaptureWindowState(); // 2026-11-02: T−3 hold open (informational)

  return (
    <span className="refresh">
      <button
        type="button"
        className="refresh__btn"
        onClick={() => start.mutate(false)}
        disabled={running || !date || paused}
      >
        {running ? "更新中…" : "この日を更新"}
      </button>
      {paused && !b && !start.isError && <OpsPauseNotice className="refresh__status" />}
      {!paused && capturing && !b && !start.isError && (
        <CaptureWindowNotice className="refresh__status" />
      )}

      {start.isError && (
        <span className="refresh__status refresh__status--error" role="status">
          更新失敗: {start.error?.detail ?? ""}
        </span>
      )}

      {/* A failing batch poll must not look like silent progress (same blindspot as RefreshButton). */}
      {!start.isError && running && poll.isError && (
        <span className="refresh__status refresh__status--error" role="status">
          状態確認エラー(再試行中): {poll.error?.detail ?? ""}
        </span>
      )}

      {b && !(running && poll.isError) && (
        <span
          className={`refresh__status refresh__status--${tone}`}
          role="status"
        >
          {statusText()}
        </span>
      )}

      {done && failed > 0 && (
        <button
          type="button"
          className="refresh__btn"
          onClick={() => start.mutate(false)}
        >
          失敗を再実行
        </button>
      )}

      {/* Reuse is a freshness optimisation, not a verdict about the source. Before a race the odds
          move continuously, so the operator needs a way out of the window — the endpoint has always
          accepted `force`, it was simply never sent (nor honoured) on this path. */}
      {done && reused > 0 && (
        <button
          type="button"
          className="refresh__btn"
          onClick={() => start.mutate(true)}
        >
          強制的に再取得
        </button>
      )}
    </span>
  );
}
