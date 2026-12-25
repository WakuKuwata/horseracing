import { useEffect, useState } from "react";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import type { ErrorInfo } from "../api/client";
import {
  getJob,
  isTerminal,
  refreshRace,
  startEveForecast,
  type Job,
  type JobAccepted,
  type JobStatus,
} from "../api/opsClient";
import { useCaptureWindowState, usePauseState } from "../api/opsStatus";
import { eveReasonText, raceRelativeDate } from "../lib/eveForecast";
import { CaptureWindowNotice, OpsPauseNotice } from "./OpsPauseNotice";

// One label per state (FR-008): 受付/取得中/成功/一部成功/失敗/対象なし(skipped). The display path
// stays on the read-only 014 data — on success we invalidate the race query so it refetches; we
// never render pseudo values here, so the existing PseudoBadge path is untouched (FR-022).
const LABEL: Record<JobStatus, string> = {
  queued: "受付済み…",
  running: "取得中…",
  succeeded: "更新完了",
  partial: "一部更新",
  failed: "更新失敗",
  skipped: "対象なし",
};

const TONE: Record<JobStatus, string> = {
  queued: "pending",
  running: "pending",
  succeeded: "ok",
  partial: "warn",
  failed: "error",
  skipped: "muted",
};

const HOLD_MESSAGE: Record<string, string> = {
  OFFICIAL_PERSON_CROSSWALK_REQUIRED: "更新保留（騎手変更後の騎手を予測データに照合できません）",
  OFFICIAL_RACE_NOT_PUBLISHED: "更新保留（JRA公式の全頭結果を確認できていません）",
  LIVE_PRICE_REQUIRES_CURRENT_DAY: "更新保留（当日データは開催日から更新できます）",
  OFFICIAL_CURRENT_PRICE_REQUIRED: "更新保留（JRA公式の当日単勝オッズを確認できていません）",
  OFFICIAL_CURRENT_TRACK_STATUS_MISSING: "更新保留（JRA公式の当日馬場・天候を確認できていません）",
};

type RefreshMode = "eve" | "refresh";

export function RefreshButton({
  raceId,
  raceDate = null,
  disabled = false,
  pollMs = 1500,
}: {
  raceId: string;
  raceDate?: string | null;
  disabled?: boolean;
  pollMs?: number;
}) {
  const qc = useQueryClient();
  const [job, setJob] = useState<{ id: string; mode: RefreshMode } | null>(null);
  const jobId = job?.id ?? null;
  const eve = job?.mode === "eve";
  const [invalidated, setInvalidated] = useState(false);
  const [evInvalidated, setEvInvalidated] = useState(false);

  const start = useMutation<JobAccepted, ErrorInfo, RefreshMode>({
    mutationFn: (mode) => mode === "eve" ? startEveForecast(raceId) : refreshRace(raceId),
    onSuccess: (accepted, mode) => {
      setInvalidated(false);
      setEvInvalidated(false);
      setJob({ id: accepted.job_id, mode });
    },
  });

  const poll = useQuery<Job, ErrorInfo>({
    queryKey: ["opsJob", jobId],
    queryFn: () => getJob(jobId as string),
    enabled: jobId != null,
    refetchInterval: (q) => (isTerminal(q.state.data?.status) ? false : pollMs),
    // Keep polling while the tab is hidden — the default pauses the interval, so a user who
    // switches away during a long job came back to an eternal 更新中… instead of 完了.
    refetchIntervalInBackground: true,
  });

  const status = poll.data?.status;

  // On a terminal success/partial, refetch the 014 views that a refresh feeds: the race detail
  // (entries/results), the odds panel, the 137 勝率×オッズ (its odds_changed / field_changed states are read-time too) and the
  // 138 注目条件 (its current values, chip_now and scratched voids are read-time) — so the whole
  // page reflects the new data without a manual reload. The 138 rules list is refetched too: its
  // prospective tallies, stages and checkpoint records are read-time over the ingested results, so
  // a chip that moved to 「300 点不通過」 must not sit above a breakdown still saying 研究中.
  useEffect(() => {
    if (!invalidated && (status === "succeeded" || status === "partial")) {
      void qc.invalidateQueries({ queryKey: ["race", raceId] });
      if (eve) {
        void qc.invalidateQueries({ queryKey: ["eve-forecast", raceId] });
      } else {
        void qc.invalidateQueries({ queryKey: ["odds", raceId] });
        void qc.invalidateQueries({ queryKey: ["market-ev", raceId] });
        void qc.invalidateQueries({ queryKey: ["purchase-candidates", raceId] });
        void qc.invalidateQueries({ queryKey: ["attention", raceId] });
        void qc.invalidateQueries({ queryKey: ["attention-rules"] });
      }
      setInvalidated(true);
    }
  }, [status, invalidated, eve, qc, raceId]);

  // 137: a refresh that wrote new odds for a pending race enqueues the 勝率×オッズ recompute
  // (ops exposes it as followup_job_id). It runs after the refresh in the CPU lane, so keep
  // polling it and refetch the market-ev view once it lands — otherwise the page would show the
  // pre-refresh values until the next reload. 138: the same job writes the race's first
  // computation (scan + picks) and the latest ens15 row the 注目条件 current values read, so the
  // attention view is refetched together with market-ev.
  const followupId =
    !eve && (status === "succeeded" || status === "partial") ? (poll.data?.followup_job_id ?? null) : null;
  const followupPoll = useQuery<Job, ErrorInfo>({
    queryKey: ["opsJob", followupId],
    queryFn: () => getJob(followupId as string),
    enabled: followupId != null,
    refetchInterval: (q) => (isTerminal(q.state.data?.status) ? false : pollMs),
    refetchIntervalInBackground: true,
  });
  const followupStatus = followupPoll.data?.status;
  useEffect(() => {
    if (!evInvalidated && isTerminal(followupStatus)) {
      void qc.invalidateQueries({ queryKey: ["market-ev", raceId] });
      void qc.invalidateQueries({ queryKey: ["purchase-candidates", raceId] });
      void qc.invalidateQueries({ queryKey: ["attention", raceId] });
      void qc.invalidateQueries({ queryKey: ["attention-rules"] });
      setEvInvalidated(true);
    }
  }, [followupStatus, evInvalidated, qc, raceId]);

  const running = start.isPending || (jobId != null && !isTerminal(status));
  // B5: ops confirmed it rejects writes (172 pause) → disabled with the reason; unknown = enabled.
  const { paused } = usePauseState();
  // 2026-11-02: a per-race hold of today's T−3 capture is open → the click is accepted, the
  // worker waits ~35 s before fetching; say so (informational, the button stays enabled).
  const { active: capturing } = useCaptureWindowState();

  // What to show next to the button.
  let tone = "";
  let text = "";
  if (start.isError) {
    tone = "error";
    text = start.variables === "eve"
      ? eveReasonText(start.error.code, "前日予測の計算を受け付けられませんでした。")
      : `更新失敗: ${start.error.detail ?? ""}`;
  } else if (running && poll.isError) {
    // The job may still be running — but say the poll itself is failing instead of sitting on a
    // silent 更新中… forever (this exact blindspot hid an ops 500 on the status endpoint).
    tone = "error";
    text = `状態確認エラー(再試行中): ${poll.error?.detail ?? ""}`;
  } else if (running) {
    tone = "pending";
    text = status ? LABEL[status] : "受付済み…";
  } else if (status) {
    tone = TONE[status];
    text = LABEL[status];
    if (status === "skipped" || status === "failed") {
      const reason = poll.data?.reason;
      const holdMessage = reason ? HOLD_MESSAGE[reason] : undefined;
      if (holdMessage) {
        tone = "warn";
        text = holdMessage;
      } else if (eve) {
        text = eveReasonText(reason, "前日予測を計算できませんでした。");
      }
    } else if (status === "succeeded") {
      if (start.data?.reused) text = "最新を再利用";
      else if (eve) text = "前日予測を更新しました";
    }
  }

  return (
    <span className="refresh">
      <button
        type="button"
        className="refresh__btn"
        onClick={() => start.mutate(raceRelativeDate(raceDate, Date.now()) === "eve" ? "eve" : "refresh")}
        disabled={running || paused || disabled}
      >
        {running ? "更新中…" : "データ更新"}
      </button>
      {paused && !text && <OpsPauseNotice className="refresh__status" />}
      {!paused && capturing && !text && <CaptureWindowNotice className="refresh__status" />}
      {text && (
        <span className={`refresh__status refresh__status--${tone}`} role="status">
          {text}
        </span>
      )}

    </span>
  );
}
