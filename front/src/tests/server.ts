import { http, HttpResponse } from "msw";
import { setupServer } from "msw/node";

// B5: every write button now asks GET /ops/v1/status first. Default to "not paused" so the
// existing button tests keep their pre-B5 behaviour; a test that wants the pause overrides it
// with server.use(...). resetHandlers() returns to this default between tests.
export const OPS_STATUS_ACTIVE = {
  collection_paused: false,
  writes_accepted: true,
  collection_mode: null,
  policy_file: { present: false, parse_error: null, schema_version: null, collection_paused: null,
    source_interval_seconds: null, ops_fetch_min_interval_seconds: null,
    shared_limiter_enabled: null },
  policy_mismatch: false,
  ops_fetch_min_interval_seconds: 1,
  detail: "書き込みを受け付けています。",
};

export const OPS_STATUS_PAUSED = {
  ...OPS_STATUS_ACTIVE,
  collection_paused: true,
  writes_accepted: false,
  collection_mode: "paused",
  policy_file: { ...OPS_STATUS_ACTIVE.policy_file, present: true, schema_version: "172-v1",
    collection_paused: true, source_interval_seconds: 60, ops_fetch_min_interval_seconds: 60,
    shared_limiter_enabled: true },
  ops_fetch_min_interval_seconds: 60,
  detail: "データ取得を停止中です。更新・予測・買い目生成・購入記録の受付を止めています。",
};

// 2026-11-02: a per-race hold of today's T−3 capture is open → the refresh buttons stay enabled
// and show a muted note (the worker waits the ~35 s hold out; nothing is refused).
export const OPS_STATUS_CAPTURING = {
  ...OPS_STATUS_ACTIVE,
  capture_window: {
    date: "2026-10-31",
    starts_at: "2026-10-31T00:45:45+00:00",
    ends_at: "2026-10-31T07:21:20+00:00",
    active: true,
    n_races: 23,
    detail: "発走直前の判断記録(T−3 捕捉)を取得中です(〜09:46:20)。データ更新はこの約 35 秒だけ待ってから進みます。予測・買い目生成・購入記録はそのまま使えます。",
    hold_ends_at: "2026-10-31T00:46:20+00:00",
    hold_seconds: 35,
  },
};

// 222: the race page always asks for the live expected values. Default to "no decision yet"; tests
// of the panel override it.
export const LIMITED_RACE_NOT_DECIDED = {
  status: "unavailable", reason: "not_decided", detail: [], version: "limited-v1",
  race_id: "", heartbeat: null, notes: [], bands: [], post_at: null, decided_at: null,
  odds_at: null, horses: [], current_at: null, current: [], current_reason: null,
};

// 推奨のまとめ(RaceRecommendationsPanel): 前日と直前の日ごとの判断も、既定は「まだ決まっていない」。
export const TIMED_DAY_NOT_DECIDED = {
  status: "available", reason: null, version: "timed-v1", time_point: "prev", date: "", heartbeat: null,
  notes: [], history: null, day: null, races: [], record: null,
};
export const LIMITED_DAY_EMPTY = {
  status: "available", reason: null, version: "limited-v1", date: "", heartbeat: null, notes: [],
  decisions: [], record: null,
};

export const server = setupServer(
  http.get("*/api/v1/limited/races/:id", () => HttpResponse.json(LIMITED_RACE_NOT_DECIDED)),
  http.get("*/api/v1/limited/races/:id/live", () => HttpResponse.json({
    status: "unavailable", reason: "not_decided", version: "live-ev-v1", race_id: "000000000000", stage: null,
    stage_decided_at: null, odds_source: null, odds_at: null, post_at: null, horses: [], excluded: [], skipped: [],
    notes: [], bands: [],
  })),
  http.get("*/api/v1/limited/races/:id/t30", () =>
    HttpResponse.json({ ...LIMITED_RACE_NOT_DECIDED, version: "limited-t30-v1" })),
  http.get("*/api/v1/timed/decisions", () => HttpResponse.json(TIMED_DAY_NOT_DECIDED)),
  http.get("*/api/v1/limited/decisions", () => HttpResponse.json(LIMITED_DAY_EMPTY)),
  http.get("*/ops/v1/status", () => HttpResponse.json(OPS_STATUS_ACTIVE)),
);
