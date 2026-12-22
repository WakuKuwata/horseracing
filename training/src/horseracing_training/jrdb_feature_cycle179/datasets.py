"""Read-only source snapshots and label-blind data gates for feature 179.

No function in this module updates business tables. Coverage is supplied by the
catalogue audit, separately from outcome labels; sparse positive gear codes are
never mistaken for missing delivery.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sqlalchemy import bindparam, text

from .records import canonical_frame_sha, identity_sha

GROUP_ORDER = ("T1", "T2", "M1", "M2", "E1")
LOWER = dt.date(2007, 1, 1)
UPPER = dt.date(2026, 11, 8)
KEYS = ["race_id", "horse_id"]


def _date(value) -> dt.date:
    return pd.Timestamp(value).date()


def export_rows(engine, *, since="2007-01-01", through="2026-11-08", race_ids=None):
    """Export bounded raw rows in one explicitly read-only repeatable snapshot.

    These are *current* stored values, not historical publication evidence.
    PostgreSQL's read-only transaction is enforced even with an overprivileged
    connection. The caller must additionally use its research read-only role.
    """
    lo, hi = _date(since), _date(through)
    if lo < LOWER or hi > UPPER or lo > hi:
        raise ValueError("source snapshot dates outside the registered 2007..2026-11-08 window")
    ids = None if race_ids is None else list(race_ids)
    if ids is not None and (
        not ids
        or any(not re.fullmatch(r"\d{12}", str(r)) for r in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("explicit distinct 12-digit race_ids required")
    sql = """
select rh.race_id, rh.horse_id, rh.horse_number, rh.frame, rh.sex, rh.age,
       rh.weight, rh.weight_diff, rh.jockey_weight, rh.odds, rh.popularity,
       rh.running_style, rh.jockey_id, rh.trainer_id, rh.entry_status,
       r.race_date, r.venue_code, r.race_number, r.distance, r.track_type,
       r.going, r.weather, r.race_class, r.grade, r.prize_money, r.post_time,
       rs.finish_order, rs.result_status,
       extract(epoch from rs.finish_time_diff) as margin_sec, rs.last_3f,
       h.sire_line, h.damsire_line, op.payout_yen as official_payout_yen
from race_horses rh join races r on r.race_id = rh.race_id
left join race_results rs on rs.race_id = rh.race_id and rs.horse_id = rh.horse_id
left join horses h on h.horse_id = rh.horse_id
left join official_win_payouts op on op.race_id = rh.race_id
                               and op.horse_number = rh.horse_number
where rh.entry_status = 'started' and r.track_type <> '障'
  and r.race_date >= :since and r.race_date <= :through
"""
    params = {"since": lo, "through": hi}
    if ids is not None:
        sql += " and rh.race_id IN :race_ids\n"
        params["race_ids"] = ids
    stmt = text(sql + " order by rh.race_id, rh.horse_number, rh.horse_id")
    if ids is not None:
        stmt = stmt.bindparams(bindparam("race_ids", expanding=True))
    with engine.connect() as raw:
        conn = raw.execution_options(isolation_level="REPEATABLE READ")
        with conn.begin():
            conn.execute(text("SET TRANSACTION READ ONLY"))
            frame = pd.read_sql(stmt, conn, params=params)
    frame.attrs.update(
        read_only=True,
        evidence_mode="historical_revised",
        mutable_source=True,
        source_window={"since": str(lo), "through": str(hi)},
    )
    return frame


def _keys(frame):
    if any(k not in frame for k in KEYS) or frame[KEYS].isna().any().any():
        raise ValueError("missing complete race/horse keys")
    if frame.duplicated(KEYS).any():
        raise ValueError("duplicate race/horse keys")
    if not frame.race_id.astype(str).str.fullmatch(r"\d{12}").all():
        raise ValueError("race_id must have twelve digits")
    if "horse_number" in frame and (
        frame.horse_number.isna().any() or frame.duplicated(["race_id", "horse_number"]).any()
    ):
        raise ValueError("duplicate or missing horse_number")


def classify_population(rows):
    """Return isolated labels; an absent result stays unknown, never a loss."""
    _keys(rows)
    frame = rows.copy()
    if "entry_status" in frame:
        frame = frame.loc[frame.entry_status.eq("started")].copy()
    cols = [c for c in ("race_id", "horse_id", "horse_number", "race_date") if c in frame]
    labels = frame[cols].copy()
    status = frame.get("result_status", pd.Series(None, index=frame.index))
    order = pd.to_numeric(
        frame.get("finish_order", pd.Series(np.nan, index=frame.index)), errors="coerce"
    )
    finished = status.eq("finished")
    valid_order = order.ge(1) & order.eq(np.floor(order))
    known = status.isin(["stopped", "disqualified"]) | (finished & valid_order)
    labels["won"] = np.where(known, (finished & order.eq(1)).astype(float), np.nan)
    labels["complete_results"] = known.groupby(frame.race_id).transform("all").to_numpy()
    winners = labels.won.fillna(0).groupby(labels.race_id).transform("sum")
    labels["n_winners"] = winners.astype(int)
    labels["dead_heat"] = winners.gt(1)
    labels["eligible_nll"] = labels.complete_results & winners.eq(1)
    if "official_payout_yen" in frame:
        labels["official_payout_yen"] = pd.to_numeric(frame.official_payout_yen, errors="coerce")
    unique = labels.drop_duplicates("race_id")
    funnel = {
        "started_rows": len(labels),
        "races": len(unique),
        "incomplete_results": int((~unique.complete_results).sum()),
        "dead_heat": int(unique.dead_heat.sum()),
        "no_winner": int(unique.n_winners.eq(0).sum()),
        "eligible_nll": int(unique.eligible_nll.sum()),
    }
    return labels.reset_index(drop=True), funnel


def attach_additions(base_rows, additions, columns=None):
    """One-to-one left join, preserving every base key and its original order."""
    _keys(base_rows)
    _keys(additions)
    columns = list(columns or [c for c in additions if c.startswith("jrdb179_")])
    if len(set(columns)) != len(columns) or any(not c.startswith("jrdb179_") for c in columns):
        raise ValueError("only distinct explicitly permitted jrdb179_ columns may be joined")
    if set(columns) & set(base_rows.columns) or set(columns) - set(additions.columns):
        raise ValueError("addition columns overlap baseline or are absent")
    extra = additions[KEYS + columns]
    result = base_rows.merge(extra, on=KEYS, how="left", sort=False, validate="one_to_one")
    if not result[KEYS].equals(base_rows[KEYS].reset_index(drop=True)):
        raise ValueError("addition join changed base population/order")
    result.attrs = dict(base_rows.attrs)
    return result


def audit_readiness(annual_by_group: Mapping, *, through="2026-11-08") -> dict:
    """Choose a common period without reading outcomes or model performance.

    Annual audit entries carry rows/supplied/anchor_known and semantic_verified.
    E1 additionally carries nonblank_codes/valid_codes. Unknown semantics or an
    unproven publication edition can be admitted only to the explicitly marked
    historical proxy evidence class, never silently upgraded here.
    """
    end_year = _date(through).year
    if _date(through) > UPPER:
        raise ValueError("audit cutoff exceeds registered upper date")
    starts, states = {}, {}
    for group in GROUP_ORDER:
        years = {int(y): r for y, r in annual_by_group.get(group, {}).items()}
        valid = {}
        for year, row in years.items():
            rows = row.get("rows", 0)
            supplied = row.get("supplied", 0)
            facts = [
                rows,
                supplied,
                row.get("anchor_known", 0),
                row.get("nonblank_codes", 0),
                row.get("valid_codes", 0),
            ]
            if any(isinstance(v, bool) or not np.isfinite(v) or v < 0 for v in facts):
                raise ValueError("invalid readiness counts")
            if supplied > rows or row.get("anchor_known", 0) > rows:
                raise ValueError("readiness count exceeds its denominator")
            ok = rows > 0 and supplied / rows >= 0.95 and row.get("semantic_verified") is True
            ok = ok and row.get("edition_verified") is True
            if group == "E1":
                n, k = row.get("nonblank_codes", 0), row.get("valid_codes", 0)
                if k > n or n > rows:
                    raise ValueError("invalid E1 denominator")
                ok = ok and n > 0 and k / n >= 0.99 and k >= 200
            else:
                ok = ok and row.get("anchor_known", 0) / rows >= 0.80 if rows else False
            valid[year] = bool(ok)
        candidates = [
            year
            for year in range(2007, end_year)
            if all(valid.get(y, False) for y in range(year, end_year + 1))
        ]
        if candidates:
            starts[group] = min(candidates)
            states[group] = {"status": "DATA_READY", "A": starts[group]}
        else:
            states[group] = {"status": "DATA_NOT_READY", "reason": "AUDIT_OR_CONTINUITY"}
    ready = [g for g in GROUP_ORDER if g in starts]
    first = max(2019, max(starts.values()) + 2) if starts else None
    years = list(range(first, end_year + 1)) if first is not None else []
    status = (
        "READY"
        if ready and len([y for y in years if y < end_year]) >= 3
        else ("DATA_NOT_READY" if not ready else "INCOMPARABLE")
    )
    return {
        "status": status,
        "ready_groups": ready,
        "A_by_group": starts,
        "years": years,
        "groups": states,
        "through": str(_date(through)),
        "family_size": 5,
    }


@dataclass
class PreparedDataset:
    rows: pd.DataFrame
    labels: pd.DataFrame
    manifest: dict


def build_baseline_rows(raw, *, mode="historical_revised"):
    """Build the existing 77-column meaning, with proxy/source limits explicit.

    Raw mutable exports cannot supply point-in-time proof. Historical rows with
    incomplete outcomes are not given fabricated loser labels before history
    aggregation. This departure from mutable V5 history is separately recorded.
    """
    from .model import BASELINE_FEATURES

    if set(BASELINE_FEATURES) <= set(raw):
        return raw.copy()
    if mode != "historical_revised":
        raise ValueError("point_in_time baseline requires a proven frozen feature snapshot")
    from horseracing_training import market_ev

    source = raw.copy()
    if "entry_status" in source:
        source = source.loc[source.entry_status.eq("started")].copy()
    if "track_type" in source:
        source = source.loc[~source.track_type.eq("障")].copy()
    labels, funnel = classify_population(source)
    good = set(labels.loc[labels.complete_results, "race_id"])
    selected = source.loc[source.race_id.isin(good)].copy()
    features = (
        market_ev.build_features(selected)
        if len(selected)
        else pd.DataFrame(columns=[*KEYS, *BASELINE_FEATURES])
    )
    # Preserve unscorable starters too. They have no fabricated history-derived
    # design values and remain explicitly incomplete in the separate labels.
    feats = source.merge(
        features[[*KEYS, *BASELINE_FEATURES]],
        on=KEYS,
        how="left",
        validate="one_to_one",
        sort=False,
        suffixes=("", "__built179"),
    )
    for column in BASELINE_FEATURES:
        computed = column + "__built179"
        if computed in feats:
            feats[column] = feats[computed].where(feats[computed].notna(), feats[column])
            feats = feats.drop(columns=computed)
    feats["field_size"] = feats.groupby("race_id").horse_id.transform("size")
    feats["race_date"] = pd.to_datetime(feats.race_date).dt.strftime("%Y-%m-%d")
    feats.attrs.update(
        evidence_mode=mode,
        history_funnel=funnel,
        baseline_feature_contract="179-v1-current-meaning-historical-proxy",
    )
    return feats


def prepare_dataset(
    base_rows,
    additions=None,
    *,
    readiness,
    mode,
    through="2026-11-08",
    min_training_rows=50000,
    min_days=150,
) -> PreparedDataset:
    from .model import BASELINE_FEATURES

    if mode not in {"historical_revised", "point_in_time"}:
        raise ValueError("invalid evidence mode")
    hi = _date(through)
    if hi > UPPER:
        raise ValueError("dataset upper cutoff exceeds registration")
    rows = base_rows.copy()
    dates = pd.to_datetime(rows.race_date)
    rows = rows.loc[dates.dt.date.between(LOWER, hi)].copy()
    if "entry_status" in rows:
        rows = rows.loc[rows.entry_status.eq("started")].copy()
    if "track_type" in rows:
        rows = rows.loc[~rows.track_type.eq("障")].copy()
    rows["race_date"] = pd.to_datetime(rows.race_date).dt.strftime("%Y-%m-%d")
    rows["year"] = pd.to_datetime(rows.race_date).dt.year
    _keys(rows)
    source_attrs = dict(base_rows.attrs)
    if mode == "point_in_time" and not (
        source_attrs.get("point_in_time_verified") is True
        and source_attrs.get("baseline_feature_contract_sha")
    ):
        raise ValueError("point_in_time baseline publication/feature contract not established")
    if not set(BASELINE_FEATURES) <= set(rows.columns):
        rows = build_baseline_rows(rows, mode=mode)
    rows["race_date"] = pd.to_datetime(rows.race_date).dt.strftime("%Y-%m-%d")
    baseline_audit = dict(rows.attrs)
    # Labels are carried separately from the predictors. Complete and single
    # winner are required in the primary fitting/scoring population.
    if "result_status" in rows:
        labels, funnel = classify_population(rows)
    elif {"won", "complete_results"} <= set(rows):
        labels = rows[
            [
                c
                for c in [*KEYS, "horse_number", "race_date", "won", "complete_results"]
                if c in rows
            ]
        ].copy()
        if "official_payout_yen" in rows:
            labels["official_payout_yen"] = pd.to_numeric(rows.official_payout_yen, errors="coerce")
        nwin = labels.won.groupby(labels.race_id).transform("sum")
        labels["n_winners"] = nwin
        labels["dead_heat"] = nwin.gt(1)
        labels["eligible_nll"] = labels.complete_results & nwin.eq(1)
        funnel = {"races": rows.race_id.nunique()}
    else:
        raise ValueError("result completeness and isolated labels are required")
    if additions is not None:
        rows = attach_additions(rows, additions)
    from .features import ALL_FEATURES

    extra = [c for c in rows if c.startswith("jrdb179_")]
    if set(extra) - set(ALL_FEATURES):
        raise ValueError("dataset contains additions outside the frozen five groups")
    # A target's last_3f/finished/margin and every other non-design outcome
    # column stay outside the feature table, even though the model allowlist
    # independently refuses to learn from them.
    metadata = [
        c
        for c in (
            "post_time",
            "observed_at",
            "baseline_available_at",
            "baseline_feature_contract_sha",
            "price_source",
        )
        if c in rows
    ]
    keep = list(dict.fromkeys([*KEYS, "race_date", "year", *BASELINE_FEATURES, *extra, *metadata]))
    rows = rows[keep].copy()
    if not rows[KEYS].reset_index(drop=True).equals(labels[KEYS].reset_index(drop=True)):
        raise ValueError("isolated labels and design rows have different keys/order")
    years = list(readiness.get("years", []))
    status = readiness.get("status", "DATA_NOT_READY")
    folds = {}
    good_ids = set(labels.loc[labels.eligible_nll, "race_id"])
    complete_ids = set(labels.loc[labels.complete_results, "race_id"])
    for year in years:
        train = rows.loc[(rows.year < year) & rows.race_id.isin(good_ids)]
        target = rows.loc[(rows.year == year) & rows.race_id.isin(complete_ids)]
        nll_target = target.loc[target.race_id.isin(good_ids)]
        folds[str(year)] = {
            "train_rows": len(train),
            "target_rows": len(target),
            "nll_target_rows": len(nll_target),
            "train_keys_sha": canonical_frame_sha(train[KEYS]),
            "target_keys_sha": canonical_frame_sha(target[KEYS]),
            "nll_target_keys_sha": canonical_frame_sha(nll_target[KEYS]),
        }
        if len(train) < min_training_rows or nll_target.empty:
            status = "INCOMPARABLE"
    target_rows = rows.loc[rows.year.isin(years) & rows.race_id.isin(good_ids)]
    if target_rows.race_date.nunique() < min_days:
        status = "INCOMPARABLE" if readiness.get("ready_groups") else "DATA_NOT_READY"
    # No outcomes enter the period choice/readiness report.
    manifest = {
        "schema_version": "179-v1",
        "mode": mode,
        "status": status,
        "history_from": str(LOWER),
        "through": str(hi),
        "years": years,
        "ready_groups": readiness.get("ready_groups", []),
        "A_by_group": readiness.get("A_by_group", {}),
        "folds": folds,
        "funnel": funnel,
        "rows_sha": canonical_frame_sha(rows),
        "labels_sha": canonical_frame_sha(labels),
        "baseline_feature_contract_sha": source_attrs.get(
            "baseline_feature_contract_sha",
            identity_sha(
                {
                    "version": "179-v1",
                    "columns": list(BASELINE_FEATURES),
                    "mode": mode,
                    "source": "current-meaning-proxy",
                }
            ),
        ),
        "historical_proxy": mode == "historical_revised",
        "baseline_build_audit": baseline_audit,
    }
    return PreparedDataset(rows.reset_index(drop=True), labels, manifest)


def export_snapshot_rows(raw, *, mode="historical_revised", through="2026-11-08"):
    """Build and isolate all scoped design/label rows without a READY gate.

    The caller saves both tables in the same immutable export manifest. Later
    prepare joins the labels only for population classification, and separates
    them again before fitting. This snapshot itself is never a registration.
    """
    bundle = prepare_dataset(
        raw,
        readiness={"status": "SNAPSHOT", "ready_groups": [], "years": []},
        mode=mode,
        through=through,
        min_training_rows=0,
        min_days=0,
    )
    bundle.manifest["status"] = "SNAPSHOT"
    return bundle
