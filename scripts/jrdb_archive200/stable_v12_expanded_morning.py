"""Open the verified original and additional saved-morning fields for v12 research."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import stable_forecast as publisher
from . import stable_v12_v4_depth_calibration as baseline
from .stable_v7_residual_morning_parity import _morning_raw

p, common, audit = baseline.probe, baseline.common, baseline.audit
KEYS, HEADS = p.KEYS, p.HEADS
SOURCE = p.ROOT / "stable-v12-v4-rider-workload-adoption-20261202-v2"
COUNTS = {"turf": (47, 9), "dirt": (49, 11)}


def load(surface, pins):
    """Return the signed panel, aligned raw cards, per-race added mask and date receipts."""
    original_count, additional_count = COUNTS[surface]
    pins[str(Path(__file__))] = common.file_sha(Path(__file__))
    evidence = audit._sealed(
        SOURCE / "serving-replay-and-morning-extension.json",
        "report_sha",
        pins,
    )
    decision = audit._sealed(SOURCE / "adoption-decision.json", "decision_sha", pins)
    now = datetime.now(UTC)
    effective = date.fromisoformat(decision["scheduled_effective_date_verified"])
    active = baseline.serving.release_for(baseline.ROOT, effective, now=now)
    common.require(
        active == decision["flat"]
        and active["release_sha"] == evidence["release_sha"]
        and evidence["same_day_odds_used"] is False,
        "EXPANDED_MORNING_ACTIVE_ROUTE",
    )
    proof = evidence["results"][surface]
    source = audit._table(
        SOURCE / f"{surface}-probabilities.parquet", proof["source_vectors_sha"], pins
    )
    use = [*KEYS, *p.forecast.LABELS, "extension", *(f"v12_{h}" for h in HEADS)]
    pinned_base = source[use].drop_duplicates().copy()
    common.require(
        not pinned_base.duplicated(KEYS).any(), "EXPANDED_MORNING_PARENT_AMBIGUOUS"
    )
    probabilities = pinned_base[[f"v12_{h}" for h in HEADS]].to_numpy(float)
    panel = p.Panel(
        pinned_base.assign(**dict(zip(HEADS, probabilities.T, strict=True)))
    )
    additional = panel.rows.extension.to_numpy(bool)[panel.starts]
    np.testing.assert_array_equal(
        panel.rows.extension.to_numpy(bool), additional[panel.races]
    )
    common.require(
        int(additional.sum()) == additional_count
        and int((~additional).sum()) == original_count,
        "EXPANDED_MORNING_RACE_COUNT",
    )
    declared = {
        (line["date"], line["race_id"])
        for line in evidence["extension_outcomes"]
        if line["surface"] == surface
    }
    observed = set(
        panel.rows.loc[additional[panel.races], KEYS[:2]].itertuples(
            index=False, name=None
        )
    )
    common.require(observed == declared, "EXPANDED_MORNING_ADDITIONAL_KEYS")
    original = next(
        q for (s, period), q in p._prepared() if (s, period) == (surface, "morning")
    )
    pd.testing.assert_frame_equal(
        panel.rows.loc[
            ~additional[panel.races], [*KEYS, *p.forecast.LABELS]
        ].reset_index(drop=True),
        original.rows[[*KEYS, *p.forecast.LABELS]],
        check_dtype=False,
        check_exact=True,
    )
    path = p.forecast.c.MORNING
    common.require(
        str(path) in evidence["sources"]
        and common.file_sha(path) == evidence["sources"][str(path)],
        "EXPANDED_MORNING_RAW_MANIFEST",
    )
    pins[str(path)] = evidence["sources"][str(path)]
    manifest = publisher.rank._manifest(path, "jrdb-morning-dataset-v1")
    days = sorted(set(panel.days))
    originals = _morning_raw(manifest, days)
    frames, receipts = [], {}
    for stamp in days:
        day = date.fromisoformat(stamp)
        members = originals[stamp]
        meta = manifest["days"][stamp]
        cutoff = datetime.fromisoformat(meta["cutoff"])
        original_card = publisher.morning.build_features(day, members, cutoff)
        expected = panel.rows.loc[panel.rows.race_date.eq(stamp), KEYS]
        cards = expected.merge(
            original_card, on=KEYS, how="left", validate="one_to_one"
        )
        common.require(
            cards.entry_status.eq("started").fillna(False).all()
            and cards.track_code.eq(p.SURFACES[surface]).fillna(False).all(),
            "EXPANDED_MORNING_NATIVE_ROSTER",
        )
        formal = publisher._recent(day - timedelta(days=publisher.ability.LAG), cutoff)
        receipts[stamp] = {
            "cutoff": cutoff.isoformat(),
            "formal_sed": [publisher.morning.reference(m) for m in formal],
            "morning_sources": meta["morning_sources"],
        }
        frames.append(cards)
    joined = pd.concat(frames, ignore_index=True)
    pd.testing.assert_frame_equal(
        joined[KEYS], panel.rows[KEYS], check_dtype=False, check_exact=True
    )
    common.require(
        np.array_equal(joined.field_size.to_numpy(int), panel.sizes[panel.races]),
        "EXPANDED_MORNING_FIELD_SIZE",
    )
    return panel, joined, additional, receipts
