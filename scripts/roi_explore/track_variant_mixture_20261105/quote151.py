"""Fixed fifteen original MEV bodies on saved judgement inputs; no fitting."""
# ruff: noqa: E402 -- repository package path before project imports.
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training/src"))
import numpy as np
import pandas as pd
from horseracing_training import market_ev

ENS = ROOT / "artifacts/market_ev/mev-ens15-v1"
JUDGED = ROOT / "artifacts/pl-top3-judged-replay-20261102/judged.parquet"
KEYS = ["race_id", "horse_id"]
CONFIG = {"model": "mev-ens15-v1", "year": 2026, "n_bodies": 15,
          "mean": "column_stack raw p then arithmetic mean; postmean clip1e-6; no field normalization",
          "q": "inverse O_J, full starter sum", "current_saved_parity_atol": 1e-12,
          "rows": 1761, "races": 131, "new_fits": 0}


def model_paths():
    # Enumeration only. Do not select a latest-year fallback.
    manifest = ENS / "ensemble_2026.json"
    data = json.loads(manifest.read_text())
    if data["year"] != 2026 or [r["seed"] for r in data["members"]] != list(range(1, 16)):
        raise ValueError("Original MEV15 manifest identity differs")
    spec = json.loads((ENS / "ensemble.spec.json").read_text())
    for s in range(1, 16):
        leaf = json.loads((ENS / f"seed_{s:02}/model.spec.json").read_text())
        for current in (spec, leaf):
            if (current.get("training_cutoff_by_year", {}).get("2026") != {"train_from": 2007, "train_through": 2025}
                    or current.get("train_from") != 2007 or current.get("train_through") != 2025
                    or current.get("trained_for_year") != 2026 or current.get("objective") != "binary"
                    or current.get("rounds") != 300):
                raise ValueError("Quote MEV body recipe/cutoff is not the original past-only2026 model")
        if any(leaf[k] != spec[k] for k in ("features", "cats", "cat_maps", "feature_hash")) or leaf["seed"] != s:
            raise ValueError("Quote MEV member input schema differs from the ensemble")
    return [ENS / "ensemble.spec.json", manifest, *[ENS / r["path"] for r in data["members"]],
            *[ENS / f"seed_{s:02}/model.spec.json" for s in range(1, 16)]]


def source_paths():
    return [Path(__file__), Path(market_ev.__file__),
            ROOT / "scripts/tests/test_track_variant_mixture_quote151_20261105.py"]


def input_paths():
    return [JUDGED, *model_paths()]


def predict_quote_rows(race_ids):
    original = pd.read_parquet(JUDGED)
    rows = original.loc[original.race_id.isin(race_ids)].copy().reset_index(drop=True)
    if len(rows) != CONFIG["rows"] or rows.race_id.nunique() != CONFIG["races"] or rows.duplicated(KEYS).any():
        raise ValueError("Quote151 must keep the original131 full fields")
    if not np.array_equal(rows.odds.to_numpy(float), rows.O_J.to_numpy(float)):
        raise ValueError("Quote model cannot receive closing odds")
    model = market_ev.EnsembleMarketEvModel.load(ENS, "mev-ens15-v1")
    boosters, manifest_sha = model.load_members(ENS / "ensemble_2026.json")
    if any(b.current_iteration() != 300 or b.num_feature() != 77 or not b.dump_model()["objective"].startswith("binary") for b in boosters):
        raise ValueError("Actual MEV native body objective/rounds/features differ")
    matrix = model.design_matrix(rows)
    vectors = [b.predict(matrix, num_threads=1) for b in boosters]
    raw = np.column_stack(vectors).mean(axis=1)
    np.testing.assert_allclose(raw, rows.current_ens15, rtol=0, atol=1e-12)
    inv = 1 / rows.odds.to_numpy(float)
    q = inv / pd.Series(inv).groupby(rows.race_id).transform("sum").to_numpy()
    np.testing.assert_allclose(q, rows.q, rtol=0, atol=1e-12)
    result = rows[KEYS + ["race_date", "horse_number", "odds", "payout_yen", "post_time"]].copy()
    result["q"], result["p_mev"] = q, np.clip(raw, 1e-6, 1-1e-6)
    audit = {"config": CONFIG, "manifest_sha256": manifest_sha, "rows": len(rows), "races": int(rows.race_id.nunique()),
             "current_ens15_maximum_difference": float(np.max(abs(raw-rows.current_ens15.to_numpy(float)))),
             "mean_field_normalization_applied": False, "new_fits": 0}
    return result, audit
