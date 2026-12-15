"""Exercise pair-file persistence in an isolated directory on one archived race."""
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from unittest.mock import patch

from deploy import OUT, ROOT, stage

if __name__ == "__main__":
    stage.install_overlay()

import datetime as dt
import numpy as np
import pandas as pd

from official_replay import source_pairs
from scripts import jrdb_annual15_forward as annual, jrdb_market_floor_forward as floor
from scripts.jrdb_clock_t90_replay import archived_projection
from scripts.jrdb_expected_payout_score import S
from scripts.jrdb_morning184 import common as C
from scripts.source_exclusive180 import manual, service
from horseracing_training.source_exclusive180 import production as P


def verify():
    expected, batches, _ = source_pairs()
    key, races = next(iter(batches.items()))
    pair, saved = next((pair, saved) for pair, saved in races if pair["offset_minutes"] == 90)
    day, config_sha = key
    rid = pair["race_id"]
    policy, policy_sha = manual.strict_policy(ROOT / "config/source-operations.json")
    cutoff = S.aware(saved["projection_audit"]["cutoff"])
    computed = S.aware(saved["computed_at"])
    recorded = S.aware(pair["recorded_at"])
    archived_cfg = OUT / "replay-configs" / f"{day}-{config_sha[:12]}.json"
    timing = {"first_day": day, "frozen_at": pair["official_quote_at"]}
    target = expected.loc[expected.race_id.eq(rid)].reset_index(drop=True)
    orig_sha = S.sha
    with (
        TemporaryDirectory(prefix="annual204-shadow-replay-") as tmp,
        patch.object(P, "file_sha", lambda path: C.file_sha(stage.planned_path(path))),
        patch.object(S, "sha", lambda path: orig_sha(stage.planned_path(path))),
        patch.object(floor, "BASE", Path(tmp).resolve() / "floor"),
        patch.object(annual, "BASE", Path(tmp).resolve() / "annual"),
    ):
        dest = Path(tmp).resolve() / "production"
        dest.mkdir()
        cfg = dest / "model-config.snapshot.json"
        copy2(archived_cfg, cfg)
        runtime = service.load_runtime(cfg, day=dt.date.fromisoformat(day), policy=policy, clock=lambda: cutoff)
        projection = archived_projection(saved, runtime, policy, dt.date.fromisoformat(day))
        prediction = service.predict_native(runtime["production"], projection, additions=runtime["additions"],
                                            capture_clr=True, clock=lambda: computed)
        quote = dest / "official-win-place-odds.json"
        copy2(pair["quote"]["path"], quote)
        capture = {**saved["official_win_place_snapshot"], "path": str(quote)}
        receipt = service.prepare_compute_receipt(
            runtime=runtime, projection=projection, prediction=prediction,
            official={"receipts": saved["official_receipts"], "receipt_shas": saved["official_receipt_shas"]},
            run_id=saved["run_id"], policy_sha=policy_sha, model_config_snapshot_path=cfg, odds_capture=capture,
        )
        body = C.write(dest / "compute-receipt.json", receipt)
        original_marker = C.read(pair["baseline_commit"]["path"])
        updated = {**original_marker, "receipt_path": str(body),
                   "receipt_sha": receipt["receipt_sha"], "receipt_file_sha": C.file_sha(body)}
        marker = C.write(dest / "compute-receipt.committed.json", C.seal(updated, "commit_sha"))
        result = {"receipt_path": str(body), "receipt_file_sha": C.file_sha(body), "commit_marker_path": str(marker)}
        floor.record({**floor.registration(), **timing}, runtime, prediction, result, lambda: recorded)
        annual.record({**annual.registration(), **timing}, runtime, prediction, result, lambda: recorded)
        controls = C.sealed(C.read(floor.BASE / "pairs" / day / f"{rid}.json"), "pair_sha")
        forecasts = C.sealed(C.read(annual.BASE / "pairs" / day / f"{rid}.json"), "pair_sha")
        rows = pd.DataFrame(forecasts["paired"])
        assert rows[P.KEYS].equals(target[P.KEYS])
        np.testing.assert_array_equal(rows.odds, target.odds)
        np.testing.assert_allclose(rows.current, target.current, rtol=0, atol=1e-12)
        np.testing.assert_allclose(rows.annual15, target.annual15, rtol=0, atol=1e-12)
        assert set(floor.ARMS) <= set(pd.DataFrame(controls["paired"]))
        release_sha = receipt["prediction_audit"]["sk_blend"]["annual_winner_promotion_sha"]
        assert controls["published_annual_winner_promotion_sha"] == release_sha
        proof = {"status": "PASS", "race_id": rid, "day": day, "quote": pair["quote"],
                 "saved_pair_matches_old_and_annual": True, "old_and_annual_are_distinct": not np.array_equal(rows.current, rows.annual15),
                 "shadow_production_receipt_sha": receipt["receipt_sha"], "sandbox_only": True}
        print(C.write(OUT / "shadow-replay.json", C.seal(proof, "report_sha"), immutable=True))


if __name__ == "__main__":
    verify()
