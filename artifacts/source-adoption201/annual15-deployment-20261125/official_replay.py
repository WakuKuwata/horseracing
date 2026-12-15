"""Replay the proposed production route with archived JRA quotes and JRDB inputs."""
from dataclasses import replace
import datetime as dt
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from deploy import OUT, ROOT, inspect_staged, stage
from horseracing_eval import jrdb_production204 as R
from horseracing_training.source_exclusive180 import production as P
from scripts import jrdb_expected_payout_forward as payout
from scripts import jrdb_expected_payout_score as scorer
from scripts.jrdb_clock_t90_replay import DAYS, archived_projection
from scripts.jrdb_morning184 import common as C
from scripts.source_exclusive180 import manual, service


def source_pairs():
    archive = ROOT / "artifacts/sk-10am-clock-residual-forward/pre-meeting-replay-flat/report.json"
    report = C.sealed(C.read(archive), "report_sha")
    ref = report["paired_predictions"]
    expected = pd.DataFrame(scorer.S.read(ref["path"], expected=ref["sha256"])["rows"])
    assert expected.race_id.nunique() == report["replayed_flat_races"] == 39
    paths = []
    for day in DAYS:
        folder = payout.BASE / "pairs" / day
        paths += [folder / f"{rid}-90.json" for rid in sorted(expected.loc[expected.race_date.eq(day), "race_id"].unique())]
        for offset in (15, 5):
            # Exercise two independent venues or races at each near-post offset/day.
            paths += sorted(folder.glob(f"*-{offset}.json"))[:2]
    refs, batches = {}, {}
    reg = payout.registration()
    for path in paths:
        pair, receipt = scorer._validate_pair(path, payout.SERVICE, reg, dt.datetime.now(dt.UTC), refs)
        key = (receipt["race_date"], receipt["model_config_file_sha"])
        batches.setdefault(key, []).append((pair, receipt))
    return expected, batches, refs


def rollback_production(production):
    activation = C.seal({k: v for k, v in production.activation.items() if k != R.ANNUAL_KEY}, "activation_sha")
    heads = {k: v for k, v in production.heads.items() if k != R.ANNUAL_HEAD}
    binding = dict(production.binding, activation_sha=P.identity_sha(activation))
    for field in ("completed_receipt_shas", "model_manifest_shas", "model_shas"):
        binding[field] = {k: v for k, v in binding[field].items() if k in heads}
    binding = C.seal(binding, "binding_sha")
    return replace(production, activation=activation, heads=heads, binding=binding)


def replay(*, smoke=False):
    active, policy = inspect_staged()
    _, policy_sha = manual.strict_policy(ROOT / "config/source-operations.json")
    expected, batches, refs = source_pairs()
    expected_counts = {90: 39, 15: 4, 5: 4}
    if smoke:
        first_key, first_races = next(iter(batches.items()))
        batches = {first_key: [next(r for r in first_races if r[0]["offset_minutes"] == n) for n in (90, 15, 5)]}
        expected_counts = {n: 1 for n in expected_counts}
    release = C.sealed(C.read(OUT / "promotion.json"), "promotion_sha")
    sandbox = C.write(OUT / "replay-activation-promotion.json", C.seal({
        **release, "effective_from": R.EFFECTIVE_FROM.isoformat(),
    }, "promotion_sha"), immutable=True)
    sandbox_descriptor = {"promotion_path": str(sandbox), "promotion_file_sha": C.file_sha(sandbox)}
    annual_shas = [m["model"]["file_sha"] for m in release["models"]]
    counts = {90: 0, 15: 0, 5: 0}
    maximum = {n: 0.0 for n in counts}
    selected_counts = {n: 0 for n in counts}
    rollback_checked = False
    hashes_checked = False
    with patch.object(P, "file_sha", lambda path: C.file_sha(stage.planned_path(path))):
        for ordinal, (key, races) in enumerate(batches.items(), 1):
            earliest = min(races, key=lambda x: x[1]["projection_audit"]["cutoff"])[1]
            day = dt.date.fromisoformat(earliest["race_date"])
            old_path = earliest["model_config_snapshot_path"]
            old = scorer.S.read(old_path, "activation_sha", expected=earliest["model_config_file_sha"], refs=refs)
            assert old[R.ADOPTION_KEY] == active[R.ADOPTION_KEY]
            pinned_paths = old["code_hashes"].keys() | active["code_hashes"].keys()
            replay_conf = C.seal({
                **old, "code_hashes": {path: P.file_sha(path) for path in pinned_paths},
                R.ANNUAL_KEY: sandbox_descriptor,
            }, "activation_sha")
            work = C.write(OUT / "replay-configs" / f"{day}-{key[1][:12]}.json", replay_conf, immutable=True)
            cutoff = scorer.S.aware(earliest["projection_audit"]["cutoff"])
            runtime = service.load_runtime(work, day=day, policy=policy, clock=lambda: cutoff)
            production = runtime["production"]
            assert production.binding["model_shas"][R.ANNUAL_HEAD] == annual_shas
            incumbent = production.binding["model_shas"][R.HEAD]
            assert not set(annual_shas) & set(incumbent)
            for pair, saved in races:
                assert saved["policy_sha"] == policy_sha
                assert saved["model_config_file_sha"] == earliest["model_config_file_sha"]
                offset = pair["offset_minutes"]
                projection = archived_projection(saved, runtime, policy, day)
                computed = scorer.S.aware(saved["computed_at"])
                pred = service.predict_native(production, projection, additions=runtime["additions"],
                                              clock=lambda: computed)
                old_frame = pd.DataFrame(saved["predictions"])
                assert pred.frame[P.KEYS].equals(old_frame[P.KEYS])
                np.testing.assert_array_equal(pred.frame.odds, old_frame.odds)
                selected = pred.frame.p_raw * pred.frame.odds > payout.THRESHOLD
                mix = pred.audit["sk_blend"]
                assert pred.audit["native_features_sha"] == saved["prediction_audit"]["native_features_sha"]
                if offset == 90:
                    target = expected.loc[expected.race_id.eq(pair["race_id"])].reset_index(drop=True)
                    assert target[P.KEYS].equals(old_frame[P.KEYS])
                    np.testing.assert_array_equal(target.odds, pred.frame.odds)
                    target_win = target.annual15
                    assert pred.audit["head"] == R.HEAD and pred.audit["model_shas"][R.HEAD] == annual_shas
                    assert pred.audit["model_shas"][R.MARKET_HEAD] == saved["prediction_audit"]["model_shas"][R.MARKET_HEAD]
                    assert mix["weights"] == saved["prediction_audit"]["sk_blend"]["weights"]
                    receipt = service.prepare_compute_receipt(
                        runtime=runtime, projection=projection, prediction=pred,
                        official={"receipts": saved["official_receipts"], "receipt_shas": saved["official_receipt_shas"]},
                        run_id=saved["run_id"], policy_sha=policy_sha,
                    )
                    R.validate_receipt(receipt, replay_conf)
                    R.validate_receipt(saved, old)
                    hashes_checked = True
                    if not rollback_checked:
                        restored = rollback_production(production)
                        after = service.predict_native(restored, projection, additions=runtime["additions"],
                                                       clock=lambda: computed)
                        np.testing.assert_allclose(after.frame.p_raw, old_frame.p_raw, rtol=0, atol=1e-12)
                        assert after.audit["model_shas"][R.HEAD] == incumbent
                        assert "annual_winner_promotion_sha" not in after.audit["sk_blend"]
                        rollback_checked = True
                else:
                    target_win = old_frame.p_raw
                    assert pred.audit["head"] == saved["prediction_audit"]["head"] == "winSK"
                    assert mix["weights"] == {"win112": 0.5, "winSK": 0.5}
                    assert "annual_winner_promotion_sha" not in mix
                np.testing.assert_allclose(pred.frame.p_raw, target_win, rtol=0, atol=1e-12)
                np.testing.assert_array_equal(selected, target_win * old_frame.odds > payout.THRESHOLD)
                maximum[offset] = max(maximum[offset], float(np.max(np.abs(pred.frame.p_raw - target_win))))
                counts[offset] += 1
                selected_counts[offset] += int(selected.sum())
            del runtime, production
            restored = None
            print(f"{day} snapshot {ordinal}/{len(batches)} verified", flush=True)
    assert rollback_checked and hashes_checked and counts == expected_counts
    example = "202605050101"
    post = dt.datetime(2026, 11, 28, 3, tzinfo=dt.UTC)
    posts = {example: post.isoformat()}
    for seconds, enabled in [(3600.000001, True), (3600, False), (3599.999999, False), (900, False), (300, False)]:
        assert bool(P._sk_early_races(posts, post - dt.timedelta(seconds=seconds))) is enabled
    result = {
        "status": "PASS", "effective_activation_sha": active["activation_sha"],
        "scope": "Archived JRA official quotes and JRDB projections; sandbox effective date for historical replay only.",
        "days": sorted({day for day, _ in batches}), "replayed_races_by_offset": {str(n): value for n, value in counts.items()},
        "max_error_by_offset": {str(n): value for n, value in maximum.items()},
        "selection_matches_saved_probabilities": True,
        "selected_by_offset": {str(n): value for n, value in selected_counts.items()},
        "receipt_validates_annual_and_archived_incumbent": hashes_checked,
        "rollback_matches_incumbent": rollback_checked,
        "exact_sixty_minute_boundary": True, "input_refs": refs,
    }
    name = "official-replay-smoke.json" if smoke else "official-replay.json"
    print(C.write(OUT / name, C.seal(result, "replay_sha"), immutable=True))
