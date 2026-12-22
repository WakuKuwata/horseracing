"""Supplemental metadata check only; original replay and all frozen math retained."""
from __future__ import annotations

import argparse
from pathlib import Path

import compat as C

R = C.module("catboost_family_original_replay_recovery", C.SOURCE / "replay.py")
_ORIGINAL_PREDICT = R.train.predict_native
_RECOVERY_OUT = C.OUT


def compatible_predict(frame, folder, arm, year=2026):
    if arm != "catboost":
        return _ORIGINAL_PREDICT(frame, folder, arm, year)
    T = R.train
    T.assert_native()
    receipt, spec = T.checked_member(folder)
    if (spec["features"] != T.NUM or spec["cats"] != T.CAT or spec["feature_order"] != T.FEATURES
            or spec["objective"] != "binary" or spec["trained_for_year"] != year
            or spec["train_through"] != year - 1 or spec["training_cutoff"] >= f"{year}-01-01"):
        raise ValueError("Native replay feature/year/cutoff contract differs")
    model = T.cb.CatBoostClassifier().load_model(str(Path(folder) / "model.cbm"))
    if (model.tree_count_ != 300 or model.feature_names_ != T.FEATURES
            or model.get_cat_feature_indices() != list(range(len(T.NUM), len(T.FEATURES)))):
        raise ValueError("CatBoost native shape differs")
    T.assert_no_ctr(T.read(Path(folder) / "model.json"), 300)
    C.check_requested_and_resolved(receipt, spec, model.get_all_params())
    C.audit_record(folder, _RECOVERY_OUT)
    raw, probabilities, _ = T.cb_raw(model, T.pool(frame, spec["cat_maps"]))
    return raw, probabilities


def recover(out=C.OUT):
    global _RECOVERY_OUT
    out = Path(out).resolve()
    _RECOVERY_OUT = out
    C.verify(out)
    C.T.M.verify_mapping(C.read(out / "compatibility/output-sha256.json"))
    if (out / "replay-predictions").exists() or (out / "replay-report.json").exists():
        raise ValueError("Recovery is create-once; failed partial outputs must be preserved elsewhere")
    R.train.predict_native = compatible_predict
    R.run(out)
    C.verify(out)
    C.T.M.verify_mapping(C.read(out / "compatibility/output-sha256.json"))
    C.write(out / "compatibility/recovery-receipt.json", {"status": "PASS", "recovery_attempt": 1,
        "main_protocol_sha256": C.sha(out / "protocol.json"),
        "compatibility_protocol_sha256": C.sha(out / "compatibility/compatibility-protocol.json"),
        "native_payload_audit_sha256": C.sha(out / "compatibility/model-audit.json"),
        "replay_report_sha256": C.sha(out / "replay-report.json"),
        "replay_output_manifest_sha256": C.sha(out / "replay-output-sha256.json"),
        "new_fits": 0, "model_or_policy_changes": 0, "original_core_changes": 0,
        "metadata_equivalence_only": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "audit", "recover"))
    parser.add_argument("--out", type=Path, default=C.OUT)
    args = parser.parse_args()
    {"freeze": C.freeze, "audit": C.audit, "recover": recover}[args.command](args.out)


if __name__ == "__main__":
    main()
