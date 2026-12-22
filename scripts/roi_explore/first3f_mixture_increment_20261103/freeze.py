"""Seal the already trained model inputs and all new increment computations."""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import infer
import mixture
import score

ROOT = infer.ROOT


def freeze(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "protocol.json").exists():
        raise FileExistsError("Protocol already frozen; preserve original experiment")
    old = infer.read_json(infer.PRIOR / "protocol.json")
    if infer.sha(infer.PRIOR / "protocol.json") != infer.read_json(infer.PRIOR / "protocol-sha256.json")["sha256"]:
        raise ValueError("Prior reconstruction protocol changed")
    infer.check_hashes(old["input_and_source_sha256"])
    if infer.read_json(infer.PRIOR / "completion-validation.json")["status"] != "PASS":
        raise ValueError("Prior saved reconstruction did not complete")
    paths = sorted(set(mixture.paths() + score.source_paths() + score.input_paths() + score.provenance_paths() + [
        Path(__file__), infer.PRIOR / "completion-validation.json",
        infer.PRIOR / "score-report.json",
        ROOT / "docs/research/first3f-scarcity-recheck-20261103.md"]))
    bindings = {str(p.resolve().relative_to(ROOT)): infer.sha(p) for p in paths}
    document = {"experiment": "first3f_joint_only_six_member_increment_v1",
                "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "config": {"inference": infer.INFERENCE_CONFIG, "mixture": mixture.MIXTURE_CONFIG,
                           "scoring": score.CONFIG},
                "inference_runtime": infer.runtime(), "input_and_source_sha256": bindings,
                "new_fits": 0, "database_calls": 0, "can_adopt": False, "eligible_for_verdict": False}
    infer.write(out / "protocol.json", document)
    infer.write(out / "protocol-sha256.json", {"sha256": infer.sha(out / "protocol.json")})
    infer.verify(out)
    print(f"frozen {len(bindings)} inputs/sources; new fits=0", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    freeze(parser.parse_args().out)
