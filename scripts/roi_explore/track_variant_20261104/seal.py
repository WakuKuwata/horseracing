"""Seal the screened experiment after successful independent input validation."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import prepare as P
import replay as R
import run as T

ROOT = P.ROOT
QA = ROOT / "artifacts/track-variant-independent-20261104/preflight"


def seal(out):
    out = Path(out).resolve()
    T.assert_native()
    original = P.read(out / "prepare-protocol.json")
    for name, expected in original["input_and_source_sha256"].items():
        if P.sha(ROOT / name) != expected:
            raise ValueError(f"Preparation input/source changed: {name}")
    summary = P.read(out / "input-summary.json")
    for name, expected in summary["prepared_sha256"].items():
        if P.sha(out / name) != expected:
            raise ValueError(f"Prepared input changed: {name}")
    qa = P.read(QA / "result.json")
    if str(qa["status"]).upper() != "PASS" or qa["prepare_protocol_sha256"] != P.sha(
        out / "prepare-protocol.json"
    ):
        raise ValueError("Independent input validation must pass before model fitting")
    for name, expected in P.read(QA / "output-sha256.json").items():
        if P.sha(QA / name) != expected:
            raise ValueError("Independent QA output changed")
    for name, expected in P.read(QA / "oracle-source-sha256.json").items():
        if P.sha(QA.parent / name) != expected:
            raise ValueError("Independent input oracle source changed")
    smoke = P.read(out / "smoke-report.json")
    if str(smoke["status"]).upper() != "PASS":
        raise ValueError("Saved-body smoke must pass before model fitting")
    qa_paths = [
        QA / n
        for n in ("result.json", "output-sha256.json", "oracle-source-sha256.json")
    ]
    qa_paths += [QA.parent / n for n in P.read(QA / "oracle-source-sha256.json")]
    qa_paths += [QA / n for n in P.read(QA / "output-sha256.json")]
    aa = P.read(out / "neutral-aa-report.json")
    if aa["status"] != "PASS" or aa["new_booster_fits"] != 1 or aa["rounds"] != 300:
        raise ValueError("One neutral300round static84 AA must pass")
    if smoke["small_fits"] != 1 or smoke["rounds"] != 3:
        raise ValueError("One3round candidate smoke must pass")
    for name, expected in aa["source_sha256"].items():
        if P.sha(ROOT / name) != expected:
            raise ValueError("Neutral AA source changed")
    for name, expected in aa["artifacts_sha256"].items():
        if P.sha(ROOT / name) != expected:
            raise ValueError("Neutral AA artifact changed")
    smoke_paths = []
    for name, expected in smoke["source_sha256"].items():
        if P.sha(ROOT / name) != expected:
            raise ValueError("Smoke source changed before full freeze")
    for fit in smoke["fits"]:
        folder = (
            out
            / "smoke"
            / f"year_{fit['year']}"
            / fit["arm"]
            / f"seed_{fit['seed']:02}"
        )
        for name, expected in fit["hashes"].items():
            if P.sha(folder / name) != expected:
                raise ValueError("Smoke body or prediction changed")
            smoke_paths.append(folder / name)
        smoke_paths.append(folder / "receipt.json")
    # Preserve the first numerical-contract audit and its source before a retry.
    failed_paths = [p for name in ("preflight-attempt01", "preflight-attempt02")
                    for p in (QA.parent / name).rglob("*") if p.is_file()]
    prepare_archive = [p for p in (ROOT / "artifacts/track-variant-20261104-prepare-source").rglob("*") if p.is_file()]
    paths = sorted(
        set(
            P.source_paths()
            + P.input_paths()
            + T.source_paths()
            + T.input_paths()
            + R.source_paths()
            + R.input_paths()
            + [
                Path(__file__).resolve(),
                P.HERE / "decide.py",
                ROOT / "scripts/tests/test_track_variant_decide_20261104.py",
                out / "prepare-protocol.json",
                out / "input-summary.json",
                out / "smoke-report.json",
                out / "neutral-aa-report.json",
            ]
            + [out / name for name in summary["prepared_sha256"]]
            + qa_paths
            + smoke_paths
            + [ROOT / n for n in aa["artifacts_sha256"]]
            + failed_paths
            + prepare_archive
        )
    )
    paths = [p.resolve() for p in paths]
    if any(not p.is_file() for p in paths):
        raise ValueError("Missing frozen source or input")
    document = {
        "experiment": "track-variant-past-clock-residual-screen-v1",
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "config": {"preparation": P.CONFIG, "training": T.CONFIG, "replay": R.CONFIG},
        "input_and_source_sha256": {str(p.relative_to(ROOT)): P.sha(p) for p in paths},
        "runtime": T.runtime(),
        "independent_input_status": "PASS",
        "new_full_fits": 24,
        "small_smoke_fits": 1,
        "neutral_aa_fits": 1,
        "new_calibrator_fits": 0,
        "small_smoke_rounds": 3,
        "can_adopt": False,
        "eligible_for_verdict": False,
    }
    P.write(out / "protocol.json", document)
    P.write(out / "protocol-sha256.json", {"sha256": P.sha(out / "protocol.json")})
    T.verify(out)
    print(
        f"Frozen {len(paths)} source/input/independent-QA bindings; full fits still0",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=P.OUT)
    seal(parser.parse_args().out)
