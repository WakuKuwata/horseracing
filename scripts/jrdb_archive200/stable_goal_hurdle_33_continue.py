"""Resume the pre-registered hurdle experiment with immutable progress receipts."""

from __future__ import annotations

import argparse
import signal
from pathlib import Path
from unittest.mock import patch

from . import stable_goal_hurdle_33_hypotheses as experiment


class BoundaryPause(Exception):
    def __init__(self, path):
        self.path = path


def run(output, limit):
    pause = False
    save_progress = experiment._progress

    def request_pause(*_):
        nonlocal pause
        pause = True

    signal.signal(signal.SIGUSR1, request_pause)

    def checkpoint(store, registration, records):
        class VersionedProgress:
            def write_json(self, filename, contents):
                experiment.c.require(
                    filename == "report.json", "HURDLE_PROGRESS_EXPECTED_AGGREGATE"
                )
                remaining = contents["remaining"]
                target = (
                    "final-report.json"
                    if not remaining
                    else f"progress/{len(records):03d}.json"
                )
                return store.write_json(target, contents)

        path = save_progress(VersionedProgress(), registration, records)
        if pause or (limit is not None and len(records) == limit):
            raise BoundaryPause(path)
        return path

    with patch.object(experiment, "_progress", checkpoint):
        try:
            return experiment.run(output, max_rounds=limit)
        except BoundaryPause as stopped:
            return stopped.path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=experiment.OUT)
    parser.add_argument("--max-rounds", type=int)
    args = parser.parse_args()
    print(run(args.output, args.max_rounds), flush=True)
