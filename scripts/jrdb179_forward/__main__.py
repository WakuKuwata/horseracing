"""Explicit manual forward preparation; capture sends nothing without --send."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import re

from .common import PREPARATION, publish
from .runtime import DEFAULT_RUNTIME, prepare_runtime, verify_runtime


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    sub.add_parser("verify-runtime")
    capture = sub.add_parser("capture")
    capture.add_argument("--date", required=True, type=dt.date.fromisoformat)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--send", action="store_true")
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--date", required=True, type=dt.date.fromisoformat)
    freeze.add_argument("--morning", type=Path, required=True)
    freeze.add_argument("--capture", type=Path, required=True)
    freeze.add_argument("--decode", type=Path, required=True)
    qualify = sub.add_parser("qualify")
    qualify.add_argument("--date", required=True, type=dt.date.fromisoformat)
    qualify.add_argument("--input", type=Path)
    qualify.add_argument("--watch", action="store_true")
    register = sub.add_parser("register-forward")
    register.add_argument("--qualification", type=Path, required=True)
    register.add_argument(
        "--dates", nargs=12, required=True, type=dt.date.fromisoformat
    )
    observe = sub.add_parser("observe-forward")
    observe.add_argument("--candidate", type=Path, required=True)
    observe.add_argument("--date", type=dt.date.fromisoformat, required=True)
    observe.add_argument("--input", type=Path, required=True)
    status = sub.add_parser("forward-status")
    status.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args(argv)
    from horseracing_db.source_guard180 import cli_gate

    refused = cli_gate('forward179', args, argv=argv)
    if refused is not None:
        return refused
    try:
        if args.command == "prepare":
            result = prepare_runtime()
            public = {
                "status": result["status"],
                "operational_registration_sha": result["operational_registration_sha"],
                "horizon_started": False,
            }
        elif args.command == "verify-runtime":
            result = verify_runtime()
            public = {
                "status": "VERIFIED_PREPARED_RUNTIME",
                "operational_registration_sha": result["operational_registration_sha"],
                "horizon_started": False,
            }
        elif args.command == "capture":
            from .capture import capture_day

            public = capture_day(
                args.date,
                output=args.output,
                send=args.send,
                runtime_registration_path=DEFAULT_RUNTIME,
            )
        elif args.command == "freeze":
            from .qualify import freeze_day

            public = freeze_day(
                args.date,
                morning_path=args.morning,
                capture_path=args.capture,
                decode_path=args.decode,
            )
        elif args.command == "register-forward":
            from .forward import register_forward

            public = register_forward(args.qualification, args.dates)
        elif args.command == "observe-forward":
            from .forward import observe_forward

            public = observe_forward(
                args.candidate, args.date, input_manifest=args.input
            )
        elif args.command == "forward-status":
            from .forward import forward_status

            public = forward_status(args.candidate)
        else:
            from .qualify import qualify_day, watch_day

            if args.watch:
                if args.input is None:
                    raise ValueError("SEALED_INPUT_REQUIRED_FOR_WATCH")
                public = watch_day(args.date, input_manifest=args.input)
            else:
                result = qualify_day(args.date, input_manifest=args.input)
                public = {
                    k: result.get(k)
                    for k in (
                        "status",
                        "day",
                        "quotes",
                        "v5_quotes",
                        "eligible_records",
                        "reasons",
                        "horizon_started",
                    )
                }
        print(json.dumps(public, sort_keys=True, default=str))
        return 0
    except Exception as error:
        reason = (
            str(error)
            if isinstance(error, ValueError)
            and re.fullmatch(r"[A-Z][A-Z0-9_]{1,95}", str(error))
            else type(error).__name__
        )
        public = {
            "status": "REFUSED",
            "command": args.command,
            "reason": reason,
            "horizon_started": False,
        }
        publish(
            PREPARATION
            / "refusals"
            / f"{dt.datetime.now(dt.UTC).strftime('%Y%m%dT%H%M%S%fZ')}.json",
            public,
        )
        print(json.dumps(public, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
