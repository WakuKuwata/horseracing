from __future__ import annotations

if __name__ == "__main__":
    from horseracing_db.source_guard180 import cli_gate

    result = cli_gate("live")
    if result is None:
        from .cli import main

        result = main()
    raise SystemExit(result)
