"""束縛された 2 ファイル(振り分け・生成)への v46 の追加分。土台は v44 が入った今の本番の 2 ファイル。

v46 の採用記録がなければ、書く値は今とまったく同じ。失敗した朝の埋め直しは、v44 の仕組みを v46 まで広げた同じ関数に替える。
"""

from __future__ import annotations

SERVING = (
    (
        'RUN_YEARS_MODEL = "jrdb-stable-pl-flat-run-years-v44"\n',
        'RUN_YEARS_MODEL = "jrdb-stable-pl-flat-run-years-v44"\n'
        "# v44 with its winner moved by the night's score of what the market misses (no price of the day).\n"
        'MARKET_MISS_MODEL = "jrdb-stable-pl-flat-market-miss-v46"\n',
    ),
    ("VERSIONED_MODELS = {\n", "VERSIONED_MODELS = {\n    MARKET_MISS_MODEL,\n"),
    (
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n",
        "def market_miss_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / MARKET_MISS_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def market_miss_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, market_miss_path, MARKET_MISS_MODEL, "MARKET_MISS", now)\n'
        "\n\n"
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n"
        "    parent = market_miss_parent_for(root, day, now=now, post=post)\n"
        "    missed = market_miss_for(root, day, now=now)\n"
        "    if missed is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == missed["parent_model"] == RUN_YEARS_MODEL\n'
        '            and parent["release_sha"] == missed["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == missed["base_release_sha"]\n'
        '            and parent["valid_until"] == missed["valid_until"],\n'
        '            "STABLE_MARKET_MISS_PARENT_CHANGED")\n'
        "    return missed\n"
        "\n\n"
        "def market_miss_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
    ),
)
FORECAST = (
    (
        "            from scripts.stable_run_years import bundle as run_years\n"
        "\n"
        "            first = run_years.retry_cutoff(ROOT, day, cutoff, now)\n",
        "            from scripts.stable_market_miss import bundle as market_miss\n"
        "\n"
        "            first = market_miss.retry_cutoff(ROOT, day, cutoff, now)\n",
    ),
    (
        "        from scripts.stable_run_years import bundle as run_years\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & run_years.waiting(ROOT, day, now).keys())\n",
        "        from scripts.stable_market_miss import bundle as market_miss\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & market_miss.waiting(ROOT, day, now).keys())\n",
    ),
    (
        '    if selected and selected["model_version"] == serving.RUN_YEARS_MODEL:\n',
        '    if selected and selected["model_version"] == serving.MARKET_MISS_MODEL:\n'
        "        # v44 and everything below it are written first, so a failure here leaves them in place.\n"
        "        from scripts.stable_market_miss import bundle as market_miss\n"
        "\n"
        "        parent = serving.market_miss_parent_for(ROOT, day, now=now)\n"
        "        return market_miss.publish_through(\n"
        "            lambda: _publish_flat(\n"
        "                day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                stage_refined=stage_refined, runs=runs, selected_override=parent,\n"
        "            ),\n"
        "            ROOT, selected, parent, day, clock=clock,\n"
        "        )\n"
        '    if selected and selected["model_version"] == serving.RUN_YEARS_MODEL:\n',
    ),
)
