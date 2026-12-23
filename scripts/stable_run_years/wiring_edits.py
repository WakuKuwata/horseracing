"""束縛された 2 ファイル(振り分け・生成)への v44 の追加分。土台は v42 が入った今の本番の 2 ファイル。

v44 の採用記録がなければ、書く値は今とまったく同じ。失敗した朝の埋め直しは、v42 の仕組みを v44 まで広げた同じ関数に替える。
"""

from __future__ import annotations

SERVING = (
    (
        'RUN_READING_MODEL = "jrdb-stable-pl-flat-run-reading-v42"\n',
        'RUN_READING_MODEL = "jrdb-stable-pl-flat-run-reading-v42"\n'
        "# v42's reading with its weights and trees learned from 2012 on instead of 2019.\n"
        'RUN_YEARS_MODEL = "jrdb-stable-pl-flat-run-years-v44"\n',
    ),
    ("VERSIONED_MODELS = {\n", "VERSIONED_MODELS = {\n    RUN_YEARS_MODEL,\n"),
    (
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n",
        "def run_years_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / RUN_YEARS_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def run_years_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, run_years_path, RUN_YEARS_MODEL, "RUN_YEARS", now)\n'
        "\n\n"
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n"
        "    parent = run_years_parent_for(root, day, now=now, post=post)\n"
        "    longer = run_years_for(root, day, now=now)\n"
        "    if longer is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == longer["parent_model"] == RUN_READING_MODEL\n'
        '            and parent["release_sha"] == longer["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == longer["base_release_sha"]\n'
        '            and parent["valid_until"] == longer["valid_until"],\n'
        '            "STABLE_RUN_YEARS_PARENT_CHANGED")\n'
        "    return longer\n"
        "\n\n"
        "def run_years_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
    ),
)
FORECAST = (
    (
        "            from scripts.stable_run_reading import bundle as run_reading\n"
        "\n"
        "            first = run_reading.retry_cutoff(ROOT, day, cutoff, now)\n",
        "            from scripts.stable_run_years import bundle as run_years\n"
        "\n"
        "            first = run_years.retry_cutoff(ROOT, day, cutoff, now)\n",
    ),
    (
        "        from scripts.stable_run_reading import bundle as run_reading\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & run_reading.waiting(ROOT, day, now).keys())\n",
        "        from scripts.stable_run_years import bundle as run_years\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & run_years.waiting(ROOT, day, now).keys())\n",
    ),
    (
        '    if selected and selected["model_version"] == serving.RUN_READING_MODEL:\n',
        '    if selected and selected["model_version"] == serving.RUN_YEARS_MODEL:\n'
        "        # v42 and everything below it are written first, so a failure here leaves them in place.\n"
        "        from scripts.stable_run_years import bundle as run_years\n"
        "\n"
        "        parent = serving.run_years_parent_for(ROOT, day, now=now)\n"
        "        return run_years.publish_through(\n"
        "            lambda: _publish_flat(\n"
        "                day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                stage_refined=stage_refined, runs=runs, selected_override=parent,\n"
        "            ),\n"
        "            ROOT, selected, parent, day, rows, clock=clock,\n"
        "        )\n"
        '    if selected and selected["model_version"] == serving.RUN_READING_MODEL:\n',
    ),
)
