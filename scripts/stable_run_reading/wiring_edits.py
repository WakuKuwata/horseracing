"""束縛された 2 ファイル(振り分け・生成)への v42 の追加分。土台は v40 と障害 v10 が入った今の本番の 2 ファイル。

v42 の採用記録がなければ、書く値は今とまったく同じ。失敗した朝の埋め直しは、v40 の仕組みを v42 まで広げた同じ関数に替える。
"""

from __future__ import annotations

SERVING = (
    (
        'RUN_POOL_MODEL = "jrdb-stable-pl-flat-past-runs-v40"\n',
        'RUN_POOL_MODEL = "jrdb-stable-pl-flat-past-runs-v40"\n'
        "# The same past runs read deeper: more of what happened in each, and its combinations with today's race.\n"
        'RUN_READING_MODEL = "jrdb-stable-pl-flat-run-reading-v42"\n',
    ),
    ("VERSIONED_MODELS = {\n", "VERSIONED_MODELS = {\n    RUN_READING_MODEL,\n"),
    (
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n",
        "def run_reading_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / RUN_READING_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def run_reading_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, run_reading_path, RUN_READING_MODEL, "RUN_READING", now)\n'
        "\n\n"
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n"
        "    parent = run_reading_parent_for(root, day, now=now, post=post)\n"
        "    reading = run_reading_for(root, day, now=now)\n"
        "    if reading is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == reading["parent_model"] == RUN_POOL_MODEL\n'
        '            and parent["release_sha"] == reading["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == reading["base_release_sha"]\n'
        '            and parent["valid_until"] == reading["valid_until"],\n'
        '            "STABLE_RUN_READING_PARENT_CHANGED")\n'
        "    return reading\n"
        "\n\n"
        "def run_reading_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
    ),
)
FORECAST = (
    (
        "            from scripts.stable_run_pool import bundle as run_pool\n"
        "\n"
        "            first = run_pool.retry_cutoff(ROOT, day, cutoff, now)\n",
        "            from scripts.stable_run_reading import bundle as run_reading\n"
        "\n"
        "            first = run_reading.retry_cutoff(ROOT, day, cutoff, now)\n",
    ),
    (
        "        from scripts.stable_run_pool import bundle as run_pool\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & run_pool.waiting(ROOT, day, now).keys())\n",
        "        from scripts.stable_run_reading import bundle as run_reading\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & run_reading.waiting(ROOT, day, now).keys())\n",
    ),
    (
        '    if selected and selected["model_version"] == serving.RUN_POOL_MODEL:\n',
        '    if selected and selected["model_version"] == serving.RUN_READING_MODEL:\n'
        "        # v40 and everything below it are written first, so a failure here leaves them in place.\n"
        "        from scripts.stable_run_reading import bundle as run_reading\n"
        "\n"
        "        parent = serving.run_reading_parent_for(ROOT, day, now=now)\n"
        "        return run_reading.publish_through(\n"
        "            lambda: _publish_flat(\n"
        "                day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                stage_refined=stage_refined, runs=runs, selected_override=parent,\n"
        "            ),\n"
        "            ROOT, selected, parent, day, rows, clock=clock,\n"
        "        )\n"
        '    if selected and selected["model_version"] == serving.RUN_POOL_MODEL:\n',
    ),
)
