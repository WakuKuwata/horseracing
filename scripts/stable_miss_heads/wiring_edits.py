"""束縛された 2 ファイル(振り分け・生成)への v52 の追加分。土台は v50 が入った今の本番の 2 ファイル。

v52 の採用記録がなければ、書く値は今とまったく同じ。失敗した朝の埋め直しは、v50 の仕組みを v52 まで広げた同じ関数に替える。
"""

from __future__ import annotations

SERVING = (
    (
        'PEOPLE_MODEL = "jrdb-stable-pl-flat-people-v50"\n',
        'PEOPLE_MODEL = "jrdb-stable-pl-flat-people-v50"\n'
        "# v50 with its three probabilities moved by the night's score of what the market misses (no price of the day).\n"
        'MISS_HEADS_MODEL = "jrdb-stable-pl-flat-miss-heads-v52"\n',
    ),
    ("VERSIONED_MODELS = {\n", "VERSIONED_MODELS = {\n    MISS_HEADS_MODEL,\n"),
    (
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n",
        "def miss_heads_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / MISS_HEADS_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def miss_heads_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, miss_heads_path, MISS_HEADS_MODEL, "MISS_HEADS", now)\n'
        "\n\n"
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n"
        "    parent = miss_heads_parent_for(root, day, now=now, post=post)\n"
        "    missed = miss_heads_for(root, day, now=now)\n"
        "    if missed is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == missed["parent_model"] == PEOPLE_MODEL\n'
        '            and parent["release_sha"] == missed["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == missed["base_release_sha"]\n'
        '            and parent["valid_until"] == missed["valid_until"],\n'
        '            "STABLE_MISS_HEADS_PARENT_CHANGED")\n'
        "    return missed\n"
        "\n\n"
        "def miss_heads_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
    ),
)
FORECAST = (
    (
        "            from scripts.stable_people_stage import bundle as people_stage\n"
        "\n"
        "            first = people_stage.retry_cutoff(ROOT, day, cutoff, now)\n",
        "            from scripts.stable_miss_heads import bundle as miss_heads\n"
        "\n"
        "            first = miss_heads.retry_cutoff(ROOT, day, cutoff, now)\n",
    ),
    (
        "        from scripts.stable_people_stage import bundle as people_stage\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & people_stage.waiting(ROOT, day, now).keys())\n",
        "        from scripts.stable_miss_heads import bundle as miss_heads\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & miss_heads.waiting(ROOT, day, now).keys())\n",
    ),
    (
        '    if selected and selected["model_version"] == serving.PEOPLE_MODEL:\n',
        '    if selected and selected["model_version"] == serving.MISS_HEADS_MODEL:\n'
        "        # v50 and everything below it are written first, so a failure here leaves them in place.\n"
        "        from scripts.stable_miss_heads import bundle as miss_heads\n"
        "\n"
        "        parent = serving.miss_heads_parent_for(ROOT, day, now=now)\n"
        "        return miss_heads.publish_through(\n"
        "            lambda: _publish_flat(\n"
        "                day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                stage_refined=stage_refined, runs=runs, selected_override=parent,\n"
        "            ),\n"
        "            ROOT, selected, parent, day, clock=clock,\n"
        "        )\n"
        '    if selected and selected["model_version"] == serving.PEOPLE_MODEL:\n',
    ),
)
