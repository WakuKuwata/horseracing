"""束縛された 2 ファイル(振り分け・生成)への障害 v10 の追加分。土台は v38 が入った今の本番の 2 ファイル。平地の行には触らない。"""

from __future__ import annotations

SERVING = (
    (
        'OBSTACLE_FIELD_MODEL = "jrdb-stable-pl-obstacle-field-v9"\nOBSTACLE_MODELS = {OBSTACLE_FIELD_MODEL, ',
        'OBSTACLE_FIELD_MODEL = "jrdb-stable-pl-obstacle-field-v9"\n'
        "# v9 on a foundation that also reads the day's JRDB indices (KYI).\n"
        'OBSTACLE_INDEX_MODEL = "jrdb-stable-pl-obstacle-day-index-v10"\n'
        "OBSTACLE_MODELS = {OBSTACLE_INDEX_MODEL, OBSTACLE_FIELD_MODEL, ",
    ),
    (
        "def obstacle_release_for(root: Path, day: dt.date, *, now):\n",
        "def obstacle_index_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / OBSTACLE_INDEX_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def obstacle_release_for(root: Path, day: dt.date, *, now):\n"
        "    parent = obstacle_index_parent_for(root, day, now=now)\n"
        '    indexed = _rolling_for(root, day, obstacle_index_path, OBSTACLE_INDEX_MODEL, "OBSTACLE_INDEX", now)\n'
        "    if indexed is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == indexed["parent_model"] == OBSTACLE_FIELD_MODEL\n'
        '            and parent["release_sha"] == indexed["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == indexed["base_release_sha"]\n'
        '            and parent["valid_until"] == indexed["valid_until"]\n'
        '            and type(indexed["track_code"]) is int and indexed["track_code"] == OBSTACLE_TRACK_CODE,\n'
        '            "STABLE_OBSTACLE_INDEX_PARENT_CHANGED")\n'
        "    return indexed\n"
        "\n\n"
        "def obstacle_index_parent_for(root: Path, day: dt.date, *, now):\n",
    ),
)
FORECAST = (
    (
        "    if version == serving.OBSTACLE_FIELD_MODEL:\n"
        "        previous = serving.obstacle_parent_for(ROOT, day, now=now)\n",
        "    if version == serving.OBSTACLE_INDEX_MODEL:\n"
        "        # v9 and everything below it are written first, so a failure here leaves them in place.\n"
        "        from scripts.stable_obstacle_index import bundle as day_index\n"
        "\n"
        "        previous = serving.obstacle_index_parent_for(ROOT, day, now=now)\n"
        '        morning.require(previous and previous["release_sha"] == active["parent_release_sha"],\n'
        '                        "STABLE_OBSTACLE_INDEX_PARENT_CHANGED")\n'
        "        day_index.publish_parent(lambda: _publish_obstacle(\n"
        "            day, rows, posts, declared, members, cutoff, now, clock, selected=previous))\n"
        '        version_paths = {version: lambda root: serving.obstacle_index_path(root, day, "manifest")}\n'
        "    elif version == serving.OBSTACLE_FIELD_MODEL:\n"
        "        previous = serving.obstacle_parent_for(ROOT, day, now=now)\n",
    ),
    (
        "    if version == serving.OBSTACLE_FIELD_MODEL:\n"
        "        from scripts.hurdle_rolling import runtime as field_runtime\n",
        "    if version == serving.OBSTACLE_INDEX_MODEL:\n"
        "        values, proof = day_index.predict(ROOT, active, previous, rows, day, cutoff, kyi_member=members.get(\"KYI\"))\n"
        "    elif version == serving.OBSTACLE_FIELD_MODEL:\n"
        "        from scripts.hurdle_rolling import runtime as field_runtime\n",
    ),
)
