"""束縛された 2 ファイル(振り分け・生成)への v36 の追加分。土台は v35 が入った今の本番の 2 ファイル。

v36 の採用記録がなければ、書く値は今とまったく同じ。失敗した朝の埋め直しは、v35 の仕組みを v36 まで広げた同じ関数に替える。
"""

from __future__ import annotations

SERVING = (
    (
        'PLACE_STAGE_MODEL = "jrdb-stable-pl-flat-place-stage-v35"\n',
        'PLACE_STAGE_MODEL = "jrdb-stable-pl-flat-place-stage-v35"\n'
        "# v35 moved by the comments on each runner's last three runs.\n"
        'TEXT_STAGE_MODEL = "jrdb-stable-pl-flat-past-comments-v36"\n',
    ),
    ("VERSIONED_MODELS = {\n", "VERSIONED_MODELS = {\n    TEXT_STAGE_MODEL,\n"),
    (
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n",
        "def text_stage_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / TEXT_STAGE_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def text_stage_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, text_stage_path, TEXT_STAGE_MODEL, "TEXT_STAGE", now)\n'
        "\n\n"
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n"
        "    parent = text_stage_parent_for(root, day, now=now, post=post)\n"
        "    comments = text_stage_for(root, day, now=now)\n"
        "    if comments is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == comments["parent_model"] == PLACE_STAGE_MODEL\n'
        '            and parent["release_sha"] == comments["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == comments["base_release_sha"]\n'
        '            and parent["valid_until"] == comments["valid_until"],\n'
        '            "STABLE_TEXT_STAGE_PARENT_CHANGED")\n'
        "    return comments\n"
        "\n\n"
        "def text_stage_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
    ),
)
FORECAST = (
    (
        "            from scripts.stable_place_stage import bundle as place_stage\n"
        "\n"
        "            first = place_stage.retry_cutoff(ROOT, day, cutoff, now)\n",
        "            from scripts.stable_text_stage import bundle as text_stage\n"
        "\n"
        "            first = text_stage.retry_cutoff(ROOT, day, cutoff, now)\n",
    ),
    (
        "        from scripts.stable_place_stage import bundle as place_stage\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & place_stage.waiting(ROOT, day, now).keys())\n",
        "        from scripts.stable_text_stage import bundle as text_stage\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & text_stage.waiting(ROOT, day, now).keys())\n",
    ),
    (
        '    if selected and selected["model_version"] == serving.PLACE_STAGE_MODEL:\n',
        '    if selected and selected["model_version"] == serving.TEXT_STAGE_MODEL:\n'
        "        # v35 and everything below it are written first, so a failure of the comments leaves them in place.\n"
        "        from scripts.stable_text_stage import bundle as text_stage\n"
        "\n"
        "        parent = serving.text_stage_parent_for(ROOT, day, now=now)\n"
        "        return text_stage.publish_through(\n"
        "            lambda: _publish_flat(\n"
        "                day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                stage_refined=stage_refined, runs=runs, selected_override=parent,\n"
        "            ),\n"
        "            ROOT, selected, parent, day, clock=clock,\n"
        "        )\n"
        '    if selected and selected["model_version"] == serving.PLACE_STAGE_MODEL:\n',
    ),
)
