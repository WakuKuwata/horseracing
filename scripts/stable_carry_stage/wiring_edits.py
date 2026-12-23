"""束縛された 2 ファイル(振り分け・生成)への v38 の追加分。土台は v36 が入った今の本番の 2 ファイル。

v38 の採用記録がなければ、書く値は今とまったく同じ。失敗した朝の埋め直しは、v36 の仕組みを v38 まで広げた同じ関数に替える。
"""

from __future__ import annotations

SERVING = (
    (
        'TEXT_STAGE_MODEL = "jrdb-stable-pl-flat-past-comments-v36"\n',
        'TEXT_STAGE_MODEL = "jrdb-stable-pl-flat-past-comments-v36"\n'
        "# v36 moved by how far the market and the forecast disagreed in the past races of the horse, jockey and trainer.\n"
        'CARRY_STAGE_MODEL = "jrdb-stable-pl-flat-past-gap-v38"\n',
    ),
    ("VERSIONED_MODELS = {\n", "VERSIONED_MODELS = {\n    CARRY_STAGE_MODEL,\n"),
    (
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n",
        "def carry_stage_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / CARRY_STAGE_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def carry_stage_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, carry_stage_path, CARRY_STAGE_MODEL, "CARRY_STAGE", now)\n'
        "\n\n"
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n"
        "    parent = carry_stage_parent_for(root, day, now=now, post=post)\n"
        "    carried = carry_stage_for(root, day, now=now)\n"
        "    if carried is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == carried["parent_model"] == TEXT_STAGE_MODEL\n'
        '            and parent["release_sha"] == carried["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == carried["base_release_sha"]\n'
        '            and parent["valid_until"] == carried["valid_until"],\n'
        '            "STABLE_CARRY_STAGE_PARENT_CHANGED")\n'
        "    return carried\n"
        "\n\n"
        "def carry_stage_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
    ),
)
FORECAST = (
    (
        "            from scripts.stable_text_stage import bundle as text_stage\n"
        "\n"
        "            first = text_stage.retry_cutoff(ROOT, day, cutoff, now)\n",
        "            from scripts.stable_carry_stage import bundle as carry_stage\n"
        "\n"
        "            first = carry_stage.retry_cutoff(ROOT, day, cutoff, now)\n",
    ),
    (
        "        from scripts.stable_text_stage import bundle as text_stage\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & text_stage.waiting(ROOT, day, now).keys())\n",
        "        from scripts.stable_carry_stage import bundle as carry_stage\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & carry_stage.waiting(ROOT, day, now).keys())\n",
    ),
    (
        '    if selected and selected["model_version"] == serving.TEXT_STAGE_MODEL:\n',
        '    if selected and selected["model_version"] == serving.CARRY_STAGE_MODEL:\n'
        "        # v36 and everything below it are written first, so a failure of the carry leaves them in place.\n"
        "        from scripts.stable_carry_stage import bundle as carry_stage\n"
        "\n"
        "        parent = serving.carry_stage_parent_for(ROOT, day, now=now)\n"
        "        return carry_stage.publish_through(\n"
        "            lambda: _publish_flat(\n"
        "                day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                stage_refined=stage_refined, runs=runs, selected_override=parent,\n"
        "            ),\n"
        "            ROOT, selected, parent, day, rows, clock=clock,\n"
        "        )\n"
        '    if selected and selected["model_version"] == serving.TEXT_STAGE_MODEL:\n',
    ),
)
